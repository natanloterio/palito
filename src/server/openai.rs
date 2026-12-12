//! OpenAI-compatible request and response shapes (the subset Palito serves).
//!
//! Supported generation fields: `max_tokens`/`max_completion_tokens`, `stop`,
//! `response_format` (`text`, `json_object`, `json_schema`) and the sampling
//! fields of `super::sampling`. Omitted sampling fields take the server
//! defaults (greedy unless `palito serve` was started with `--temperature`).
//! Unsupported behavior (`n` > 1) is rejected rather than silently ignored;
//! other unknown fields are ignored.

use super::sampling::SamplingFields;
use super::worker::ReplyCall;
use palito::{
    chat::Message,
    engine::FinishReason,
    grammar::JsonSchema,
    tools::{ToolMode, ToolSpec},
    vision::{ImageInput, image_placeholder},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Deserialize)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    pub max_tokens: Option<u32>,
    pub max_completion_tokens: Option<u32>,
    pub stream_options: Option<StreamOptions>,
    /// llama.cpp/vLLM convention: `{"enable_thinking": false}` for Qwen3.
    pub chat_template_kwargs: Option<TemplateKwargs>,
    /// llama.cpp convention: "none" keeps `<think>` reasoning inside `content`;
    /// anything else returns it as `reasoning_content`.
    pub reasoning_format: Option<String>,
    pub n: Option<u32>,
    pub stop: Option<Value>,
    pub response_format: Option<Value>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    #[serde(flatten)]
    pub sampling: SamplingFields,
}

#[derive(Deserialize)]
pub struct CompletionRequest {
    pub prompt: Value,
    #[serde(default)]
    pub stream: bool,
    pub max_tokens: Option<u32>,
    pub stream_options: Option<StreamOptions>,
    pub n: Option<u32>,
    pub stop: Option<Value>,
    pub response_format: Option<Value>,
    #[serde(flatten)]
    pub sampling: SamplingFields,
}

#[derive(Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: Option<Value>,
    pub tool_calls: Option<Value>,
    pub tool_call_id: Option<String>,
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    fn has_tool_turn(&self) -> bool {
        self.role == "tool"
            || self
                .tool_calls
                .as_ref()
                .is_some_and(|calls| calls.as_array().is_none_or(|calls| !calls.is_empty()))
    }

    fn to_message(
        &self,
        string_arguments: bool,
        next_image: &mut usize,
    ) -> Result<Message, String> {
        let tool_calls = match &self.tool_calls {
            None | Some(Value::Null) => None,
            Some(calls) => Some(history_calls(calls, string_arguments)?),
        };
        let (text, images) = content_parts(self.content.as_ref(), next_image)?;
        Ok(Message {
            tool_calls,
            tool_call_id: self.tool_call_id.clone(),
            reasoning_content: self.reasoning_content.clone(),
            images,
            ..Message::new(&self.role, text)
        })
    }
}

/// Validated copy of a history turn's `tool_calls`. With `string_arguments`
/// false the template applies `tojson`, so valid JSON text is parsed first.
fn history_calls(calls: &Value, string_arguments: bool) -> Result<Value, String> {
    let calls = calls.as_array().ok_or("tool_calls must be an array")?;
    calls
        .iter()
        .map(|call| history_call(call, string_arguments))
        .collect::<Result<Vec<_>, _>>()
        .map(Value::Array)
}

fn history_call(call: &Value, string_arguments: bool) -> Result<Value, String> {
    let function = call.get("function").ok_or("tool call without \"function\"")?;
    function
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or("tool call function needs a non-empty string \"name\"")?;
    let arguments = match function.get("arguments") {
        Some(Value::String(text)) if !string_arguments => serde_json::from_str::<Value>(text)
            .unwrap_or_else(|_| Value::String(text.clone())),
        Some(value @ (Value::String(_) | Value::Object(_))) => value.clone(),
        _ => return Err("tool call arguments must be a string or an object".into()),
    };
    let mut copy = call.clone();
    copy["function"]["arguments"] = arguments;
    Ok(copy)
}

#[derive(Deserialize, Default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Deserialize)]
pub struct TemplateKwargs {
    pub enable_thinking: Option<bool>,
}

/// OpenAI's default for /v1/completions.
pub const COMPLETION_DEFAULT_MAX_TOKENS: u32 = 16;

impl ChatRequest {
    pub fn messages(&self) -> Result<Vec<Message>, String> {
        self.messages_for(true)
    }

    /// The messages for a template; see `history_calls` for `string_arguments`.
    pub fn messages_for(&self, string_arguments: bool) -> Result<Vec<Message>, String> {
        if self.messages.is_empty() {
            return Err("messages must not be empty".into());
        }
        let mut next_image = 0usize;
        self.messages
            .iter()
            .map(|message| message.to_message(string_arguments, &mut next_image))
            .collect()
    }

    pub fn has_tool_history(&self) -> bool {
        self.messages.iter().any(ChatMessage::has_tool_turn)
    }

    /// Whether the request has tools or tool turns in its history.
    pub fn uses_tools(&self) -> bool {
        self.tools.as_ref().is_some_and(|tools| !tools.is_empty()) || self.has_tool_history()
    }

    /// None when the request does not involve tools.
    pub fn tool_spec(&self) -> Result<Option<ToolSpec>, String> {
        let tools = self.tools.as_deref().unwrap_or_default();
        if tools.is_empty() {
            if demands_a_call(self.tool_choice.as_ref()) {
                return Err("tool_choice needs a non-empty tools list".into());
            }
            return Ok(self.uses_tools().then(ToolSpec::forbidden));
        }
        let spec = ToolSpec::parse(tools, self.tool_choice.as_ref(), self.parallel_tool_calls)?;
        if spec.mode != ToolMode::Forbidden && self.json_schema()?.is_some() {
            return Err("response_format cannot be combined with active tools".into());
        }
        Ok(Some(spec))
    }

    pub fn max_tokens(&self) -> Option<u32> {
        self.max_completion_tokens.or(self.max_tokens)
    }

    pub fn enable_thinking(&self) -> bool {
        self.chat_template_kwargs
            .as_ref()
            .and_then(|kwargs| kwargs.enable_thinking)
            .unwrap_or(true)
    }

    pub fn check_supported(&self) -> Result<(), String> {
        check_supported(self.n)
    }

    pub fn stop(&self) -> Result<Vec<String>, String> {
        stop_sequences(self.stop.as_ref())
    }

    pub fn json_schema(&self) -> Result<Option<JsonSchema>, String> {
        json_schema(self.response_format.as_ref())
    }

    pub fn split_reasoning(&self) -> bool {
        self.reasoning_format.as_deref() != Some("none")
    }
}

impl CompletionRequest {
    pub fn prompt(&self) -> Result<String, String> {
        match &self.prompt {
            Value::String(text) => Ok(text.clone()),
            Value::Array(items) if items.len() == 1 && items[0].is_string() => {
                Ok(items[0].as_str().unwrap_or_default().to_owned())
            }
            _ => Err("prompt must be a string (or an array with one string)".into()),
        }
    }

    pub fn check_supported(&self) -> Result<(), String> {
        check_supported(self.n)
    }

    pub fn stop(&self) -> Result<Vec<String>, String> {
        stop_sequences(self.stop.as_ref())
    }

    pub fn json_schema(&self) -> Result<Option<JsonSchema>, String> {
        json_schema(self.response_format.as_ref())
    }
}

/// `response_format`: `{"type": "text"}` (or null), `{"type": "json_object"}`,
/// or `{"type": "json_schema", "json_schema": {"name": ..., "schema": {...}}}`.
/// `name` and `strict` are accepted and ignored: output always follows the
/// schema.
fn json_schema(format: Option<&Value>) -> Result<Option<JsonSchema>, String> {
    let Some(format) = format.filter(|format| !format.is_null()) else {
        return Ok(None);
    };
    let kind = format
        .get("type")
        .and_then(Value::as_str)
        .ok_or("response_format must be an object with a string \"type\"")?;
    match kind {
        "text" => Ok(None),
        "json_object" => Ok(Some(JsonSchema::any_object())),
        "json_schema" => {
            let schema = format
                .get("json_schema")
                .and_then(|spec| spec.get("schema"))
                .ok_or("response_format json_schema needs json_schema.schema")?;
            JsonSchema::new(schema.clone())
                .map(Some)
                .map_err(|error| error.to_string())
        }
        other => Err(format!(
            "unsupported response_format type {other:?} (text, json_object or json_schema)"
        )),
    }
}

fn demands_a_call(choice: Option<&Value>) -> bool {
    !matches!(choice.map(|choice| (choice, choice.as_str())), None
        | Some((Value::Null, _))
        | Some((_, Some("none" | "auto"))))
}

fn check_supported(n: Option<u32>) -> Result<(), String> {
    if n.is_some_and(|n| n != 1) {
        return Err("only n = 1 is supported".into());
    }
    Ok(())
}

/// `stop`: null, a string, or an array of strings (empty strings are ignored).
fn stop_sequences(stop: Option<&Value>) -> Result<Vec<String>, String> {
    let stops = match stop {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(text)) => vec![text.clone()],
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| item.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()
            .ok_or("stop must be a string or an array of strings")?,
        Some(_) => return Err("stop must be a string or an array of strings".into()),
    };
    let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
    palito::stop::validate(&stops).map_err(|error| error.to_string())?;
    Ok(stops)
}

/// Message content: a string, or multimodal parts `[{"type": "text", ...}, {"type": "image_url", ...}]`.
fn content_parts(
    content: Option<&Value>,
    next_image: &mut usize,
) -> Result<(String, Vec<ImageInput>), String> {
    match content {
        None | Some(Value::Null) => Ok((String::new(), Vec::new())),
        Some(Value::String(text)) => Ok((text.clone(), Vec::new())),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            let mut images = Vec::new();
            for part in parts {
                let kind = part
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or("content part must have a string \"type\"")?;
                match kind {
                    "text" => {
                        let s = part
                            .get("text")
                            .and_then(Value::as_str)
                            .ok_or("text content part needs a string \"text\"")?;
                        text.push_str(s);
                    }
                    "image_url" => {
                        let url = match part.get("image_url") {
                            Some(Value::String(url)) => url.as_str(),
                            Some(Value::Object(obj)) => obj
                                .get("url")
                                .and_then(Value::as_str)
                                .ok_or("image_url object needs a string \"url\"")?,
                            _ => return Err("image_url part needs an \"image_url\" object or URL string".into()),
                        };
                        let img = ImageInput::from_url(url).map_err(|e| e.to_string())?;
                        text.push_str(&image_placeholder(*next_image));
                        *next_image += 1;
                        images.push(img);
                    }
                    other => {
                        return Err(format!(
                            "unsupported content part type {other:?} (supported: text, image_url)"
                        ));
                    }
                }
            }
            Ok((text, images))
        }
        Some(_) => Err("message content must be a string or content parts".into()),
    }
}

pub fn finish_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop | FinishReason::Cancelled => "stop",
        FinishReason::Length | FinishReason::ContextFull => "length",
    }
}

/// `tool_calls` only when the reply ended normally with complete calls.
pub fn finish_reason_with_calls(reason: FinishReason, calls: &[ReplyCall]) -> &'static str {
    if reason == FinishReason::Stop && !calls.is_empty() && calls.iter().all(|call| call.complete) {
        "tool_calls"
    } else {
        finish_reason(reason)
    }
}

#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptTokensDetails {
    pub cached_tokens: usize,
}

#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub prompt_tokens_details: PromptTokensDetails,
}

impl Usage {
    pub fn new(prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            prompt_tokens_details: PromptTokensDetails { cached_tokens },
        }
    }
}

pub fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

/// Unique per process run: start time plus a counter.
pub fn response_id(prefix: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let count = COUNTER.fetch_add(1, Ordering::Relaxed);
    let start = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos() as u64);
    format!("{prefix}-{start:x}{count:x}")
}

pub fn error_body(message: &str, kind: &str) -> Value {
    json!({"error": {"message": message, "type": kind, "param": null, "code": null}})
}

#[cfg(test)]
mod tests {
    use super::*;
    use palito::sampling::Sampling;

    fn chat(body: Value) -> ChatRequest {
        serde_json::from_value(body).unwrap()
    }

    #[test]
    fn parses_string_and_part_content_and_options() {
        let request = chat(json!({
            "model": "anything",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": [{"type": "text", "text": "Hi"}, {"type": "text", "text": "!"}]}
            ],
            "temperature": 0.7,
            "max_tokens": 10,
            "max_completion_tokens": 5,
            "chat_template_kwargs": {"enable_thinking": false},
            "stop": null
        }));
        let messages = request.messages().unwrap();
        assert_eq!(messages[1], Message::user("Hi!"));
        assert_eq!(request.max_tokens(), Some(5));
        assert!(!request.enable_thinking());
        assert!(request.check_supported().is_ok());
    }

    #[test]
    fn rejects_unsupported_requests() {
        let base = json!({"messages": [{"role": "user", "content": "x"}]});
        let with = |key: &str, value: Value| {
            let mut body = base.clone();
            body[key] = value;
            chat(body)
        };
        assert!(with("n", json!(2)).check_supported().is_err());
        assert_eq!(with("stop", json!(["\n", ""])).stop().unwrap(), vec!["\n"]);
        assert_eq!(with("stop", json!("END")).stop().unwrap(), vec!["END"]);
        assert!(with("stop", json!([1])).stop().is_err());
        assert!(with("stop", json!(vec!["x"; 17])).stop().is_err());
        let defaults = Sampling { temperature: 0.6, top_p: 0.95, top_k: 20, ..Sampling::GREEDY };
        let custom = with("temperature", json!(0.2)).sampling.resolve(&defaults, 100).unwrap();
        assert_eq!((custom.temperature, custom.top_p, custom.top_k), (0.2, 0.95, 20));
        assert!(with("top_p", json!(0)).sampling.resolve(&defaults, 100).is_err());
        assert!(with("reasoning_format", json!("none")).split_reasoning() == false);
        assert!(chat(base.clone()).split_reasoning());
        let image = json!([{"type": "image_url", "image_url": {"url": "x"}}]);
        let mut body = base.clone();
        body["messages"][0]["content"] = image;
        assert!(chat(body).messages().is_err());
        assert!(chat(json!({"messages": []})).messages().is_err());
        let prompt: CompletionRequest = serde_json::from_value(json!({"prompt": ["a", "b"]})).unwrap();
        assert!(prompt.prompt().is_err());
    }

    #[test]
    fn finish_reason_reports_tool_calls_only_for_complete_calls_on_stop() {
        let complete = [ReplyCall {
            id: "c".into(),
            name: "a".into(),
            arguments: "{}".into(),
            complete: true,
        }];
        let partial = [ReplyCall { complete: false, ..complete[0].clone() }];
        assert_eq!(finish_reason_with_calls(FinishReason::Stop, &complete), "tool_calls");
        assert_eq!(finish_reason_with_calls(FinishReason::Length, &partial), "length");
        assert_eq!(finish_reason_with_calls(FinishReason::Stop, &[]), "stop");
    }

    #[test]
    fn tool_spec_rules() {
        let tool = json!({"type": "function", "function": {"name": "a"}});
        let base = json!({"messages": [{"role": "user", "content": "x"}]});
        let with = |extra: Value| {
            let mut body = base.clone();
            body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            chat(body)
        };
        assert!(with(json!({})).tool_spec().unwrap().is_none());
        assert!(with(json!({"tools": []})).tool_spec().unwrap().is_none());
        assert!(with(json!({"tools": [], "tool_choice": "required"})).tool_spec().is_err());
        assert!(
            with(json!({"tools": [tool], "response_format": {"type": "json_object"}}))
                .tool_spec()
                .is_err()
        );
        assert!(
            with(json!({"tools": [tool], "tool_choice": "none", "response_format": {"type": "json_object"}}))
                .tool_spec()
                .is_ok()
        );
    }

    #[test]
    fn history_without_tools_is_forbidden_mode() {
        let request = chat(json!({"messages": [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "a", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "ok"}]}));
        assert!(request.uses_tools());
        assert_eq!(request.tool_spec().unwrap().unwrap().mode, ToolMode::Forbidden);
    }

    #[test]
    fn string_arguments_become_objects_only_when_the_template_needs_it() {
        let body = |args: &str| {
            chat(json!({"messages": [{"role": "assistant", "content": "", "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "a", "arguments": args}}]}]}))
        };
        let arguments =
            |m: &Message| m.tool_calls.as_ref().unwrap()[0]["function"]["arguments"].clone();
        assert_eq!(arguments(&body("{\"x\":1}").messages_for(true).unwrap()[0]), json!("{\"x\":1}"));
        assert_eq!(arguments(&body("{\"x\":1}").messages_for(false).unwrap()[0]), json!({"x": 1}));
        assert_eq!(arguments(&body("{\"x\":").messages_for(false).unwrap()[0]), json!("{\"x\":"));
    }

    #[test]
    fn valid_json_arguments_of_any_type_are_not_double_encoded() {
        for (text, parsed) in [("[1,2]", json!([1, 2])), ("5", json!(5)), ("\"x\"", json!("x"))] {
            let request = chat(json!({"messages": [{"role": "assistant", "content": "", "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "a", "arguments": text}}]}]}));
            let messages = request.messages_for(false).unwrap();
            assert_eq!(messages[0].tool_calls.as_ref().unwrap()[0]["function"]["arguments"], parsed);
        }
    }

    #[test]
    fn malformed_history_calls_are_rejected() {
        for call in [
            json!({"function": {"arguments": "{}"}}),
            json!({"function": {"name": "a", "arguments": 1}}),
        ] {
            let request =
                chat(json!({"messages": [{"role": "assistant", "content": "", "tool_calls": [call]}]}));
            assert!(request.messages_for(true).is_err());
        }
    }

    #[test]
    fn parses_response_format() {
        let format = |value: Value| {
            chat(json!({"messages": [], "response_format": value})).json_schema()
        };
        assert_eq!(chat(json!({"messages": []})).json_schema(), Ok(None));
        assert_eq!(format(json!({"type": "text"})), Ok(None));
        assert_eq!(format(json!({"type": "json_object"})), Ok(Some(JsonSchema::any_object())));
        let schema = json!({"type": "object", "properties": {"a": {"type": "integer"}}});
        let parsed = format(json!({
            "type": "json_schema",
            "json_schema": {"name": "thing", "strict": true, "schema": schema}
        }))
        .unwrap()
        .unwrap();
        assert_eq!(parsed.schema(), &schema);
        for (bad, needle) in [
            (json!("json"), "string \"type\""),
            (json!({"type": "xml"}), "unsupported response_format"),
            (json!({"type": "json_schema", "json_schema": {"name": "x"}}), "json_schema.schema"),
            (
                json!({"type": "json_schema", "json_schema": {"schema": {"type": "array", "uniqueItems": true}}}),
                "uniqueItems",
            ),
        ] {
            let error = format(bad.clone()).unwrap_err();
            assert!(error.contains(needle), "{bad}: {error}");
        }
    }
}
