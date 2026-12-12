//! Native OpenAI Responses API (`POST /v1/responses`) for OpenAI SDKs
//! (`client.responses.create`), Codex CLI, OpenCode, and Agent SDKs.

use super::{
    openai,
    sampling::SamplingFields,
    worker::{Event, ModelReport, Prompt, Reply},
};
use axum::response::{
    IntoResponse, Response,
    sse::{Event as SseEvent, KeepAlive, Sse},
};
use futures_util::stream::{self, StreamExt};
use palito::{
    chat::{Message, ToolFormat},
    engine::{FinishReason, GenerationOptions},
    grammar::JsonSchema,
    sampling::Sampling,
    tools::{ToolMode, ToolSpec},
    vision::{ImageInput, image_placeholder},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc::UnboundedReceiver;

#[derive(Deserialize)]
pub struct ResponsesRequest {
    pub model: Option<String>,
    pub instructions: Option<String>,
    pub input: Option<Value>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub parallel_tool_calls: Option<bool>,
    pub text: Option<Value>,
    pub reasoning: Option<Value>,
    pub max_output_tokens: Option<u32>,
    pub stop: Option<Value>,
    #[serde(default)]
    pub stream: bool,
    #[serde(flatten)]
    pub sampling: SamplingFields,
}

pub struct PreparedResponses {
    pub model: Arc<str>,
    pub prompt: Prompt,
    pub options: GenerationOptions,
    pub stream: bool,
}

pub fn prefixed_id(prefix: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let count = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    format!("{prefix}_{nanos:x}{count:x}")
}

pub fn normalize_call_id(id: &str) -> String {
    if id.starts_with("call_") {
        id.to_owned()
    } else if let Some(rest) = id.strip_prefix("call-") {
        format!("call_{rest}")
    } else {
        format!("call_{id}")
    }
}

impl ResponsesRequest {
    pub fn prepare(
        &self,
        default_model: &Arc<str>,
        report: &ModelReport,
        default_sampling: &Sampling,
    ) -> Result<PreparedResponses, String> {
        if !report.has_chat_template {
            return Err(
                "this model has no chat template; /v1/responses requires a chat model".into(),
            );
        }
        if self.max_output_tokens == Some(0) {
            return Err("max_output_tokens must be greater than 0".into());
        }
        let model: Arc<str> = match self.model.as_deref().map(str::trim) {
            Some("") => return Err("model must not be empty".into()),
            Some(name) => Arc::from(name),
            None => default_model.clone(),
        };
        let enable_thinking = parse_reasoning(self.reasoning.as_ref())?;
        let json_schema = parse_text_format(self.text.as_ref())?;
        let raw_input = self
            .input
            .as_ref()
            .filter(|v| !v.is_null())
            .ok_or("input is required")?;
        let string_arguments = report
            .tool_format
            .as_ref()
            .is_none_or(|f| f.string_arguments);
        let (messages, has_tool_history) =
            parse_input_messages(self.instructions.as_deref(), raw_input, string_arguments)?;
        if messages.iter().any(|m| !m.images.is_empty()) && !report.has_vision {
            return Err(
                "this model has no vision projector loaded; pass --mmproj <path>".into(),
            );
        }
        let prompt = build_prompt(
            messages,
            has_tool_history,
            self.tools.as_deref(),
            self.tool_choice.as_ref(),
            self.parallel_tool_calls,
            report.tool_format.as_ref(),
            json_schema.is_some(),
        )?;
        let sampling = self
            .sampling
            .resolve(default_sampling, report.vocab_tokens)?;
        let stop = parse_stops(self.stop.as_ref())?;
        let options = GenerationOptions {
            max_tokens: self.max_output_tokens,
            enable_thinking,
            sampling,
            stop,
            json_schema,
        };
        Ok(PreparedResponses {
            model,
            prompt,
            options,
            stream: self.stream,
        })
    }
}

fn parse_reasoning(reasoning: Option<&Value>) -> Result<bool, String> {
    let Some(val) = reasoning.filter(|v| !v.is_null()) else {
        return Ok(true);
    };
    let obj = val
        .as_object()
        .ok_or("reasoning must be an object")?;
    match obj.get("effort") {
        None | Some(Value::Null) => Ok(true),
        Some(Value::String(effort)) => Ok(effort != "none"),
        Some(_) => Err("reasoning.effort must be a string".into()),
    }
}

fn parse_text_format(text: Option<&Value>) -> Result<Option<JsonSchema>, String> {
    let Some(text) = text.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let obj = text.as_object().ok_or("text must be an object")?;
    let Some(format) = obj.get("format").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let kind = format
        .get("type")
        .and_then(Value::as_str)
        .ok_or("text.format must be an object with a string \"type\"")?;
    match kind {
        "text" => Ok(None),
        "json_object" => Ok(Some(JsonSchema::any_object())),
        "json_schema" => {
            let schema = format
                .get("schema")
                .or_else(|| format.get("json_schema").and_then(|s| s.get("schema")))
                .ok_or("text.format json_schema needs \"schema\"")?;
            JsonSchema::new(schema.clone())
                .map(Some)
                .map_err(|e| e.to_string())
        }
        other => Err(format!(
            "unsupported text.format type {other:?} (expected \"text\", \"json_object\", or \"json_schema\")"
        )),
    }
}

fn parse_stops(stop: Option<&Value>) -> Result<Vec<String>, String> {
    let stops = match stop {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) => items
            .iter()
            .map(|i| i.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()
            .ok_or("stop must be a string or an array of strings")?,
        Some(_) => return Err("stop must be a string or an array of strings".into()),
    };
    let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
    palito::stop::validate(&stops).map_err(|e| e.to_string())?;
    Ok(stops)
}

fn parse_input_messages(
    instructions: Option<&str>,
    input: &Value,
    string_arguments: bool,
) -> Result<(Vec<Message>, bool), String> {
    let mut out = Vec::new();
    if let Some(sys) = instructions.map(str::trim).filter(|s| !s.is_empty()) {
        out.push(Message::system(sys));
    }
    let mut has_tool_history = false;
    match input {
        Value::String(text) => {
            if text.is_empty() {
                return Err("input must not be empty".into());
            }
            out.push(Message::user(text));
        }
        Value::Array(items) => {
            if items.is_empty() {
                return Err("input array must not be empty".into());
            }
            let mut pending_reasoning: Option<String> = None;
            let mut next_image = 0usize;
            for item in items {
                let obj = item
                    .as_object()
                    .ok_or("each input item must be an object")?;
                let item_type = obj.get("type").and_then(Value::as_str);
                match item_type {
                    None | Some("message") => {
                        let raw_role = obj
                            .get("role")
                            .and_then(Value::as_str)
                            .ok_or("message input item needs a string \"role\"")?;
                        let role = match raw_role {
                            "developer" | "system" => "system",
                            "user" => "user",
                            "assistant" => "assistant",
                            other => {
                                return Err(format!(
                                    "unsupported message role {other:?} (expected \"user\", \"assistant\", \"system\", or \"developer\")"
                                ));
                            }
                        };
                        let (content, images) =
                            extract_message_content(obj.get("content"), &mut next_image)?;
                        let mut msg = Message::new(role, content);
                        msg.images = images;
                        if role == "assistant"
                            && let Some(r) = pending_reasoning.take()
                        {
                            msg.reasoning_content = Some(r);
                        }
                        out.push(msg);
                    }
                    Some("reasoning") => {
                        if let Some(Value::Array(summary)) = obj.get("summary") {
                            let mut buf = String::new();
                            for part in summary {
                                if let Some(t) = part.get("text").and_then(Value::as_str) {
                                    buf.push_str(t);
                                }
                            }
                            if !buf.is_empty() {
                                pending_reasoning = Some(buf);
                            }
                        }
                    }
                    Some("function_call") => {
                        has_tool_history = true;
                        let call_id = obj
                            .get("call_id")
                            .or_else(|| obj.get("id"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .ok_or("function_call item needs a non-empty string \"call_id\"")?;
                        let name = obj
                            .get("name")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .ok_or("function_call item needs a non-empty string \"name\"")?;
                        let arguments = match obj.get("arguments") {
                            Some(Value::String(text)) if !string_arguments => {
                                serde_json::from_str::<Value>(text)
                                    .unwrap_or_else(|_| Value::String(text.clone()))
                            }
                            Some(val @ (Value::String(_) | Value::Object(_))) => val.clone(),
                            _ => {
                                return Err(
                                    "function_call \"arguments\" must be a string or an object"
                                        .into(),
                                );
                            }
                        };
                        let call_obj = json!({
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": arguments,
                            }
                        });
                        if let Some(last) = out.last_mut().filter(|m| m.role == "assistant") {
                            match &mut last.tool_calls {
                                Some(Value::Array(arr)) => arr.push(call_obj),
                                _ => last.tool_calls = Some(Value::Array(vec![call_obj])),
                            }
                        } else {
                            let mut msg = Message::assistant("");
                            msg.reasoning_content = pending_reasoning.take();
                            msg.tool_calls = Some(Value::Array(vec![call_obj]));
                            out.push(msg);
                        }
                    }
                    Some("function_call_output") => {
                        has_tool_history = true;
                        let call_id = obj
                            .get("call_id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .ok_or(
                                "function_call_output item needs a non-empty string \"call_id\"",
                            )?;
                        let output_val = obj
                            .get("output")
                            .ok_or("function_call_output item needs \"output\"")?;
                        let content = match output_val {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        let mut msg = Message::new("tool", content);
                        msg.tool_call_id = Some(call_id.to_owned());
                        out.push(msg);
                    }
                    Some(other) => {
                        return Err(format!("unsupported input item type {other:?}"));
                    }
                }
            }
        }
        _ => return Err("input must be a string or an array of input items".into()),
    }
    if out.is_empty() || out.iter().all(|m| m.role == "system") {
        return Err("input must contain at least one non-system item".into());
    }
    // Merge consecutive leading system/developer messages into a single system message
    // so templates expecting at most `messages[0].role == "system"` (Llama 3.1, Qwen3)
    // include both `instructions` and leading `developer`/`system` items cleanly.
    let leading_sys = out.iter().take_while(|m| m.role == "system").count();
    if leading_sys > 1 {
        let merged = out[..leading_sys]
            .iter()
            .map(|m| m.content.as_str())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        out.splice(0..leading_sys, [Message::system(merged)]);
    }
    Ok((out, has_tool_history))
}

fn extract_message_content(
    content: Option<&Value>,
    next_image: &mut usize,
) -> Result<(String, Vec<ImageInput>), String> {
    match content {
        None | Some(Value::Null) => Ok((String::new(), Vec::new())),
        Some(Value::String(text)) => Ok((text.clone(), Vec::new())),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            let mut images = Vec::new();
            for part in parts {
                let kind = part
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or("message content part needs a string \"type\"")?;
                match kind {
                    "input_text" | "output_text" | "text" => {
                        let text = part
                            .get("text")
                            .and_then(Value::as_str)
                            .ok_or("text content part needs a string \"text\"")?;
                        out.push_str(text);
                    }
                    "input_image" | "image_url" => {
                        let url = match part.get("image_url") {
                            Some(Value::String(url)) => url.as_str(),
                            Some(Value::Object(obj)) => obj
                                .get("url")
                                .and_then(Value::as_str)
                                .ok_or("input_image image_url object needs a string \"url\"")?,
                            _ => return Err("input_image part needs \"image_url\"".into()),
                        };
                        let img = ImageInput::from_url(url).map_err(|e| e.to_string())?;
                        out.push_str(&image_placeholder(*next_image));
                        *next_image += 1;
                        images.push(img);
                    }
                    "refusal" => {
                        let text = part
                            .get("refusal")
                            .and_then(Value::as_str)
                            .unwrap_or_default();
                        out.push_str(text);
                    }
                    other => {
                        return Err(format!("unsupported content part type {other:?}"));
                    }
                }
            }
            Ok((out, images))
        }
        Some(_) => Err("message content must be a string or content parts".into()),
    }
}

fn normalize_tool(tool: &Value) -> Result<Value, String> {
    if tool.get("type").and_then(Value::as_str) != Some("function") {
        return Err("tools entries must have type \"function\"".into());
    }
    if tool.get("function").is_some() {
        return Ok(tool.clone());
    }
    // Responses API flat shape: {"type": "function", "name": ..., "description": ..., "parameters": ..., "strict": ...}
    let mut func = serde_json::Map::new();
    for key in ["name", "description", "parameters", "strict", "defer_loading"] {
        if let Some(v) = tool.get(key) {
            func.insert(key.to_owned(), v.clone());
        }
    }
    let mut wrapped = json!({
        "type": "function",
        "function": Value::Object(func),
    });
    if let Some(dl) = tool.get("defer_loading") {
        wrapped["defer_loading"] = dl.clone();
    }
    Ok(wrapped)
}

fn normalize_tool_choice(choice: Option<&Value>) -> Option<Value> {
    let val = choice?;
    if let Some(obj) = val.as_object()
        && obj.get("type").and_then(Value::as_str) == Some("function")
        && obj.get("function").is_none()
        && let Some(name) = obj.get("name")
    {
        return Some(json!({
            "type": "function",
            "function": { "name": name }
        }));
    }
    Some(val.clone())
}

fn demands_a_call(choice: Option<&Value>) -> bool {
    !matches!(
        choice.map(|c| (c, c.as_str())),
        None | Some((Value::Null, _)) | Some((_, Some("none" | "auto")))
    )
}

fn build_prompt(
    messages: Vec<Message>,
    has_tool_history: bool,
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    parallel_tool_calls: Option<bool>,
    format: Option<&ToolFormat>,
    json_output: bool,
) -> Result<Prompt, String> {
    let normalized_choice = normalize_tool_choice(tool_choice);
    let raw_tools = tools.unwrap_or_default();
    let spec = if raw_tools.is_empty() {
        if demands_a_call(normalized_choice.as_ref()) {
            return Err("tool_choice needs a non-empty tools list".into());
        }
        has_tool_history.then(ToolSpec::forbidden)
    } else {
        let normalized_tools: Vec<Value> = raw_tools
            .iter()
            .map(normalize_tool)
            .collect::<Result<_, _>>()?;
        let spec = ToolSpec::parse(
            &normalized_tools,
            normalized_choice.as_ref(),
            parallel_tool_calls,
        )?;
        if spec.mode != ToolMode::Forbidden && json_output {
            return Err("text.format json_schema/json_object cannot be combined with active tools".into());
        }
        Some(spec)
    };

    let Some(spec) = spec else {
        return Ok(Prompt::Chat(messages));
    };
    let forbidden = spec.mode == ToolMode::Forbidden;
    if format.is_none() {
        if forbidden && !has_tool_history {
            return Ok(Prompt::Chat(messages));
        }
        return Err("this model's chat template has no supported tool call format".into());
    }
    if forbidden && json_output {
        return Ok(Prompt::Chat(messages));
    }
    Ok(Prompt::ChatTools(messages, spec))
}

fn response_status(reason: FinishReason) -> (&'static str, Value) {
    match reason {
        FinishReason::Length | FinishReason::ContextFull => (
            "incomplete",
            json!({"reason": "max_output_tokens"}),
        ),
        FinishReason::Stop | FinishReason::Cancelled => ("completed", Value::Null),
    }
}

pub fn final_response(id: &str, created_at: u64, model: &str, reply: &Reply) -> Value {
    let (status, incomplete_details) = response_status(reply.completion.finish_reason);
    let mut output = Vec::new();
    if let Some(reasoning) = &reply.reasoning
        && !reasoning.is_empty()
    {
        output.push(json!({
            "type": "reasoning",
            "id": prefixed_id("rs"),
            "summary": [{
                "type": "summary_text",
                "text": reasoning,
            }]
        }));
    }
    if !reply.content.is_empty() || reply.tool_calls.is_empty() {
        output.push(json!({
            "type": "message",
            "id": prefixed_id("msg"),
            "status": status,
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": reply.content,
                "annotations": [],
            }]
        }));
    }
    for call in &reply.tool_calls {
        let call_status = if call.complete && status == "completed" {
            "completed"
        } else {
            "incomplete"
        };
        output.push(json!({
            "type": "function_call",
            "id": prefixed_id("fc"),
            "call_id": normalize_call_id(&call.id),
            "name": call.name,
            "arguments": call.arguments,
            "status": call_status,
        }));
    }
    build_response_envelope(
        id,
        created_at,
        status,
        model,
        output,
        &reply.content,
        incomplete_details,
        Some(usage_json(&reply.completion)),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_response_envelope(
    id: &str,
    created_at: u64,
    status: &str,
    model: &str,
    output: Vec<Value>,
    output_text: &str,
    incomplete_details: Value,
    usage: Option<Value>,
) -> Value {
    json!({
        "id": id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": null,
        "incomplete_details": incomplete_details,
        "model": model,
        "output": output,
        "output_text": output_text,
        "usage": usage,
    })
}

fn usage_json(completion: &palito::engine::Completion) -> Value {
    json!({
        "input_tokens": completion.prompt_tokens,
        "input_tokens_details": {
            "cached_tokens": completion.cached_tokens,
        },
        "output_tokens": completion.generated_tokens,
        "total_tokens": completion.prompt_tokens + completion.generated_tokens,
    })
}

enum OpenItem {
    Reasoning {
        output_index: usize,
        id: String,
        text: String,
    },
    Message {
        output_index: usize,
        id: String,
        text: String,
    },
    FunctionCall {
        output_index: usize,
        id: String,
        call_id: String,
        name: String,
        arguments: String,
    },
}

struct StreamState {
    resp_id: String,
    created_at: u64,
    model: Arc<str>,
    events: UnboundedReceiver<Event>,
    seq: u64,
    phase: StreamPhase,
    next_output_index: usize,
    open: Option<OpenItem>,
    completed_items: Vec<Value>,
    output_text: String,
}

enum StreamPhase {
    Start,
    Body,
    End,
}

impl StreamState {
    fn next_seq(&mut self) -> u64 {
        let s = self.seq;
        self.seq += 1;
        s
    }

    fn emit(&mut self, event_name: &str, mut payload: Value, out: &mut Vec<Result<SseEvent, Infallible>>) {
        let seq = self.next_seq();
        payload["type"] = json!(event_name);
        payload["sequence_number"] = json!(seq);
        out.push(Ok(SseEvent::default()
            .event(event_name)
            .data(payload.to_string())));
    }

    fn close_open(&mut self, item_status: &str, out: &mut Vec<Result<SseEvent, Infallible>>) {
        let Some(open) = self.open.take() else {
            return;
        };
        match open {
            OpenItem::Reasoning {
                output_index,
                id,
                text,
            } => {
                self.emit(
                    "response.reasoning_summary_text.done",
                    json!({
                        "item_id": id,
                        "output_index": output_index,
                        "summary_index": 0,
                        "text": text,
                    }),
                    out,
                );
                let item = json!({
                    "id": id,
                    "type": "reasoning",
                    "summary": [{
                        "type": "summary_text",
                        "text": text,
                    }]
                });
                self.emit(
                    "response.output_item.done",
                    json!({
                        "output_index": output_index,
                        "item": item,
                    }),
                    out,
                );
                self.completed_items.push(item);
            }
            OpenItem::Message {
                output_index,
                id,
                text,
            } => {
                self.emit(
                    "response.output_text.done",
                    json!({
                        "item_id": id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                    }),
                    out,
                );
                let item = json!({
                    "id": id,
                    "type": "message",
                    "status": item_status,
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": text,
                        "annotations": [],
                    }]
                });
                self.emit(
                    "response.output_item.done",
                    json!({
                        "output_index": output_index,
                        "item": item,
                    }),
                    out,
                );
                self.completed_items.push(item);
            }
            OpenItem::FunctionCall {
                output_index,
                id,
                call_id,
                name,
                arguments,
            } => {
                self.emit(
                    "response.function_call_arguments.done",
                    json!({
                        "item_id": id,
                        "output_index": output_index,
                        "name": name,
                        "arguments": arguments,
                    }),
                    out,
                );
                let item = json!({
                    "id": id,
                    "type": "function_call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments,
                    "status": item_status,
                });
                self.emit(
                    "response.output_item.done",
                    json!({
                        "output_index": output_index,
                        "item": item,
                    }),
                    out,
                );
                self.completed_items.push(item);
            }
        }
    }
}

pub fn sse(resp_id: String, model: Arc<str>, events: UnboundedReceiver<Event>) -> Response {
    let state = StreamState {
        resp_id,
        created_at: openai::unix_seconds(),
        model,
        events,
        seq: 0,
        phase: StreamPhase::Start,
        next_output_index: 0,
        open: None,
        completed_items: Vec::new(),
        output_text: String::new(),
    };
    let stream = stream::unfold(state, |mut state| async move {
        let mut out: Vec<Result<SseEvent, Infallible>> = Vec::new();
        match state.phase {
            StreamPhase::End => return None,
            StreamPhase::Start => {
                let initial = build_response_envelope(
                    &state.resp_id,
                    state.created_at,
                    "in_progress",
                    &state.model,
                    Vec::new(),
                    "",
                    Value::Null,
                    None,
                );
                state.emit("response.created", json!({"response": initial}), &mut out);
                state.emit("response.in_progress", json!({"response": initial}), &mut out);
                state.phase = StreamPhase::Body;
                return Some((out, state));
            }
            StreamPhase::Body => match state.events.recv().await {
                Some(Event::Text { reasoning: true, text }) => {
                    if text.is_empty() {
                        return Some((out, state));
                    }
                    let needs_open = !matches!(state.open, Some(OpenItem::Reasoning { .. }));
                    if needs_open {
                        state.close_open("completed", &mut out);
                        let idx = state.next_output_index;
                        state.next_output_index += 1;
                        let id = prefixed_id("rs");
                        state.emit(
                            "response.output_item.added",
                            json!({
                                "output_index": idx,
                                "item": {
                                    "id": id,
                                    "type": "reasoning",
                                    "summary": [],
                                }
                            }),
                            &mut out,
                        );
                        state.open = Some(OpenItem::Reasoning {
                            output_index: idx,
                            id,
                            text: String::new(),
                        });
                    }
                    let (output_index, id) = match &mut state.open {
                        Some(OpenItem::Reasoning {
                            output_index,
                            id,
                            text: buf,
                        }) => {
                            buf.push_str(&text);
                            (*output_index, id.clone())
                        }
                        _ => unreachable!(),
                    };
                    state.emit(
                        "response.reasoning_summary_text.delta",
                        json!({
                            "item_id": id,
                            "output_index": output_index,
                            "summary_index": 0,
                            "delta": text,
                        }),
                        &mut out,
                    );
                    return Some((out, state));
                }
                Some(Event::Text {
                    reasoning: false,
                    text,
                }) => {
                    if text.is_empty() {
                        return Some((out, state));
                    }
                    let needs_open = !matches!(state.open, Some(OpenItem::Message { .. }));
                    if needs_open {
                        state.close_open("completed", &mut out);
                        let idx = state.next_output_index;
                        state.next_output_index += 1;
                        let id = prefixed_id("msg");
                        state.emit(
                            "response.output_item.added",
                            json!({
                                "output_index": idx,
                                "item": {
                                    "id": id,
                                    "type": "message",
                                    "status": "in_progress",
                                    "role": "assistant",
                                    "content": [],
                                }
                            }),
                            &mut out,
                        );
                        state.open = Some(OpenItem::Message {
                            output_index: idx,
                            id,
                            text: String::new(),
                        });
                    }
                    state.output_text.push_str(&text);
                    let (output_index, id) = match &mut state.open {
                        Some(OpenItem::Message {
                            output_index,
                            id,
                            text: buf,
                        }) => {
                            buf.push_str(&text);
                            (*output_index, id.clone())
                        }
                        _ => unreachable!(),
                    };
                    state.emit(
                        "response.output_text.delta",
                        json!({
                            "item_id": id,
                            "output_index": output_index,
                            "content_index": 0,
                            "delta": text,
                        }),
                        &mut out,
                    );
                    return Some((out, state));
                }
                Some(Event::CallStart { id, name, .. }) => {
                    state.close_open("completed", &mut out);
                    let idx = state.next_output_index;
                    state.next_output_index += 1;
                    let fc_id = prefixed_id("fc");
                    let call_id = normalize_call_id(&id);
                    state.emit(
                        "response.output_item.added",
                        json!({
                            "output_index": idx,
                            "item": {
                                "id": fc_id,
                                "type": "function_call",
                                "call_id": call_id,
                                "name": name,
                                "arguments": "",
                                "status": "in_progress",
                            }
                        }),
                        &mut out,
                    );
                    state.open = Some(OpenItem::FunctionCall {
                        output_index: idx,
                        id: fc_id,
                        call_id,
                        name,
                        arguments: String::new(),
                    });
                    return Some((out, state));
                }
                Some(Event::CallArguments { text, .. }) => {
                    if let Some(OpenItem::FunctionCall {
                        output_index,
                        id,
                        arguments,
                        ..
                    }) = &mut state.open
                    {
                        arguments.push_str(&text);
                        let (idx, fc_id) = (*output_index, id.clone());
                        state.emit(
                            "response.function_call_arguments.delta",
                            json!({
                                "item_id": fc_id,
                                "output_index": idx,
                                "delta": text,
                            }),
                            &mut out,
                        );
                    }
                    return Some((out, state));
                }
                Some(Event::Done(Ok(reply))) => {
                    let (status, incomplete_details) =
                        response_status(reply.completion.finish_reason);
                    // Sync final trimmed text if a message item is open or if nothing was opened.
                    if let Some(OpenItem::Message { text: buf, .. }) = &mut state.open {
                        *buf = reply.content.clone();
                        state.output_text = reply.content.clone();
                    }
                    state.close_open(status, &mut out);
                    if state.completed_items.is_empty() && reply.tool_calls.is_empty() {
                        let idx = state.next_output_index;
                        state.next_output_index += 1;
                        let id = prefixed_id("msg");
                        state.emit(
                            "response.output_item.added",
                            json!({
                                "output_index": idx,
                                "item": {
                                    "id": id,
                                    "type": "message",
                                    "status": "in_progress",
                                    "role": "assistant",
                                    "content": [],
                                }
                            }),
                            &mut out,
                        );
                        state.output_text = reply.content.clone();
                        state.open = Some(OpenItem::Message {
                            output_index: idx,
                            id,
                            text: reply.content.clone(),
                        });
                        state.close_open(status, &mut out);
                    }
                    eprintln!(
                        "response: {} prompt + {} generated tokens, first token {:.0} ms, {:.1} tok/s, {:?}",
                        reply.completion.prompt_tokens,
                        reply.completion.generated_tokens,
                        reply.completion.ttft_ns as f64 / 1e6,
                        reply.completion.tokens_per_second,
                        reply.completion.finish_reason
                    );
                    let completed = build_response_envelope(
                        &state.resp_id,
                        state.created_at,
                        status,
                        &state.model,
                        std::mem::take(&mut state.completed_items),
                        &state.output_text.clone(),
                        incomplete_details,
                        Some(usage_json(&reply.completion)),
                    );
                    state.emit(
                        "response.completed",
                        json!({"response": completed}),
                        &mut out,
                    );
                    state.phase = StreamPhase::End;
                    return Some((out, state));
                }
                Some(Event::Done(Err(message))) => {
                    state.emit(
                        "error",
                        json!({"error": {"message": message, "type": "server_error", "code": null, "param": null}}),
                        &mut out,
                    );
                    state.phase = StreamPhase::End;
                    return Some((out, state));
                }
                None => {
                    state.emit(
                        "error",
                        json!({"error": {"message": "engine stopped", "type": "server_error", "code": null, "param": null}}),
                        &mut out,
                    );
                    state.phase = StreamPhase::End;
                    return Some((out, state));
                }
            },
        }
    })
    .flat_map(stream::iter);

    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::ReplyCall;

    #[test]
    fn parses_flat_and_nested_tools_developer_role_and_call_history() {
        let flat_tool = json!({
            "type": "function",
            "name": "lookup",
            "description": "Look up a key",
            "parameters": {"type": "object", "properties": {"k": {"type": "string"}}},
            "strict": true
        });
        let normalized = normalize_tool(&flat_tool).unwrap();
        assert_eq!(normalized["function"]["name"], "lookup");
        assert_eq!(
            normalize_tool_choice(Some(&json!({"type": "function", "name": "lookup"}))),
            Some(json!({"type": "function", "function": {"name": "lookup"}}))
        );

        let input = json!([
            {"role": "developer", "content": "Follow JSON rules."},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "thinking"}]},
            {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{\"k\":\"a\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": {"v": 42}}
        ]);
        let (msgs, has_tools) = parse_input_messages(Some("Sys."), &input, true).unwrap();
        assert!(has_tools);
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content, "Sys.\n\nFollow JSON rules.");
        assert_eq!(msgs[1], Message::user("Hi"));
        assert_eq!(msgs[2].role, "assistant");
        assert_eq!(msgs[2].reasoning_content.as_deref(), Some("thinking"));
        assert_eq!(msgs[2].tool_calls.as_ref().unwrap()[0]["function"]["name"], "lookup");
        assert_eq!(msgs[3].role, "tool");
        assert_eq!(msgs[3].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(msgs[3].content, "{\"v\":42}");
    }

    #[test]
    fn parses_text_format_and_reasoning_effort() {
        assert!(!parse_reasoning(Some(&json!({"effort": "none"}))).unwrap());
        assert!(parse_reasoning(Some(&json!({"effort": "high"}))).unwrap());
        assert!(parse_reasoning(None).unwrap());

        let schema = json!({"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]});
        let parsed = parse_text_format(Some(&json!({
            "format": {"type": "json_schema", "name": "res", "schema": schema}
        })))
        .unwrap()
        .unwrap();
        assert_eq!(parsed.schema(), &schema);
    }

    #[test]
    fn builds_final_response_with_reasoning_and_function_call() {
        let reply = Reply {
            completion: palito::engine::Completion {
                text: "done".into(),
                finish_reason: FinishReason::Stop,
                stop_sequence: None,
                prompt_tokens: 10,
                cached_tokens: 4,
                generated_tokens: 5,
                ttft_ns: 1_000_000,
                tokens_per_second: 100.0,
            },
            reasoning: Some("plan".into()),
            content: String::new(),
            tool_calls: vec![ReplyCall {
                id: "call-abc".into(),
                name: "fn1".into(),
                arguments: "{\"x\":1}".into(),
                complete: true,
            }],
        };
        let resp = final_response("resp_1", 123, "m", &reply);
        assert_eq!(resp["object"], "response");
        assert_eq!(resp["status"], "completed");
        assert_eq!(resp["output"][0]["type"], "reasoning");
        assert_eq!(resp["output"][1]["type"], "function_call");
        assert_eq!(resp["output"][1]["call_id"], "call_abc");
        assert_eq!(resp["usage"]["input_tokens"], 10);
        assert_eq!(resp["usage"]["input_tokens_details"]["cached_tokens"], 4);
        assert_eq!(resp["usage"]["output_tokens"], 5);
        assert_eq!(resp["usage"]["total_tokens"], 15);
    }
}
