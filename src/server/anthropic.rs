//! Native Anthropic Messages API (`POST /v1/messages` and
//! `POST /v1/messages/count_tokens`) for zero-proxy compatibility with
//! Claude Code, Cline, Continue, `@anthropic-ai/sdk`, and `anthropic` Python.

use super::{
    sampling::SamplingFields,
    worker::{Event, ModelReport, Prompt, Reply, ReplyCall},
};
use axum::{
    http::{HeaderMap, StatusCode, header},
    response::{
        IntoResponse, Response,
        sse::{Event as SseEvent, KeepAlive, Sse},
    },
};
use futures_util::stream::{self, StreamExt};
use palito::{
    chat::{Message, ToolDialect, ToolFormat},
    engine::{Completion, FinishReason, GenerationOptions},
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
pub struct MessagesRequest {
    pub model: Option<String>,
    pub max_tokens: Option<u32>,
    pub system: Option<Value>,
    pub messages: Option<Vec<AnthropicMessage>>,
    #[serde(default)]
    pub stream: bool,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub thinking: Option<Value>,
    pub stop_sequences: Option<Vec<String>>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
}

#[derive(Deserialize)]
pub struct CountTokensRequest {
    #[allow(dead_code)]
    pub model: Option<String>,
    pub system: Option<Value>,
    pub messages: Option<Vec<AnthropicMessage>>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub thinking: Option<Value>,
}

#[derive(Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: Value,
}

pub struct PreparedMessages {
    pub model: Arc<str>,
    pub prompt: Prompt,
    pub options: GenerationOptions,
    pub stream: bool,
    pub input_tokens: usize,
}

impl MessagesRequest {
    pub fn prepare(
        &self,
        default_model: &Arc<str>,
        report: &ModelReport,
        default_sampling: &Sampling,
    ) -> Result<PreparedMessages, String> {
        if !report.has_chat_template {
            return Err("this model has no chat template; /v1/messages requires a chat model".into());
        }
        let max_tokens = match self.max_tokens {
            Some(0) => return Err("max_tokens must be greater than 0".into()),
            Some(n) => n,
            None => return Err("max_tokens is required".into()),
        };
        let model: Arc<str> = match self.model.as_deref().map(str::trim) {
            Some("") => return Err("model must not be empty".into()),
            Some(name) => Arc::from(name),
            None => default_model.clone(),
        };
        let enable_thinking = parse_thinking(self.thinking.as_ref())?;
        let raw_messages = self
            .messages
            .as_deref()
            .filter(|m| !m.is_empty())
            .ok_or("messages must be a non-empty array")?;
        let prompt = build_prompt(
            self.system.as_ref(),
            raw_messages,
            self.tools.as_deref(),
            self.tool_choice.as_ref(),
            report.tool_format.as_ref(),
        )?;
        let has_images = match &prompt {
            Prompt::Chat(msgs) | Prompt::ChatTools(msgs, _) => {
                msgs.iter().any(|m| !m.images.is_empty())
            }
            Prompt::Text(_) => false,
        };
        if has_images && !report.has_vision {
            return Err(
                "this model has no vision projector loaded; pass --mmproj <path>".into(),
            );
        }
        let sampling_fields = SamplingFields {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            ..SamplingFields::default()
        };
        let sampling = sampling_fields.resolve(default_sampling, report.vocab_tokens)?;
        let stop = parse_stops(self.stop_sequences.as_deref())?;
        let input_tokens = count_prompt_tokens(&prompt, report, enable_thinking)?;
        let options = GenerationOptions {
            max_tokens: Some(max_tokens),
            enable_thinking,
            sampling,
            stop,
            json_schema: None,
        };
        Ok(PreparedMessages {
            model,
            prompt,
            options,
            stream: self.stream,
            input_tokens,
        })
    }
}

impl CountTokensRequest {
    pub fn count(&self, report: &ModelReport) -> Result<usize, String> {
        if !report.has_chat_template {
            return Err("this model has no chat template; /v1/messages requires a chat model".into());
        }
        let enable_thinking = parse_thinking(self.thinking.as_ref())?;
        let raw_messages = self
            .messages
            .as_deref()
            .filter(|m| !m.is_empty())
            .ok_or("messages must be a non-empty array")?;
        let prompt = build_prompt(
            self.system.as_ref(),
            raw_messages,
            self.tools.as_deref(),
            self.tool_choice.as_ref(),
            report.tool_format.as_ref(),
        )?;
        count_prompt_tokens(&prompt, report, enable_thinking)
    }
}

fn count_prompt_tokens(
    prompt: &Prompt,
    report: &ModelReport,
    enable_thinking: bool,
) -> Result<usize, String> {
    let template = report
        .chat_template
        .as_ref()
        .ok_or("model has no chat template")?;
    let rendered = match prompt {
        Prompt::Chat(messages) => template
            .render_thinking(messages, true, enable_thinking)
            .map_err(|e| e.to_string())?,
        Prompt::ChatTools(messages, spec) => {
            let dialect = report
                .tool_format
                .map_or(ToolDialect::UniversalPrompt, |f| f.dialect);
            template
                .render_tools_for(dialect, messages, spec.template_tools(), enable_thinking)
                .map_err(|e| e.to_string())?
        }
        Prompt::Text(text) => text.clone(),
    };
    report
        .tokenizer
        .tokenize(&rendered)
        .map(|ids| ids.len())
        .map_err(|e| e.to_string())
}

fn build_prompt(
    system: Option<&Value>,
    raw_messages: &[AnthropicMessage],
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    format: Option<&ToolFormat>,
) -> Result<Prompt, String> {
    let string_arguments = format.is_none_or(|f| f.string_arguments);
    let (messages, has_tool_history) =
        translate_messages(system, raw_messages, string_arguments)?;
    let spec = translate_tools(tools, tool_choice, has_tool_history)?;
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
    Ok(Prompt::ChatTools(messages, spec))
}

fn translate_messages(
    system: Option<&Value>,
    raw_messages: &[AnthropicMessage],
    string_arguments: bool,
) -> Result<(Vec<Message>, bool), String> {
    let mut out = Vec::with_capacity(raw_messages.len() + 1);
    if let Some(sys_text) = parse_system(system)?
        && !sys_text.is_empty()
    {
        out.push(Message::system(sys_text));
    }
    let mut has_tool_history = false;
    let mut next_image = 0usize;
    for msg in raw_messages {
        match msg.role.as_str() {
            "user" => translate_user_turn(
                &msg.content,
                &mut out,
                &mut has_tool_history,
                &mut next_image,
            )?,
            "assistant" => {
                translate_assistant_turn(
                    &msg.content,
                    string_arguments,
                    &mut out,
                    &mut has_tool_history,
                )?;
            }
            other => {
                return Err(format!(
                    "unsupported message role {other:?} (expected \"user\" or \"assistant\")"
                ));
            }
        }
    }
    if out.is_empty() {
        return Err("messages must not be empty".into());
    }
    Ok((out, has_tool_history))
}

fn parse_system(system: Option<&Value>) -> Result<Option<String>, String> {
    match system {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(Value::Array(blocks)) => {
            let mut parts = Vec::with_capacity(blocks.len());
            for block in blocks {
                let kind = block
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or("system content block must have a string \"type\"")?;
                if kind != "text" {
                    return Err(format!("unsupported system block type {kind:?}"));
                }
                let text = block
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or("system text block requires a string \"text\"")?;
                if !text.is_empty() {
                    parts.push(text);
                }
            }
            Ok(Some(parts.join("\n")))
        }
        Some(_) => Err("system must be a string or an array of text blocks".into()),
    }
}

fn translate_user_turn(
    content: &Value,
    out: &mut Vec<Message>,
    has_tool_history: &mut bool,
    next_image: &mut usize,
) -> Result<(), String> {
    match content {
        Value::String(text) => {
            out.push(Message::user(text.clone()));
            Ok(())
        }
        Value::Array(blocks) => {
            let mut text_buf = String::new();
            let mut images = Vec::new();
            let mut tool_results = Vec::new();
            for block in blocks {
                let kind = block
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or("content block must have a string \"type\"")?;
                match kind {
                    "text" => {
                        let text = block
                            .get("text")
                            .and_then(Value::as_str)
                            .ok_or("text block requires a string \"text\"")?;
                        text_buf.push_str(text);
                    }
                    "image" => {
                        let source = block
                            .get("source")
                            .and_then(Value::as_object)
                            .ok_or("image block requires a \"source\" object")?;
                        let src_type = source
                            .get("type")
                            .and_then(Value::as_str)
                            .ok_or("image source requires a string \"type\"")?;
                        let img = match src_type {
                            "base64" => {
                                let media_type = source
                                    .get("media_type")
                                    .and_then(Value::as_str)
                                    .unwrap_or("image/png")
                                    .to_owned();
                                let data = source
                                    .get("data")
                                    .and_then(Value::as_str)
                                    .filter(|s| !s.is_empty())
                                    .ok_or("base64 image source requires non-empty \"data\"")?
                                    .to_owned();
                                ImageInput::Base64 { media_type, data }
                            }
                            "url" => {
                                let url = source
                                    .get("url")
                                    .and_then(Value::as_str)
                                    .ok_or("url image source requires a string \"url\"")?;
                                ImageInput::from_url(url).map_err(|e| e.to_string())?
                            }
                            other => {
                                return Err(format!(
                                    "unsupported Anthropic image source type {other:?}"
                                ));
                            }
                        };
                        text_buf.push_str(&image_placeholder(*next_image));
                        *next_image += 1;
                        images.push(img);
                    }
                    "tool_result" => {
                        let id = block
                            .get("tool_use_id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .ok_or("tool_result block requires a non-empty \"tool_use_id\"")?;
                        let result_text = parse_tool_result_content(block.get("content"))?;
                        tool_results.push((id.to_owned(), result_text));
                    }
                    other => {
                        return Err(format!("unsupported user content block type {other:?}"));
                    }
                }
            }
            if !tool_results.is_empty() {
                *has_tool_history = true;
                for (id, result_text) in tool_results {
                    let mut msg = Message::new("tool", result_text);
                    msg.tool_call_id = Some(id);
                    out.push(msg);
                }
                if !text_buf.is_empty() || !images.is_empty() {
                    let mut msg = Message::user(text_buf);
                    msg.images = images;
                    out.push(msg);
                }
            } else {
                let mut msg = Message::user(text_buf);
                msg.images = images;
                out.push(msg);
            }
            Ok(())
        }
        _ => Err("user message content must be a string or an array of content blocks".into()),
    }
}

fn parse_tool_result_content(content: Option<&Value>) -> Result<String, String> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(blocks)) => {
            let mut parts = Vec::with_capacity(blocks.len());
            for block in blocks {
                let kind = block
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or("tool_result content block must have a string \"type\"")?;
                if kind != "text" {
                    return Err(format!("unsupported tool_result content block type {kind:?}"));
                }
                let text = block
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or("tool_result text block requires a string \"text\"")?;
                parts.push(text);
            }
            Ok(parts.concat())
        }
        Some(_) => Err("tool_result content must be a string or an array of text blocks".into()),
    }
}

fn translate_assistant_turn(
    content: &Value,
    string_arguments: bool,
    out: &mut Vec<Message>,
    has_tool_history: &mut bool,
) -> Result<(), String> {
    match content {
        Value::String(text) => {
            out.push(Message::assistant(text.clone()));
            Ok(())
        }
        Value::Array(blocks) => {
            let mut text_parts = Vec::new();
            let mut thinking_parts = Vec::new();
            let mut calls = Vec::new();
            for block in blocks {
                let kind = block
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or("content block must have a string \"type\"")?;
                match kind {
                    "text" => {
                        let text = block
                            .get("text")
                            .and_then(Value::as_str)
                            .ok_or("text block requires a string \"text\"")?;
                        text_parts.push(text);
                    }
                    "thinking" => {
                        let thinking = block
                            .get("thinking")
                            .and_then(Value::as_str)
                            .ok_or("thinking block requires a string \"thinking\"")?;
                        thinking_parts.push(thinking);
                    }
                    "redacted_thinking" => {}
                    "tool_use" => {
                        let id = block
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .ok_or("tool_use block requires a non-empty \"id\"")?;
                        let name = block
                            .get("name")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .ok_or("tool_use block requires a non-empty \"name\"")?;
                        let input = match block.get("input") {
                            None | Some(Value::Null) => json!({}),
                            Some(obj @ Value::Object(_)) => obj.clone(),
                            Some(_) => return Err("tool_use \"input\" must be a JSON object".into()),
                        };
                        let arguments = if string_arguments {
                            Value::String(input.to_string())
                        } else {
                            input
                        };
                        calls.push(json!({
                            "id": id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": arguments,
                            }
                        }));
                    }
                    other => {
                        return Err(format!(
                            "unsupported assistant content block type {other:?}"
                        ));
                    }
                }
            }
            if !calls.is_empty() {
                *has_tool_history = true;
            }
            let mut msg = Message::assistant(text_parts.concat());
            if !thinking_parts.is_empty() {
                msg.reasoning_content = Some(thinking_parts.concat());
            }
            if !calls.is_empty() {
                msg.tool_calls = Some(Value::Array(calls));
            }
            out.push(msg);
            Ok(())
        }
        _ => Err("assistant message content must be a string or an array of content blocks".into()),
    }
}

fn translate_tools(
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    has_tool_history: bool,
) -> Result<Option<ToolSpec>, String> {
    let (openai_choice, parallel) = translate_tool_choice(tool_choice)?;
    let tools = tools.unwrap_or_default();
    if tools.is_empty() {
        let demands_call = openai_choice
            .as_ref()
            .is_some_and(|c| c != &json!("auto") && c != &json!("none"));
        if demands_call {
            return Err("tool_choice requires a non-empty tools list".into());
        }
        return Ok(has_tool_history.then(ToolSpec::forbidden));
    }
    let mut openai_tools = Vec::with_capacity(tools.len());
    for tool in tools {
        let obj = tool
            .as_object()
            .ok_or("each tools entry must be a JSON object")?;
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or("tool definition requires a non-empty string \"name\"")?;
        let description = match obj.get("description") {
            None | Some(Value::Null) => "",
            Some(Value::String(s)) => s.as_str(),
            Some(_) => return Err("tool \"description\" must be a string".into()),
        };
        let schema = match obj.get("input_schema") {
            None | Some(Value::Null) => json!({"type": "object"}),
            Some(schema @ Value::Object(_)) => schema.clone(),
            Some(_) => return Err(format!("input_schema of tool {name:?} must be an object")),
        };
        openai_tools.push(json!({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": schema,
            }
        }));
    }
    ToolSpec::parse(&openai_tools, openai_choice.as_ref(), parallel).map(Some)
}

fn translate_tool_choice(choice: Option<&Value>) -> Result<(Option<Value>, Option<bool>), String> {
    let Some(choice) = choice.filter(|c| !c.is_null()) else {
        return Ok((None, None));
    };
    let obj = choice
        .as_object()
        .ok_or("tool_choice must be an object with a \"type\" field")?;
    let kind = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or("tool_choice requires a string \"type\"")?;
    let parallel = match obj.get("disable_parallel_tool_use") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(disable)) => Some(!disable),
        Some(_) => return Err("disable_parallel_tool_use must be a boolean".into()),
    };
    match kind {
        "auto" => Ok((Some(json!("auto")), parallel)),
        "any" => Ok((Some(json!("required")), parallel)),
        "none" => Ok((Some(json!("none")), Some(false))),
        "tool" => {
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or("tool_choice of type \"tool\" requires a non-empty \"name\"")?;
            Ok((
                Some(json!({"type": "function", "function": {"name": name}})),
                parallel,
            ))
        }
        other => Err(format!(
            "unsupported tool_choice type {other:?} (expected \"auto\", \"any\", \"tool\", or \"none\")"
        )),
    }
}

fn parse_thinking(thinking: Option<&Value>) -> Result<bool, String> {
    let Some(thinking) = thinking.filter(|t| !t.is_null()) else {
        return Ok(true);
    };
    let obj = thinking
        .as_object()
        .ok_or("thinking must be an object with a \"type\" field")?;
    match obj.get("type").and_then(Value::as_str) {
        Some("enabled" | "adaptive") => {
            if let Some(budget) = obj.get("budget_tokens")
                && !budget.as_u64().is_some_and(|n| n > 0)
            {
                return Err("thinking.budget_tokens must be a positive integer".into());
            }
            Ok(true)
        }
        Some("disabled") => Ok(false),
        Some(other) => Err(format!(
            "unsupported thinking.type {other:?} (expected \"enabled\" or \"disabled\")"
        )),
        None => Err("thinking requires a string \"type\"".into()),
    }
}

fn parse_stops(stops: Option<&[String]>) -> Result<Vec<String>, String> {
    let stops: Vec<String> = stops
        .unwrap_or_default()
        .iter()
        .filter(|s| !s.is_empty())
        .cloned()
        .collect();
    palito::stop::validate(&stops).map_err(|e| e.to_string())?;
    Ok(stops)
}

pub fn anthropic_id(prefix: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let count = COUNTER.fetch_add(1, Ordering::Relaxed);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos() as u64);
    format!("{prefix}_{now:x}{count:x}")
}

fn anthropic_tool_id(raw_id: &str) -> String {
    if let Some(suffix) = raw_id.strip_prefix("call-") {
        format!("toolu_{suffix}")
    } else if raw_id.starts_with("toolu_") {
        raw_id.to_owned()
    } else {
        format!("toolu_{raw_id}")
    }
}

pub fn stop_reason(completion: &Completion, calls: &[ReplyCall]) -> &'static str {
    if completion.finish_reason == FinishReason::Stop
        && !calls.is_empty()
        && calls.iter().all(|c| c.complete)
    {
        "tool_use"
    } else if completion.stop_sequence.is_some() {
        "stop_sequence"
    } else {
        match completion.finish_reason {
            FinishReason::Stop | FinishReason::Cancelled => "end_turn",
            FinishReason::Length | FinishReason::ContextFull => "max_tokens",
        }
    }
}

pub fn final_message(id: &str, model: &str, reply: &Reply) -> Value {
    let mut content = Vec::new();
    if let Some(thinking) = &reply.reasoning
        && !thinking.is_empty()
    {
        content.push(json!({
            "type": "thinking",
            "thinking": thinking,
            "signature": "",
        }));
    }
    let has_calls = !reply.tool_calls.is_empty();
    if !reply.content.is_empty() || (!has_calls && content.is_empty()) {
        content.push(json!({
            "type": "text",
            "text": reply.content,
        }));
    }
    for call in &reply.tool_calls {
        let input = serde_json::from_str::<Value>(&call.arguments)
            .ok()
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({}));
        content.push(json!({
            "type": "tool_use",
            "id": anthropic_tool_id(&call.id),
            "name": call.name,
            "input": input,
        }));
    }
    let completion = &reply.completion;
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason(completion, &reply.tool_calls),
        "stop_sequence": completion.stop_sequence,
        "usage": usage_json(
            completion.prompt_tokens,
            completion.generated_tokens,
            completion.cached_tokens,
        ),
    })
}

fn usage_json(input_tokens: usize, output_tokens: usize, cached_tokens: usize) -> Value {
    json!({
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": cached_tokens,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpenBlock {
    Thinking(usize),
    Text(usize),
    ToolUse(usize),
}

impl OpenBlock {
    fn index(self) -> usize {
        match self {
            Self::Thinking(i) | Self::Text(i) | Self::ToolUse(i) => i,
        }
    }
}

enum StreamPhase {
    Start,
    Body,
    End,
}

struct StreamState {
    id: String,
    model: Arc<str>,
    input_tokens: usize,
    next_index: usize,
    open: Option<OpenBlock>,
    events: UnboundedReceiver<Event>,
    phase: StreamPhase,
}

pub fn sse(
    id: String,
    model: Arc<str>,
    input_tokens: usize,
    events: UnboundedReceiver<Event>,
) -> Response {
    let init = StreamState {
        id,
        model,
        input_tokens,
        next_index: 0,
        open: None,
        events,
        phase: StreamPhase::Start,
    };
    let body = stream::unfold(init, |mut state| async move {
        match state.phase {
            StreamPhase::End => None,
            StreamPhase::Start => {
                let start_msg = json!({
                    "type": "message_start",
                    "message": {
                        "id": state.id,
                        "type": "message",
                        "role": "assistant",
                        "model": &*state.model,
                        "content": [],
                        "stop_reason": null,
                        "stop_sequence": null,
                        "usage": usage_json(state.input_tokens, 0, 0),
                    }
                });
                state.phase = StreamPhase::Body;
                Some((vec![sse_event("message_start", start_msg)], state))
            }
            StreamPhase::Body => {
                let mut out = Vec::new();
                loop {
                    match state.events.recv().await {
                        Some(Event::Text { reasoning: _, text }) if text.is_empty() => continue,
                        Some(Event::Text { reasoning: true, text }) => {
                            let idx = match state.open {
                                Some(OpenBlock::Thinking(idx)) => idx,
                                prev => {
                                    close_open(prev, &mut out);
                                    let idx = state.next_index;
                                    state.next_index += 1;
                                    state.open = Some(OpenBlock::Thinking(idx));
                                    out.push(sse_event(
                                        "content_block_start",
                                        json!({
                                            "type": "content_block_start",
                                            "index": idx,
                                            "content_block": {
                                                "type": "thinking",
                                                "thinking": "",
                                                "signature": "",
                                            }
                                        }),
                                    ));
                                    idx
                                }
                            };
                            out.push(sse_event(
                                "content_block_delta",
                                json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {
                                        "type": "thinking_delta",
                                        "thinking": text,
                                    }
                                }),
                            ));
                            return Some((out, state));
                        }
                        Some(Event::Text { reasoning: false, text }) => {
                            let idx = match state.open {
                                Some(OpenBlock::Text(idx)) => idx,
                                prev => {
                                    close_open(prev, &mut out);
                                    let idx = state.next_index;
                                    state.next_index += 1;
                                    state.open = Some(OpenBlock::Text(idx));
                                    out.push(sse_event(
                                        "content_block_start",
                                        json!({
                                            "type": "content_block_start",
                                            "index": idx,
                                            "content_block": {
                                                "type": "text",
                                                "text": "",
                                            }
                                        }),
                                    ));
                                    idx
                                }
                            };
                            out.push(sse_event(
                                "content_block_delta",
                                json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {
                                        "type": "text_delta",
                                        "text": text,
                                    }
                                }),
                            ));
                            return Some((out, state));
                        }
                        Some(Event::CallStart { id, name, .. }) => {
                            close_open(state.open.take(), &mut out);
                            let idx = state.next_index;
                            state.next_index += 1;
                            state.open = Some(OpenBlock::ToolUse(idx));
                            out.push(sse_event(
                                "content_block_start",
                                json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": anthropic_tool_id(&id),
                                        "name": name,
                                        "input": {},
                                    }
                                }),
                            ));
                            return Some((out, state));
                        }
                        Some(Event::CallArguments { text, .. }) if text.is_empty() => continue,
                        Some(Event::CallArguments { text, .. }) => {
                            if let Some(OpenBlock::ToolUse(idx)) = state.open {
                                out.push(sse_event(
                                    "content_block_delta",
                                    json!({
                                        "type": "content_block_delta",
                                        "index": idx,
                                        "delta": {
                                            "type": "input_json_delta",
                                            "partial_json": text,
                                        }
                                    }),
                                ));
                                return Some((out, state));
                            }
                            continue;
                        }
                        Some(Event::Done(Ok(reply))) => {
                            close_open(state.open.take(), &mut out);
                            let completion = &reply.completion;
                            eprintln!(
                                "anthropic.message: {} prompt + {} generated tokens, first token {:.0} ms, {:.1} tok/s, {:?}",
                                completion.prompt_tokens,
                                completion.generated_tokens,
                                completion.ttft_ns as f64 / 1e6,
                                completion.tokens_per_second,
                                completion.finish_reason
                            );
                            out.push(sse_event(
                                "message_delta",
                                json!({
                                    "type": "message_delta",
                                    "delta": {
                                        "stop_reason": stop_reason(completion, &reply.tool_calls),
                                        "stop_sequence": completion.stop_sequence,
                                    },
                                    "usage": usage_json(
                                        completion.prompt_tokens,
                                        completion.generated_tokens,
                                        completion.cached_tokens,
                                    ),
                                }),
                            ));
                            out.push(sse_event("message_stop", json!({"type": "message_stop"})));
                            state.phase = StreamPhase::End;
                            return Some((out, state));
                        }
                        Some(Event::Done(Err(message))) => {
                            close_open(state.open.take(), &mut out);
                            out.push(sse_event("error", error_body(&message, "api_error")));
                            state.phase = StreamPhase::End;
                            return Some((out, state));
                        }
                        None => {
                            close_open(state.open.take(), &mut out);
                            out.push(sse_event("error", error_body("engine stopped", "api_error")));
                            state.phase = StreamPhase::End;
                            return Some((out, state));
                        }
                    }
                }
            }
        }
    })
    .flat_map(stream::iter);
    Sse::new(body)
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn close_open(open: Option<OpenBlock>, out: &mut Vec<Result<SseEvent, Infallible>>) {
    if let Some(block) = open {
        out.push(sse_event(
            "content_block_stop",
            json!({
                "type": "content_block_stop",
                "index": block.index(),
            }),
        ));
    }
}

fn sse_event(name: &'static str, payload: Value) -> Result<SseEvent, Infallible> {
    Ok(SseEvent::default().event(name).data(payload.to_string()))
}

pub fn error_body(message: &str, kind: &str) -> Value {
    json!({
        "type": "error",
        "error": {
            "type": kind,
            "message": message,
        }
    })
}

pub fn error_response(status: StatusCode, message: &str, kind: &str) -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static("application/json"),
    );
    (status, headers, error_body(message, kind).to_string()).into_response()
}

pub fn invalid_request(message: &str) -> Response {
    error_response(StatusCode::BAD_REQUEST, message, "invalid_request_error")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_system_thinking_tool_use_and_tool_result_blocks() {
        let msgs: Vec<AnthropicMessage> = serde_json::from_value(json!([
            {"role": "user", "content": "Weather in Tokyo?"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Need weather tool.", "signature": "sig"},
                {"type": "text", "text": "Checking..."},
                {"type": "tool_use", "id": "toolu_01", "name": "weather", "input": {"city": "Tokyo"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01", "content": [
                    {"type": "text", "text": "{\"temp\": 18}"}
                ]},
                {"type": "text", "text": "Summarize briefly."}
            ]}
        ]))
        .unwrap();
        let sys = json!([
            {"type": "text", "text": "Be concise.", "cache_control": {"type": "ephemeral"}}
        ]);
        let (translated, has_tools) = translate_messages(Some(&sys), &msgs, true).unwrap();
        assert!(has_tools);
        assert_eq!(translated.len(), 5);
        assert_eq!(translated[0], Message::system("Be concise."));
        assert_eq!(translated[1], Message::user("Weather in Tokyo?"));
        assert_eq!(translated[2].role, "assistant");
        assert_eq!(translated[2].content, "Checking...");
        assert_eq!(translated[2].reasoning_content.as_deref(), Some("Need weather tool."));
        assert_eq!(
            translated[2].tool_calls.as_ref().unwrap()[0]["function"]["arguments"],
            json!("{\"city\":\"Tokyo\"}")
        );
        assert_eq!(translated[3].role, "tool");
        assert_eq!(translated[3].tool_call_id.as_deref(), Some("toolu_01"));
        assert_eq!(translated[3].content, "{\"temp\": 18}");
        assert_eq!(translated[4], Message::user("Summarize briefly."));
    }

    #[test]
    fn translates_tool_choice_variants_and_rejects_invalid_shapes() {
        let tool = json!({
            "name": "weather",
            "description": "Get weather",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        });
        let spec_any = translate_tools(
            Some(std::slice::from_ref(&tool)),
            Some(&json!({"type": "any", "disable_parallel_tool_use": true})),
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(spec_any.mode, ToolMode::Required);
        assert!(!spec_any.parallel);

        let spec_named = translate_tools(
            Some(std::slice::from_ref(&tool)),
            Some(&json!({"type": "tool", "name": "weather"})),
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(spec_named.mode, ToolMode::Named("weather".into()));

        let spec_none =
            translate_tools(Some(&[tool]), Some(&json!({"type": "none"})), false)
                .unwrap()
                .unwrap();
        assert_eq!(spec_none.mode, ToolMode::Forbidden);

        assert!(translate_tools(None, Some(&json!({"type": "any"})), false).is_err());
    }

    #[test]
    fn formats_final_message_with_thinking_tool_use_and_cache_read_tokens() {
        let reply = Reply {
            completion: Completion {
                text: String::new(),
                finish_reason: FinishReason::Stop,
                stop_sequence: None,
                prompt_tokens: 50,
                cached_tokens: 32,
                generated_tokens: 14,
                ttft_ns: 1_000_000,
                tokens_per_second: 300.0,
            },
            reasoning: Some("Let me check.".into()),
            content: String::new(),
            tool_calls: vec![ReplyCall {
                id: "call-abc123".into(),
                name: "weather".into(),
                arguments: "{\"city\": \"Rio\"}".into(),
                complete: true,
            }],
        };
        let msg = final_message("msg_01", "qwen3-8b", &reply);
        assert_eq!(msg["id"], "msg_01");
        assert_eq!(msg["type"], "message");
        assert_eq!(msg["stop_reason"], "tool_use");
        assert_eq!(msg["usage"]["input_tokens"], 50);
        assert_eq!(msg["usage"]["output_tokens"], 14);
        assert_eq!(msg["usage"]["cache_read_input_tokens"], 32);
        assert_eq!(msg["content"][0]["type"], "thinking");
        assert_eq!(msg["content"][1]["type"], "tool_use");
        assert_eq!(msg["content"][1]["id"], "toolu_abc123");
        assert_eq!(msg["content"][1]["input"], json!({"city": "Rio"}));
    }
}
