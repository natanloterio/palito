//! Chat prompts rendered from the GGUF `tokenizer.chat_template` (Hugging Face Jinja).
//!
//! Rendering follows the Hugging Face conventions: `trim_blocks`, `lstrip_blocks`,
//! Python string methods, `raise_exception` and `strftime_now`. The rendered text
//! is then tokenized normally, so embedded control tokens become their IDs.

mod tojson;

use crate::{
    Error, Result,
    gguf::{Gguf, Value},
};
use minijinja::{
    Environment, ErrorKind, Value as TemplateValue, context, syntax::SyntaxConfig, value::Serde,
};
use serde::Serialize;
use std::{collections::HashMap, path::Path, time::SystemTime};

const TEMPLATE_NAME: &str = "chat";
const TEMPLATE_KEY: &str = "tokenizer.chat_template";

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Message {
    pub role: String,
    pub content: String,
    /// OpenAI-shaped calls of an assistant turn. Absent fields stay undefined
    /// in the template.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Multimodal images attached to this message (omitted from Jinja serialization;
    /// placeholders in `content` mark where each image belongs).
    #[serde(skip)]
    pub images: Vec<crate::vision::ImageInput>,
}

impl Message {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
            images: Vec::new(),
        }
    }
    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }
}

/// How a chat template expects tool definitions, history turns, and generated calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolDialect {
    /// `<tool_call>\n{"name": ..., "arguments": ...}\n</tool_call>` (Qwen2.5, Qwen3, Hermes).
    QwenXmlJson,
    /// `<|python_tag|>{"name": ..., "parameters": ...}` closed by EOG (Llama 3.1 / 3.2).
    LlamaPythonTag,
    /// `[TOOL_CALLS][{"name": ..., "arguments": ...}]` closed by EOG (Mistral).
    MistralToolCalls,
    /// Prompt-injected `<tools>` + `<tool_call>` JSON with strict role normalization
    /// (Qwen3.5, Gemma-2/3, Phi-3, SmolLM2, OLMo-2, and templates without native JSON tool tags).
    UniversalPrompt,
}

/// Tool-calling dialect and argument conventions of a chat template.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToolFormat {
    pub dialect: ToolDialect,
    /// The template inserts string `arguments` as they are; otherwise it
    /// applies `tojson` to them.
    pub string_arguments: bool,
    /// Whether generated call JSON uses `"parameters"` instead of `"arguments"`.
    pub parameters_key: bool,
}

impl ToolFormat {
    pub const fn universal() -> Self {
        Self {
            dialect: ToolDialect::UniversalPrompt,
            string_arguments: true,
            parameters_key: false,
        }
    }
}

const DEFAULT_CHATML_TEMPLATE: &str = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";
const DEFAULT_GRANITE_TEMPLATE: &str = "{% for message in messages %}{{'<|start_of_role|>' + message['role'] + '<|end_of_role|>' + message['content'] + '<|end_of_text|>\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|start_of_role|>assistant<|end_of_role|>' }}{% endif %}";
const DEFAULT_LLAMA3_TEMPLATE: &str = "{{ bos_token }}{% for message in messages %}{{'<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] + '<|eot_id|>'}}{% endfor %}{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}";
const DEFAULT_GEMMA_TEMPLATE: &str = "{{ bos_token }}{% for message in messages %}{% set role = 'model' if message['role'] == 'assistant' else message['role'] %}{{'<start_of_turn>' + role + '\n' + message['content'] + '<end_of_turn>\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<start_of_turn>model\n' }}{% endif %}";
const DEFAULT_GEMMA4_TEMPLATE: &str = "{{ bos_token }}{% for message in messages %}{% set role = 'model' if message['role'] == 'assistant' else message['role'] %}{{'<|turn>' + role + '\n' + message['content'] + '<turn|>\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|turn>model\n' }}{% endif %}";
const DEFAULT_MUSE_GLIMMER_TEMPLATE: &str = "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'assistant' %}{{ '<|start|>assistant to=user<|message|>' + message['content'] + '<|eot|>' }}{% else %}{{ '<|start|>' + message['role'] + '<|message|>' + message['content'] + '<|eot|>' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|start|>assistant' }}{% endif %}";
const DEFAULT_FLINT_TEMPLATE: &str = "{% for message in messages %}{% if message['role'] == 'system' %}{{ '<|system|>' + message['content'] }}{% elif message['role'] == 'developer' %}{{ '<|developer|>' + message['content'] }}{% elif message['role'] == 'user' %}{{ '<|user|>' + message['content'] }}{% elif message['role'] == 'assistant' %}{{ '<|assistant|>\n' + message['content'] }}{% elif message['role'] == 'tool' %}{{ '<|observation|><tool_response>' + message['content'] + '</tool_response>' }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}";
const DEFAULT_INKLING2_TEMPLATE: &str = "{% for message in messages %}{% if message['role'] == 'system' %}{{ '<|message_system|><|content_text|>' + message['content'] + '<|end_message|>' }}{% elif message['role'] == 'user' %}{{ '<|message_user|><|content_text|>' + message['content'] + '<|end_message|>' }}{% elif message['role'] == 'assistant' %}{{ '<|message_model|><|content_text|>' + message['content'] + '<|end_message|><|content_model_end_sampling|>' }}{% elif message['role'] == 'tool' %}{{ '<|message_tool|><|content_text|>' + message['content'] + '<|end_message|>' }}{% endif %}{% endfor %}";

pub struct ChatTemplate {
    env: Environment<'static>,
    source: String,
    bos_token: String,
    eos_token: String,
    enable_thinking: bool,
    supports_system: bool,
}

fn strip_hf_generation_tags(source: &str) -> String {
    let mut out = source.to_owned();
    for (pat, rep) in [
        ("{%- generation -%}", "{%- if true -%}"),
        ("{%- generation %}", "{%- if true %}"),
        ("{% generation -%}", "{% if true -%}"),
        ("{% generation %}", "{% if true %}"),
        ("{%- endgeneration -%}", "{%- endif -%}"),
        ("{%- endgeneration %}", "{%- endif %}"),
        ("{% endgeneration -%}", "{% endif -%}"),
        ("{% endgeneration %}", "{% endif %}"),
    ] {
        if out.contains(pat) {
            out = out.replace(pat, rep);
        }
    }
    out
}

impl ChatTemplate {
    /// Compiles `source`; `bos_token`/`eos_token` are the texts the template may emit.
    pub fn new(source: &str, bos_token: &str, eos_token: &str) -> Result<Self> {
        let mut env = Environment::new();
        let syntax = SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
            .map_err(template_error)?;
        env.set_syntax(syntax);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson::tojson);
        env.add_function("raise_exception", |message: String| {
            Err::<String, _>(minijinja::Error::new(ErrorKind::InvalidOperation, message))
        });
        env.add_function("strftime_now", |format: String| {
            strftime(&format, unix_days_now())
        });
        let normalized_source = strip_hf_generation_tags(source);
        env.add_template_owned(TEMPLATE_NAME, normalized_source)
            .map_err(template_error)?;
        let supports_system = probe_system_role(&env);
        Ok(Self {
            env,
            source: source.to_owned(),
            bos_token: bos_token.into(),
            eos_token: eos_token.into(),
            enable_thinking: true,
            supports_system,
        })
    }

    /// Sets `enable_thinking` for reasoning templates (Qwen3); others ignore it.
    pub fn with_thinking(self, enable_thinking: bool) -> Self {
        Self {
            enable_thinking,
            ..self
        }
    }

    /// Reads the template and BOS/EOS texts from GGUF metadata.
    ///
    /// When the tokenizer already prepends BOS, the template's `bos_token` renders
    /// empty so the prompt does not start with two BOS tokens. `override_source`
    /// replaces the embedded template (for models without one). Models whose GGUF
    /// omits `tokenizer.chat_template` despite carrying `<|im_start|>` and `<|im_end|>`
    /// control tokens (such as OLMo-2) fall back to standard ChatML.
    pub fn from_model(
        path: &Path,
        override_source: Option<&str>,
        tokenizer_adds_bos: bool,
    ) -> Result<Self> {
        let metadata = Gguf::read_metadata_excluding(
            path,
            &[
                "tokenizer.ggml.merges",
                "tokenizer.ggml.scores",
                "tokenizer.ggml.token_type",
            ],
        )?;
        let source = match (override_source, metadata.get(TEMPLATE_KEY)) {
            (Some(source), _) => source.to_owned(),
            (None, Some(Value::Text(source))) if !source.trim().is_empty() => source.clone(),
            (None, _) => {
                if let Some(fallback) = fallback_chat_template(&metadata) {
                    fallback.to_owned()
                } else {
                    return Err(Error::Invalid(format!(
                        "model has no {TEMPLATE_KEY}; supply --chat-template-file"
                    )));
                }
            }
        };
        let bos = special_token(&metadata, "tokenizer.ggml.bos_token_id")?;
        let eos = special_token(&metadata, "tokenizer.ggml.eos_token_id")?;
        let bos = if tokenizer_adds_bos { "" } else { bos };
        Self::new(&source, bos, eos)
    }

    pub fn render(&self, messages: &[Message], add_generation_prompt: bool) -> Result<String> {
        self.render_thinking(messages, add_generation_prompt, self.enable_thinking)
    }

    /// `render` with an explicit `enable_thinking` for this call.
    pub fn render_thinking(
        &self,
        messages: &[Message],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Result<String> {
        if has_tool_turns(messages) {
            let dialect = self
                .tool_format()
                .map_or(ToolDialect::UniversalPrompt, |f| f.dialect);
            if dialect != ToolDialect::QwenXmlJson {
                return self.render_tools_with_prompt(
                    dialect,
                    messages,
                    None,
                    add_generation_prompt,
                    enable_thinking,
                );
            }
        }
        let template_messages = TemplateValue::from(Serde(messages));
        self.env
            .get_template(TEMPLATE_NAME)
            .and_then(|template| {
                template.render(context! {
                    messages => template_messages,
                    add_generation_prompt => add_generation_prompt,
                    bos_token => &self.bos_token,
                    eos_token => &self.eos_token,
                    enable_thinking => enable_thinking,
                })
            })
            .map_err(template_error)
    }

    /// Renders a conversation with tool fields and, when given, tool
    /// definitions, ending with the generation prompt.
    pub fn render_tools(
        &self,
        messages: &[Message],
        tools: Option<&[serde_json::Value]>,
        enable_thinking: bool,
    ) -> Result<String> {
        let dialect = self
            .tool_format()
            .map_or(ToolDialect::UniversalPrompt, |f| f.dialect);
        self.render_tools_for(dialect, messages, tools, enable_thinking)
    }

    /// Renders tool definitions and history using the chosen `dialect`.
    pub fn render_tools_for(
        &self,
        dialect: ToolDialect,
        messages: &[Message],
        tools: Option<&[serde_json::Value]>,
        enable_thinking: bool,
    ) -> Result<String> {
        self.render_tools_with_prompt(dialect, messages, tools, true, enable_thinking)
    }

    fn render_tools_with_prompt(
        &self,
        dialect: ToolDialect,
        messages: &[Message],
        tools: Option<&[serde_json::Value]>,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Result<String> {
        match dialect {
            ToolDialect::QwenXmlJson => {
                self.render_raw(TemplateValue::from(Serde(messages)), tools, TemplateValue::UNDEFINED, add_generation_prompt, enable_thinking)
            }
            ToolDialect::LlamaPythonTag => {
                let normalized = normalize_llama_messages(messages, self.source.contains("arguments is string"));
                let has_first_user = messages
                    .iter()
                    .find(|m| m.role != "system")
                    .is_some_and(|m| m.role == "user");
                let in_user = if has_first_user {
                    TemplateValue::UNDEFINED
                } else {
                    TemplateValue::from(false)
                };
                self.render_raw(normalized, tools, in_user, add_generation_prompt, enable_thinking)
            }
            ToolDialect::MistralToolCalls => {
                let normalized = normalize_mistral_messages(messages, self.source.contains("arguments is string"));
                self.render_raw(TemplateValue::from(Serde(&normalized)), tools, TemplateValue::UNDEFINED, add_generation_prompt, enable_thinking)
            }
            ToolDialect::UniversalPrompt => {
                let active_tools = tools.filter(|t| !t.is_empty());
                let template_reads_tools =
                    self.source.contains("tools") && !self.source.contains("<function=");
                if active_tools.is_none() && !has_tool_turns(messages) {
                    return self.render_raw(
                        TemplateValue::from(Serde(messages)),
                        None,
                        TemplateValue::UNDEFINED,
                        add_generation_prompt,
                        enable_thinking,
                    );
                }
                if template_reads_tools && messages.is_empty() {
                    return self.render_raw(
                        TemplateValue::from(Serde(messages)),
                        active_tools,
                        TemplateValue::UNDEFINED,
                        add_generation_prompt,
                        enable_thinking,
                    );
                }
                let normalized = normalize_universal_messages(
                    messages,
                    active_tools,
                    self.supports_system,
                    self.source.contains("<tool_response>"),
                );
                self.render_raw(
                    TemplateValue::from(Serde(&normalized)),
                    None,
                    TemplateValue::UNDEFINED,
                    add_generation_prompt,
                    enable_thinking,
                )
            }
        }
    }

    fn render_raw(
        &self,
        messages: TemplateValue,
        tools: Option<&[serde_json::Value]>,
        tools_in_user_message: TemplateValue,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Result<String> {
        let tools = tools.map_or(TemplateValue::UNDEFINED, |tools| {
            TemplateValue::from(Serde(tools))
        });
        self.env
            .get_template(TEMPLATE_NAME)
            .and_then(|template| {
                template.render(context! {
                    messages => messages,
                    tools => tools,
                    tools_in_user_message => tools_in_user_message,
                    add_generation_prompt => add_generation_prompt,
                    bos_token => &self.bos_token,
                    eos_token => &self.eos_token,
                    enable_thinking => enable_thinking,
                })
            })
            .map_err(template_error)
    }

    /// The tool call format of this template.
    pub fn tool_format(&self) -> Option<ToolFormat> {
        let source = &self.source;
        let string_arguments = source.contains("arguments is string");
        if source.contains("<tool_call>")
            && (source.contains("<function-name>") || source.contains("</tool_call>"))
            && !source.contains("<function=")
        {
            return Some(ToolFormat {
                dialect: ToolDialect::QwenXmlJson,
                string_arguments,
                parameters_key: false,
            });
        }
        if source.contains("<|python_tag|>")
            || (source.contains("Environment: ipython") && source.contains("\"parameters\""))
        {
            return Some(ToolFormat {
                dialect: ToolDialect::LlamaPythonTag,
                string_arguments,
                parameters_key: source.contains("\"parameters\""),
            });
        }
        if source.contains("[TOOL_CALLS]") {
            return Some(ToolFormat {
                dialect: ToolDialect::MistralToolCalls,
                string_arguments,
                parameters_key: false,
            });
        }
        Some(ToolFormat::universal())
    }
}

/// Drops the oldest non-system turns until `fits` accepts the conversation.
///
/// System messages are kept, and the remaining turns always start with a user
/// message because strict templates reject a leading assistant turn.
pub fn fit_history(
    messages: &[Message],
    mut fits: impl FnMut(&[Message]) -> Result<bool>,
) -> Result<Vec<Message>> {
    let (system, turns): (Vec<_>, Vec<_>) =
        messages.iter().cloned().partition(|m| m.role == "system");
    for start in 0..turns.len() {
        if turns[start].role != "user" {
            continue;
        }
        let candidate = [system.as_slice(), &turns[start..]].concat();
        if fits(&candidate)? {
            return Ok(candidate);
        }
    }
    Err(Error::Invalid(
        "latest message does not fit in --context with --tokens reserved for the reply".into(),
    ))
}

fn special_token<'a>(metadata: &'a HashMap<String, Value>, key: &str) -> Result<&'a str> {
    let tokens = match metadata.get("tokenizer.ggml.tokens") {
        Some(Value::Strings(tokens)) => tokens,
        _ => return Err(Error::Invalid("missing tokenizer.ggml.tokens".into())),
    };
    match metadata.get(key) {
        None => Ok(""),
        Some(Value::Integer(id)) => usize::try_from(*id)
            .ok()
            .and_then(|id| tokens.get(id))
            .map(String::as_str)
            .ok_or_else(|| Error::Invalid(format!("{key} is outside the vocabulary"))),
        Some(_) => Err(Error::Invalid(format!("invalid {key}"))),
    }
}

fn has_special_tokens(metadata: &HashMap<String, Value>, required: &[&str]) -> bool {
    let (Some(Value::Strings(tokens)), Some(Value::Integers(types))) = (
        metadata.get("tokenizer.ggml.tokens"),
        metadata.get("tokenizer.ggml.token_type"),
    ) else {
        return false;
    };
    required.iter().all(|&want| {
        tokens
            .iter()
            .zip(types)
            .any(|(tok, &kind)| matches!(kind, 3 | 4) && tok == want)
    })
}

fn fallback_chat_template(metadata: &HashMap<String, Value>) -> Option<&'static str> {
    if has_special_tokens(metadata, &["<|im_start|>", "<|im_end|>"]) {
        return Some(DEFAULT_CHATML_TEMPLATE);
    }
    if has_special_tokens(
        metadata,
        &["<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>"],
    ) {
        return Some(DEFAULT_GRANITE_TEMPLATE);
    }
    if has_special_tokens(
        metadata,
        &["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"],
    ) {
        return Some(DEFAULT_LLAMA3_TEMPLATE);
    }
    if has_special_tokens(metadata, &["<|turn>", "<turn|>"]) {
        return Some(DEFAULT_GEMMA4_TEMPLATE);
    }
    if has_special_tokens(metadata, &["<|start|>", "<|message|>", "<|eot|>"]) {
        return Some(DEFAULT_MUSE_GLIMMER_TEMPLATE);
    }
    if has_special_tokens(metadata, &["<|system|>", "<|user|>", "<|assistant|>"]) {
        return Some(DEFAULT_FLINT_TEMPLATE);
    }
    if has_special_tokens(
        metadata,
        &["<|message_user|>", "<|content_text|>", "<|end_message|>"],
    ) {
        return Some(DEFAULT_INKLING2_TEMPLATE);
    }
    if has_special_tokens(metadata, &["<start_of_turn>", "<end_of_turn>"]) {
        return Some(DEFAULT_GEMMA_TEMPLATE);
    }
    match metadata.get("general.architecture") {
        Some(Value::Text(arch))
            if matches!(
                arch.as_str(),
                "qwen2"
                    | "qwen3"
                    | "qwen3moe"
                    | "qwen35"
                    | "qwen35moe"
                    | "qwen4exp"
                    | "nemotron_h"
                    | "nemotron_h_moe"
                    | "ricursive"
                    | "lfm2"
                    | "lfm2moe"
                    | "lfm3"
            ) =>
        {
            Some(DEFAULT_CHATML_TEMPLATE)
        }
        Some(Value::Text(arch)) if arch == "granite" => Some(DEFAULT_GRANITE_TEMPLATE),
        Some(Value::Text(arch)) if arch == "gemma4" => Some(DEFAULT_GEMMA4_TEMPLATE),
        Some(Value::Text(arch)) if arch == "muse-glimmer" => Some(DEFAULT_MUSE_GLIMMER_TEMPLATE),
        Some(Value::Text(arch)) if arch == "flint" => Some(DEFAULT_FLINT_TEMPLATE),
        Some(Value::Text(arch)) if matches!(arch.as_str(), "inkling2" | "inkling2_loop") => {
            Some(DEFAULT_INKLING2_TEMPLATE)
        }
        _ => None,
    }
}

fn probe_system_role(env: &Environment<'_>) -> bool {
    const SYS_PROBE: &str = "__palito_sys_probe__";
    let Ok(template) = env.get_template(TEMPLATE_NAME) else {
        return false;
    };
    let probe_msgs = [Message::system(SYS_PROBE), Message::user("u")];
    let messages = TemplateValue::from(Serde(&probe_msgs[..]));
    template
        .render(context! {
            messages => messages,
            add_generation_prompt => true,
            bos_token => "",
            eos_token => "",
            enable_thinking => true,
        })
        .is_ok_and(|rendered| rendered.contains(SYS_PROBE))
}

fn has_tool_turns(messages: &[Message]) -> bool {
    messages.iter().any(|m| {
        m.role == "tool"
            || m.role == "ipython"
            || m.tool_call_id.is_some()
            || m.tool_calls
                .as_ref()
                .is_some_and(|calls| calls.as_array().is_none_or(|a| !a.is_empty()))
    })
}

fn coerce_call_arguments(calls: &serde_json::Value, string_arguments: bool) -> serde_json::Value {
    let Some(items) = calls.as_array() else {
        return calls.clone();
    };
    serde_json::Value::Array(
        items
            .iter()
            .map(|call| {
                let mut copy = call.clone();
                if let Some(args) = copy.get_mut("function").and_then(|f| f.get_mut("arguments")) {
                    match args {
                        serde_json::Value::String(s) if !string_arguments => {
                            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(s) {
                                *args = parsed;
                            }
                        }
                        ref other if string_arguments && !other.is_string() => {
                            *args = serde_json::Value::String(other.to_string());
                        }
                        _ => {}
                    }
                }
                copy
            })
            .collect(),
    )
}

fn normalize_llama_messages(messages: &[Message], string_arguments: bool) -> TemplateValue {
    let mut entries = Vec::with_capacity(messages.len());
    for m in messages {
        if m.role == "tool" || m.role == "ipython" {
            let content = match serde_json::from_str::<serde_json::Value>(&m.content) {
                Ok(val @ (serde_json::Value::Object(_) | serde_json::Value::Array(_))) => {
                    TemplateValue::from(Serde(val))
                }
                _ => TemplateValue::from(m.content.as_str()),
            };
            entries.push(context! {
                role => &m.role,
                content => content,
            });
            continue;
        }
        if let Some(calls) = m.tool_calls.as_ref().and_then(|c| c.as_array()).filter(|a| !a.is_empty()) {
            let coerced = coerce_call_arguments(&serde_json::Value::Array(calls.clone()), string_arguments);
            let list = coerced.as_array().expect("array");
            for (idx, call) in list.iter().enumerate() {
                let single = serde_json::Value::Array(vec![call.clone()]);
                let content = if idx == 0 { m.content.as_str() } else { "" };
                entries.push(context! {
                    role => &m.role,
                    content => content,
                    tool_calls => TemplateValue::from(Serde(single)),
                });
            }
            continue;
        }
        entries.push(context! {
            role => &m.role,
            content => &m.content,
        });
    }
    TemplateValue::from(entries)
}

fn mistral_call_id(raw: &str, seen: &mut Vec<(String, String)>) -> String {
    if raw.len() == 9 && raw.chars().all(|c| c.is_ascii_alphanumeric()) {
        return raw.to_owned();
    }
    if let Some((_, mapped)) = seen.iter().find(|(k, _)| k == raw) {
        return mapped.clone();
    }
    const ALPHABET: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    let mut hash: u64 = 0xcbf29ce484222325 ^ (seen.len() as u64);
    for &b in raw.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let mut out = String::with_capacity(9);
    let mut n = hash;
    for _ in 0..9 {
        out.push(ALPHABET[(n % 62) as usize] as char);
        n /= 62;
        if n == 0 {
            n = hash.rotate_left(13) ^ 0x9e3779b97f4a7c15;
        }
    }
    seen.push((raw.to_owned(), out.clone()));
    out
}

fn normalize_mistral_messages(messages: &[Message], string_arguments: bool) -> Vec<Message> {
    let mut id_map = Vec::new();
    messages
        .iter()
        .map(|m| {
            let mut copy = m.clone();
            if let Some(calls) = &copy.tool_calls {
                let mut coerced = coerce_call_arguments(calls, string_arguments);
                if let Some(items) = coerced.as_array_mut() {
                    for item in items {
                        let raw = item
                            .get("id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("call_0");
                        let mapped = mistral_call_id(raw, &mut id_map);
                        item["id"] = serde_json::Value::String(mapped);
                    }
                }
                copy.tool_calls = Some(coerced);
            }
            if let Some(id) = &copy.tool_call_id {
                copy.tool_call_id = Some(mistral_call_id(id, &mut id_map));
            } else if copy.role == "tool" {
                let fallback = id_map
                    .last()
                    .map(|(_, v)| v.clone())
                    .unwrap_or_else(|| "call00001".into());
                copy.tool_call_id = Some(fallback);
            }
            copy
        })
        .collect()
}

fn universal_tools_prompt(tools: &[serde_json::Value]) -> String {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
    );
    for tool in tools {
        out.push('\n');
        out.push_str(&tojson::spaced_json(tool));
    }
    out.push_str(
        "\n</tools>\n\nFor each function call, return a json object with function name and arguments \
         within <tool_call></tool_call> XML tags:\n<tool_call>\n\
         {\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>\n\n\
         Tool outputs are returned within <tool_response></tool_response> XML tags. \
         Use them to answer the user's question.",
    );
    out
}

fn format_xml_tool_call(call: &serde_json::Value) -> Option<String> {
    let func = call.get("function").unwrap_or(call);
    let name = func.get("name")?.as_str()?;
    let args = match func.get("arguments") {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(other) => tojson::spaced_json(other),
        None => "{}".into(),
    };
    let name_json = tojson::spaced_json(&name);
    Some(format!("<tool_call>\n{{\"name\": {name_json}, \"arguments\": {args}}}\n</tool_call>"))
}

fn push_merged_turn(turns: &mut Vec<Message>, role: &str, content: String, reasoning: Option<String>) {
    if let Some(last) = turns.last_mut().filter(|last| last.role == role) {
        if !content.is_empty() {
            if !last.content.is_empty() {
                last.content.push('\n');
            }
            last.content.push_str(&content);
        }
        if last.reasoning_content.is_none() {
            last.reasoning_content = reasoning;
        }
        return;
    }
    let mut msg = Message::new(role, content);
    msg.reasoning_content = reasoning;
    turns.push(msg);
}

fn normalize_universal_messages(
    messages: &[Message],
    tools: Option<&[serde_json::Value]>,
    supports_system: bool,
    strict_tool_response_bounds: bool,
) -> Vec<Message> {
    let mut system_parts = Vec::new();
    let mut idx = 0;
    while idx < messages.len() && messages[idx].role == "system" {
        let trimmed = messages[idx].content.trim();
        if !trimmed.is_empty() {
            system_parts.push(trimmed.to_owned());
        }
        idx += 1;
    }
    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
        system_parts.push(universal_tools_prompt(tools));
    }

    let mut turns: Vec<Message> = Vec::new();
    let mut pending_user_prefix = String::new();
    let rest = &messages[idx..];

    for (pos, m) in rest.iter().enumerate() {
        match m.role.as_str() {
            "system" => {
                let trimmed = m.content.trim();
                if !trimmed.is_empty() {
                    if !pending_user_prefix.is_empty() {
                        pending_user_prefix.push_str("\n\n");
                    }
                    pending_user_prefix.push_str(trimmed);
                }
            }
            "tool" | "ipython" => {
                let next_is_tool = rest
                    .get(pos + 1)
                    .is_some_and(|n| n.role == "tool" || n.role == "ipython");
                let mut body = format!("<tool_response>\n{}\n</tool_response>", m.content);
                if !next_is_tool && !strict_tool_response_bounds {
                    body.push_str("\nUse the tool response above to answer the user's request.");
                }
                if !pending_user_prefix.is_empty() {
                    body = format!("{pending_user_prefix}\n\n{body}");
                    pending_user_prefix.clear();
                }
                push_merged_turn(&mut turns, "user", body, None);
            }
            "assistant" => {
                if !pending_user_prefix.is_empty() {
                    let prefix = std::mem::take(&mut pending_user_prefix);
                    push_merged_turn(&mut turns, "user", prefix, None);
                }
                let mut parts = Vec::new();
                if !m.content.is_empty() {
                    parts.push(m.content.clone());
                }
                if let Some(calls) = m.tool_calls.as_ref().and_then(|v| v.as_array()) {
                    for call in calls {
                        if let Some(rendered) = format_xml_tool_call(call) {
                            parts.push(rendered);
                        }
                    }
                }
                push_merged_turn(&mut turns, "assistant", parts.join("\n"), m.reasoning_content.clone());
            }
            _ => {
                let mut body = m.content.clone();
                if !pending_user_prefix.is_empty() {
                    body = if body.is_empty() {
                        std::mem::take(&mut pending_user_prefix)
                    } else {
                        format!("{}\n\n{body}", std::mem::take(&mut pending_user_prefix))
                    };
                }
                push_merged_turn(&mut turns, "user", body, None);
            }
        }
    }

    if !pending_user_prefix.is_empty() {
        push_merged_turn(&mut turns, "user", pending_user_prefix, None);
    }

    let system_header = system_parts.join("\n\n");
    if !system_header.is_empty() {
        if supports_system {
            let mut out = Vec::with_capacity(turns.len() + 1);
            out.push(Message::system(system_header));
            out.extend(turns);
            return out;
        }
        if let Some(first) = turns.first_mut().filter(|f| f.role == "user") {
            first.content = if first.content.is_empty() {
                system_header
            } else {
                format!("{system_header}\n\n{}", first.content)
            };
        } else {
            turns.insert(0, Message::user(system_header));
        }
    }
    turns
}

fn template_error(error: minijinja::Error) -> Error {
    Error::Invalid(format!("chat template: {error:#}"))
}

fn unix_days_now() -> i64 {
    let seconds = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs());
    i64::try_from(seconds / 86_400).unwrap_or(0)
}

/// Date-only `strftime` (UTC), enough for chat templates that print today's date.
fn strftime(format: &str, unix_days: i64) -> String {
    const MONTHS: [&str; 12] = [
        "January", "February", "March", "April", "May", "June", "July", "August",
        "September", "October", "November", "December",
    ];
    let (year, month, day) = civil_from_days(unix_days);
    let name = MONTHS[(month - 1) as usize];
    let mut output = String::new();
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            output.push(c);
            continue;
        }
        match chars.next() {
            Some('d') => output.push_str(&format!("{day:02}")),
            Some('m') => output.push_str(&format!("{month:02}")),
            Some('Y') => output.push_str(&year.to_string()),
            Some('b') => output.push_str(&name[..3]),
            Some('B') => output.push_str(name),
            Some('%') => output.push('%'),
            Some(other) => {
                output.push('%');
                output.push(other);
            }
            None => output.push('%'),
        }
    }
    output
}

/// Howard Hinnant's days-to-civil conversion for the proleptic Gregorian calendar.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const CHATML: &str = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

    #[test]
    fn renders_chatml_with_generation_prompt() {
        let template = ChatTemplate::new(CHATML, "", "<|im_end|>").unwrap();
        let text = template
            .render(&[Message::system("Be brief."), Message::user("Hi")], true)
            .unwrap();
        assert_eq!(
            text,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn exposes_bos_and_eos_tokens_and_block_trimming() {
        let source = "{{ bos_token }}\n  {% for m in messages %}\n[{{ m.content }}]{{ eos_token }}\n  {% endfor %}";
        let template = ChatTemplate::new(source, "<s>", "</s>").unwrap();
        let text = template.render(&[Message::user("a")], false).unwrap();
        assert_eq!(text, "<s>\n[a]</s>\n");
    }

    #[test]
    fn supports_python_string_methods_used_by_qwen_templates() {
        let source = "{% for m in messages %}{{ m.content.strip().split('|')[0] }}{% if m.content.startswith(' x') %}!{% endif %}{% endfor %}";
        let template = ChatTemplate::new(source, "", "").unwrap();
        assert_eq!(template.render(&[Message::user(" x|y ")], false).unwrap(), "x!");
    }

    #[test]
    fn passes_enable_thinking_to_the_template() {
        let source = "{% if enable_thinking is defined and enable_thinking is false %}off{% else %}on{% endif %}";
        let template = ChatTemplate::new(source, "", "").unwrap();
        assert_eq!(template.render(&[], true).unwrap(), "on");
        let template = template.with_thinking(false);
        assert_eq!(template.render(&[], true).unwrap(), "off");
    }

    #[test]
    fn raise_exception_becomes_an_error() {
        let source = "{{ raise_exception('roles must alternate') }}";
        let template = ChatTemplate::new(source, "", "").unwrap();
        let error = template.render(&[], false).unwrap_err().to_string();
        assert!(error.contains("roles must alternate"), "{error}");
    }

    #[test]
    fn invalid_template_fails_at_construction() {
        assert!(ChatTemplate::new("{% for %}", "", "").is_err());
    }

    #[test]
    fn strftime_formats_dates() {
        // 2024-07-26 is 19930 days after the Unix epoch.
        assert_eq!(strftime("%d %b %Y", 19_930), "26 Jul 2024");
        assert_eq!(strftime("%Y-%m-%d %B %% %H", 19_930), "2024-07-26 July % %H");
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(-1), (1969, 12, 31));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
    }

    #[test]
    fn fit_history_keeps_everything_when_it_fits() {
        let messages = [Message::system("s"), Message::user("u")];
        assert_eq!(fit_history(&messages, |_| Ok(true)).unwrap(), messages);
    }

    #[test]
    fn fit_history_drops_oldest_turns_and_keeps_system() {
        let messages = [
            Message::system("s"),
            Message::user("u1"),
            Message::assistant("a1"),
            Message::user("u2"),
            Message::assistant("a2"),
            Message::user("u3"),
        ];
        let fitted = fit_history(&messages, |m| Ok(m.len() <= 4)).unwrap();
        assert_eq!(
            fitted,
            [
                Message::system("s"),
                Message::user("u2"),
                Message::assistant("a2"),
                Message::user("u3"),
            ]
        );
    }

    #[test]
    fn fit_history_fails_when_latest_message_cannot_fit() {
        let messages = [Message::user("long")];
        assert!(fit_history(&messages, |_| Ok(false)).is_err());
    }

    #[test]
    fn fit_history_propagates_errors() {
        let messages = [Message::user("u")];
        let result = fit_history(&messages, |_| Err(Error::Invalid("boom".into())));
        assert!(result.unwrap_err().to_string().contains("boom"));
    }

    /// The parts of the Qwen3-30B-A3B template that handle tools.
    const QWEN3_TOOLS_TEMPLATE: &str = r#"{%- if tools %}
{{- '<|im_start|>system\n# Tools\n<tools>' }}
{%- for tool in tools %}{{- "\n" }}{{- tool | tojson }}{%- endfor %}
{{- '\n</tools>\n<tool_call>\n{"name": <function-name>}\n</tool_call><|im_end|>\n' }}
{%- elif messages[0].role == 'system' %}
{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
{%- endif %}
{%- for message in messages %}
{%- if message.role == "user" or (message.role == "system" and not loop.first) %}
{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
{%- elif message.role == "assistant" %}
{{- '<|im_start|>assistant\n' + message.content }}
{%- if message.tool_calls %}
{%- for tool_call in message.tool_calls %}
{%- if tool_call.function %}{%- set tool_call = tool_call.function %}{%- endif %}
{{- '<tool_call>\n{"name": "' }}{{- tool_call.name }}{{- '", "arguments": ' }}
{%- if tool_call.arguments is string %}{{- tool_call.arguments }}{%- else %}{{- tool_call.arguments | tojson }}{%- endif %}
{{- '}\n</tool_call>' }}
{%- endfor %}
{%- endif %}
{{- '<|im_end|>\n' }}
{%- elif message.role == "tool" %}
{{- '<|im_start|>user\n<tool_response>\n' + message.content + '\n</tool_response><|im_end|>\n' }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"#;

    #[test]
    fn renders_tools_calls_and_results_with_the_qwen3_template() {
        let template = ChatTemplate::new(QWEN3_TOOLS_TEMPLATE, "", "<|im_end|>").unwrap();
        let tools = [json!({"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}})];
        let mut call = Message::assistant("");
        call.tool_calls = Some(json!([{"id": "call_1", "type": "function",
            "function": {"name": "weather", "arguments": "{\"city\":\"Rio\"}"}}]));
        let messages = [Message::user("Tempo?"), call, Message::new("tool", "28C")];
        let prompt = template.render_tools(&messages, Some(&tools), true).unwrap();
        assert!(prompt.contains("<tools>"));
        assert!(prompt.contains("{\"name\": \"weather\", \"arguments\": {\"city\":\"Rio\"}}"));
        assert!(prompt.contains("<tool_response>\n28C\n</tool_response>"));
    }

    #[test]
    fn render_without_tool_fields_is_unchanged() {
        let template = ChatTemplate::new(QWEN3_TOOLS_TEMPLATE, "", "<|im_end|>").unwrap();
        let messages = [Message::system("S"), Message::user("Oi")];
        assert_eq!(
            template.render_tools(&messages, None, true).unwrap(),
            template.render_thinking(&messages, true, true).unwrap()
        );
    }

    #[test]
    fn absent_reasoning_content_is_undefined_in_the_template() {
        let source = "{% for m in messages %}{% if m.reasoning_content is defined %}set{% else %}unset{% endif %}{% endfor %}";
        let template = ChatTemplate::new(source, "", "").unwrap();
        let mut with = Message::assistant("a");
        with.reasoning_content = Some("r".into());
        let prompt = template.render_tools(&[Message::assistant("a"), with], None, true).unwrap();
        assert_eq!(prompt, "unsetset");
    }

    #[test]
    fn plain_render_keeps_tool_history() {
        let template = ChatTemplate::new(QWEN3_TOOLS_TEMPLATE, "", "<|im_end|>").unwrap();
        let mut call = Message::assistant("");
        call.tool_calls = Some(serde_json::json!([{"id": "1", "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\": \"Rio\"}"}}]));
        let messages = [Message::user("Tempo?"), call, Message::new("tool", "22 C")];
        let prompt = template.render_thinking(&messages, true, false).unwrap();
        assert!(prompt.contains("get_weather"), "{prompt}");
        assert_eq!(prompt, template.render_tools(&messages, None, false).unwrap());
    }

    #[test]
    fn tool_json_keeps_the_key_order_the_client_sent() {
        let template = ChatTemplate::new("{{ tools[0] | tojson }}", "", "").unwrap();
        let tool = serde_json::json!({"type": "function", "function": {"name": "a", "description": "b"}});
        let prompt = template.render_tools(&[], Some(&[tool]), true).unwrap();
        assert_eq!(prompt, r#"{"type": "function", "function": {"name": "a", "description": "b"}}"#);
    }

    #[test]
    fn tool_json_is_not_html_escaped() {
        let template = ChatTemplate::new("{{ tools[0] | tojson }}", "", "").unwrap();
        let tool = serde_json::json!({"a": "<b>&'ç😊\"\n", "n": [1, 2.5, null, true]});
        let prompt = template.render_tools(&[], Some(&[tool]), true).unwrap();
        assert_eq!(prompt, r#"{"a": "<b>&'ç😊\"\n", "n": [1, 2.5, null, true]}"#);
    }

    #[test]
    fn tojson_with_options_still_works() {
        let template = ChatTemplate::new("{{ tools[0] | tojson(indent=2) }}", "", "").unwrap();
        let tool = serde_json::json!({"a": 1});
        let prompt = template.render_tools(&[], Some(&[tool]), true).unwrap();
        assert_eq!(prompt, "{\n  \"a\": 1\n}");
    }

    #[test]
    fn detects_tool_dialects_and_universal_fallback() {
        let qwen3 = ChatTemplate::new(QWEN3_TOOLS_TEMPLATE, "", "").unwrap();
        assert_eq!(
            qwen3.tool_format(),
            Some(ToolFormat {
                dialect: ToolDialect::QwenXmlJson,
                string_arguments: true,
                parameters_key: false,
            })
        );
        let qwen25 = ChatTemplate::new("<tool_call> <function-name> {{ a | tojson }}", "", "").unwrap();
        assert_eq!(
            qwen25.tool_format(),
            Some(ToolFormat {
                dialect: ToolDialect::QwenXmlJson,
                string_arguments: false,
                parameters_key: false,
            })
        );
        let llama = ChatTemplate::new(
            "<|python_tag|>{\"name\": \"x\", \"parameters\": {{ a | tojson }}}",
            "",
            "",
        )
        .unwrap();
        assert_eq!(
            llama.tool_format(),
            Some(ToolFormat {
                dialect: ToolDialect::LlamaPythonTag,
                string_arguments: false,
                parameters_key: true,
            })
        );
        let mistral = ChatTemplate::new("[TOOL_CALLS]{{ a | tojson }}", "", "").unwrap();
        assert_eq!(
            mistral.tool_format(),
            Some(ToolFormat {
                dialect: ToolDialect::MistralToolCalls,
                string_arguments: false,
                parameters_key: false,
            })
        );
        let qwen35 = ChatTemplate::new("<tool_call><function=x> <function-name>", "", "").unwrap();
        assert_eq!(qwen35.tool_format(), Some(ToolFormat::universal()));
        assert_eq!(
            ChatTemplate::new("{{ messages }}", "", "").unwrap().tool_format(),
            Some(ToolFormat::universal())
        );
    }

    #[test]
    fn llama_dialect_splits_parallel_calls_and_renders_json_tool_results() {
        let llama_source = r#"{{- bos_token }}
{%- if not tools_in_user_message is defined %}{%- set tools_in_user_message = true %}{%- endif %}
{%- if messages[0]['role'] == 'system' %}{%- set system_message = messages[0]['content'] %}{%- set messages = messages[1:] %}{%- else %}{%- set system_message = "" %}{%- endif %}
{{- "<|start_header_id|>system<|end_header_id|>\n\n" + system_message + "<|eot_id|>" }}
{%- if tools_in_user_message and tools is defined and not tools is none %}
{%- if messages | length != 0 %}{%- set first_user = messages[0]['content'] %}{%- set messages = messages[1:] %}{%- else %}{{- raise_exception("no first user") }}{%- endif %}
{{- "<|start_header_id|>user<|end_header_id|>\n\n" }}{%- for t in tools %}{{ t | tojson }}{%- endfor %}{{ "\n" + first_user + "<|eot_id|>" }}
{%- endif %}
{%- for message in messages %}
{%- if not (message.role == 'ipython' or message.role == 'tool' or 'tool_calls' in message) %}
{{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] + '<|eot_id|>' }}
{%- elif 'tool_calls' in message %}
{%- if not message.tool_calls|length == 1 %}{{- raise_exception("single call only") }}{%- endif %}
{%- set tc = message.tool_calls[0].function %}
{{- '<|start_header_id|>assistant<|end_header_id|>\n\n<|python_tag|>{"name": "' + tc.name + '", "parameters": ' }}{{- tc.arguments | tojson }}{{- "}<|eom_id|>" }}
{%- elif message.role == "tool" or message.role == "ipython" %}
{{- "<|start_header_id|>ipython<|end_header_id|>\n\n" }}
{%- if message.content is mapping or message.content is iterable %}{{- message.content | tojson }}{%- else %}{{- message.content }}{%- endif %}
{{- "<|eot_id|>" }}
{%- endif %}
{%- endfor %}"#;
        let template = ChatTemplate::new(llama_source, "", "<|eot_id|>").unwrap();
        let tools = [json!({"type": "function", "function": {"name": "w", "parameters": {"type": "object"}}})];
        let mut assistant = Message::assistant("");
        assistant.tool_calls = Some(json!([
            {"id": "c1", "type": "function", "function": {"name": "w", "arguments": "{\"city\": \"Tokyo\"}"}},
            {"id": "c2", "type": "function", "function": {"name": "w", "arguments": "{\"city\": \"Rio\"}"}}
        ]));
        let messages = [
            Message::system("Be concise."),
            Message::user("Compare Tokyo and Rio."),
            assistant,
            Message::new("tool", "{\"temp\": 18}"),
        ];
        let prompt = template.render_tools(&messages, Some(&tools), true).unwrap();
        assert!(prompt.contains("\"parameters\": {\"city\": \"Tokyo\"}"), "{prompt}");
        assert!(prompt.contains("\"parameters\": {\"city\": \"Rio\"}"), "{prompt}");
        assert!(prompt.contains("<|start_header_id|>ipython<|end_header_id|>\n\n{\"temp\": 18}<|eot_id|>"), "{prompt}");
        // System-only messages fall back to tools_in_user_message=false instead of raising.
        assert!(template.render_tools(&[Message::system("Only sys")], Some(&tools), true).is_ok());
    }

    #[test]
    fn mistral_dialect_normalizes_tool_call_ids_to_nine_alphanumeric_chars() {
        let mistral_source = r#"{%- for m in messages %}
{%- if m.role == 'assistant' and m.tool_calls is defined %}
{{- '[TOOL_CALLS][' }}
{%- for tc in m.tool_calls %}
{%- if tc.id|length != 9 %}{{ raise_exception('Tool call IDs should be alphanumeric strings with length 9!') }}{%- endif %}
{{- '{"name": "' + tc.function.name + '", "arguments": ' }}{{ tc.function.arguments | tojson }}{{ ', "id": "' + tc.id + '"}' }}
{%- endfor %}{{- ']</s>' }}
{%- elif m.role == 'tool' %}
{%- if m.tool_call_id|length != 9 %}{{ raise_exception('bad tool_call_id') }}{%- endif %}
{{- '[TOOL_RESULTS]{"content": ' + m.content + ', "call_id": "' + m.tool_call_id + '"}[/TOOL_RESULTS]' }}
{%- else %}{{- '[INST]' + m.content + '[/INST]' }}{%- endif %}
{%- endfor %}"#;
        let template = ChatTemplate::new(mistral_source, "<s>", "</s>").unwrap();
        let mut assistant = Message::assistant("");
        assistant.tool_calls = Some(json!([{
            "id": "call-very-long-openai-id-12345",
            "type": "function",
            "function": {"name": "weather", "arguments": "{\"city\": \"Paris\"}"}
        }]));
        let mut tool_msg = Message::new("tool", "\"sunny\"");
        tool_msg.tool_call_id = Some("call-very-long-openai-id-12345".into());
        let prompt = template
            .render_tools(&[Message::user("Weather?"), assistant, tool_msg], None, true)
            .unwrap();
        assert!(prompt.contains("[TOOL_CALLS][{\"name\": \"weather\", \"arguments\": {\"city\": \"Paris\"}"), "{prompt}");
        assert!(prompt.contains("[TOOL_RESULTS]"), "{prompt}");
    }

    #[test]
    fn universal_dialect_renders_strict_alternating_gemma_and_phi_templates() {
        let gemma2 = "{{ bos_token }}{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate') }}{% endif %}{{ '<start_of_turn>' + message['role'] + '\n' + message['content'] + '<end_of_turn>\n' }}{% endfor %}{% if add_generation_prompt %}{{'<start_of_turn>model\n'}}{% endif %}";
        let template = ChatTemplate::new(gemma2, "<bos>", "<eos>").unwrap();
        let tools = [json!({"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}})];
        let mut assistant = Message::assistant("");
        assistant.tool_calls = Some(json!([
            {"id": "1", "type": "function", "function": {"name": "weather", "arguments": "{\"city\": \"Tokyo\"}"}}
        ]));
        let messages = [
            Message::system("Be helpful."),
            Message::user("Tokyo weather?"),
            assistant,
            Message::new("tool", "18C"),
            Message::new("tool", "humid"),
        ];
        let prompt = template.render_tools(&messages, Some(&tools), false).unwrap();
        assert!(prompt.contains("Be helpful."));
        assert!(prompt.contains("<tools>"));
        assert!(prompt.contains("<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Tokyo\"}}\n</tool_call>"));
        assert!(prompt.contains("<tool_response>\n18C\n</tool_response>\n<tool_response>\nhumid\n</tool_response>"));
    }
}
