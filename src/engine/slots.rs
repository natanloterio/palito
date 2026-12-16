//! `Engine` over a backend with several slots: requests are prepared here and
//! then advanced in turns by the server's scheduler.

use super::{
    Engine, EngineOptions, GenerationOptions, TextRequest,
    build_multimodal_chunks_with, open,
    output::{ReplyOutput, ReplyPlan, TextOutput, ToolOutput},
    text::{TextSink, TrimmedText},
    tools::{
        CALL_CLOSE, CALL_OPEN, LLAMA_PYTHON_TAG, MISTRAL_TOOL_CALLS, RoleGate, THINK_CLOSE,
        THINK_OPEN, ToolRequest, ToolVocab,
    },
};
use crate::{
    Error, Result,
    chat::{ChatTemplate, Message, ToolDialect, ToolFormat},
    grammar::{Constraint, JsonDecoder, LogitConstraint},
    sampling::Sampler,
    slots::{SlotBackend, SlotRun},
    stop,
    tokenizer::Tokenizer,
    tools::{
        TokenRole, ToolEvent, ToolGate, ToolMode, ToolSpec, ToolTokens,
        call_grammar::{CallGrammarShape, call_grammar_for},
        gate::starts_with_brace,
    },
};
use std::{
    cell::Cell,
    path::Path,
    rc::Rc,
    sync::{Arc, OnceLock},
};

pub type SlotEngine = Engine<dyn SlotBackend>;

/// Immutable, `Send + Sync` request preparer extracted from `SlotEngine`.
///
/// Runs chat-template rendering, tokenization, multimodal image encoding, and
/// `llguidance` `JsonSchema` / tool-grammar compilation on Tokio request threads
/// so the GPU worker thread never stalls on host preprocessing.
pub struct PromptPreparer {
    tokenizer: Arc<Tokenizer>,
    eog: Arc<[i32]>,
    template: Option<Arc<ChatTemplate>>,
    vision: Option<Arc<crate::vision::VisionProjector>>,
    context_tokens: u32,
    vocab_tokens: u32,
    json_decoder: OnceLock<Arc<JsonDecoder>>,
    tool_vocab: OnceLock<ToolVocab>,
    tool_pieces: OnceLock<Arc<[Option<Box<[u8]>>]>>,
}

/// A pre-tokenized, pre-compiled request ready to be turned into a `SlotRun`
/// in O(1) on the GPU worker thread.
pub struct PreparedSlotRun {
    tokens: Vec<i32>,
    multimodal: Option<Vec<crate::vision::PromptChunk>>,
    prompt_tokens: usize,
    budget: u32,
    room: u32,
    sampler: Sampler,
    stops: Vec<String>,
    eog: Arc<[i32]>,
    tokenizer: Arc<Tokenizer>,
    rendered_prompt: Option<String>,
    kind: PreparedKind,
}

enum PreparedKind {
    Text {
        constraint: Option<Constraint>,
        trim: bool,
    },
    Tools {
        gate: ToolGate,
        watch_xml_open: bool,
        applies_stops: bool,
    },
}

impl PreparedSlotRun {
    /// Prompt tokens for LPM prefix-cache scoring (empty for multimodal prompts).
    pub fn prompt(&self) -> &[i32] {
        &self.tokens
    }

    /// Takes the rendered chat prompt (present for chat / chat-tools requests)
    /// so the caller can detect an already-opened `<think>` tag without re-rendering.
    pub fn take_rendered_prompt(&mut self) -> Option<String> {
        self.rendered_prompt.take()
    }

    pub fn is_tools(&self) -> bool {
        matches!(self.kind, PreparedKind::Tools { .. })
    }

    /// Attaches a text callback on the worker thread and produces a `SlotRun`.
    pub fn into_text_run(self, on_text: Box<dyn FnMut(&str) -> bool>) -> SlotRun {
        let PreparedKind::Text { constraint, trim } = self.kind else {
            panic!("into_text_run called on a tool-calling PreparedSlotRun");
        };
        let plan = ReplyPlan {
            tokenizer: self.tokenizer,
            eog: self.eog.clone(),
            prompt_tokens: self.prompt_tokens,
            budget: self.budget,
            room: self.room,
        };
        let output: Box<dyn ReplyOutput> = if trim {
            Box::new(TextOutput::new(plan, &self.stops, TrimmedText::new(on_text)).trimmed())
        } else {
            Box::new(TextOutput::new(plan, &self.stops, on_text))
        };
        let constraint = constraint.map(|c| Box::new(c) as Box<dyn LogitConstraint>);
        if let Some(chunks) = self.multimodal {
            SlotRun::new_multimodal(
                chunks,
                self.prompt_tokens,
                self.budget,
                self.sampler,
                constraint,
                output,
                self.eog,
            )
        } else {
            SlotRun::new(
                self.tokens,
                self.budget,
                self.sampler,
                constraint,
                output,
                self.eog,
            )
        }
    }

    /// Attaches a tool-event callback on the worker thread and produces a `SlotRun`.
    pub fn into_tool_run(self, on_event: Box<dyn FnMut(ToolEvent) -> bool>) -> SlotRun {
        let PreparedKind::Tools { gate, watch_xml_open, applies_stops } = self.kind else {
            panic!("into_tool_run called on a text PreparedSlotRun");
        };
        let plan = ReplyPlan {
            tokenizer: self.tokenizer,
            eog: self.eog.clone(),
            prompt_tokens: self.prompt_tokens,
            budget: self.budget,
            room: self.room,
        };
        let role = Rc::new(Cell::new(TokenRole::Text));
        let gate: Box<dyn LogitConstraint> = Box::new(RoleGate { gate, role: role.clone() });
        let stops = applies_stops.then_some(self.stops.as_slice());
        let output: Box<dyn ReplyOutput> =
            Box::new(ToolOutput::new(plan, role, watch_xml_open, stops, on_event));
        if let Some(chunks) = self.multimodal {
            SlotRun::new_multimodal(
                chunks,
                self.prompt_tokens,
                self.budget,
                self.sampler,
                Some(gate),
                output,
                self.eog,
            )
        } else {
            SlotRun::new(
                self.tokens,
                self.budget,
                self.sampler,
                Some(gate),
                output,
                self.eog,
            )
        }
    }
}

impl PromptPreparer {
    pub fn new(
        tokenizer: Arc<Tokenizer>,
        eog: Arc<[i32]>,
        template: Option<Arc<ChatTemplate>>,
        vision: Option<Arc<crate::vision::VisionProjector>>,
        context_tokens: u32,
        vocab_tokens: u32,
    ) -> Self {
        Self {
            tokenizer,
            eog,
            template,
            vision,
            context_tokens,
            vocab_tokens,
            json_decoder: OnceLock::new(),
            tool_vocab: OnceLock::new(),
            tool_pieces: OnceLock::new(),
        }
    }

    pub fn render_chat(&self, messages: &[Message], enable_thinking: bool) -> Result<String> {
        let template = self.template.as_ref().ok_or_else(|| {
            Error::Invalid("model has no chat template; use plain completion".into())
        })?;
        template.render_thinking(messages, true, enable_thinking)
    }

    pub fn tool_format(&self) -> Option<ToolFormat> {
        if self.eog.is_empty() {
            return None;
        }
        let format = self.template.as_ref()?.tool_format()?;
        let resolved = match format.dialect {
            ToolDialect::QwenXmlJson => format,
            ToolDialect::LlamaPythonTag if self.single_token(LLAMA_PYTHON_TAG).is_some() => format,
            ToolDialect::MistralToolCalls if self.single_token(MISTRAL_TOOL_CALLS).is_some() => {
                format
            }
            ToolDialect::LlamaPythonTag
            | ToolDialect::MistralToolCalls
            | ToolDialect::UniversalPrompt => ToolFormat::universal(),
        };
        Some(resolved)
    }

    pub fn render_chat_tools(
        &self,
        messages: &[Message],
        spec: &ToolSpec,
        enable_thinking: bool,
    ) -> Result<String> {
        let template = self.template.as_ref().ok_or_else(|| {
            Error::Invalid("model has no chat template; use plain completion".into())
        })?;
        let dialect = self
            .tool_format()
            .map_or(ToolDialect::UniversalPrompt, |f| f.dialect);
        template.render_tools_for(dialect, messages, spec.template_tools(), enable_thinking)
    }

    pub fn prepare_chat(
        &self,
        messages: &[Message],
        options: &GenerationOptions,
    ) -> Result<PreparedSlotRun> {
        let prompt = self.render_chat(messages, options.thinking())?;
        if super::messages_have_images(messages) {
            let (chunks, prompt_tokens) = build_multimodal_chunks_with(
                self.vision.as_deref(),
                &self.tokenizer,
                &prompt,
                messages,
            )?;
            stop::validate(&options.stop)?;
            let sampler = Sampler::new(options.sampling.clone())?;
            let constraint = match &options.json_schema {
                Some(schema) => Some(self.json_decoder()?.constraint(schema)?),
                None => None,
            };
            let (budget, room) = self.reply_budget(prompt_tokens, options.max_tokens, true)?;
            return Ok(PreparedSlotRun {
                tokens: Vec::new(),
                multimodal: Some(chunks),
                prompt_tokens,
                budget,
                room,
                sampler,
                stops: options.stop.clone(),
                eog: self.eog.clone(),
                tokenizer: self.tokenizer.clone(),
                rendered_prompt: Some(prompt),
                kind: PreparedKind::Text { constraint, trim: true },
            });
        }
        self.prepare_text(&prompt, options, true, Some(prompt.clone()))
    }

    pub fn prepare_complete(
        &self,
        prompt: &str,
        options: &GenerationOptions,
    ) -> Result<PreparedSlotRun> {
        self.prepare_text(prompt, options, false, None)
    }

    pub fn prepare_chat_tools(
        &self,
        messages: &[Message],
        spec: &ToolSpec,
        options: &GenerationOptions,
    ) -> Result<PreparedSlotRun> {
        if options.json_schema.is_some() {
            return Err(Error::Invalid("tools cannot be combined with JSON output".into()));
        }
        stop::validate(&options.stop)?;
        let format = self.tool_format().ok_or_else(|| {
            Error::Invalid("model has no chat template or EOG token for tool calling".into())
        })?;
        let sampler = Sampler::new(options.sampling.clone())?;
        let prompt = self.render_chat_tools(messages, spec, options.enable_thinking)?;
        let (tokens, multimodal, prompt_tokens) = if super::messages_have_images(messages) {
            let (chunks, count) = build_multimodal_chunks_with(
                self.vision.as_deref(),
                &self.tokenizer,
                &prompt,
                messages,
            )?;
            (Vec::new(), Some(chunks), count)
        } else {
            let toks = self.tokenizer.tokenize(&prompt)?;
            let count = toks.len();
            (toks, None, count)
        };
        let (budget, room) = self.reply_budget(prompt_tokens, options.max_tokens, false)?;
        let (gate, watch_xml_open) = self.tool_gate(spec, &prompt, format)?;
        for warning in &spec.warnings {
            eprintln!("warning: {warning}");
        }
        let applies_stops = matches!(spec.mode, ToolMode::Auto | ToolMode::Forbidden);
        Ok(PreparedSlotRun {
            tokens,
            multimodal,
            prompt_tokens,
            budget,
            room,
            sampler,
            stops: options.stop.clone(),
            eog: self.eog.clone(),
            tokenizer: self.tokenizer.clone(),
            rendered_prompt: Some(prompt),
            kind: PreparedKind::Tools { gate, watch_xml_open, applies_stops },
        })
    }

    fn prepare_text(
        &self,
        prompt: &str,
        options: &GenerationOptions,
        trim: bool,
        rendered_prompt: Option<String>,
    ) -> Result<PreparedSlotRun> {
        stop::validate(&options.stop)?;
        let sampler = Sampler::new(options.sampling.clone())?;
        let constraint = match &options.json_schema {
            Some(schema) => Some(self.json_decoder()?.constraint(schema)?),
            None => None,
        };
        let tokens = self.tokenizer.tokenize(prompt)?;
        let prompt_tokens = tokens.len();
        let (budget, room) = self.reply_budget(prompt_tokens, options.max_tokens, false)?;
        Ok(PreparedSlotRun {
            tokens,
            multimodal: None,
            prompt_tokens,
            budget,
            room,
            sampler,
            stops: options.stop.clone(),
            eog: self.eog.clone(),
            tokenizer: self.tokenizer.clone(),
            rendered_prompt,
            kind: PreparedKind::Text { constraint, trim },
        })
    }

    fn reply_budget(
        &self,
        prompt_tokens: usize,
        max_tokens: Option<u32>,
        multimodal: bool,
    ) -> Result<(u32, u32)> {
        let context = self.context_tokens as usize;
        if prompt_tokens == 0 || prompt_tokens >= context {
            let label = if multimodal { "multimodal prompt" } else { "prompt" };
            return Err(Error::Invalid(format!(
                "{label} of {prompt_tokens} tokens does not fit in the {context}-token context"
            )));
        }
        let room = (context + 1 - prompt_tokens) as u32;
        let budget = max_tokens.map_or(room, |max| max.min(room));
        if budget == 0 {
            return Err(Error::Invalid("max_tokens must be positive".into()));
        }
        Ok((budget, room))
    }

    fn json_decoder(&self) -> Result<&JsonDecoder> {
        if let Some(decoder) = self.json_decoder.get() {
            return Ok(decoder);
        }
        let eog = &self.eog;
        let built = Arc::new(JsonDecoder::with_tokenizer(
            self.vocab_tokens as usize,
            self.tokenizer.clone(),
            |id| eog.contains(&id),
        )?);
        Ok(self.json_decoder.get_or_init(|| built))
    }

    fn tool_vocab(&self) -> &ToolVocab {
        self.tool_vocab.get_or_init(|| {
            let vocab = self.vocab_tokens as usize;
            let xml_open = self.single_token(CALL_OPEN);
            let xml_close = self.single_token(CALL_CLOSE);
            ToolVocab {
                tokens: ToolTokens {
                    call_open: xml_open.unwrap_or(-1),
                    call_close: xml_close.unwrap_or(-1),
                    think_open: self.single_token(THINK_OPEN),
                    think_close: self.single_token(THINK_CLOSE),
                    eog: self.eog.to_vec(),
                    whitespace: (0..vocab)
                        .map(|id| {
                            self.tokenizer
                                .token_bytes(id)
                                .is_some_and(|b| !b.is_empty() && b.iter().all(u8::is_ascii_whitespace))
                        })
                        .collect(),
                    opens_brace: (0..vocab)
                        .map(|id| self.tokenizer.token_bytes(id).is_some_and(starts_with_brace))
                        .collect(),
                },
                xml_open,
                xml_close,
                llama_open: self.single_token(LLAMA_PYTHON_TAG),
                mistral_open: self.single_token(MISTRAL_TOOL_CALLS),
                pieces: None,
            }
        })
    }

    fn tool_pieces(&self) -> Arc<[Option<Box<[u8]>>]> {
        self.tool_pieces
            .get_or_init(|| {
                let vocab = self.vocab_tokens as usize;
                (0..vocab)
                    .map(|id| self.tokenizer.token_bytes(id).map(Box::from))
                    .collect::<Vec<_>>()
                    .into()
            })
            .clone()
    }

    fn tool_gate(
        &self,
        spec: &ToolSpec,
        prompt: &str,
        format: ToolFormat,
    ) -> Result<(ToolGate, bool)> {
        let opens_reasoning = prompt.trim_end().ends_with(THINK_OPEN);
        let vocab = self.tool_vocab();
        match format.dialect {
            ToolDialect::LlamaPythonTag => {
                let open = vocab.llama_open.ok_or_else(|| {
                    Error::Invalid("model has no single <|python_tag|> token".into())
                })?;
                let shape = CallGrammarShape::Single {
                    parameters_key: format.parameters_key,
                };
                let call = self.call_constraint(spec, shape)?;
                let gate = ToolGate::new_open_to_eog(
                    vocab.tokens.clone(),
                    open,
                    call,
                    spec.mode.clone(),
                    opens_reasoning,
                    true,
                )?;
                Ok((gate, false))
            }
            ToolDialect::MistralToolCalls => {
                let open = vocab.mistral_open.ok_or_else(|| {
                    Error::Invalid("model has no single [TOOL_CALLS] token".into())
                })?;
                let shape = CallGrammarShape::JsonArray {
                    parallel: spec.parallel,
                    parameters_key: format.parameters_key,
                };
                let call = self.call_constraint(spec, shape)?;
                let gate = ToolGate::new_open_to_eog(
                    vocab.tokens.clone(),
                    open,
                    call,
                    spec.mode.clone(),
                    opens_reasoning,
                    false,
                )?;
                Ok((gate, false))
            }
            ToolDialect::QwenXmlJson | ToolDialect::UniversalPrompt => {
                if let (Some(open), Some(close)) = (vocab.xml_open, vocab.xml_close) {
                    let mut tokens = vocab.tokens.clone();
                    tokens.call_open = open;
                    tokens.call_close = close;
                    let shape = CallGrammarShape::Single {
                        parameters_key: format.parameters_key,
                    };
                    let call = self.call_constraint(spec, shape)?;
                    let gate = ToolGate::new(
                        tokens,
                        call,
                        spec.mode.clone(),
                        spec.parallel,
                        opens_reasoning,
                    );
                    return Ok((gate, false));
                }
                let pieces = self.tool_pieces();
                let shape = CallGrammarShape::TaggedXml {
                    open_already_emitted: spec.mode == ToolMode::Auto,
                };
                let call = self.call_constraint(spec, shape)?;
                let watch_xml_open = spec.mode == ToolMode::Auto;
                let gate = ToolGate::new_multi_token_xml(
                    vocab.tokens.clone(),
                    pieces,
                    call,
                    spec.mode.clone(),
                    opens_reasoning,
                )?;
                Ok((gate, watch_xml_open))
            }
        }
    }

    fn call_constraint(
        &self,
        spec: &ToolSpec,
        shape: CallGrammarShape,
    ) -> Result<Option<Constraint>> {
        if spec.mode == ToolMode::Forbidden {
            return Ok(None);
        }
        let grammar = call_grammar_for(&spec.defs, &spec.mode, shape);
        self.json_decoder()?.lark_constraint(&grammar).map(Some)
    }

    fn single_token(&self, text: &str) -> Option<i32> {
        let added = self.tokenizer.tokenize("").ok()?;
        let ids = self.tokenizer.tokenize(text).ok()?;
        let mut own = ids.into_iter().filter(|id| !added.contains(id));
        let token = own.next()?;
        own.next().is_none().then_some(token)
    }
}

impl SlotEngine {
    /// Extracts a `Send + Sync` `Arc<PromptPreparer>` so request handler threads
    /// can perform chat rendering, tokenization, and grammar compilation off the
    /// GPU worker thread.
    pub fn prompt_preparer(&self) -> Arc<PromptPreparer> {
        Arc::new(PromptPreparer::new(
            self.tokenizer.clone(),
            self.eog.clone(),
            self.template.clone(),
            self.vision.clone(),
            self.context_tokens(),
            self.vocab_tokens(),
        ))
    }
    pub fn open_slots(path: &Path, options: &EngineOptions, slots: u32) -> Result<Self> {
        let opened = open::open_slots(path, options, slots)?;
        let mut engine = Self::wrap(
            path,
            opened.backend,
            opened.config,
            opened.profile,
            options.chat_template.as_deref(),
        )?;
        engine.notices = opened.notices;
        engine.attach_vision(path, options.mmproj.as_deref())?;
        Ok(engine)
    }

    pub fn slots(&self) -> usize {
        self.executor.backend.slot_count()
    }

    pub fn backend_mut(&mut self) -> &mut dyn SlotBackend {
        &mut *self.executor.backend
    }

    pub fn prepare_chat(
        &mut self,
        messages: &[Message],
        options: &GenerationOptions,
        on_text: Box<dyn FnMut(&str) -> bool>,
    ) -> Result<SlotRun> {
        let prompt = self.render_chat(messages, options.thinking())?;
        if super::messages_have_images(messages) {
            let (chunks, prompt_tokens) = self.build_multimodal_chunks(&prompt, messages)?;
            crate::stop::validate(&options.stop)?;
            let sampler = crate::sampling::Sampler::new(options.sampling.clone())?;
            let constraint = match &options.json_schema {
                Some(schema) => Some(Box::new(self.json_decoder()?.constraint(schema)?)
                    as Box<dyn LogitConstraint>),
                None => None,
            };
            let context = self.context_tokens() as usize;
            if prompt_tokens == 0 || prompt_tokens >= context {
                return Err(crate::Error::Invalid(format!(
                    "multimodal prompt of {prompt_tokens} tokens does not fit in the {context}-token context"
                )));
            }
            let room = (context + 1 - prompt_tokens) as u32;
            let budget = options.max_tokens.map_or(room, |max| max.min(room));
            if budget == 0 {
                return Err(crate::Error::Invalid("max_tokens must be positive".into()));
            }
            let plan = self.reply_plan(prompt_tokens, budget, room);
            let output: Box<dyn ReplyOutput> = Box::new(
                TextOutput::new(plan, &options.stop, TrimmedText::new(on_text)).trimmed(),
            );
            return Ok(SlotRun::new_multimodal(
                chunks,
                prompt_tokens,
                budget,
                sampler,
                constraint,
                output,
                self.eog.clone(),
            ));
        }
        self.prepare_text(&prompt, options, TrimmedText::new(on_text), true)
    }

    pub fn prepare_complete(
        &mut self,
        prompt: &str,
        options: &GenerationOptions,
        on_text: Box<dyn FnMut(&str) -> bool>,
    ) -> Result<SlotRun> {
        self.prepare_text(prompt, options, on_text, false)
    }

    pub fn prepare_chat_tools(
        &mut self,
        messages: &[Message],
        spec: &ToolSpec,
        options: &GenerationOptions,
        on_event: Box<dyn FnMut(ToolEvent) -> bool>,
    ) -> Result<SlotRun> {
        let ToolRequest {
            tokens,
            multimodal,
            prompt_tokens,
            budget,
            room,
            sampler,
            gate,
            role,
            watch_xml_open,
            applies_stops,
        } = self.tool_request(messages, spec, options)?;
        let plan = self.reply_plan(prompt_tokens, budget, room);
        let stops = applies_stops.then_some(options.stop.as_slice());
        let output: Box<dyn ReplyOutput> =
            Box::new(ToolOutput::new(plan, role, watch_xml_open, stops, on_event));
        let gate: Box<dyn LogitConstraint> = Box::new(gate);
        if let Some(chunks) = multimodal {
            return Ok(SlotRun::new_multimodal(
                chunks,
                prompt_tokens,
                budget,
                sampler,
                Some(gate),
                output,
                self.eog.clone(),
            ));
        }
        Ok(SlotRun::new(tokens, budget, sampler, Some(gate), output, self.eog.clone()))
    }

    fn prepare_text(
        &mut self,
        prompt: &str,
        options: &GenerationOptions,
        sink: impl TextSink + 'static,
        trim: bool,
    ) -> Result<SlotRun> {
        let TextRequest { tokens, budget, room, sampler, constraint } =
            self.text_request(prompt, options)?;
        let plan = self.reply_plan(tokens.len(), budget, room);
        let output = TextOutput::new(plan, &options.stop, sink);
        let output: Box<dyn ReplyOutput> =
            if trim { Box::new(output.trimmed()) } else { Box::new(output) };
        let constraint = constraint.map(|c| Box::new(c) as Box<dyn LogitConstraint>);
        Ok(SlotRun::new(tokens, budget, sampler, constraint, output, self.eog.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gguf::Value, grammar::JsonSchema};
    use std::collections::HashMap;

    fn test_tokenizer() -> Arc<Tokenizer> {
        let mut tokens: Vec<String> = Vec::new();
        let mut types: Vec<u64> = Vec::new();
        // Token 0: EOS
        tokens.push("<|endoftext|>".into());
        types.push(3);
        // Printable ASCII bytes so llguidance can compile any JSON schema cleanly.
        for b in 32u8..=126u8 {
            let s = if b == b' ' {
                "\u{0120}".to_string()
            } else {
                (b as char).to_string()
            };
            if !tokens.contains(&s) {
                tokens.push(s);
                types.push(1);
            }
        }
        tokens.push("\u{010A}".into());
        types.push(1);
        let metadata = HashMap::from([
            ("tokenizer.ggml.model".into(), Value::Text("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::Text("smollm".into())),
            ("tokenizer.ggml.tokens".into(), Value::Strings(tokens)),
            ("tokenizer.ggml.token_type".into(), Value::Integers(types)),
            ("tokenizer.ggml.merges".into(), Value::Strings(Vec::new())),
        ]);
        Arc::new(Tokenizer::from_metadata(&metadata).expect("test tokenizer"))
    }

    #[test]
    fn prompt_preparer_is_send_sync_and_compiles_json_schema_off_thread() {
        fn assert_send_sync<T: Send + Sync>() {}
        fn assert_send<T: Send>() {}
        assert_send_sync::<PromptPreparer>();
        assert_send::<PreparedSlotRun>();

        let tokenizer = test_tokenizer();
        let vocab = tokenizer.vocab_tokens() as u32;
        let preparer = Arc::new(PromptPreparer::new(
            tokenizer,
            Arc::from([0i32]),
            None,
            None,
            256,
            vocab,
        ));

        let mut handles = Vec::new();
        for i in 0..4 {
            let prep = preparer.clone();
            handles.push(std::thread::spawn(move || {
                let opts = GenerationOptions {
                    max_tokens: Some(16),
                    json_schema: Some(JsonSchema::any_object()),
                    ..GenerationOptions::default()
                };
                let prepared = prep
                    .prepare_complete(&format!("prompt-{i}"), &opts)
                    .expect("prepare_complete with JsonSchema");
                assert!(!prepared.prompt().is_empty());
                assert!(!prepared.is_tools());
                prepared
            }));
        }

        for h in handles {
            let prepared = h.join().expect("worker thread panicked");
            let prompt_len = prepared.prompt().len();
            let run = prepared.into_text_run(Box::new(|_| true));
            assert_eq!(run.prompt().len(), prompt_len);
            // Constraint must be attached, so token_only/greedy-only batch_token is None.
            assert!(run.batch_token().is_none());
        }
    }
}
