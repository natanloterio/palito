//! Chat with tool calling across Qwen, Llama 3.x, Mistral, and universal
//! prompt-injected chat models. Separate from `Engine::generate`, so requests
//! without tools keep their decode path.

use super::{
    Completion, Engine, GenerationOptions, ReplyOutput,
    output::ToolOutput,
    run_stats,
};
use crate::{
    Error, GenerationMode, Result,
    backend::Backend,
    chat::{Message, ToolDialect, ToolFormat},
    grammar::{Constraint, LogitConstraint},
    sampling::Sampler,
    stop,
    tools::{
        TokenRole, ToolCall, ToolEvent, ToolGate, ToolMode, ToolSpec, ToolTokens,
        call_grammar::{CallGrammarShape, call_grammar_for},
        gate::starts_with_brace,
    },
};
use std::{cell::Cell, rc::Rc, sync::Arc};

pub(super) const CALL_OPEN: &str = "<tool_call>";
pub(super) const CALL_CLOSE: &str = "</tool_call>";
pub(super) const LLAMA_PYTHON_TAG: &str = "<|python_tag|>";
pub(super) const MISTRAL_TOOL_CALLS: &str = "[TOOL_CALLS]";
pub(super) const THINK_OPEN: &str = "<think>";
pub(super) const THINK_CLOSE: &str = "</think>";

#[derive(Clone, Debug)]
pub struct ToolCompletion {
    /// `text` holds the reply without tool call markup.
    pub completion: Completion,
    pub calls: Vec<ToolCall>,
}

/// Cached vocabulary tables for tool-call gating on this engine.
#[derive(Clone)]
pub(super) struct ToolVocab {
    pub tokens: ToolTokens,
    pub xml_open: Option<i32>,
    pub xml_close: Option<i32>,
    pub llama_open: Option<i32>,
    pub mistral_open: Option<i32>,
    pub pieces: Option<Arc<[Option<Box<[u8]>>]>>,
}

/// Publishes each token's role to the token callback, which runs while the
/// executor holds the gate.
pub(super) struct RoleGate {
    pub(super) gate: ToolGate,
    pub(super) role: Rc<Cell<TokenRole>>,
}

impl LogitConstraint for RoleGate {
    fn sample(
        &mut self,
        logits: &[f32],
        pick: &mut dyn FnMut(&[f32]) -> Result<i32>,
    ) -> Result<i32> {
        let token = self.gate.sample(logits, pick)?;
        self.role.set(self.gate.last_role());
        Ok(token)
    }

    fn forced_next(&mut self) -> Result<Option<i32>> {
        let token = self.gate.forced_next()?;
        if token.is_some() {
            self.role.set(self.gate.last_role());
        }
        Ok(token)
    }
}

/// A validated request with tools.
pub(super) struct ToolRequest {
    pub tokens: Vec<i32>,
    pub multimodal: Option<Vec<crate::vision::PromptChunk>>,
    pub prompt_tokens: usize,
    pub budget: u32,
    pub room: u32,
    pub sampler: Sampler,
    pub gate: RoleGate,
    pub role: Rc<Cell<TokenRole>>,
    pub watch_xml_open: bool,
    pub applies_stops: bool,
}

impl<B: Backend + ?Sized> Engine<B> {
    /// The model's tool call format, when Palito can generate it.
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

    pub fn supports_tools(&self) -> bool {
        self.tool_format().is_some()
    }

    /// The prompt `chat_tools` would evaluate.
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

    /// Generates an assistant reply that may call the tools in `spec`.
    /// `on_event` gets text and calls as they are generated; false stops.
    pub fn chat_tools(
        &mut self,
        messages: &[Message],
        spec: &ToolSpec,
        options: &GenerationOptions,
        on_event: impl FnMut(ToolEvent) -> bool,
    ) -> Result<ToolCompletion> {
        let ToolRequest {
            tokens,
            multimodal,
            prompt_tokens,
            budget,
            room,
            mut sampler,
            mut gate,
            role,
            watch_xml_open,
            applies_stops,
        } = self.tool_request(messages, spec, options)?;
        let plan = self.reply_plan(prompt_tokens, budget, room);
        let stops = applies_stops.then_some(options.stop.as_slice());
        let mut output = ToolOutput::new(plan, role, watch_xml_open, stops, on_event);
        let result = if let Some(chunks) = &multimodal {
            self.executor.generate_multimodal_constrained(
                chunks,
                budget,
                GenerationMode::UntilEog,
                &mut sampler,
                Some(&mut gate as &mut dyn LogitConstraint),
                |token| output.token(token),
            )
        } else {
            self.executor.generate_constrained(
                &tokens,
                budget,
                GenerationMode::UntilEog,
                &mut sampler,
                Some(&mut gate as &mut dyn LogitConstraint),
                |token| output.token(token),
            )
        };
        let sample = match result {
            Ok(sample) => Some(sample),
            Err(Error::Cancelled) => {
                self.executor.on_request_complete()?;
                None
            }
            Err(error) => return Err(error),
        };
        if sample.is_some() {
            output.drain()?;
        }
        output.complete(sample.as_ref().map(run_stats))
    }

    pub(super) fn tool_request(
        &mut self,
        messages: &[Message],
        spec: &ToolSpec,
        options: &GenerationOptions,
    ) -> Result<ToolRequest> {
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
            let (chunks, count) = self.build_multimodal_chunks(&prompt, messages)?;
            (Vec::new(), Some(chunks), count)
        } else {
            let toks = self.executor.tokenize(&prompt)?;
            let count = toks.len();
            (toks, None, count)
        };
        let (budget, room) = self.reply_budget(prompt_tokens, options.max_tokens)?;
        let role = Rc::new(Cell::new(TokenRole::Text));
        let (gate, watch_xml_open) = self.tool_gate(spec, &prompt, format)?;
        let gate = RoleGate { gate, role: role.clone() };
        for warning in &spec.warnings {
            eprintln!("warning: {warning}");
        }
        let applies_stops = matches!(spec.mode, ToolMode::Auto | ToolMode::Forbidden);
        Ok(ToolRequest {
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
        })
    }

    fn reply_budget(&self, prompt: usize, max_tokens: Option<u32>) -> Result<(u32, u32)> {
        let context = self.context_tokens() as usize;
        if prompt == 0 || prompt >= context {
            return Err(Error::Invalid(format!(
                "prompt of {prompt} tokens does not fit in the {context}-token context"
            )));
        }
        let room = (context + 1 - prompt) as u32;
        let budget = max_tokens.map_or(room, |max| max.min(room));
        if budget == 0 {
            return Err(Error::Invalid("max_tokens must be positive".into()));
        }
        Ok((budget, room))
    }

    fn tool_gate(
        &mut self,
        spec: &ToolSpec,
        prompt: &str,
        format: ToolFormat,
    ) -> Result<(ToolGate, bool)> {
        let opens_reasoning = prompt.trim_end().ends_with(THINK_OPEN);
        let vocab = self.tool_vocab()?;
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
                    vocab.tokens,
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
                    vocab.tokens,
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
                    let mut tokens = vocab.tokens;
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
                let pieces = self.tool_pieces()?;
                let shape = CallGrammarShape::TaggedXml {
                    open_already_emitted: spec.mode == ToolMode::Auto,
                };
                let call = self.call_constraint(spec, shape)?;
                let watch_xml_open = spec.mode == ToolMode::Auto;
                let gate = ToolGate::new_multi_token_xml(
                    vocab.tokens,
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
        &mut self,
        spec: &ToolSpec,
        shape: CallGrammarShape,
    ) -> Result<Option<Constraint>> {
        if spec.mode == ToolMode::Forbidden {
            return Ok(None);
        }
        let grammar = call_grammar_for(&spec.defs, &spec.mode, shape);
        self.json_decoder()?.lark_constraint(&grammar).map(Some)
    }

    fn tool_vocab(&mut self) -> Result<ToolVocab> {
        if self.tool_vocab.is_none() {
            self.tool_vocab = Some(self.find_tool_vocab());
        }
        self.tool_vocab
            .clone()
            .ok_or_else(|| Error::Backend("tool vocabulary missing".into()))
    }

    fn tool_pieces(&mut self) -> Result<Arc<[Option<Box<[u8]>>]>> {
        let vocab = self.executor.info().vocab_tokens as usize;
        if self.tool_vocab.is_none() {
            self.tool_vocab = Some(self.find_tool_vocab());
        }
        let pieces: Arc<[Option<Box<[u8]>>]> = match self
            .tool_vocab
            .as_ref()
            .and_then(|entry| entry.pieces.clone())
        {
            Some(pieces) => pieces,
            None => {
                let built: Arc<[Option<Box<[u8]>>]> = (0..vocab)
                    .map(|id| self.tokenizer.token_bytes(id).map(Box::from))
                    .collect::<Vec<_>>()
                    .into();
                if let Some(entry) = self.tool_vocab.as_mut() {
                    entry.pieces = Some(built.clone());
                }
                built
            }
        };
        Ok(pieces)
    }

    fn find_tool_vocab(&self) -> ToolVocab {
        let vocab = self.executor.info().vocab_tokens as usize;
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
    }

    /// The ID of `text` when it is one vocabulary token (BOS/EOS aside).
    fn single_token(&self, text: &str) -> Option<i32> {
        let added = self.executor.tokenize("").ok()?;
        let ids = self.executor.tokenize(text).ok()?;
        let mut own = ids.into_iter().filter(|id| !added.contains(id));
        let token = own.next()?;
        own.next().is_none().then_some(token)
    }
}
