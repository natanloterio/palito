//! `Engine` over a backend with several slots: requests are prepared here and
//! then advanced in turns by the server's scheduler.

use super::{
    Engine, EngineOptions, GenerationOptions, TextRequest,
    open,
    output::{ReplyOutput, TextOutput, ToolOutput},
    text::{TextSink, TrimmedText},
    tools::ToolRequest,
};
use crate::{
    Result,
    chat::Message,
    grammar::LogitConstraint,
    slots::{SlotBackend, SlotRun},
    tools::{ToolEvent, ToolSpec},
};
use std::path::Path;

pub type SlotEngine = Engine<dyn SlotBackend>;

impl SlotEngine {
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
