//! One request generating in steps, so slots can take turns on the device.
//! Follows the rules of `Executor::generate_streaming` and
//! `generate_constrained`, one turn at a time.

use super::{
    BatchOutput, PROMPT_TURN_TOKENS, RowSample, SOLO_BURST_TOKENS, SampledBatchRow,
    SampledPromptChunk, SlotBackend,
};
use crate::{
    Error, GenerationMode, Result,
    engine::{Completion, FinishReason, ReplyOutput, RunStats, SlotReply},
    grammar::{LogitConstraint, MAX_FF_BATCH},
    sampling::Sampler,
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

/// Maximum prefill tokens evaluated per chunk for interactive runs so
/// `CancelFlag` can abort between chunks in under ~10 ms.
pub const INTERACTIVE_PREFILL_CHUNK: usize = 512;

/// Lock-free cancellation flag checked between prefill chunks and before every
/// decode step.
#[derive(Clone, Debug, Default)]
pub struct CancelFlag(Arc<AtomicBool>);

impl CancelFlag {
    pub fn new() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Advance {
    Working,
    PausedBackpressure,
    Finished,
}

struct TokenSinkOutput<F> {
    prompt_len: usize,
    eog: Arc<[i32]>,
    on_token: F,
    generated: usize,
    last: Option<i32>,
    cancelled: bool,
}

impl<F: FnMut(i32) -> bool> ReplyOutput for TokenSinkOutput<F> {
    fn token(&mut self, token: i32) -> Result<()> {
        self.generated += 1;
        self.last = Some(token);
        if !(self.on_token)(token) {
            self.cancelled = true;
            return Err(Error::Cancelled);
        }
        Ok(())
    }

    fn drain(&mut self) -> Result<()> {
        Ok(())
    }

    fn finish(self: Box<Self>, stats: Option<RunStats>) -> Result<SlotReply> {
        let finish_reason = if self.cancelled {
            FinishReason::Cancelled
        } else if self.last.is_some_and(|tok| self.eog.contains(&tok)) {
            FinishReason::Stop
        } else {
            FinishReason::Length
        };
        Ok(SlotReply::Text(Completion {
            text: String::new(),
            finish_reason,
            stop_sequence: None,
            prompt_tokens: self.prompt_len,
            cached_tokens: stats.map_or(0, |s| s.cached_tokens),
            generated_tokens: self.generated,
            ttft_ns: stats.map_or(0, |s| s.ttft_ns),
            tokens_per_second: stats.map_or(0.0, |s| s.tokens_per_second),
        }))
    }
}

enum Phase {
    /// `next` is None until the prefix cache was consulted.
    Prompt { next: Option<usize> },
    Generate,
    Done,
}

pub struct SlotRun {
    prompt: Vec<i32>,
    multimodal: Option<Vec<crate::vision::PromptChunk>>,
    prompt_len: usize,
    budget: usize,
    sampler: Sampler,
    constraint: Option<Box<dyn LogitConstraint>>,
    output: Box<dyn ReplyOutput>,
    eog: Arc<[i32]>,
    phase: Phase,
    generated: usize,
    last: i32,
    pending_forced: Option<i32>,
    cancelled: bool,
    cancelled_by_flag: bool,
    cancel_flag: CancelFlag,
    interactive: bool,
    cached: usize,
    /// Prompt chunk length, set by `open_prompt`.
    turn: usize,
    start: Instant,
    ttft_ns: u64,
    decode_start: Option<Instant>,
    decode_ns: u64,
}

impl SlotRun {
    pub(crate) fn new(
        prompt: Vec<i32>,
        budget: u32,
        mut sampler: Sampler,
        constraint: Option<Box<dyn LogitConstraint>>,
        output: Box<dyn ReplyOutput>,
        eog: Arc<[i32]>,
    ) -> Self {
        sampler.begin(&prompt);
        let prompt_len = prompt.len();
        Self {
            prompt,
            multimodal: None,
            prompt_len,
            budget: budget as usize,
            sampler,
            constraint,
            output,
            eog,
            phase: Phase::Prompt { next: None },
            generated: 0,
            last: 0,
            pending_forced: None,
            cancelled: false,
            cancelled_by_flag: false,
            cancel_flag: CancelFlag::new(),
            interactive: true,
            cached: 0,
            turn: 0,
            start: Instant::now(),
            ttft_ns: 0,
            decode_start: None,
            decode_ns: 0,
        }
    }

    /// Creates a `SlotRun` that streams generated token IDs directly to `on_token`
    /// (returning `false` cancels generation).
    pub fn from_token_sink(
        prompt: Vec<i32>,
        budget: u32,
        sampler: Sampler,
        eog: Arc<[i32]>,
        on_token: impl FnMut(i32) -> bool + 'static,
    ) -> Self {
        let output: Box<dyn ReplyOutput> = Box::new(TokenSinkOutput {
            prompt_len: prompt.len(),
            eog: eog.clone(),
            on_token,
            generated: 0,
            last: None,
            cancelled: false,
        });
        Self::new(prompt, budget, sampler, None, output, eog)
    }

    /// Creates a multimodal `SlotRun` that streams generated token IDs directly
    /// to `on_token` (returning `false` cancels generation).
    pub fn from_multimodal_token_sink(
        chunks: Vec<crate::vision::PromptChunk>,
        budget: u32,
        sampler: Sampler,
        eog: Arc<[i32]>,
        on_token: impl FnMut(i32) -> bool + 'static,
    ) -> Self {
        let prompt_len: usize = chunks.iter().map(|c| c.token_count()).sum();
        let output: Box<dyn ReplyOutput> = Box::new(TokenSinkOutput {
            prompt_len,
            eog: eog.clone(),
            on_token,
            generated: 0,
            last: None,
            cancelled: false,
        });
        Self::new_multimodal(chunks, prompt_len, budget, sampler, None, output, eog)
    }

    pub fn with_cancel_flag(mut self, cancel_flag: CancelFlag) -> Self {
        self.cancel_flag = cancel_flag;
        self
    }

    pub fn cancel_flag(&self) -> CancelFlag {
        self.cancel_flag.clone()
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled || self.cancelled_by_flag || self.cancel_flag.is_cancelled()
    }

    pub fn with_interactive(mut self, interactive: bool) -> Self {
        self.interactive = interactive;
        self
    }

    fn check_cancelled(&mut self) -> bool {
        if self.cancel_flag.is_cancelled() {
            self.cancelled = true;
            self.cancelled_by_flag = true;
            self.phase = Phase::Done;
            true
        } else {
            false
        }
    }

    fn cap_prefill_turn(&self, turn: usize) -> usize {
        if self.interactive {
            turn.min(INTERACTIVE_PREFILL_CHUNK).max(1)
        } else {
            turn.max(1)
        }
    }

    pub(crate) fn new_multimodal(
        chunks: Vec<crate::vision::PromptChunk>,
        prompt_len: usize,
        budget: u32,
        mut sampler: Sampler,
        constraint: Option<Box<dyn LogitConstraint>>,
        output: Box<dyn ReplyOutput>,
        eog: Arc<[i32]>,
    ) -> Self {
        let leading_prompt: Vec<i32> = chunks
            .iter()
            .filter(|c| c.token_count() > 0)
            .take_while(|c| matches!(c, crate::vision::PromptChunk::Tokens(_)))
            .filter_map(|c| match c {
                crate::vision::PromptChunk::Tokens(ts) => Some(ts.as_slice()),
                crate::vision::PromptChunk::Embeddings { .. } => None,
            })
            .flatten()
            .copied()
            .collect();
        let text_history: Vec<i32> = chunks
            .iter()
            .filter_map(|c| match c {
                crate::vision::PromptChunk::Tokens(ts) => Some(ts.as_slice()),
                crate::vision::PromptChunk::Embeddings { .. } => None,
            })
            .flatten()
            .copied()
            .collect();
        sampler.begin(&text_history);
        Self {
            prompt: leading_prompt,
            multimodal: Some(chunks),
            prompt_len,
            budget: budget as usize,
            sampler,
            constraint,
            output,
            eog,
            phase: Phase::Prompt { next: None },
            generated: 0,
            last: 0,
            pending_forced: None,
            cancelled: false,
            cancelled_by_flag: false,
            cancel_flag: CancelFlag::new(),
            interactive: true,
            cached: 0,
            turn: 0,
            start: Instant::now(),
            ttft_ns: 0,
            decode_start: None,
            decode_ns: 0,
        }
    }

    pub fn prompt(&self) -> &[i32] {
        &self.prompt
    }

    /// While generating greedily without a constraint: the token to evaluate next
    /// and its position, so the scheduler can batch it with other slots.
    pub fn batch_token(&self) -> Option<(i32, u32)> {
        (matches!(self.phase, Phase::Generate)
            && self.token_only()
            && !self.cancelled
            && !self.cancel_flag.is_cancelled())
        .then(|| (self.last, (self.prompt_len + self.generated - 1) as u32))
    }

    /// Takes the greedy token a batched step computed for `batch_token`.
    pub fn accept_batched(&mut self, token: i32) -> Result<Advance> {
        if self.check_cancelled() {
            return Ok(Advance::Finished);
        }
        if self.batch_token().is_none() {
            return Err(Error::Backend("batched token for a task that is not batching".into()));
        }
        self.deliver(token)?;
        self.after_tokens()
    }

    /// Whether this run is generating and can join a `decode_batch_sampled` step.
    pub fn can_batch_sampled(&self) -> bool {
        matches!(self.phase, Phase::Generate) && !self.cancelled
    }

    /// Whether this run is generating without any `LogitConstraint` or `HostLogits`
    /// dependency, so GPU step `t+1` can launch speculatively while CPU processes step `t`.
    pub fn can_overlap_decode(&self) -> bool {
        matches!(self.phase, Phase::Generate)
            && !self.cancelled
            && self.constraint.is_none()
            && self.sampler.supports_device_sample()
    }

    /// Current `(last_token, position)` when `can_overlap_decode()` is true.
    pub fn overlap_token(&self) -> Option<(i32, u32)> {
        self.can_overlap_decode()
            .then(|| (self.last, (self.prompt_len + self.generated - 1) as u32))
    }

    /// Prepares an unconstrained greedy or device-sampled row at `position` for
    /// `SlotBackend::launch_decode_batch_overlap`.
    pub fn prepare_overlap_row(
        &mut self,
        slot: usize,
        position: u32,
    ) -> Result<SampledBatchRow<'_>> {
        if !self.can_overlap_decode() {
            return Err(Error::Backend(
                "overlap batch row for a constrained or host-logits task".into(),
            ));
        }
        let token = self.last;
        if self.token_only() {
            return Ok(SampledBatchRow {
                slot,
                token,
                position,
                sample: RowSample::Greedy,
            });
        }
        let Some(params) = self.sampler.next_device_params() else {
            return Err(Error::Backend(
                "overlap batch row requires host logits".into(),
            ));
        };
        Ok(SampledBatchRow {
            slot,
            token,
            position,
            sample: RowSample::Device { params, mask: None },
        })
    }

    /// Prepares one row for `SlotBackend::decode_batch_sampled`.
    pub fn prepare_sampled_row(
        &mut self,
        slot: usize,
        vocab_tokens: usize,
    ) -> Result<SampledBatchRow<'_>> {
        if !self.can_batch_sampled() {
            return Err(Error::Backend(
                "sampled batch row for a task that is not generating".into(),
            ));
        }
        let token = self.last;
        let position = (self.prompt_len + self.generated - 1) as u32;
        self.pending_forced = None;

        if self.token_only() {
            return Ok(SampledBatchRow {
                slot,
                token,
                position,
                sample: RowSample::Greedy,
            });
        }

        if let Some(forced) = self.forced_next()? {
            self.pending_forced = Some(forced);
            return Ok(SampledBatchRow {
                slot,
                token,
                position,
                sample: RowSample::Greedy,
            });
        }

        let sample = match &mut self.constraint {
            None => match self.sampler.next_device_params() {
                Some(params) => RowSample::Device { params, mask: None },
                None => RowSample::HostLogits,
            },
            Some(constraint) => match constraint.next_mask_words(vocab_tokens)? {
                Some(mask) => match self.sampler.next_device_params() {
                    Some(params) => RowSample::Device { params, mask: Some(mask) },
                    None => RowSample::HostLogits,
                },
                None => RowSample::HostLogits,
            },
        };
        Ok(SampledBatchRow { slot, token, position, sample })
    }

    /// Accepts a device-sampled (or greedy) token from `decode_batch_sampled`.
    pub fn accept_batched_sampled(&mut self, token: i32) -> Result<Advance> {
        if !self.can_batch_sampled() {
            return Err(Error::Backend("batched token for a task that is not batching".into()));
        }
        if let Some(forced) = self.pending_forced.take() {
            // `forced_next()` already accepted `forced` into `self.constraint`.
            self.sampler.accept(forced);
            self.deliver(forced)?;
            return self.after_tokens();
        }
        if let Some(constraint) = &mut self.constraint {
            constraint.accept_token(token)?;
        }
        if !self.token_only() {
            self.sampler.accept(token);
        }
        self.deliver(token)?;
        self.after_tokens()
    }

    /// Accepts host logits from `decode_batch_sampled` and runs host constraint + sampler.
    pub fn accept_batched_logits(&mut self, logits: &[f32]) -> Result<Advance> {
        if !self.can_batch_sampled() {
            return Err(Error::Backend("batched logits for a task that is not batching".into()));
        }
        if let Some(forced) = self.pending_forced.take() {
            self.sampler.accept(forced);
            self.deliver(forced)?;
            return self.after_tokens();
        }
        let token = self.draw_from_logits(logits)?;
        self.deliver(token)?;
        self.after_tokens()
    }

    /// Accepts one output from `SlotBackend::decode_batch_sampled`.
    pub fn accept_sampled_batch(&mut self, output: BatchOutput) -> Result<Advance> {
        match output {
            BatchOutput::Token(token) => self.accept_batched_sampled(token),
            BatchOutput::Logits(logits) => self.accept_batched_logits(&logits),
        }
    }

    /// Before a prompt chunk, a text run can have its chunk evaluated in a batch
    /// with other slots' (`SlotBackend::prefill_chunks` or `prefill_chunks_sampled`).
    pub fn wants_prompt_batch(&self) -> bool {
        self.multimodal.is_none()
            && matches!(self.phase, Phase::Prompt { .. })
            && !self.cancelled
            && !self.cancel_flag.is_cancelled()
    }

    /// Whether this prompt run is plain greedy and unconstrained, so it can use
    /// the all-greedy `prefill_chunks` / `prefill_batch` fast path.
    pub fn prompt_batch_is_greedy(&self) -> bool {
        self.wants_prompt_batch() && self.token_only()
    }

    /// Consults the prefix cache once on `slot`, then returns the length of the next
    /// prompt chunk when it can join a batched prompt step (`allow_intermediate` allows
    /// non-final chunks).
    pub fn open_prompt_slot(
        &mut self,
        backend: &mut dyn SlotBackend,
        slot: usize,
        allow_intermediate: bool,
    ) -> Result<Option<usize>> {
        if self.check_cancelled() {
            return Ok(None);
        }
        if let Phase::Prompt { next: None } = self.phase {
            self.sampler.check_vocabulary(backend.info().vocab_tokens)?;
            let next = backend.restore_slot_prompt(slot, &self.prompt)?;
            if next > self.prompt.len() {
                return Err(Error::Backend("prefix restoration exceeds prompt length".into()));
            }
            self.cached = next;
            self.phase = Phase::Prompt { next: Some(next) };
        }
        let cap = backend.prompt_batch_capacity();
        let turn = if backend.prompt_chunk_invariant_slots() && cap > 0 {
            cap.min(2048).min(backend.info().context_tokens as usize)
        } else {
            PROMPT_TURN_TOKENS.min(backend.info().batch_tokens) as usize
        };
        self.turn = self.cap_prefill_turn(turn);
        Ok(self
            .prompt_chunk(allow_intermediate)
            .map(|(_, chunk, _)| chunk.len()))
    }

    /// On the slot already selected: consults the prefix cache once, then returns the
    /// length of the prompt's rest when it is the last chunk.
    pub fn open_prompt(&mut self, backend: &mut dyn SlotBackend) -> Result<Option<usize>> {
        if self.check_cancelled() {
            return Ok(None);
        }
        if let Phase::Prompt { next: None } = self.phase {
            self.sampler.check_vocabulary(backend.info().vocab_tokens)?;
            let next = self.restore(backend)?;
            self.phase = Phase::Prompt { next: Some(next) };
        }
        let turn = PROMPT_TURN_TOKENS.min(backend.info().batch_tokens) as usize;
        self.turn = self.cap_prefill_turn(turn);
        Ok(self.prompt_rest().map(|(_, rest)| rest.len()))
    }

    /// After `open_prompt_slot`: `(position, tokens, is_last)` of the next chunk.
    pub fn prompt_chunk(&self, allow_intermediate: bool) -> Option<(u32, &[i32], bool)> {
        let Phase::Prompt { next: Some(next) } = self.phase else {
            return None;
        };
        let turn = self.turn.max(1);
        let end = ((next / turn + 1) * turn).min(self.prompt.len());
        let last = end == self.prompt.len();
        (next < end && (last || allow_intermediate)).then(|| (next as u32, &self.prompt[next..end], last))
    }

    /// After `open_prompt`: the position and tokens of the last prompt chunk.
    pub fn prompt_rest(&self) -> Option<(u32, &[i32])> {
        self.prompt_chunk(false).map(|(pos, tokens, _)| (pos, tokens))
    }

    /// Accepts the result of a batched prompt chunk on `slot`: `Some(token)` for the
    /// final chunk, or `None` after an intermediate chunk.
    pub fn accept_prompt_chunk(
        &mut self,
        backend: &mut dyn SlotBackend,
        slot: usize,
        allow_intermediate: bool,
        token: Option<i32>,
    ) -> Result<Advance> {
        if self.check_cancelled() {
            return Ok(Advance::Finished);
        }
        let Some((pos, chunk, last)) = self.prompt_chunk(allow_intermediate) else {
            return Err(Error::Backend("batched prompt for a task that is not batching".into()));
        };
        if !self.token_only() {
            return Err(Error::Backend("batched prompt for a task that is not batching".into()));
        }
        let end = pos as usize + chunk.len();
        if !last {
            if token.is_some() {
                return Err(Error::Backend("unexpected token for intermediate prompt chunk".into()));
            }
            self.phase = Phase::Prompt { next: Some(end) };
            return Ok(Advance::Working);
        }
        let Some(first) = token else {
            return Err(Error::Backend("missing token for final prompt chunk".into()));
        };
        backend.finish_slot_prompt(slot, &self.prompt)?;
        self.ttft_ns = self.start.elapsed().as_nanos() as u64;
        self.decode_start = Some(Instant::now());
        self.phase = Phase::Generate;
        self.deliver(first)?;
        self.after_tokens()
    }

    /// Prepares one prompt chunk for `SlotBackend::prefill_chunks_sampled`.
    pub fn prepare_sampled_prompt_chunk(
        &mut self,
        slot: usize,
        allow_intermediate: bool,
        vocab_tokens: usize,
    ) -> Result<SampledPromptChunk<'_>> {
        let Some((position, chunk, last)) = self.prompt_chunk(allow_intermediate) else {
            return Err(Error::Backend(
                "sampled batched prompt for a task that is not batching".into(),
            ));
        };
        let start = position as usize;
        let end = start + chunk.len();
        self.pending_forced = None;

        if !last {
            return Ok(SampledPromptChunk {
                slot,
                position,
                tokens: &self.prompt[start..end],
                sample: None,
            });
        }

        if self.token_only() {
            return Ok(SampledPromptChunk {
                slot,
                position,
                tokens: &self.prompt[start..end],
                sample: Some(RowSample::Greedy),
            });
        }

        if let Some(forced) = self.forced_next()? {
            self.pending_forced = Some(forced);
            return Ok(SampledPromptChunk {
                slot,
                position,
                tokens: &self.prompt[start..end],
                sample: Some(RowSample::Greedy),
            });
        }

        let sample = match &mut self.constraint {
            None => match self.sampler.next_device_params() {
                Some(params) => RowSample::Device { params, mask: None },
                None => RowSample::HostLogits,
            },
            Some(constraint) => match constraint.next_mask_words(vocab_tokens)? {
                Some(mask) => match self.sampler.next_device_params() {
                    Some(params) => RowSample::Device { params, mask: Some(mask) },
                    None => RowSample::HostLogits,
                },
                None => RowSample::HostLogits,
            },
        };
        Ok(SampledPromptChunk {
            slot,
            position,
            tokens: &self.prompt[start..end],
            sample: Some(sample),
        })
    }

    /// Accepts one output from `SlotBackend::prefill_chunks_sampled`.
    pub fn accept_sampled_prompt_chunk(
        &mut self,
        backend: &mut dyn SlotBackend,
        slot: usize,
        allow_intermediate: bool,
        output: Option<BatchOutput>,
    ) -> Result<Advance> {
        let Some((pos, chunk, last)) = self.prompt_chunk(allow_intermediate) else {
            return Err(Error::Backend(
                "sampled batched prompt for a task that is not batching".into(),
            ));
        };
        let end = pos as usize + chunk.len();
        if !last {
            if output.is_some() {
                return Err(Error::Backend("unexpected output for intermediate prompt chunk".into()));
            }
            self.phase = Phase::Prompt { next: Some(end) };
            return Ok(Advance::Working);
        }
        let Some(output) = output else {
            return Err(Error::Backend("missing output for final prompt chunk".into()));
        };
        backend.finish_slot_prompt(slot, &self.prompt)?;
        let first = if let Some(forced) = self.pending_forced.take() {
            // `forced_next()` already accepted `forced` into `self.constraint`.
            self.sampler.accept(forced);
            forced
        } else {
            match output {
                BatchOutput::Token(token) => {
                    if let Some(constraint) = &mut self.constraint {
                        constraint.accept_token(token)?;
                    }
                    if !self.token_only() {
                        self.sampler.accept(token);
                    }
                    token
                }
                BatchOutput::Logits(logits) => self.draw_from_logits(&logits)?,
            }
        };
        self.ttft_ns = self.start.elapsed().as_nanos() as u64;
        self.decode_start = Some(Instant::now());
        self.phase = Phase::Generate;
        self.deliver(first)?;
        self.after_tokens()
    }

    /// Takes the first token a batched prompt step computed for `open_prompt`'s
    /// chunk; the slot must be selected.
    pub fn accept_prompt_batched(
        &mut self,
        backend: &mut dyn SlotBackend,
        token: i32,
    ) -> Result<Advance> {
        if self.check_cancelled() {
            return Ok(Advance::Finished);
        }
        if !matches!(self.phase, Phase::Prompt { next: Some(_) }) || !self.token_only() {
            return Err(Error::Backend("batched prompt for a task that is not batching".into()));
        }
        backend.store_prefix(&self.prompt)?;
        self.ttft_ns = self.start.elapsed().as_nanos() as u64;
        self.decode_start = Some(Instant::now());
        self.phase = Phase::Generate;
        self.deliver(token)?;
        self.after_tokens()
    }

    /// One turn on the slot already selected. `alone` allows a short burst.
    pub fn advance(&mut self, backend: &mut dyn SlotBackend, alone: bool) -> Result<Advance> {
        if self.check_cancelled() {
            return Ok(Advance::Finished);
        }
        match self.phase {
            Phase::Prompt { next } => self.prompt_turn(backend, next),
            Phase::Generate => self.generate_turn(backend, alone),
            Phase::Done => Ok(Advance::Finished),
        }
    }

    pub fn into_reply(self) -> Result<SlotReply> {
        let cancelled_by_flag = self.cancelled_by_flag || self.cancel_flag.is_cancelled();
        let stats = (!self.cancelled && !cancelled_by_flag).then(|| RunStats {
            cached_tokens: self.cached,
            ttft_ns: self.ttft_ns,
            tokens_per_second: if self.decode_ns == 0 {
                0.0
            } else {
                (self.generated.saturating_sub(1)) as f64 * 1e9 / self.decode_ns as f64
            },
        });
        let mut reply = self.output.finish(stats)?;
        if cancelled_by_flag {
            match &mut reply {
                SlotReply::Text(completion) => {
                    completion.finish_reason = FinishReason::Cancelled;
                    completion.stop_sequence = None;
                }
                SlotReply::Tools(tool_completion) => {
                    tool_completion.completion.finish_reason = FinishReason::Cancelled;
                    tool_completion.completion.stop_sequence = None;
                }
            }
        }
        Ok(reply)
    }

    /// Plain greedy without penalties, logit bias, or a constraint needs no host logits.
    fn token_only(&self) -> bool {
        !self.sampler.needs_host_logits() && self.constraint.is_none()
    }

    fn prompt_turn(
        &mut self,
        backend: &mut dyn SlotBackend,
        next: Option<usize>,
    ) -> Result<Advance> {
        if self.check_cancelled() {
            return Ok(Advance::Finished);
        }
        if self.multimodal.is_some() {
            return self.prompt_turn_multimodal(backend);
        }
        let next = match next {
            Some(next) => next,
            None => {
                self.sampler.check_vocabulary(backend.info().vocab_tokens)?;
                self.restore(backend)?
            }
        };
        if self.check_cancelled() {
            return Ok(Advance::Finished);
        }
        let turn = if backend.prompt_chunk_invariant_slots() {
            2048usize.min(backend.info().batch_tokens as usize)
        } else {
            PROMPT_TURN_TOKENS.min(backend.info().batch_tokens) as usize
        };
        let turn = self.cap_prefill_turn(turn);
        // Blocks aligned to position 0, so a restored prefix evaluates the same blocks.
        let end = ((next / turn + 1) * turn).min(self.prompt.len());
        let last = end == self.prompt.len();
        let forced_first = if last && !self.token_only() {
            self.forced_next()?
        } else {
            None
        };
        if last && !self.token_only() && forced_first.is_none() {
            backend.evaluate(&self.prompt[next..end], next as u32)?;
        } else {
            backend.evaluate_for_sampling(&self.prompt[next..end], next as u32)?;
        }
        if self.check_cancelled() {
            return Ok(Advance::Finished);
        }
        if !last {
            self.phase = Phase::Prompt { next: Some(end) };
            return Ok(Advance::Working);
        }
        backend.store_prefix(&self.prompt)?;
        let first = if self.token_only() {
            backend.sample_greedy()?
        } else if let Some(token) = forced_first {
            self.sampler.accept(token);
            token
        } else {
            self.draw(backend)?
        };
        self.ttft_ns = self.start.elapsed().as_nanos() as u64;
        self.decode_start = Some(Instant::now());
        self.phase = Phase::Generate;
        self.deliver(first)?;
        self.after_tokens()
    }

    fn prompt_turn_multimodal(&mut self, backend: &mut dyn SlotBackend) -> Result<Advance> {
        if self.check_cancelled() {
            return Ok(Advance::Finished);
        }
        self.sampler.check_vocabulary(backend.info().vocab_tokens)?;
        let chunks = self.multimodal.take().unwrap_or_default();
        let chunk_size =
            self.cap_prefill_turn(PROMPT_TURN_TOKENS.min(backend.info().batch_tokens) as usize);
        let emb_dim = backend.embedding_dim().unwrap_or(0);
        for chunk in &chunks {
            if let crate::vision::PromptChunk::Embeddings {
                data,
                count,
                grid_w,
                grid_h,
                deepstack,
            } = chunk
            {
                let dim = backend.embedding_dim().ok_or_else(|| {
                    Error::Invalid(
                        "active backend does not support multimodal embedding inputs".into(),
                    )
                })?;
                if *count == 0 || data.len() != (*count) * dim {
                    return Err(Error::Invalid(format!(
                        "multimodal embedding size mismatch: expected {}x{dim}, got {} floats",
                        count,
                        data.len()
                    )));
                }
                if !((*grid_w == 0 && *grid_h == 0)
                    || grid_w.checked_mul(*grid_h) == Some(*count))
                {
                    return Err(Error::Invalid(format!(
                        "multimodal embedding grid mismatch: {}x{} does not match {count} tokens",
                        grid_w, grid_h
                    )));
                }
                if !deepstack.iter().all(|ds| ds.len() == (*count) * dim) {
                    return Err(Error::Invalid(format!(
                        "multimodal deepstack size mismatch: expected {}x{dim} floats per layer",
                        count
                    )));
                }
            }
        }
        let forced_first = if !self.token_only() {
            self.forced_next()?
        } else {
            None
        };
        let host_logits = !self.token_only() && forced_first.is_none();
        let non_empty: Vec<_> = chunks.iter().filter(|c| c.token_count() > 0).collect();

        let mut leading_seg_count = 0usize;
        let mut leading_tokens: Vec<i32> = Vec::new();
        for segment in &non_empty {
            match segment {
                crate::vision::PromptChunk::Tokens(tokens) => {
                    leading_tokens.extend_from_slice(tokens);
                    leading_seg_count += 1;
                }
                crate::vision::PromptChunk::Embeddings { .. } => break,
            }
        }
        let remaining_segments = &non_empty[leading_seg_count..];

        backend.reset()?;
        let mut position = 0usize;
        if !leading_tokens.is_empty() {
            let restored = backend.restore_prefix(&leading_tokens)?;
            if restored > leading_tokens.len() {
                return Err(Error::Backend(
                    "prefix restoration exceeds prompt length".into(),
                ));
            }
            self.cached = restored;
            position = restored;
            let uncached = &leading_tokens[restored..];
            if !uncached.is_empty() {
                let is_last_overall = remaining_segments.is_empty();
                let n_sub = uncached.len().div_ceil(chunk_size);
                for (sub_idx, sub) in uncached.chunks(chunk_size).enumerate() {
                    if self.check_cancelled() {
                        return Ok(Advance::Finished);
                    }
                    let is_last = is_last_overall && sub_idx + 1 == n_sub;
                    if host_logits && is_last {
                        backend.evaluate(sub, position as u32)?;
                    } else {
                        backend.evaluate_for_sampling(sub, position as u32)?;
                    }
                    position += sub.len();
                }
            }
            if self.check_cancelled() {
                return Ok(Advance::Finished);
            }
            backend.store_prefix(&leading_tokens)?;
        }

        for (seg_idx, segment) in remaining_segments.iter().enumerate() {
            let is_last_seg = seg_idx + 1 == remaining_segments.len();
            match segment {
                crate::vision::PromptChunk::Tokens(tokens) => {
                    let n_sub = tokens.len().div_ceil(chunk_size);
                    for (sub_idx, sub) in tokens.chunks(chunk_size).enumerate() {
                        if self.check_cancelled() {
                            return Ok(Advance::Finished);
                        }
                        let is_last = is_last_seg && sub_idx + 1 == n_sub;
                        if host_logits && is_last {
                            backend.evaluate(sub, position as u32)?;
                        } else {
                            backend.evaluate_for_sampling(sub, position as u32)?;
                        }
                        position += sub.len();
                    }
                }
                crate::vision::PromptChunk::Embeddings { data, count, .. } => {
                    let n_sub = (*count).div_ceil(chunk_size);
                    for sub_idx in 0..n_sub {
                        if self.check_cancelled() {
                            return Ok(Advance::Finished);
                        }
                        let tok_start = sub_idx * chunk_size;
                        let tok_end = (tok_start + chunk_size).min(*count);
                        let sub = &data[tok_start * emb_dim..tok_end * emb_dim];
                        let is_last = is_last_seg && sub_idx + 1 == n_sub;
                        if host_logits && is_last {
                            backend.evaluate_embeddings(sub, position as u32)?;
                        } else {
                            backend.evaluate_embeddings_for_sampling(sub, position as u32)?;
                        }
                        position += tok_end - tok_start;
                    }
                }
            }
        }
        if self.check_cancelled() {
            return Ok(Advance::Finished);
        }
        let first = if self.token_only() {
            backend.sample_greedy()?
        } else if let Some(token) = forced_first {
            self.sampler.accept(token);
            token
        } else {
            self.draw(backend)?
        };
        self.ttft_ns = self.start.elapsed().as_nanos() as u64;
        self.decode_start = Some(Instant::now());
        self.phase = Phase::Generate;
        self.deliver(first)?;
        self.after_tokens()
    }

    fn restore(&mut self, backend: &mut dyn SlotBackend) -> Result<usize> {
        backend.reset()?;
        let restored = backend.restore_prefix(&self.prompt)?;
        if restored > self.prompt.len() {
            return Err(Error::Backend("prefix restoration exceeds prompt length".into()));
        }
        self.cached = restored;
        Ok(restored)
    }

    fn generate_turn(&mut self, backend: &mut dyn SlotBackend, alone: bool) -> Result<Advance> {
        if self.check_cancelled() {
            return Ok(Advance::Finished);
        }
        let position = (self.prompt_len + self.generated - 1) as u32;
        if self.token_only() {
            backend.evaluate_for_sampling(&[self.last], position)?;
            self.sample_burst(backend, alone)?;
            return self.after_tokens();
        }
        let batch_cap = MAX_FF_BATCH.min(backend.info().batch_tokens as usize).max(1);
        let mut pending = Vec::with_capacity(batch_cap + 1);
        pending.push(self.last);
        while !self.cancelled
            && !self.cancel_flag.is_cancelled()
            && self.generated < self.budget
            && !self.eog.contains(&self.last)
            && pending.len() <= batch_cap
        {
            let Some(token) = self.forced_next()? else {
                break;
            };
            self.sampler.accept(token);
            self.deliver(token)?;
            pending.push(token);
        }
        if self.check_cancelled() {
            return Ok(Advance::Finished);
        }
        if self.cancelled || self.generated >= self.budget || self.eog.contains(&self.last) {
            return self.after_tokens();
        }
        if pending.len() > batch_cap {
            backend.evaluate_for_sampling(&pending[..batch_cap], position)?;
            return self.after_tokens();
        }
        backend.evaluate(&pending, position)?;
        if self.check_cancelled() {
            return Ok(Advance::Finished);
        }
        let token = self.draw(backend)?;
        self.deliver(token)?;
        self.after_tokens()
    }

    fn forced_next(&mut self) -> Result<Option<i32>> {
        match &mut self.constraint {
            Some(constraint) => constraint.forced_next(),
            None => Ok(None),
        }
    }

    fn sample_burst(&mut self, backend: &mut dyn SlotBackend, alone: bool) -> Result<()> {
        let remaining = self.budget - self.generated;
        let maximum = if alone { remaining.min(SOLO_BURST_TOKENS as usize) } else { 1 };
        let vocabulary = backend.info().vocab_tokens;
        let (output, generated, last, cancel_flag) = (
            &mut self.output,
            &mut self.generated,
            &mut self.last,
            &self.cancel_flag,
        );
        let result = backend.sample_tokens_streaming(
            maximum,
            GenerationMode::UntilEog,
            &mut |token| {
                if cancel_flag.is_cancelled() {
                    return Err(Error::Cancelled);
                }
                *generated += 1;
                *last = token;
                output.token(token)
            },
        );
        match result {
            Ok(sampled)
                if sampled.is_empty()
                    || sampled.len() > maximum
                    || sampled.iter().any(|&t| t < 0 || t as u32 >= vocabulary) =>
            {
                Err(Error::Backend("invalid sampled token batch".into()))
            }
            Ok(_) => Ok(()),
            Err(Error::Cancelled) => {
                self.cancelled = true;
                if self.cancel_flag.is_cancelled() {
                    self.cancelled_by_flag = true;
                }
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    fn draw(&mut self, backend: &dyn SlotBackend) -> Result<i32> {
        let logits = backend.logits()?;
        if logits.len() != backend.info().vocab_tokens as usize {
            return Err(Error::Backend("logits do not cover the vocabulary".into()));
        }
        self.draw_from_logits(logits)
    }

    fn draw_from_logits(&mut self, logits: &[f32]) -> Result<i32> {
        let sampler = &mut self.sampler;
        let token = match &mut self.constraint {
            None => sampler.sample(logits)?,
            Some(constraint) => constraint.sample(logits, &mut |masked| sampler.sample(masked))?,
        };
        sampler.accept(token);
        Ok(token)
    }

    fn deliver(&mut self, token: i32) -> Result<()> {
        self.generated += 1;
        self.last = token;
        match self.output.token(token) {
            Err(Error::Cancelled) => {
                self.cancelled = true;
                Ok(())
            }
            other => other,
        }
    }

    fn after_tokens(&mut self) -> Result<Advance> {
        if !self.cancelled
            && self.generated < self.budget
            && !self.eog.contains(&self.last)
        {
            return Ok(Advance::Working);
        }
        if !self.cancelled {
            self.output.drain()?;
        }
        if self.generated > 1 {
            self.decode_ns = self
                .decode_start
                .map_or(0, |start| start.elapsed().as_nanos() as u64);
        }
        self.phase = Phase::Done;
        Ok(Advance::Finished)
    }
}

#[cfg(test)]
mod tests;
