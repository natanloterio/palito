//! Gives each active slot one turn at a time on the device.

use super::{
    Advance, BatchOutput, BatchRow, OverlapStep, PromptChunk, PromptRow, RowSample,
    SampledBatchRow, SampledPromptChunk, SlotBackend, SlotCandidate, pick_slot,
};
use crate::{Error, Result};

/// A request occupying a slot.
pub trait SlotTask {
    fn prompt(&self) -> &[i32];
    /// The client is gone: the slot can be freed without more device work.
    fn abandoned(&self) -> bool;
    fn advance(&mut self, backend: &mut dyn SlotBackend, alone: bool) -> Result<Advance>;
    /// Delivers the reply to the client.
    fn complete(self);
    fn fail(self, error: String);
    /// The token and position a batched decode step would evaluate for this task.
    fn batch_token(&self) -> Option<(i32, u32)> {
        None
    }
    /// Takes the token a batched step computed for `batch_token`.
    fn accept_batched(&mut self, _token: i32) -> Result<Advance> {
        Err(Error::Backend("task cannot take batched tokens".into()))
    }
    /// Whether this task can join a sampled/constrained batched decode step.
    fn can_batch_sampled(&self) -> bool {
        self.batch_token().is_some()
    }
    /// Prepares one row for `SlotBackend::decode_batch_sampled`.
    fn prepare_sampled_row(
        &mut self,
        slot: usize,
        _vocab_tokens: usize,
    ) -> Result<SampledBatchRow<'_>> {
        let Some((token, position)) = self.batch_token() else {
            return Err(Error::Backend("task cannot take sampled batched tokens".into()));
        };
        Ok(SampledBatchRow {
            slot,
            token,
            position,
            sample: RowSample::Greedy,
        })
    }
    /// Accepts the result of `SlotBackend::decode_batch_sampled` for this task.
    fn accept_sampled_batch(&mut self, output: BatchOutput) -> Result<Advance> {
        match output {
            BatchOutput::Token(token) => self.accept_batched(token),
            BatchOutput::Logits(_) => {
                Err(Error::Backend("task cannot take sampled batched logits".into()))
            }
        }
    }
    /// Whether this task is generating without a `LogitConstraint` or `HostLogits`
    /// dependency, so GPU step `t+1` can be launched before CPU inspects step `t`'s token.
    fn can_overlap_decode(&self) -> bool {
        self.batch_token().is_some()
    }
    /// Current `(last_token, position)` when `can_overlap_decode()` is true.
    fn overlap_token(&self) -> Option<(i32, u32)> {
        self.batch_token()
    }
    /// Prepares an unconstrained greedy or device-sampled row at `position` for
    /// `SlotBackend::launch_decode_batch_overlap`.
    fn prepare_overlap_row(&mut self, slot: usize, position: u32) -> Result<SampledBatchRow<'_>> {
        let Some((token, _)) = self.batch_token() else {
            return Err(Error::Backend("task cannot overlap batched decode".into()));
        };
        Ok(SampledBatchRow {
            slot,
            token,
            position,
            sample: RowSample::Greedy,
        })
    }
    /// Whether the task's prompt chunk may join a batched prompt step.
    fn wants_prompt_batch(&self) -> bool {
        false
    }
    /// Whether this prompt task is plain greedy and unconstrained (eligible for the
    /// all-greedy `prefill_chunks` / `prefill_batch` fast path).
    fn prompt_batch_is_greedy(&self) -> bool {
        self.wants_prompt_batch()
    }
    /// On its selected slot: prepares the prompt (prefix cache) and returns the
    /// length of its last chunk, when that is what remains.
    fn open_prompt(&mut self, _backend: &mut dyn SlotBackend) -> Result<Option<usize>> {
        Ok(None)
    }
    /// After `open_prompt`: the position and tokens of the last prompt chunk.
    fn prompt_rest(&self) -> Option<(u32, &[i32])> {
        None
    }
    /// On its selected slot: takes the first token a batched prompt step computed.
    fn accept_prompt_batched(
        &mut self,
        _backend: &mut dyn SlotBackend,
        _token: i32,
    ) -> Result<Advance> {
        Err(Error::Backend("task cannot take batched prompts".into()))
    }
    /// Prepares `slot`'s prompt (without forcing unnecessary slot switches) and returns
    /// the length of the next batchable chunk.
    fn open_prompt_slot(
        &mut self,
        backend: &mut dyn SlotBackend,
        slot: usize,
        _allow_intermediate: bool,
    ) -> Result<Option<usize>> {
        backend.select_slot(slot)?;
        self.open_prompt(backend)
    }
    /// After `open_prompt_slot`: `(position, tokens, is_last)` of the next chunk.
    fn prompt_chunk(&self, _allow_intermediate: bool) -> Option<(u32, &[i32], bool)> {
        self.prompt_rest().map(|(pos, tokens)| (pos, tokens, true))
    }
    /// Accepts the result of a batched prompt chunk on `slot`.
    fn accept_prompt_chunk(
        &mut self,
        backend: &mut dyn SlotBackend,
        slot: usize,
        _allow_intermediate: bool,
        token: Option<i32>,
    ) -> Result<Advance> {
        let token = token.ok_or_else(|| Error::Backend("missing batched prompt token".into()))?;
        backend.select_slot(slot)?;
        self.accept_prompt_batched(backend, token)
    }
    /// Prepares one prompt chunk for `SlotBackend::prefill_chunks_sampled`.
    fn prepare_sampled_prompt_chunk(
        &mut self,
        slot: usize,
        allow_intermediate: bool,
        _vocab_tokens: usize,
    ) -> Result<SampledPromptChunk<'_>> {
        let Some((position, tokens, last)) = self.prompt_chunk(allow_intermediate) else {
            return Err(Error::Backend("task cannot take sampled batched prompts".into()));
        };
        Ok(SampledPromptChunk {
            slot,
            position,
            tokens,
            sample: last.then_some(RowSample::Greedy),
        })
    }
    /// Accepts the result of `SlotBackend::prefill_chunks_sampled` for `slot`.
    fn accept_sampled_prompt_chunk(
        &mut self,
        backend: &mut dyn SlotBackend,
        slot: usize,
        allow_intermediate: bool,
        output: Option<BatchOutput>,
    ) -> Result<Advance> {
        let token = match output {
            None => None,
            Some(BatchOutput::Token(tok)) => Some(tok),
            Some(BatchOutput::Logits(_)) => {
                return Err(Error::Backend("task cannot take sampled batched prompt logits".into()));
            }
        };
        self.accept_prompt_chunk(backend, slot, allow_intermediate, token)
    }
    /// Remaining embedding inputs when this task is an embedding request.
    fn embed_inputs(&self) -> Option<&[Vec<i32>]> {
        None
    }
    /// Accepts vectors computed by `embed_batch` for `embed_inputs`.
    fn accept_embedded(&mut self, _vectors: Vec<Vec<f32>>) -> Result<Advance> {
        Err(Error::Backend("task cannot take batched embeddings".into()))
    }
    /// Returns true while the task's output channel is full and cannot accept
    /// more items without blocking. Tasks with a buffered item from a failed
    /// `try_send` may attempt a non-blocking flush here; returning `false`
    /// allows the scheduler to resume the slot.
    fn poll_backpressure(&mut self) -> bool {
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotState {
    Empty,
    Active,
    PausedBackpressure,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Round {
    /// No slot is active.
    Idle,
    Ran,
    /// The device stopped responding; the remaining tasks are still in their slots.
    DeviceLost,
}

enum OverlapRoundResult {
    Continued,
    Drained(Vec<bool>),
    DeviceLost,
}

struct PendingOverlap {
    rows: Vec<(usize, u32)>,
    step: OverlapStep,
}

/// Maximum decode batch size supported by the 2-slot overlap ring buffer (`slot_batch::MAX_ROWS`).
/// Larger tiled decode batches (`17..=64` rows) run synchronously via tiled `decode_batch*`.
const MAX_OVERLAP_BATCH_ROWS: usize = 16;

/// Default maximum prefill tokens evaluated per scheduler round while at least one
/// slot is actively decoding (`PALITO_PREFILL_INTERLEAVE_BUDGET`; `0` disables capping).
pub const DEFAULT_PREFILL_INTERLEAVE_BUDGET: usize = 4096;

pub struct Scheduler<T: SlotTask> {
    tasks: Vec<Option<T>>,
    states: Vec<SlotState>,
    last_used: Vec<u64>,
    clock: u64,
    overlap: Option<PendingOverlap>,
    overlap_allowed: bool,
    prefill_interleave_budget: usize,
    max_active_decode: Option<usize>,
}

fn overlap_env_enabled() -> bool {
    !std::env::var("PALITO_NO_OVERLAP_SCHED").is_ok_and(|v| !v.is_empty() && v != "0")
}

fn prefill_interleave_budget_env() -> usize {
    match std::env::var("PALITO_PREFILL_INTERLEAVE_BUDGET") {
        Ok(val) => val
            .trim()
            .parse::<usize>()
            .unwrap_or(DEFAULT_PREFILL_INTERLEAVE_BUDGET),
        Err(_) => DEFAULT_PREFILL_INTERLEAVE_BUDGET,
    }
}

impl<T: SlotTask> Scheduler<T> {
    pub fn new(slots: usize) -> Self {
        Self::with_overlap(slots, overlap_env_enabled())
    }

    pub fn with_overlap(slots: usize, overlap_allowed: bool) -> Self {
        Self {
            tasks: (0..slots).map(|_| None).collect(),
            states: vec![SlotState::Empty; slots],
            last_used: vec![0; slots],
            clock: 0,
            overlap: None,
            overlap_allowed,
            prefill_interleave_budget: prefill_interleave_budget_env(),
            max_active_decode: None,
        }
    }

    pub fn slot_state(&self, slot: usize) -> Option<SlotState> {
        self.states.get(slot).copied()
    }

    /// Sets the maximum prefill tokens evaluated per round while decode slots are active
    /// (`0` disables capping).
    pub fn with_prefill_interleave_budget(mut self, budget: usize) -> Self {
        self.prefill_interleave_budget = budget;
        self
    }

    /// Caps concurrently active decode slots (`None` or `Some(0)` means unlimited).
    pub fn with_max_active_decode(mut self, max_active: Option<usize>) -> Self {
        self.max_active_decode = max_active.filter(|&n| n > 0);
        self
    }

    /// Effective upper bound on concurrently active slots.
    pub fn max_active_slots(&self) -> usize {
        self.max_active_decode
            .map_or(self.tasks.len(), |cap| cap.min(self.tasks.len()))
    }

    /// Number of currently occupied slots.
    pub fn active_count(&self) -> usize {
        self.tasks.iter().filter(|t| t.is_some()).count()
    }

    pub fn has_free_slot(&self) -> bool {
        self.active_count() < self.max_active_slots()
    }

    pub fn is_idle(&self) -> bool {
        self.tasks.iter().all(Option::is_none)
    }

    /// Puts `task` in the free slot that restores most of its prompt.
    pub fn admit(&mut self, backend: &dyn SlotBackend, task: T) {
        if !self.has_free_slot() {
            task.fail("no free slot".into());
            return;
        }
        let free: Vec<SlotCandidate> = (0..self.tasks.len())
            .filter(|&slot| self.tasks[slot].is_none())
            .map(|slot| SlotCandidate {
                slot,
                restorable: backend.restorable(slot, task.prompt()),
                allocated: backend.slot_allocated(slot),
                last_used: self.last_used[slot],
            })
            .collect();
        match pick_slot(&free) {
            Some(slot) => {
                self.touch(slot);
                self.tasks[slot] = Some(task);
                self.states[slot] = SlotState::Active;
            }
            None => task.fail("no free slot".into()),
        }
    }

    /// One turn for each active slot, in slot order. Slots that are generating
    /// greedily share their turn: one batched decode step when the backend can.
    pub fn round(&mut self, backend: &mut dyn SlotBackend) -> Round {
        if self.is_idle() && self.overlap.is_none() {
            return Round::Idle;
        }
        self.refresh_backpressure();
        let overlap_done = if let Some(pending) = self.overlap.take() {
            match self.step_pending_overlap(backend, pending) {
                OverlapRoundResult::Continued => return Round::Ran,
                OverlapRoundResult::Drained(done) => done,
                OverlapRoundResult::DeviceLost => return Round::DeviceLost,
            }
        } else {
            vec![false; self.tasks.len()]
        };
        if self.is_idle() {
            return Round::Ran;
        }
        let Some(embedded) = self.embed_batch_turn(backend, &overlap_done) else {
            return Round::DeviceLost;
        };
        let Some(batched) = self.batch_turn(backend, &overlap_done) else {
            return Round::DeviceLost;
        };
        let has_active_decode = self.has_active_decode(&overlap_done, &batched);
        let Some(prompted) = self.prompt_batch_turn(backend, &overlap_done, has_active_decode)
        else {
            return Round::DeviceLost;
        };
        for slot in 0..self.tasks.len() {
            if !overlap_done[slot]
                && !embedded[slot]
                && !batched[slot]
                && !prompted[slot]
                && !self.turn(backend, slot)
            {
                return Round::DeviceLost;
            }
        }
        Round::Ran
    }

    /// Polls every occupied slot's backpressure state without blocking, allowing
    /// paused slots to resume once their bounded channel drains.
    fn refresh_backpressure(&mut self) {
        for slot in 0..self.tasks.len() {
            let Some(task) = self.tasks[slot].as_mut() else {
                self.states[slot] = SlotState::Empty;
                continue;
            };
            if task.abandoned() {
                continue;
            }
            if task.poll_backpressure() {
                self.states[slot] = SlotState::PausedBackpressure;
            } else {
                self.states[slot] = SlotState::Active;
            }
        }
    }

    fn all_active_in_slots(&self, slots: &[usize]) -> bool {
        let active = self.tasks.iter().filter(|t| t.is_some()).count();
        active == slots.len() && slots.iter().all(|&s| self.tasks[s].is_some())
    }

    fn has_active_decode(&self, overlap_done: &[bool], batched: &[bool]) -> bool {
        if overlap_done.iter().any(|&d| d) || batched.iter().any(|&d| d) {
            return true;
        }
        self.tasks.iter().enumerate().any(|(slot, t)| {
            self.states[slot] != SlotState::PausedBackpressure
                && t.as_ref().is_some_and(|t| {
                    !t.abandoned() && (t.can_batch_sampled() || t.batch_token().is_some())
                })
        })
    }

    fn deliver_overlap_token(
        &mut self,
        backend: &mut dyn SlotBackend,
        slot: usize,
        token: i32,
    ) -> Result<bool> {
        let mut task = self.tasks[slot].take().expect("overlap slot has a task");
        let accepted = if task.batch_token().is_some() {
            task.accept_batched(token)
        } else {
            task.accept_sampled_batch(BatchOutput::Token(token))
        };
        match accepted {
            Ok(Advance::Working) => {
                self.tasks[slot] = Some(task);
                self.states[slot] = SlotState::Active;
                Ok(true)
            }
            Ok(Advance::PausedBackpressure) => {
                self.tasks[slot] = Some(task);
                self.states[slot] = SlotState::PausedBackpressure;
                Ok(true)
            }
            Ok(Advance::Finished) => {
                self.states[slot] = SlotState::Empty;
                self.touch(slot);
                task.complete();
                Ok(true)
            }
            Err(error) => {
                self.tasks[slot] = Some(task);
                if !self.drop_task(backend, slot, &error.to_string()) {
                    return Ok(false);
                }
                Ok(true)
            }
        }
    }

    /// Collects an in-flight speculative step and discards/rolls back every row.
    /// Used when all rows finished on the preceding step or an error occurred.
    fn discard_pending_overlap(
        &mut self,
        backend: &mut dyn SlotBackend,
        pending: PendingOverlap,
    ) -> bool {
        let _ = backend.collect_decode_batch_overlap(pending.step);
        for (slot, _) in pending.rows {
            if backend.rollback_slot_position(slot, 1).is_err() {
                return false;
            }
        }
        backend.device_alive().is_ok()
    }

    fn step_pending_overlap(
        &mut self,
        backend: &mut dyn SlotBackend,
        pending: PendingOverlap,
    ) -> OverlapRoundResult {
        let context = backend.info().context_tokens as usize;
        let pending_slots: Vec<usize> = pending.rows.iter().map(|&(s, _)| s).collect();
        let can_continue = self.overlap_allowed
            && backend.supports_overlap_decode()
            && pending.rows.len() <= MAX_OVERLAP_BATCH_ROWS
            && self.all_active_in_slots(&pending_slots)
            && pending.rows.iter().all(|&(slot, pos)| {
                (pos as usize) + 2 <= context
                    && self.states[slot] != SlotState::PausedBackpressure
                    && self.tasks[slot]
                        .as_ref()
                        .is_some_and(|t| !t.abandoned() && t.can_overlap_decode())
            });

        if can_continue {
            // Launch GPU step t+2 BEFORE waiting on step t+1's DtoH copy.
            let mut next_meta = Vec::with_capacity(pending.rows.len());
            let mut prep_err: Option<(usize, String)> = None;
            let mut batch_tasks: Vec<(usize, u32, T)> = pending
                .rows
                .iter()
                .map(|&(slot, pos)| {
                    (
                        slot,
                        pos + 1,
                        self.tasks[slot].take().expect("pending slot has a task"),
                    )
                })
                .collect();
            let launch_res = {
                let mut rows = Vec::with_capacity(batch_tasks.len());
                for (slot, next_pos, task) in &mut batch_tasks {
                    match task.prepare_overlap_row(*slot, *next_pos) {
                        Ok(row) => {
                            next_meta.push((*slot, *next_pos));
                            rows.push(row);
                        }
                        Err(err) => {
                            prep_err = Some((*slot, err.to_string()));
                            break;
                        }
                    }
                }
                if prep_err.is_some() {
                    Err(Error::Backend("overlap prep failed".into()))
                } else {
                    backend.launch_decode_batch_overlap(&rows, Some(pending.step.ring))
                }
            };
            for (slot, _, task) in batch_tasks {
                self.tasks[slot] = Some(task);
            }

            if let Ok(next_step) = launch_res {
                let next_pending = PendingOverlap { rows: next_meta, step: next_step };
                let tokens = match backend.collect_decode_batch_overlap(pending.step) {
                    Ok(tokens) if tokens.len() == pending.rows.len() => tokens,
                    result => {
                        let error = match result {
                            Err(err) => err.to_string(),
                            Ok(_) => "overlapped decode returned the wrong number of tokens".into(),
                        };
                        let _ = self.discard_pending_overlap(backend, next_pending);
                        for &(slot, _) in &pending.rows {
                            if !self.drop_task(backend, slot, &error) {
                                return OverlapRoundResult::DeviceLost;
                            }
                        }
                        return if backend.device_alive().is_ok() {
                            OverlapRoundResult::Continued
                        } else {
                            OverlapRoundResult::DeviceLost
                        };
                    }
                };
                for ((slot, _), token) in pending.rows.into_iter().zip(tokens) {
                    match self.deliver_overlap_token(backend, slot, token) {
                        Ok(true) => {}
                        _ => {
                            let _ = self.discard_pending_overlap(backend, next_pending);
                            return OverlapRoundResult::DeviceLost;
                        }
                    }
                }
                if self.is_idle() {
                    if !self.discard_pending_overlap(backend, next_pending) {
                        return OverlapRoundResult::DeviceLost;
                    }
                } else {
                    self.overlap = Some(next_pending);
                }
                return OverlapRoundResult::Continued;
            }
            // Fall through to drain `pending` if launching step t+2 failed.
            if let Some((slot, msg)) = prep_err {
                let _ = self.discard_pending_overlap(backend, pending);
                if !self.drop_task(backend, slot, &msg) || backend.device_alive().is_err() {
                    return OverlapRoundResult::DeviceLost;
                }
                return OverlapRoundResult::Drained(vec![false; self.tasks.len()]);
            }
        }

        // Drain path: collect step t+1, deliver to still-active rows, discard & rollback finished/abandoned rows.
        let mut done = vec![false; self.tasks.len()];
        let tokens = match backend.collect_decode_batch_overlap(pending.step) {
            Ok(tokens) if tokens.len() == pending.rows.len() => tokens,
            result => {
                let error = match result {
                    Err(err) => err.to_string(),
                    Ok(_) => "overlapped decode returned the wrong number of tokens".into(),
                };
                for &(slot, _) in &pending.rows {
                    done[slot] = true;
                    if self.tasks[slot].is_some() {
                        if !self.drop_task(backend, slot, &error) {
                            return OverlapRoundResult::DeviceLost;
                        }
                    } else if backend.abandon_slot(slot).is_err() {
                        return OverlapRoundResult::DeviceLost;
                    }
                }
                return if backend.device_alive().is_ok() {
                    OverlapRoundResult::Drained(done)
                } else {
                    OverlapRoundResult::DeviceLost
                };
            }
        };

        for ((slot, _), token) in pending.rows.into_iter().zip(tokens) {
            let keep = self.states[slot] != SlotState::PausedBackpressure
                && self.tasks[slot]
                    .as_ref()
                    .is_some_and(|t| !t.abandoned() && t.can_overlap_decode());
            if !keep {
                // Speculative token discarded: roll back the 1 extra KV step so slot position stays exact.
                if let Some(task) = self.tasks[slot].as_ref()
                    && task.abandoned()
                {
                    self.tasks[slot] = None;
                    self.states[slot] = SlotState::Empty;
                    self.touch(slot);
                }
                if backend.rollback_slot_position(slot, 1).is_err() {
                    return OverlapRoundResult::DeviceLost;
                }
                continue;
            }
            done[slot] = true;
            match self.deliver_overlap_token(backend, slot, token) {
                Ok(true) => {}
                _ => return OverlapRoundResult::DeviceLost,
            }
        }
        OverlapRoundResult::Drained(done)
    }
    /// Evaluates active embedding requests together in a single `embed_batch` pass.
    fn embed_batch_turn(
        &mut self,
        backend: &mut dyn SlotBackend,
        already_done: &[bool],
    ) -> Option<Vec<bool>> {
        let mut done = vec![false; self.tasks.len()];
        let ready: Vec<usize> = (0..self.tasks.len())
            .filter(|&slot| {
                !already_done[slot]
                    && self.states[slot] != SlotState::PausedBackpressure
                    && self.tasks[slot]
                        .as_ref()
                        .is_some_and(|t| !t.abandoned() && t.embed_inputs().is_some())
            })
            .collect();
        if ready.is_empty() {
            return Some(done);
        }
        let first_slot = ready[0];
        if let Err(error) = backend.select_slot(first_slot) {
            for slot in ready {
                if let Some(task) = self.tasks[slot].take() {
                    self.states[slot] = SlotState::Empty;
                    task.fail(error.to_string());
                }
            }
            return None;
        }
        let result = if ready.len() == 1 {
            let inputs = self.tasks[first_slot]
                .as_ref()
                .and_then(SlotTask::embed_inputs)
                .unwrap_or(&[])
                .to_vec();
            backend.embed_batch(&inputs)
        } else {
            let mut combined = Vec::new();
            for &slot in &ready {
                if let Some(inputs) = self.tasks[slot].as_ref().and_then(SlotTask::embed_inputs) {
                    combined.extend_from_slice(inputs);
                }
            }
            backend.embed_batch(&combined)
        };
        for &slot in &ready {
            done[slot] = true;
        }
        match result {
            Ok(all_vectors) => {
                let mut iter = all_vectors.into_iter();
                for slot in ready {
                    let mut task = self.tasks[slot].take().expect("ready embed slot has a task");
                    let count = task.embed_inputs().map_or(0, <[Vec<i32>]>::len);
                    let vectors: Vec<Vec<f32>> = iter.by_ref().take(count).collect();
                    match task.accept_embedded(vectors) {
                        Ok(Advance::Working) => {
                            self.tasks[slot] = Some(task);
                            self.states[slot] = SlotState::Active;
                        }
                        Ok(Advance::PausedBackpressure) => {
                            self.tasks[slot] = Some(task);
                            self.states[slot] = SlotState::PausedBackpressure;
                        }
                        Ok(Advance::Finished) => {
                            self.states[slot] = SlotState::Empty;
                            self.touch(slot);
                            task.complete();
                        }
                        Err(error) => {
                            self.tasks[slot] = Some(task);
                            if !self.drop_task(backend, slot, &error.to_string()) {
                                return None;
                            }
                        }
                    }
                }
                Some(done)
            }
            Err(error) => {
                let msg = error.to_string();
                for slot in ready {
                    if !self.drop_task(backend, slot, &msg) {
                        return None;
                    }
                }
                backend.device_alive().is_ok().then_some(done)
            }
        }
    }

    /// Runs the batchable tasks in steps of at most the backend's capacity (at least
    /// two each). Returns which slots had their turn, or None when the device is lost.
    fn batch_turn(
        &mut self,
        backend: &mut dyn SlotBackend,
        already_done: &[bool],
    ) -> Option<Vec<bool>> {
        let mut done = vec![false; self.tasks.len()];
        let capacity = backend.batch_capacity();
        if capacity < 2 {
            return Some(done);
        }
        let supports_sampled = backend.supports_sampled_batch();
        let ready: Vec<usize> = (0..self.tasks.len())
            .filter(|&slot| {
                if already_done[slot] || self.states[slot] == SlotState::PausedBackpressure {
                    return false;
                }
                let Some(task) = self.tasks[slot].as_ref() else {
                    return false;
                };
                if task.abandoned() {
                    return false;
                }
                if supports_sampled {
                    task.can_batch_sampled()
                } else {
                    task.batch_token().is_some()
                }
            })
            .collect();
        let vocab_tokens = backend.info().vocab_tokens as usize;
        let context = backend.info().context_tokens as usize;
        let can_overlap_backend = self.overlap_allowed && backend.supports_overlap_decode();
        for chunk in ready.chunks(capacity).filter(|chunk| chunk.len() >= 2) {
            let can_start_overlap = can_overlap_backend
                && self.overlap.is_none()
                && chunk.len() <= MAX_OVERLAP_BATCH_ROWS
                && self.all_active_in_slots(chunk)
                && chunk.iter().all(|&slot| {
                    self.tasks[slot].as_ref().is_some_and(|task| {
                        task.can_overlap_decode()
                            && task
                                .overlap_token()
                                .is_some_and(|(_, pos)| (pos as usize) + 2 <= context)
                    })
                });
            if can_start_overlap {
                for &slot in chunk {
                    done[slot] = true;
                }
                if !self.start_overlap_batch(backend, chunk) {
                    return None;
                }
                continue;
            }
            let all_greedy = chunk.iter().all(|&slot| {
                self.tasks[slot]
                    .as_ref()
                    .is_some_and(|task| task.batch_token().is_some())
            });
            if all_greedy {
                let rows: Vec<BatchRow> = chunk
                    .iter()
                    .map(|&slot| {
                        let (token, position) = self.tasks[slot]
                            .as_ref()
                            .expect("ready slot has a task")
                            .batch_token()
                            .expect("all_greedy slot has batch_token");
                        BatchRow { slot, token, position }
                    })
                    .collect();
                for row in &rows {
                    done[row.slot] = true;
                }
                let next = match backend.decode_batch(&rows) {
                    Ok(next) if next.len() == rows.len() => next,
                    result => {
                        let error = match result {
                            Err(error) => error.to_string(),
                            Ok(_) => "batched decode returned the wrong number of tokens".into(),
                        };
                        for row in &rows {
                            if !self.drop_task(backend, row.slot, &error) {
                                return None;
                            }
                        }
                        if backend.device_alive().is_err() {
                            return None;
                        }
                        continue;
                    }
                };
                for (row, token) in rows.iter().zip(next) {
                    let mut task = self.tasks[row.slot].take().expect("batched slot has a task");
                    match task.accept_batched(token) {
                        Ok(Advance::Working) => {
                            self.tasks[row.slot] = Some(task);
                            self.states[row.slot] = SlotState::Active;
                        }
                        Ok(Advance::PausedBackpressure) => {
                            self.tasks[row.slot] = Some(task);
                            self.states[row.slot] = SlotState::PausedBackpressure;
                        }
                        Ok(Advance::Finished) => {
                            self.states[row.slot] = SlotState::Empty;
                            self.touch(row.slot);
                            task.complete();
                        }
                        Err(error) => {
                            self.tasks[row.slot] = Some(task);
                            if !self.drop_task(backend, row.slot, &error.to_string()) {
                                return None;
                            }
                        }
                    }
                }
                continue;
            }

            let mut batch_tasks: Vec<(usize, T)> = chunk
                .iter()
                .map(|&slot| (slot, self.tasks[slot].take().expect("ready slot has a task")))
                .collect();
            let mut ok_slots: Vec<usize> = Vec::with_capacity(batch_tasks.len());
            let mut failed_prep: Vec<(usize, String)> = Vec::new();
            let result = {
                let mut rows: Vec<SampledBatchRow<'_>> = Vec::with_capacity(batch_tasks.len());
                for (slot, task) in &mut batch_tasks {
                    match task.prepare_sampled_row(*slot, vocab_tokens) {
                        Ok(row) => {
                            ok_slots.push(*slot);
                            rows.push(row);
                        }
                        Err(error) => failed_prep.push((*slot, error.to_string())),
                    }
                }
                if rows.is_empty() {
                    Ok(Vec::new())
                } else {
                    backend.decode_batch_sampled(&rows)
                }
            };
            for (slot, task) in batch_tasks {
                self.tasks[slot] = Some(task);
            }
            for (slot, error) in &failed_prep {
                done[*slot] = true;
                if !self.drop_task(backend, *slot, error) {
                    return None;
                }
            }
            for &slot in &ok_slots {
                done[slot] = true;
            }
            if !ok_slots.is_empty() {
                let next = match result {
                    Ok(next) if next.len() == ok_slots.len() => next,
                    result => {
                        let error = match result {
                            Err(error) => error.to_string(),
                            Ok(_) => {
                                "sampled batched decode returned the wrong number of outputs".into()
                            }
                        };
                        for &slot in &ok_slots {
                            if !self.drop_task(backend, slot, &error) {
                                return None;
                            }
                        }
                        if backend.device_alive().is_err() {
                            return None;
                        }
                        continue;
                    }
                };
                for (slot, output) in ok_slots.into_iter().zip(next) {
                    let mut task = self.tasks[slot].take().expect("batched slot has a task");
                    let accepted = match &output {
                        BatchOutput::Logits(logits) if logits.len() != vocab_tokens => {
                            Err(Error::Backend("logits do not cover the vocabulary".into()))
                        }
                        _ => task.accept_sampled_batch(output),
                    };
                    match accepted {
                        Ok(Advance::Working) => {
                            self.tasks[slot] = Some(task);
                            self.states[slot] = SlotState::Active;
                        }
                        Ok(Advance::PausedBackpressure) => {
                            self.tasks[slot] = Some(task);
                            self.states[slot] = SlotState::PausedBackpressure;
                        }
                        Ok(Advance::Finished) => {
                            self.states[slot] = SlotState::Empty;
                            self.touch(slot);
                            task.complete();
                        }
                        Err(error) => {
                            self.tasks[slot] = Some(task);
                            if !self.drop_task(backend, slot, &error.to_string()) {
                                return None;
                            }
                        }
                    }
                }
            }
            if !failed_prep.is_empty() && backend.device_alive().is_err() {
                return None;
            }
        }
        Some(done)
    }

    fn start_overlap_batch(&mut self, backend: &mut dyn SlotBackend, chunk: &[usize]) -> bool {
        let mut batch_tasks: Vec<(usize, u32, T)> = chunk
            .iter()
            .map(|&slot| {
                let task = self.tasks[slot].take().expect("ready overlap slot has a task");
                let (_, pos) = task.overlap_token().expect("overlap task has token/pos");
                (slot, pos, task)
            })
            .collect();

        // Launch step t from host tokens.
        let mut prep_err: Option<(usize, String)> = None;
        let step0_res = {
            let mut rows0 = Vec::with_capacity(batch_tasks.len());
            for (slot, pos, task) in &mut batch_tasks {
                match task.prepare_overlap_row(*slot, *pos) {
                    Ok(row) => rows0.push(row),
                    Err(err) => {
                        prep_err = Some((*slot, err.to_string()));
                        break;
                    }
                }
            }
            if prep_err.is_some() {
                Err(Error::Backend("overlap step 0 prep failed".into()))
            } else {
                backend.launch_decode_batch_overlap(&rows0, None)
            }
        };

        let step0 = match step0_res {
            Ok(step) => step,
            Err(err) => {
                for (slot, _, task) in batch_tasks {
                    self.tasks[slot] = Some(task);
                }
                if let Some((slot, msg)) = prep_err {
                    return self.drop_task(backend, slot, &msg) && backend.device_alive().is_ok();
                }
                let msg = err.to_string();
                for &slot in chunk {
                    if !self.drop_task(backend, slot, &msg) {
                        return false;
                    }
                }
                return backend.device_alive().is_ok();
            }
        };

        // Launch speculative step t+1 directly from step t's device tokens!
        let mut meta1 = Vec::with_capacity(batch_tasks.len());
        let step1_res = {
            let mut rows1 = Vec::with_capacity(batch_tasks.len());
            for (slot, pos, task) in &mut batch_tasks {
                match task.prepare_overlap_row(*slot, *pos + 1) {
                    Ok(row) => {
                        meta1.push((*slot, *pos + 1));
                        rows1.push(row);
                    }
                    Err(err) => {
                        prep_err = Some((*slot, err.to_string()));
                        break;
                    }
                }
            }
            if prep_err.is_some() {
                Err(Error::Backend("overlap step 1 prep failed".into()))
            } else {
                backend.launch_decode_batch_overlap(&rows1, Some(step0.ring))
            }
        };

        let rows0_slots: Vec<usize> = batch_tasks.iter().map(|(s, _, _)| *s).collect();
        for (slot, _, task) in batch_tasks {
            self.tasks[slot] = Some(task);
        }

        let step1 = step1_res.ok().map(|step| PendingOverlap { rows: meta1, step });

        // Wait ONLY for step t's DtoH copy while GPU executes step t+1.
        let tokens0 = match backend.collect_decode_batch_overlap(step0) {
            Ok(tokens) if tokens.len() == rows0_slots.len() => tokens,
            result => {
                let error = match result {
                    Err(err) => err.to_string(),
                    Ok(_) => "overlapped decode returned the wrong number of tokens".into(),
                };
                if let Some(p) = step1 {
                    let _ = self.discard_pending_overlap(backend, p);
                }
                for &slot in &rows0_slots {
                    if !self.drop_task(backend, slot, &error) {
                        return false;
                    }
                }
                return backend.device_alive().is_ok();
            }
        };

        for (slot, token) in rows0_slots.into_iter().zip(tokens0) {
            match self.deliver_overlap_token(backend, slot, token) {
                Ok(true) => {}
                _ => {
                    if let Some(p) = step1 {
                        let _ = self.discard_pending_overlap(backend, p);
                    }
                    return false;
                }
            }
        }

        if let Some(p) = step1 {
            if self.is_idle() {
                return self.discard_pending_overlap(backend, p);
            }
            self.overlap = Some(p);
        }
        true
    }

    /// Evaluates prompt chunks of waiting tasks in batched passes of up to
    /// `prompt_batch_capacity` tokens (intermediate chunks included when supported).
    /// All-greedy unconstrained groups take the existing `prefill_chunks` / `prefill_batch`
    /// fast path; mixed or non-greedy/constrained groups use `prefill_chunks_sampled`.
    /// Returns which slots had their turn, or None when the device is lost.
    fn prompt_batch_turn(
        &mut self,
        backend: &mut dyn SlotBackend,
        already_done: &[bool],
        has_active_decode: bool,
    ) -> Option<Vec<bool>> {
        let mut done = vec![false; self.tasks.len()];
        let capacity = backend.prompt_batch_capacity();
        let allow_intermediate = backend.supports_prompt_chunks();
        let supports_sampled = backend.supports_sampled_batch();
        let interleave_cap = (has_active_decode && self.prefill_interleave_budget > 0)
            .then_some(self.prefill_interleave_budget);
        let eligible = |task: &T| {
            !task.abandoned()
                && if supports_sampled {
                    task.wants_prompt_batch()
                } else {
                    task.prompt_batch_is_greedy()
                }
        };
        let waiting: Vec<usize> = (0..self.tasks.len())
            .filter(|&slot| {
                !already_done[slot]
                    && self.states[slot] != SlotState::PausedBackpressure
                    && self.tasks[slot].as_ref().is_some_and(eligible)
            })
            .collect();
        if capacity == 0 || waiting.is_empty() || (!allow_intermediate && waiting.len() < 2) {
            return Some(done);
        }
        // Consult each prefix cache first: what remains decides the batches.
        let mut opened: Vec<(usize, usize)> = Vec::with_capacity(waiting.len());
        for slot in waiting {
            let mut task = self.tasks[slot].take().expect("waiting slot has a task");
            let open_res = task.open_prompt_slot(backend, slot, allow_intermediate);
            self.tasks[slot] = Some(task);
            match open_res {
                Ok(Some(rest)) if rest <= capacity => {
                    opened.push((slot, rest));
                }
                Ok(_) => {}
                Err(error) => {
                    done[slot] = true;
                    if !self.drop_task(backend, slot, &error.to_string())
                        || backend.device_alive().is_err()
                    {
                        return None;
                    }
                }
            }
        }
        if opened.is_empty() || (!allow_intermediate && opened.len() < 2) {
            return Some(done);
        }
        let groups: Vec<Vec<usize>> = if let Some(budget) = interleave_cap {
            // Bounded chunked prefill-decode interleaving: cap prefill tokens per round
            // while decode slots are active, always allowing at least 1 chunk for forward
            // progress so a single chunk > budget never deadlocks.
            let limit = capacity.min(budget);
            let mut group = Vec::new();
            let mut total = 0usize;
            for (slot, rest) in opened {
                if !group.is_empty() && total + rest > limit {
                    break;
                }
                group.push(slot);
                total += rest;
                if total >= limit {
                    break;
                }
            }
            if group.is_empty() { Vec::new() } else { vec![group] }
        } else {
            let mut groups: Vec<Vec<usize>> = Vec::new();
            let mut current: Vec<usize> = Vec::new();
            let mut total = 0usize;
            for (slot, rest) in opened {
                if !current.is_empty() && total + rest > capacity {
                    groups.push(std::mem::take(&mut current));
                    total = 0;
                }
                current.push(slot);
                total += rest;
            }
            if !current.is_empty() {
                groups.push(current);
            }
            groups
        };
        let vocab_tokens = backend.info().vocab_tokens as usize;
        let total_groups = groups.len();
        let mut ran_any_group = false;
        let mut skipped_singleton: Option<usize> = None;
        for (g_idx, group) in groups.into_iter().enumerate() {
            if !allow_intermediate && group.len() < 2 {
                if interleave_cap.is_some() && group.len() == 1 {
                    skipped_singleton = Some(group[0]);
                }
                continue;
            }
            ran_any_group = true;
            let all_greedy = group.iter().all(|&slot| {
                self.tasks[slot]
                    .as_ref()
                    .is_some_and(SlotTask::prompt_batch_is_greedy)
            });
            if all_greedy {
                let result: Result<Vec<Option<i32>>> = if allow_intermediate {
                    let chunks: Vec<PromptChunk> = group
                        .iter()
                        .map(|&slot| {
                            let task = self.tasks[slot].as_ref().expect("ready slot has a task");
                            let (position, tokens, sample) =
                                task.prompt_chunk(true).expect("ready task has a chunk");
                            PromptChunk { slot, position, tokens, sample }
                        })
                        .collect();
                    backend.prefill_chunks(&chunks)
                } else {
                    let rows: Vec<PromptRow> = group
                        .iter()
                        .map(|&slot| {
                            let task = self.tasks[slot].as_ref().expect("ready slot has a task");
                            let (position, tokens) =
                                task.prompt_rest().expect("ready task has a chunk");
                            PromptRow { slot, position, tokens }
                        })
                        .collect();
                    backend
                        .prefill_batch(&rows)
                        .map(|tokens| tokens.into_iter().map(Some).collect())
                };
                for &slot in &group {
                    done[slot] = true;
                }
                let next = match result {
                    Ok(next) if next.len() == group.len() => next,
                    result => {
                        let error = match result {
                            Err(error) => error.to_string(),
                            Ok(_) => "batched prompt returned the wrong number of tokens".into(),
                        };
                        for &slot in &group {
                            if !self.drop_task(backend, slot, &error) {
                                return None;
                            }
                        }
                        if backend.device_alive().is_err() {
                            return None;
                        }
                        continue;
                    }
                };
                for (&slot, token) in group.iter().zip(next) {
                    let mut task = self.tasks[slot].take().expect("ready slot has a task");
                    let accepted =
                        task.accept_prompt_chunk(backend, slot, allow_intermediate, token);
                    match accepted {
                        Ok(Advance::Working) => {
                            self.tasks[slot] = Some(task);
                            self.states[slot] = SlotState::Active;
                        }
                        Ok(Advance::PausedBackpressure) => {
                            self.tasks[slot] = Some(task);
                            self.states[slot] = SlotState::PausedBackpressure;
                        }
                        Ok(Advance::Finished) => {
                            self.states[slot] = SlotState::Empty;
                            self.touch(slot);
                            task.complete();
                        }
                        Err(error) => {
                            self.tasks[slot] = Some(task);
                            if !self.drop_task(backend, slot, &error.to_string()) {
                                return None;
                            }
                        }
                    }
                }
            } else {
                let mut batch_tasks: Vec<(usize, T)> = group
                    .iter()
                    .map(|&slot| (slot, self.tasks[slot].take().expect("ready slot has a task")))
                    .collect();
                let mut ok_slots: Vec<usize> = Vec::with_capacity(batch_tasks.len());
                let mut failed_prep: Vec<(usize, String)> = Vec::new();
                let result = {
                    let mut chunks: Vec<SampledPromptChunk<'_>> =
                        Vec::with_capacity(batch_tasks.len());
                    for (slot, task) in &mut batch_tasks {
                        match task.prepare_sampled_prompt_chunk(
                            *slot,
                            allow_intermediate,
                            vocab_tokens,
                        ) {
                            Ok(chunk) => {
                                ok_slots.push(*slot);
                                chunks.push(chunk);
                            }
                            Err(error) => failed_prep.push((*slot, error.to_string())),
                        }
                    }
                    if chunks.is_empty() {
                        Ok(Vec::new())
                    } else {
                        backend.prefill_chunks_sampled(&chunks)
                    }
                };
                for (slot, task) in batch_tasks {
                    self.tasks[slot] = Some(task);
                }
                for (slot, error) in &failed_prep {
                    done[*slot] = true;
                    if !self.drop_task(backend, *slot, error) {
                        return None;
                    }
                }
                for &slot in &ok_slots {
                    done[slot] = true;
                }
                if !ok_slots.is_empty() {
                    let next = match result {
                        Ok(next) if next.len() == ok_slots.len() => next,
                        result => {
                            let error = match result {
                                Err(error) => error.to_string(),
                                Ok(_) => {
                                    "sampled batched prompt returned the wrong number of outputs"
                                        .into()
                                }
                            };
                            for &slot in &ok_slots {
                                if !self.drop_task(backend, slot, &error) {
                                    return None;
                                }
                            }
                            if backend.device_alive().is_err() {
                                return None;
                            }
                            continue;
                        }
                    };
                    for (slot, output) in ok_slots.into_iter().zip(next) {
                        let mut task = self.tasks[slot].take().expect("ready slot has a task");
                        let accepted = match &output {
                            Some(BatchOutput::Logits(logits)) if logits.len() != vocab_tokens => {
                                Err(Error::Backend("logits do not cover the vocabulary".into()))
                            }
                            _ => task.accept_sampled_prompt_chunk(
                                backend,
                                slot,
                                allow_intermediate,
                                output,
                            ),
                        };
                        match accepted {
                            Ok(Advance::Working) => {
                                self.tasks[slot] = Some(task);
                                self.states[slot] = SlotState::Active;
                            }
                            Ok(Advance::PausedBackpressure) => {
                                self.tasks[slot] = Some(task);
                                self.states[slot] = SlotState::PausedBackpressure;
                            }
                            Ok(Advance::Finished) => {
                                self.states[slot] = SlotState::Empty;
                                self.touch(slot);
                                task.complete();
                            }
                            Err(error) => {
                                self.tasks[slot] = Some(task);
                                if !self.drop_task(backend, slot, &error.to_string()) {
                                    return None;
                                }
                            }
                        }
                    }
                }
                if !failed_prep.is_empty() && backend.device_alive().is_err() {
                    return None;
                }
            }
            // When multiple multi-slot prompt groups remain, yield after one capacity-sized
            // group (unless only a 1-slot tail group is left) so already-prefilled slots can
            // take a ~4 ms batched decode step and stream their first SSE tokens immediately.
            if interleave_cap.is_none() && allow_intermediate && g_idx == 0 && total_groups > 1 {
                let remaining_waiting = (0..self.tasks.len())
                    .filter(|&s| {
                        !done[s]
                            && self.states[s] != SlotState::PausedBackpressure
                            && self.tasks[s].as_ref().is_some_and(eligible)
                    })
                    .count();
                if remaining_waiting >= 2 {
                    for s in 0..self.tasks.len() {
                        if !done[s]
                            && self.states[s] != SlotState::PausedBackpressure
                            && self.tasks[s].as_ref().is_some_and(eligible)
                        {
                            done[s] = true;
                        }
                    }
                    break;
                }
            }
        }
        if interleave_cap.is_some() && (ran_any_group || skipped_singleton.is_some()) {
            // Defer remaining waiting prompt slots to the next round so active decode slots
            // interleave without stalling behind an uncapped burst of prefill chunks.
            for s in 0..self.tasks.len() {
                if Some(s) == skipped_singleton {
                    continue;
                }
                if !done[s]
                    && self.states[s] != SlotState::PausedBackpressure
                    && self.tasks[s].as_ref().is_some_and(eligible)
                {
                    done[s] = true;
                }
            }
        }
        Some(done)
    }

    /// Fails the slot's task and resets the slot; false when that fails.
    fn drop_task(&mut self, backend: &mut dyn SlotBackend, slot: usize, error: &str) -> bool {
        if let Some(task) = self.tasks[slot].take() {
            task.fail(error.to_owned());
        }
        self.states[slot] = SlotState::Empty;
        self.touch(slot);
        backend.abandon_slot(slot).is_ok()
    }

    /// Ends every active task with `error`.
    pub fn fail_all(&mut self, error: &str) {
        self.overlap = None;
        for (slot, task) in self.tasks.iter_mut().enumerate() {
            if let Some(task) = task.take() {
                self.states[slot] = SlotState::Empty;
                task.fail(error.to_owned());
            }
        }
    }

    /// Returns false when the device is lost.
    fn turn(&mut self, backend: &mut dyn SlotBackend, slot: usize) -> bool {
        let alone = self
            .tasks
            .iter()
            .enumerate()
            .filter(|&(idx, t)| t.is_some() && self.states[idx] != SlotState::PausedBackpressure)
            .count()
            == 1;
        let Some(mut task) = self.tasks[slot].take() else {
            self.states[slot] = SlotState::Empty;
            return true;
        };
        if task.abandoned() {
            // Its K/V stays valid as this slot's prefix cache.
            self.states[slot] = SlotState::Empty;
            self.touch(slot);
            return true;
        }
        if self.states[slot] == SlotState::PausedBackpressure {
            self.tasks[slot] = Some(task);
            return true;
        }
        if let Err(error) = backend.select_slot(slot) {
            self.states[slot] = SlotState::Empty;
            task.fail(error.to_string());
            return false;
        }
        match task.advance(backend, alone) {
            Ok(Advance::Working) => {
                self.tasks[slot] = Some(task);
                self.states[slot] = SlotState::Active;
                true
            }
            Ok(Advance::PausedBackpressure) => {
                self.tasks[slot] = Some(task);
                self.states[slot] = SlotState::PausedBackpressure;
                true
            }
            Ok(Advance::Finished) => {
                self.states[slot] = SlotState::Empty;
                self.touch(slot);
                task.complete();
                true
            }
            Err(error) => {
                self.states[slot] = SlotState::Empty;
                task.fail(error.to_string());
                self.touch(slot);
                backend.abandon_slot(slot).is_ok() && backend.device_alive().is_ok()
            }
        }
    }

    fn touch(&mut self, slot: usize) {
        self.clock += 1;
        self.last_used[slot] = self.clock;
    }
}

#[cfg(test)]
mod tests;
