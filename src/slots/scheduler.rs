//! Gives each active slot one turn at a time on the device.

use super::{
    Advance, BatchOutput, BatchRow, PromptChunk, PromptRow, RowSample, SampledBatchRow,
    SampledPromptChunk, SlotBackend, SlotCandidate, pick_slot,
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Round {
    /// No slot is active.
    Idle,
    Ran,
    /// The device stopped responding; the remaining tasks are still in their slots.
    DeviceLost,
}

pub struct Scheduler<T: SlotTask> {
    tasks: Vec<Option<T>>,
    last_used: Vec<u64>,
    clock: u64,
}

impl<T: SlotTask> Scheduler<T> {
    pub fn new(slots: usize) -> Self {
        Self {
            tasks: (0..slots).map(|_| None).collect(),
            last_used: vec![0; slots],
            clock: 0,
        }
    }

    pub fn has_free_slot(&self) -> bool {
        self.tasks.iter().any(Option::is_none)
    }

    pub fn is_idle(&self) -> bool {
        self.tasks.iter().all(Option::is_none)
    }

    /// Puts `task` in the free slot that restores most of its prompt.
    pub fn admit(&mut self, backend: &dyn SlotBackend, task: T) {
        let free: Vec<SlotCandidate> = (0..self.tasks.len())
            .filter(|&slot| self.tasks[slot].is_none())
            .map(|slot| SlotCandidate {
                slot,
                restorable: backend.restorable(slot, task.prompt()),
                last_used: self.last_used[slot],
            })
            .collect();
        match pick_slot(&free) {
            Some(slot) => {
                self.touch(slot);
                self.tasks[slot] = Some(task);
            }
            None => task.fail("no free slot".into()),
        }
    }

    /// One turn for each active slot, in slot order. Slots that are generating
    /// greedily share their turn: one batched decode step when the backend can.
    pub fn round(&mut self, backend: &mut dyn SlotBackend) -> Round {
        if self.is_idle() {
            return Round::Idle;
        }
        let Some(embedded) = self.embed_batch_turn(backend) else {
            return Round::DeviceLost;
        };
        let Some(batched) = self.batch_turn(backend) else {
            return Round::DeviceLost;
        };
        let Some(prompted) = self.prompt_batch_turn(backend) else {
            return Round::DeviceLost;
        };
        for slot in 0..self.tasks.len() {
            if !embedded[slot] && !batched[slot] && !prompted[slot] && !self.turn(backend, slot) {
                return Round::DeviceLost;
            }
        }
        Round::Ran
    }

    /// Evaluates active embedding requests together in a single `embed_batch` pass.
    fn embed_batch_turn(&mut self, backend: &mut dyn SlotBackend) -> Option<Vec<bool>> {
        let mut done = vec![false; self.tasks.len()];
        let ready: Vec<usize> = (0..self.tasks.len())
            .filter(|&slot| {
                self.tasks[slot]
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
                        Ok(Advance::Working) => self.tasks[slot] = Some(task),
                        Ok(Advance::Finished) => {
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
    fn batch_turn(&mut self, backend: &mut dyn SlotBackend) -> Option<Vec<bool>> {
        let mut done = vec![false; self.tasks.len()];
        let capacity = backend.batch_capacity();
        if capacity < 2 {
            return Some(done);
        }
        let supports_sampled = backend.supports_sampled_batch();
        let ready: Vec<usize> = (0..self.tasks.len())
            .filter(|&slot| {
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
        for chunk in ready.chunks(capacity).filter(|chunk| chunk.len() >= 2) {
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
                        Ok(Advance::Working) => self.tasks[row.slot] = Some(task),
                        Ok(Advance::Finished) => {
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
                        Ok(Advance::Working) => self.tasks[slot] = Some(task),
                        Ok(Advance::Finished) => {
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

    /// Evaluates prompt chunks of waiting tasks in batched passes of up to
    /// `prompt_batch_capacity` tokens (intermediate chunks included when supported).
    /// All-greedy unconstrained groups take the existing `prefill_chunks` / `prefill_batch`
    /// fast path; mixed or non-greedy/constrained groups use `prefill_chunks_sampled`.
    /// Returns which slots had their turn, or None when the device is lost.
    fn prompt_batch_turn(&mut self, backend: &mut dyn SlotBackend) -> Option<Vec<bool>> {
        let mut done = vec![false; self.tasks.len()];
        let capacity = backend.prompt_batch_capacity();
        let allow_intermediate = backend.supports_prompt_chunks();
        let supports_sampled = backend.supports_sampled_batch();
        let eligible = |task: &T| {
            !task.abandoned()
                && if supports_sampled {
                    task.wants_prompt_batch()
                } else {
                    task.prompt_batch_is_greedy()
                }
        };
        let waiting: Vec<usize> = (0..self.tasks.len())
            .filter(|&slot| self.tasks[slot].as_ref().is_some_and(eligible))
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
        let vocab_tokens = backend.info().vocab_tokens as usize;
        let total_groups = groups.len();
        for (g_idx, group) in groups.into_iter().enumerate() {
            if !allow_intermediate && group.len() < 2 {
                continue;
            }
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
                        Ok(Advance::Working) => self.tasks[slot] = Some(task),
                        Ok(Advance::Finished) => {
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
                            Ok(Advance::Working) => self.tasks[slot] = Some(task),
                            Ok(Advance::Finished) => {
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
            if allow_intermediate && g_idx == 0 && total_groups > 1 {
                let remaining_waiting = (0..self.tasks.len())
                    .filter(|&s| {
                        !done[s] && self.tasks[s].as_ref().is_some_and(eligible)
                    })
                    .count();
                if remaining_waiting >= 2 {
                    for s in 0..self.tasks.len() {
                        if !done[s] && self.tasks[s].as_ref().is_some_and(eligible) {
                            done[s] = true;
                        }
                    }
                    break;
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
        self.touch(slot);
        backend.abandon_slot(slot).is_ok()
    }

    /// Ends every active task with `error`.
    pub fn fail_all(&mut self, error: &str) {
        for task in self.tasks.iter_mut().filter_map(Option::take) {
            task.fail(error.to_owned());
        }
    }

    /// Returns false when the device is lost.
    fn turn(&mut self, backend: &mut dyn SlotBackend, slot: usize) -> bool {
        let alone = self.tasks.iter().flatten().count() == 1;
        let Some(mut task) = self.tasks[slot].take() else {
            return true;
        };
        if task.abandoned() {
            // Its K/V stays valid as this slot's prefix cache.
            self.touch(slot);
            return true;
        }
        if let Err(error) = backend.select_slot(slot) {
            task.fail(error.to_string());
            return false;
        }
        match task.advance(backend, alone) {
            Ok(Advance::Working) => {
                self.tasks[slot] = Some(task);
                true
            }
            Ok(Advance::Finished) => {
                self.touch(slot);
                task.complete();
                true
            }
            Err(error) => {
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
