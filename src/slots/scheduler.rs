//! Gives each active slot one turn at a time on the device.

use super::{Advance, BatchRow, PromptRow, SlotBackend, SlotCandidate, pick_slot};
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
    /// Whether the task's last prompt chunk may join a batched prompt step.
    fn wants_prompt_batch(&self) -> bool {
        false
    }
    /// On its selected slot: prepares the prompt (prefix cache) and returns the
    /// position and tokens of its last chunk, when that is what remains.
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
        let Some(prompted) = self.prompt_batch_turn(backend) else {
            return Round::DeviceLost;
        };
        let Some(batched) = self.batch_turn(backend) else {
            return Round::DeviceLost;
        };
        for slot in 0..self.tasks.len() {
            if !batched[slot] && !prompted[slot] && !self.turn(backend, slot) {
                return Round::DeviceLost;
            }
        }
        Round::Ran
    }

    /// Runs the batchable tasks in steps of at most the backend's capacity (at least
    /// two each). Returns which slots had their turn, or None when the device is lost.
    fn batch_turn(&mut self, backend: &mut dyn SlotBackend) -> Option<Vec<bool>> {
        let mut done = vec![false; self.tasks.len()];
        let capacity = backend.batch_capacity();
        if capacity < 2 {
            return Some(done);
        }
        let ready: Vec<BatchRow> = (0..self.tasks.len())
            .filter_map(|slot| {
                let task = self.tasks[slot].as_ref()?;
                if task.abandoned() {
                    return None;
                }
                let (token, position) = task.batch_token()?;
                Some(BatchRow { slot, token, position })
            })
            .collect();
        for rows in ready.chunks(capacity).filter(|rows| rows.len() >= 2) {
            for row in rows {
                done[row.slot] = true;
            }
            let next = match backend.decode_batch(rows) {
                Ok(next) if next.len() == rows.len() => next,
                result => {
                    let error = match result {
                        Err(error) => error.to_string(),
                        Ok(_) => "batched decode returned the wrong number of tokens".into(),
                    };
                    for row in rows {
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
        }
        Some(done)
    }

    /// Evaluates the last prompt chunks of the waiting greedy tasks in one batched
    /// step (at most the backend's capacity in tokens, at least two tasks). Returns
    /// which slots had their turn, or None when the device is lost.
    fn prompt_batch_turn(&mut self, backend: &mut dyn SlotBackend) -> Option<Vec<bool>> {
        let mut done = vec![false; self.tasks.len()];
        let capacity = backend.prompt_batch_capacity();
        let waiting: Vec<usize> = (0..self.tasks.len())
            .filter(|&slot| {
                self.tasks[slot]
                    .as_ref()
                    .is_some_and(|task| !task.abandoned() && task.wants_prompt_batch())
            })
            .collect();
        if capacity == 0 || waiting.len() < 2 {
            return Some(done);
        }
        // Consult each prefix cache first: what remains decides the batch.
        let mut ready = Vec::new();
        let mut total = 0usize;
        for slot in waiting {
            if let Err(error) = backend.select_slot(slot) {
                let task = self.tasks[slot].take().expect("waiting slot has a task");
                task.fail(error.to_string());
                return None;
            }
            let task = self.tasks[slot].as_mut().expect("waiting slot has a task");
            match task.open_prompt(backend) {
                Ok(Some(rest)) if total + rest <= capacity => {
                    total += rest;
                    ready.push(slot);
                }
                Ok(_) => {}
                Err(error) => {
                    done[slot] = true;
                    if !self.drop_task(backend, slot, &error.to_string()) {
                        return None;
                    }
                }
            }
        }
        if ready.len() < 2 {
            return Some(done);
        }
        let result = {
            let rows: Vec<PromptRow> = ready
                .iter()
                .map(|&slot| {
                    let task = self.tasks[slot].as_ref().expect("ready slot has a task");
                    let (position, tokens) = task.prompt_rest().expect("ready task has a chunk");
                    PromptRow { slot, position, tokens }
                })
                .collect();
            backend.prefill_batch(&rows)
        };
        for &slot in &ready {
            done[slot] = true;
        }
        let next = match result {
            Ok(next) if next.len() == ready.len() => next,
            result => {
                let error = match result {
                    Err(error) => error.to_string(),
                    Ok(_) => "batched prompt returned the wrong number of tokens".into(),
                };
                for &slot in &ready {
                    if !self.drop_task(backend, slot, &error) {
                        return None;
                    }
                }
                return backend.device_alive().is_ok().then_some(done);
            }
        };
        for (&slot, token) in ready.iter().zip(next) {
            let mut task = self.tasks[slot].take().expect("ready slot has a task");
            let accepted = backend
                .select_slot(slot)
                .and_then(|()| task.accept_prompt_batched(backend, token));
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
