//! Server slots: several sequences taking turns on one device.

mod run;
mod scheduler;

pub use run::{Advance, CancelFlag, INTERACTIVE_PREFILL_CHUNK, SlotRun};
pub use scheduler::{Round, Scheduler, SlotState, SlotTask};

use crate::{Error, Result, backend::Backend, sampling::DeviceSampleParams};

pub const MAX_SLOTS: u32 = 64;
/// Most prompt tokens one slot evaluates in an unbatched turn.
pub const PROMPT_TURN_TOKENS: u32 = 512;
/// Most tokens a slot generates in a turn while no other slot is active.
pub const SOLO_BURST_TOKENS: u32 = 8;
const SLOT_CONTEXT_STEP: u32 = 256;

/// Context of each slot when `slots` share `total` tokens: the integer share,
/// rounded up to a multiple of 256. One slot keeps `total` as it is.
pub fn slot_context(total: u32, slots: u32) -> Result<u32> {
    if slots == 0 || slots > MAX_SLOTS {
        return Err(Error::Invalid(format!(
            "--parallel must be between 1 and {MAX_SLOTS}"
        )));
    }
    if slots == 1 {
        return Ok(total);
    }
    let share = total / slots;
    if share == 0 {
        return Err(Error::Invalid(format!(
            "context of {total} tokens is too small for --parallel {slots}"
        )));
    }
    Ok(share.next_multiple_of(SLOT_CONTEXT_STEP))
}

/// A backend holding several sequences, one active at a time. The `Backend`
/// methods act on the active slot.
pub trait SlotBackend: Backend {
    fn slot_count(&self) -> usize;
    /// Whether `slot`'s device buffers are already allocated.
    fn slot_allocated(&self, _slot: usize) -> bool {
        true
    }
    /// Most tokens a slot may request in one turn while other slots are active.
    fn shared_burst_tokens(&self) -> usize {
        1
    }
    /// Waits for the device to finish and makes `slot` the active one.
    fn select_slot(&mut self, slot: usize) -> Result<()>;
    /// Tokens of `prompt` the cache of `slot` would restore, without changing it.
    fn restorable(&self, slot: usize, prompt: &[i32]) -> usize;
    /// Drops the slot's prefix and clears any failure left on the device.
    fn abandon_slot(&mut self, slot: usize) -> Result<()>;
    /// Err when the device context no longer responds.
    fn device_alive(&mut self) -> Result<()>;
    /// Most rows `decode_batch` takes in one call; 0 when slots cannot be batched.
    fn batch_capacity(&self) -> usize {
        0
    }
    /// Evaluates each row's token on its slot in one pass and returns each slot's
    /// greedy next token. A failure leaves every row's slot to be reset.
    fn decode_batch(&mut self, _rows: &[BatchRow]) -> Result<Vec<i32>> {
        Err(Error::Invalid("this backend cannot batch slots".into()))
    }
    /// Whether `decode_batch_sampled` can batch mixed greedy, sampled, and constrained rows.
    fn supports_sampled_batch(&self) -> bool {
        false
    }
    /// Evaluates each row's token on its slot in one pass and samples or returns host logits
    /// according to `row.sample`. A failure leaves every row's slot to be reset.
    fn decode_batch_sampled(&mut self, _rows: &[SampledBatchRow<'_>]) -> Result<Vec<BatchOutput>> {
        Err(Error::Invalid("this backend cannot batch sampled slots".into()))
    }
    /// Most prompt tokens (over all rows) `prefill_batch` takes; 0 when it cannot.
    fn prompt_batch_capacity(&self) -> usize {
        0
    }
    /// Evaluates each row's last prompt tokens on its slot (restored and open for
    /// the prompt) in one pass and returns each slot's greedy next token, exactly as
    /// evaluating each row alone. A failure leaves every row's slot to be reset.
    fn prefill_batch(&mut self, _rows: &[PromptRow]) -> Result<Vec<i32>> {
        Err(Error::Invalid("this backend cannot batch slot prompts".into()))
    }
    /// Prepares `slot` for a prompt and restores any cached prefix without capturing
    /// single-token decode graphs or synchronizing between slots.
    fn restore_slot_prompt(&mut self, slot: usize, prompt: &[i32]) -> Result<usize> {
        self.select_slot(slot)?;
        self.reset()?;
        self.restore_prefix(prompt)
    }
    /// Commits `prompt` to `slot`'s prefix cache after its prompt finishes.
    fn finish_slot_prompt(&mut self, slot: usize, prompt: &[i32]) -> Result<()> {
        self.select_slot(slot)?;
        self.store_prefix(prompt)
    }
    /// Whether prompt evaluation produces identical bytes regardless of chunk size.
    fn prompt_chunk_invariant_slots(&self) -> bool {
        false
    }
    /// Whether `prefill_chunks` can evaluate non-final (`sample == false`) chunks.
    fn supports_prompt_chunks(&self) -> bool {
        false
    }
    /// Evaluates prompt chunks (intermediate or final) across slots in one pass.
    /// Final chunks (`sample == true`) return `Some(token)`, intermediate ones `None`.
    fn prefill_chunks(&mut self, chunks: &[PromptChunk]) -> Result<Vec<Option<i32>>> {
        if chunks.iter().all(|c| c.sample) {
            let rows: Vec<PromptRow> = chunks
                .iter()
                .map(|c| PromptRow {
                    slot: c.slot,
                    position: c.position,
                    tokens: c.tokens,
                })
                .collect();
            return self
                .prefill_batch(&rows)
                .map(|tokens| tokens.into_iter().map(Some).collect());
        }
        Err(Error::Invalid("this backend cannot batch intermediate prompt chunks".into()))
    }
    /// Evaluates prompt chunks (intermediate or final) across slots in one pass,
    /// sampling or returning host logits for final chunks (`sample == Some(..)`).
    fn prefill_chunks_sampled(
        &mut self,
        _chunks: &[SampledPromptChunk<'_>],
    ) -> Result<Vec<Option<BatchOutput>>> {
        Err(Error::Invalid("this backend cannot batch sampled prompt chunks".into()))
    }
    /// Read-only longest cached prefix length for `prompt` across all slots / radix cache.
    /// Used by the LPM admission queue; must never mutate LRU ticks or refcounts.
    fn peek_prefix_len(&self, _prompt: &[i32]) -> usize {
        0
    }
    /// Whether this backend supports 1-step-ahead overlapped batched decode
    /// (launching GPU step `t+1` from device tokens while CPU processes step `t`).
    fn supports_overlap_decode(&self) -> bool {
        false
    }
    /// Launches an unconstrained greedy or device-sampled decode batch asynchronously.
    ///
    /// When `from_prev_ring` is `None`, each row's `token` is uploaded from host.
    /// When `from_prev_ring` is `Some(prev_ring)`, each row's input token is read
    /// directly on device from `prev_ring`'s output buffer.
    /// Every row must be `RowSample::Greedy` or `RowSample::Device { mask: None, .. }`.
    fn launch_decode_batch_overlap(
        &mut self,
        _rows: &[SampledBatchRow<'_>],
        _from_prev_ring: Option<usize>,
    ) -> Result<OverlapStep> {
        Err(Error::Invalid("this backend cannot overlap batched decode".into()))
    }
    /// Waits for `step`'s async DtoH copy to finish and returns its sampled tokens,
    /// without synchronizing subsequent overlapped steps already in flight.
    fn collect_decode_batch_overlap(&mut self, _step: OverlapStep) -> Result<Vec<i32>> {
        Err(Error::Invalid("this backend cannot overlap batched decode".into()))
    }
    /// Rolls back `slot`'s KV sequence position by `steps` when a speculative
    /// overlapped token is discarded because `slot` finished or was abandoned on
    /// the preceding step.
    fn rollback_slot_position(&mut self, _slot: usize, _steps: usize) -> Result<()> {
        Ok(())
    }
}

/// Handle for an in-flight overlapped batched decode step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverlapStep {
    /// Device/host ring buffer index (`0` or `1`).
    pub ring: usize,
    /// Number of rows in the launched batch.
    pub rows: usize,
}

/// One slot's last prompt tokens in a batched prompt step, evaluated at `position`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptRow<'a> {
    pub slot: usize,
    pub position: u32,
    pub tokens: &'a [i32],
}

/// One slot's prompt chunk in `SlotBackend::prefill_chunks`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptChunk<'a> {
    pub slot: usize,
    pub position: u32,
    pub tokens: &'a [i32],
    pub sample: bool,
}

/// One slot's prompt chunk in `SlotBackend::prefill_chunks_sampled`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampledPromptChunk<'a> {
    pub slot: usize,
    pub position: u32,
    pub tokens: &'a [i32],
    /// `Some(sample)` for the final chunk of a prompt; `None` for intermediate chunks.
    pub sample: Option<RowSample<'a>>,
}

/// One slot's next token in a batched decode step: `token` evaluated at `position`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchRow {
    pub slot: usize,
    pub token: i32,
    pub position: u32,
}

/// How one row in `SlotBackend::decode_batch_sampled` selects its next token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RowSample<'a> {
    /// Greedy argmax on device, no grammar mask.
    Greedy,
    /// Device sampling with optional packed `u32` vocab bitmask.
    Device {
        params: DeviceSampleParams,
        mask: Option<&'a [u32]>,
    },
    /// Backend returns host logits for this row (penalties / `logit_bias` fallback).
    HostLogits,
}

/// One slot's input row in `SlotBackend::decode_batch_sampled`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampledBatchRow<'a> {
    pub slot: usize,
    pub token: i32,
    pub position: u32,
    pub sample: RowSample<'a>,
}

/// One slot's output from `SlotBackend::decode_batch_sampled`.
#[derive(Clone, Debug, PartialEq)]
pub enum BatchOutput {
    Token(i32),
    Logits(Vec<f32>),
}

/// A free slot that could take a request.
#[derive(Clone, Copy)]
pub struct SlotCandidate {
    pub slot: usize,
    /// Prompt tokens its prefix cache would restore.
    pub restorable: usize,
    /// Whether the slot's device buffers are already allocated.
    pub allocated: bool,
    /// Larger is more recent.
    pub last_used: u64,
}

/// The slot restoring the most tokens; on a tie, an already-allocated slot,
/// then the least recently used, then the lowest index.
pub fn pick_slot(free: &[SlotCandidate]) -> Option<usize> {
    use std::cmp::Reverse;
    free.iter()
        .max_by_key(|c| (c.restorable, c.allocated, Reverse(c.last_used), Reverse(c.slot)))
        .map(|c| c.slot)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_slot_keeps_the_context() {
        assert_eq!(slot_context(1000, 1).unwrap(), 1000);
    }

    #[test]
    fn context_rounds_up_to_256() {
        assert_eq!(slot_context(4096, 4).unwrap(), 1024);
        // Integer division comes first.
        assert_eq!(slot_context(4097, 4).unwrap(), 1024);
        assert_eq!(slot_context(4100, 4).unwrap(), 1280);
    }

    #[test]
    fn context_smaller_than_the_slots_fails() {
        assert!(slot_context(3, 4).is_err());
    }

    #[test]
    fn picks_most_restorable_then_oldest() {
        let c = |slot, restorable, last_used| SlotCandidate {
            slot,
            restorable,
            allocated: true,
            last_used,
        };
        assert_eq!(pick_slot(&[c(0, 0, 1), c(1, 512, 9)]), Some(1));
        assert_eq!(pick_slot(&[c(0, 512, 9), c(1, 512, 2)]), Some(1));
        assert_eq!(pick_slot(&[]), None);
    }

    #[test]
    fn prefers_allocated_slot_on_restorable_tie() {
        let c = |slot, restorable, allocated, last_used| SlotCandidate {
            slot,
            restorable,
            allocated,
            last_used,
        };
        // Reuse allocated slot 0 over cold unallocated slot 1 when nothing is restorable.
        assert_eq!(pick_slot(&[c(0, 0, true, 5), c(1, 0, false, 0)]), Some(0));
        // Still prefer a prefix-cache hit over allocation state.
        assert_eq!(pick_slot(&[c(0, 0, true, 5), c(1, 128, false, 0)]), Some(1));
        // When all allocated slots are absent, pick the lowest unallocated slot.
        assert_eq!(pick_slot(&[c(1, 0, false, 0), c(2, 0, false, 0)]), Some(1));
    }
}
