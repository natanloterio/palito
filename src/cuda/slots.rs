//! Several sequences on one device. Weights, kernels and the workspace are
//! shared; each slot owns its K/V, logits, position, prefix cache and decode
//! graph. The active slot's state lives in the backend's own fields, so the
//! numerical code does not know slots exist.

use super::{CudaBackend, State, decode, failure, invalid, kv, paged_kv, prefix};
use crate::{Result, slots::SlotBackend};
use cudarc::driver::{CudaSlice, CudaStream};
use std::{mem::swap, sync::Arc};

/// Partition `n` decode rows into chunks of size `<= cap` (with `cap >= 2`).
///
/// - For `n <= cap`: single chunk `[n]` (zero-overhead pass-through).
/// - For `n > cap`: splits into chunks of at most `cap` while avoiding a 1-row tail
///   (since `decode_slots` / `decode_slots_sampled` require `chunk.len() >= 2`).
///   When `n % cap == 1` and `cap >= 3`, the final two chunks become `[cap - 1, 2]`
///   (e.g. `17 -> [15, 2]`, `32 -> [16, 16]`, `33 -> [16, 15, 2]`, `64 -> [16, 16, 16, 16]`).
pub(super) fn tile_decode_batch_lens(n: usize, cap: usize) -> Vec<usize> {
    if n == 0 || cap == 0 {
        return Vec::new();
    }
    if n <= cap {
        return vec![n];
    }
    let full = n / cap;
    let rem = n % cap;
    if rem == 0 {
        return vec![cap; full];
    }
    if rem == 1 && cap >= 3 {
        let mut out = Vec::with_capacity(full + 1);
        out.resize(full - 1, cap);
        out.push(cap - 1);
        out.push(2);
        return out;
    }
    let mut out = Vec::with_capacity(full + 1);
    out.resize(full, cap);
    out.push(rem);
    out
}

/// The state of a slot that is not active.
pub(super) struct ParkedSlot {
    // First: its graph holds raw addresses of the buffers below.
    pub(super) decode: Option<decode::DecodeState>,
    pub(super) keys: Vec<kv::KvBuffer>,
    pub(super) values: Vec<kv::KvBuffer>,
    pub(super) paged_seq: Option<paged_kv::SequenceKvState>,
    k_bounds: Vec<CudaSlice<u16>>,
    quest_built_pages: usize,
    logits: Vec<f32>,
    pub(super) state: State,
    pub(super) prefix: Option<prefix::PrefixCache>,
    pub(super) prompt_open: bool,
}

/// What to allocate for each slot beyond the first.
pub(super) struct SlotShape {
    pub slots: usize,
    pub layers: usize,
    pub kv_elements: usize,
    pub k_bounds_elements: usize,
    pub vocabulary: usize,
    pub kv_format: kv::KvFormat,
    pub decode_graph: bool,
    pub prefix_cache: bool,
}

/// One entry per slot; slot 0 starts active, so its entry is empty.
pub(super) fn park_slots(
    stream: &Arc<CudaStream>,
    shape: &SlotShape,
    paged_arena: Option<&paged_kv::PagedKvArena>,
) -> Result<Vec<Option<ParkedSlot>>> {
    let mut parked = vec![];
    parked.push(None);
    for _ in 1..shape.slots {
        parked.push(Some(new_slot(stream, shape, paged_arena)?));
    }
    Ok(parked)
}

fn new_slot(
    stream: &Arc<CudaStream>,
    shape: &SlotShape,
    paged_arena: Option<&paged_kv::PagedKvArena>,
) -> Result<ParkedSlot> {
    let (keys, values, paged_seq) = if let Some(arena) = paged_arena {
        (Vec::new(), Vec::new(), Some(arena.new_sequence()?))
    } else {
        let buffers = || {
            (0..shape.layers)
                .map(|_| kv::KvBuffer::zeros(stream, shape.kv_elements, shape.kv_format))
                .collect::<Result<Vec<_>>>()
        };
        (buffers()?, buffers()?, None)
    };
    let k_bounds = if shape.k_bounds_elements > 0 {
        (0..shape.layers)
            .map(|_| stream.alloc_zeros::<u16>(shape.k_bounds_elements).map_err(failure))
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    Ok(ParkedSlot {
        decode: shape
            .decode_graph
            .then(|| decode::DecodeState::new(stream, shape.vocabulary))
            .transpose()?,
        keys,
        values,
        paged_seq,
        k_bounds,
        quest_built_pages: 0,
        logits: vec![0.0; shape.vocabulary],
        state: State::default(),
        prefix: (shape.prefix_cache && paged_arena.is_none()).then(prefix::PrefixCache::default),
        prompt_open: false,
    })
}

impl CudaBackend {
    /// Makes `slot` the active one, latching any unread status failure on actual switches.
    fn activate(&mut self, slot: usize) -> Result<()> {
        if slot >= self.parked.len() {
            return Err(invalid("slot out of range"));
        }
        if slot == self.active_slot {
            return Ok(());
        }
        // An unread speculative replay may have set the shared status word after the
        // outgoing slot's last turn; latch it onto that slot and clear before switching.
        // The DtoH + synchronize below orders all prior work on `self.stream`.
        let mut status = [0i32];
        self.stream
            .memcpy_dtoh(&self.work.status, &mut status[..])
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if status[0] != 0 {
            self.state.failed = true;
            self.stream
                .memset_zeros(&mut self.work.status)
                .map_err(failure)?;
        }
        let mut next = self.parked[slot]
            .take()
            .ok_or_else(|| failure("slot state missing"))?;
        swap(&mut self.decode, &mut next.decode);
        swap(&mut self.keys, &mut next.keys);
        swap(&mut self.values, &mut next.values);
        swap(&mut self.paged_seq, &mut next.paged_seq);
        swap(&mut self.k_bounds, &mut next.k_bounds);
        swap(&mut self.quest_built_pages, &mut next.quest_built_pages);
        swap(&mut self.logits, &mut next.logits);
        swap(&mut self.state, &mut next.state);
        swap(&mut self.prefix, &mut next.prefix);
        swap(&mut self.prompt_open, &mut next.prompt_open);
        self.parked[self.active_slot] = Some(next);
        self.active_slot = slot;
        Ok(())
    }

    /// Before the active slot restores `prompt`: when another slot's prefix cache
    /// restores more of it, copies that slot's K/V rows and cache over this slot's.
    /// The bytes are what this slot would have computed (same tokens, positions and
    /// prefill chunks, or any chunks when prompt evaluation is chunk-invariant), so
    /// the result is exactly the uncached one.
    pub(super) fn adopt_shared_prefix(&mut self, prompt: &[i32]) -> Result<usize> {
        let exact = self.prompt_chunk_invariant();
        let Some(own) = self.prefix.as_ref().map(|p| p.restorable(prompt, exact)) else {
            return Ok(0);
        };
        let best = self
            .parked
            .iter()
            .enumerate()
            .filter_map(|(slot, parked)| {
                let cache = parked.as_ref()?.prefix.as_ref()?;
                Some((cache.restorable(prompt, exact), slot))
            })
            .max();
        let Some((rows, slot)) = best.filter(|&(rows, _)| rows > own) else {
            return Ok(0);
        };
        let row_width = self.weights.spec.kv_heads * self.weights.spec.dim;
        let source = self.parked[slot].as_ref().expect("filtered above");
        for (layer, (keys, values)) in self.keys.iter_mut().zip(&mut self.values).enumerate() {
            keys.copy_prefix_from(&self.stream, &source.keys[layer], rows, row_width)?;
            values.copy_prefix_from(&self.stream, &source.values[layer], rows, row_width)?;
        }
        self.prefix.clone_from(&source.prefix);
        Ok(rows)
    }

    /// Marks the shared status word as a failed kernel would.
    #[doc(hidden)]
    pub fn poison_status_for_test(&mut self) -> Result<()> {
        self.stream
            .memcpy_htod(&[1], &mut self.work.status.slice_mut(..1))
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)
    }

    /// Resets `slot` for a prompt and restores its longest available cached prefix
    /// (adopting from any other slot asynchronously on `self.stream` without CPU syncs
    /// or single-token decode graph captures).
    fn restore_slot_prompt_inner(&mut self, slot: usize, prompt: &[i32]) -> Result<usize> {
        if slot >= self.parked.len() {
            return Err(invalid("slot out of range"));
        }
        self.clear_slot_live_prompt(slot);
        if self.paged_kv.is_some() {
            let use_radix = self.paged_prefix_cache;
            if slot == self.active_slot {
                self.stream
                    .memset_zeros(&mut self.work.status)
                    .map_err(failure)?;
                self.state = State::default();
                self.diagnostic = None;
                if let Some(decode) = &mut self.decode {
                    decode.sampled = None;
                }
                self.quest_built_pages = 0;
                self.prompt_history.clear();
                self.eagle3_pending_start = 0;
                self.prompt_open = true;
                let arena = self.paged_kv.as_mut().unwrap();
                let seq = self
                    .paged_seq
                    .as_mut()
                    .ok_or_else(|| failure("active slot paged KV state missing"))?;
                let restored = arena.restore_sequence_from_prefix_into(seq, prompt, use_radix)?;
                self.state.position = restored;
                return Ok(restored);
            }
            let arena = self.paged_kv.as_mut().unwrap();
            let parked = self.parked[slot]
                .as_mut()
                .ok_or_else(|| failure("slot state missing"))?;
            parked.state = State::default();
            if let Some(decode) = &mut parked.decode {
                decode.sampled = None;
            }
            parked.quest_built_pages = 0;
            parked.prompt_open = true;
            let seq = parked
                .paged_seq
                .as_mut()
                .ok_or_else(|| failure("parked slot paged KV state missing"))?;
            let restored = arena.restore_sequence_from_prefix_into(seq, prompt, use_radix)?;
            parked.state.position = restored;
            return Ok(restored);
        }
        if !self.k_bounds.is_empty() || self.eagle3.is_some() {
            self.activate(slot)?;
            crate::backend::Backend::reset(self)?;
            return crate::backend::Backend::restore_prefix(self, prompt);
        }
        let exact = self.slot_prefix_is_exact();
        if slot == self.active_slot {
            self.stream
                .memset_zeros(&mut self.work.status)
                .map_err(failure)?;
            self.state = State::default();
            self.diagnostic = None;
            if let Some(decode) = &mut self.decode {
                decode.sampled = None;
            }
            self.quest_built_pages = 0;
            self.prompt_history.clear();
            self.eagle3_pending_start = 0;
            self.prompt_open = true;
            if self.prefix.is_none() {
                return Ok(0);
            }
            self.adopt_shared_prefix(prompt)?;
            let restored = self
                .prefix
                .as_mut()
                .expect("checked above")
                .restore(prompt, exact);
            self.state.position = restored;
            return Ok(restored);
        }

        let has_prefix = {
            let parked = self.parked[slot]
                .as_mut()
                .ok_or_else(|| failure("slot state missing"))?;
            parked.state = State::default();
            if let Some(decode) = &mut parked.decode {
                decode.sampled = None;
            }
            parked.quest_built_pages = 0;
            parked.prompt_open = true;
            parked.prefix.is_some()
        };
        if !has_prefix {
            return Ok(0);
        }
        let own = self.parked[slot]
            .as_ref()
            .and_then(|p| p.prefix.as_ref())
            .map_or(0, |p| p.restorable(prompt, exact));
        let mut best: Option<(usize, usize)> = self
            .prefix
            .as_ref()
            .map(|p| (p.restorable(prompt, exact), self.active_slot));
        for (other, parked) in self.parked.iter().enumerate() {
            if other == slot {
                continue;
            }
            if let Some(cache) = parked.as_ref().and_then(|p| p.prefix.as_ref()) {
                let rows = cache.restorable(prompt, exact);
                if best.is_none_or(|(b_rows, _)| rows > b_rows) {
                    best = Some((rows, other));
                }
            }
        }
        if let Some((rows, src_slot)) = best.filter(|&(rows, _)| rows > own) {
            let row_width = self.weights.spec.kv_heads * self.weights.spec.dim;
            if src_slot == self.active_slot {
                let dest = self.parked[slot]
                    .as_mut()
                    .ok_or_else(|| failure("slot state missing"))?;
                for layer in 0..self.keys.len() {
                    dest.keys[layer].copy_prefix_from(
                        &self.stream,
                        &self.keys[layer],
                        rows,
                        row_width,
                    )?;
                    dest.values[layer].copy_prefix_from(
                        &self.stream,
                        &self.values[layer],
                        rows,
                        row_width,
                    )?;
                }
                dest.prefix.clone_from(&self.prefix);
            } else if src_slot < slot {
                let (left, right) = self.parked.split_at_mut(slot);
                let src = left[src_slot]
                    .as_ref()
                    .ok_or_else(|| failure("slot state missing"))?;
                let dest = right[0]
                    .as_mut()
                    .ok_or_else(|| failure("slot state missing"))?;
                for layer in 0..src.keys.len() {
                    dest.keys[layer].copy_prefix_from(
                        &self.stream,
                        &src.keys[layer],
                        rows,
                        row_width,
                    )?;
                    dest.values[layer].copy_prefix_from(
                        &self.stream,
                        &src.values[layer],
                        rows,
                        row_width,
                    )?;
                }
                dest.prefix.clone_from(&src.prefix);
            } else {
                let (left, right) = self.parked.split_at_mut(src_slot);
                let dest = left[slot]
                    .as_mut()
                    .ok_or_else(|| failure("slot state missing"))?;
                let src = right[0]
                    .as_ref()
                    .ok_or_else(|| failure("slot state missing"))?;
                for layer in 0..src.keys.len() {
                    dest.keys[layer].copy_prefix_from(
                        &self.stream,
                        &src.keys[layer],
                        rows,
                        row_width,
                    )?;
                    dest.values[layer].copy_prefix_from(
                        &self.stream,
                        &src.values[layer],
                        rows,
                        row_width,
                    )?;
                }
                dest.prefix.clone_from(&src.prefix);
            }
        }
        let parked = self.parked[slot]
            .as_mut()
            .ok_or_else(|| failure("slot state missing"))?;
        let restored = parked
            .prefix
            .as_mut()
            .expect("checked above")
            .restore(prompt, exact);
        parked.state.position = restored;
        Ok(restored)
    }

    fn finish_slot_prompt_inner(&mut self, slot: usize, prompt: &[i32]) -> Result<()> {
        if slot >= self.parked.len() {
            return Err(invalid("slot out of range"));
        }
        if slot == self.active_slot {
            return crate::backend::Backend::store_prefix(self, prompt);
        }
        let parked = self.parked[slot]
            .as_mut()
            .ok_or_else(|| failure("slot state missing"))?;
        parked.prompt_open = false;
        if let Some(prefix) = &mut parked.prefix {
            prefix.store(prompt);
        }
        Ok(())
    }
}

impl SlotBackend for CudaBackend {
    fn slot_count(&self) -> usize {
        self.parked.len()
    }

    fn select_slot(&mut self, slot: usize) -> Result<()> {
        if self.slot_prefill_capacity() >= 2048
            && self.weights.spec.info.context_tokens >= 2048
            && (self.weights.spec.info.batch_tokens as usize) < 2048
        {
            self.ensure_slot_prefill_workspace(4096)?;
        }
        if self.slot_batch_capacity() >= 2 && self.weights.spec.info.context_tokens >= 2048 {
            self.ensure_slot_batch_init()?;
            self.ensure_slot_batch_outputs()?;
        }
        self.activate(slot)?;
        // Slot 0's graph is captured at open, the others on first use (skipped in paged-KV mode).
        if self.paged_kv.is_none() && self.decode.as_ref().is_some_and(|d| !d.has_graph()) {
            self.capture_decode_graph()?;
        }
        Ok(())
    }

    fn restorable(&self, slot: usize, prompt: &[i32]) -> usize {
        if let Some(arena) = &self.paged_kv {
            return if self.paged_prefix_cache {
                arena.radix.restorable_prefix_len(prompt)
            } else {
                0
            };
        }
        let cache = if slot == self.active_slot {
            self.prefix.as_ref()
        } else {
            self.parked
                .get(slot)
                .and_then(Option::as_ref)
                .and_then(|parked| parked.prefix.as_ref())
        };
        let exact = self.slot_prefix_is_exact();
        cache.map_or(0, |cache| cache.restorable(prompt, exact))
    }

    fn abandon_slot(&mut self, slot: usize) -> Result<()> {
        self.clear_slot_live_prompt(slot);
        self.activate(slot)?;
        crate::backend::Backend::reset(self)?;
        if let Some(prefix) = &mut self.prefix {
            *prefix = prefix::PrefixCache::default();
        }
        Ok(())
    }

    fn device_alive(&mut self) -> Result<()> {
        self.stream.synchronize().map_err(failure)
    }

    fn batch_capacity(&self) -> usize {
        let cap = self.slot_batch_capacity();
        if cap >= 2 {
            self.parked.len().min(crate::slots::MAX_SLOTS as usize)
        } else {
            cap
        }
    }

    fn decode_batch(&mut self, rows: &[crate::slots::BatchRow]) -> Result<Vec<i32>> {
        let cap = self.slot_batch_capacity();
        if cap < 2 || rows.len() <= cap {
            return self.decode_slots(rows);
        }
        let mut out = Vec::with_capacity(rows.len());
        let mut offset = 0;
        for len in tile_decode_batch_lens(rows.len(), cap) {
            out.extend(self.decode_slots(&rows[offset..offset + len])?);
            offset += len;
        }
        Ok(out)
    }

    fn supports_sampled_batch(&self) -> bool {
        self.slot_sample_supported()
    }

    fn decode_batch_sampled(
        &mut self,
        rows: &[crate::slots::SampledBatchRow<'_>],
    ) -> Result<Vec<crate::slots::BatchOutput>> {
        let cap = self.slot_batch_capacity();
        if cap < 2 || rows.len() <= cap {
            return self.decode_slots_sampled(rows);
        }
        let mut out = Vec::with_capacity(rows.len());
        let mut offset = 0;
        for len in tile_decode_batch_lens(rows.len(), cap) {
            out.extend(self.decode_slots_sampled(&rows[offset..offset + len])?);
            offset += len;
        }
        Ok(out)
    }

    fn prompt_batch_capacity(&self) -> usize {
        self.slot_prefill_capacity()
    }

    fn prefill_batch(&mut self, rows: &[crate::slots::PromptRow]) -> Result<Vec<i32>> {
        self.prefill_slots(rows)
    }

    fn restore_slot_prompt(&mut self, slot: usize, prompt: &[i32]) -> Result<usize> {
        self.restore_slot_prompt_inner(slot, prompt)
    }

    fn finish_slot_prompt(&mut self, slot: usize, prompt: &[i32]) -> Result<()> {
        self.finish_slot_prompt_inner(slot, prompt)
    }

    fn prompt_chunk_invariant_slots(&self) -> bool {
        self.slot_prefix_is_exact()
    }

    fn supports_prompt_chunks(&self) -> bool {
        self.slot_prefill_capacity() > 0
    }

    fn prefill_chunks(
        &mut self,
        chunks: &[crate::slots::PromptChunk],
    ) -> Result<Vec<Option<i32>>> {
        self.prefill_slot_chunks(chunks)
    }

    fn prefill_chunks_sampled(
        &mut self,
        chunks: &[crate::slots::SampledPromptChunk<'_>],
    ) -> Result<Vec<Option<crate::slots::BatchOutput>>> {
        self.prefill_slot_chunks_sampled(chunks)
    }

    fn peek_prefix_len(&self, prompt: &[i32]) -> usize {
        if let Some(arena) = &self.paged_kv {
            return if self.paged_prefix_cache {
                arena.peek_prefix_len(prompt)
            } else {
                0
            };
        }
        let exact = self.slot_prefix_is_exact();
        let mut best = self
            .prefix
            .as_ref()
            .map_or(0, |cache| cache.restorable(prompt, exact));
        for parked in self.parked.iter().flatten() {
            if let Some(cache) = &parked.prefix {
                best = best.max(cache.restorable(prompt, exact));
            }
        }
        best
    }

    fn supports_overlap_decode(&self) -> bool {
        self.slot_overlap_supported()
    }

    fn launch_decode_batch_overlap(
        &mut self,
        rows: &[crate::slots::SampledBatchRow<'_>],
        from_prev_ring: Option<usize>,
    ) -> Result<crate::slots::OverlapStep> {
        self.launch_decode_slots_overlap(rows, from_prev_ring)
    }

    fn collect_decode_batch_overlap(
        &mut self,
        step: crate::slots::OverlapStep,
    ) -> Result<Vec<i32>> {
        self.collect_decode_slots_overlap(step)
    }

    fn rollback_slot_position(&mut self, slot: usize, steps: usize) -> Result<()> {
        self.rollback_slot_pos(slot, steps)
    }
}

#[cfg(test)]
mod tests {
    use super::tile_decode_batch_lens;

    #[test]
    fn tile_decode_batch_lens_covers_2_to_64_without_singleton_tails() {
        for n in 2..=64 {
            let chunks = tile_decode_batch_lens(n, 16);
            assert!(!chunks.is_empty(), "n={n}");
            assert_eq!(chunks.iter().sum::<usize>(), n, "n={n}, chunks={chunks:?}");
            for &len in &chunks {
                assert!(
                    (2..=16).contains(&len),
                    "n={n} produced invalid chunk len {len} in {chunks:?}"
                );
            }
            if n <= 16 {
                assert_eq!(chunks, vec![n], "n={n} must be single pass-through chunk");
            }
        }
        assert_eq!(tile_decode_batch_lens(17, 16), vec![15, 2]);
        assert_eq!(tile_decode_batch_lens(32, 16), vec![16, 16]);
        assert_eq!(tile_decode_batch_lens(33, 16), vec![16, 15, 2]);
        assert_eq!(tile_decode_batch_lens(49, 16), vec![16, 16, 15, 2]);
        assert_eq!(tile_decode_batch_lens(64, 16), vec![16, 16, 16, 16]);
    }
}
