//! Batched last prompt chunks across server slots: one forward pass evaluates the
//! remaining prompt tokens of several slots (each after its prefix-cache restore)
//! and returns each slot's greedy first token.
//!
//! Exact: on a chunk-invariant backend (`prompt_chunk_invariant`) every projection,
//! norm and FFN is per row (integer accumulation, per-row activation scales), and
//! each slot's rows attend its own cache through the same attention tile code as a
//! one-slot prefill, so every row gets the bytes a one-slot prompt chunk gives it.
//! The LM head and greedy pick run per slot with the one-slot kernels.

use super::{CudaBackend, CudaMatmul, failure, invalid, kv};
use crate::{Result, slots::PromptRow};
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

/// Most rows (prompt tokens over all slots) in one pass.
const MAX_ROWS: usize = 1024;

/// Device tables of one multi-slot prompt pass.
pub(super) struct SlotPrefill {
    /// Per row: its position.
    pub positions: CudaSlice<i32>,
    /// Per layer, per row: the base address of the row's slot cache.
    pub row_keys: CudaSlice<u64>,
    pub row_values: CudaSlice<u64>,
    /// Per layer, per slot segment: the slot's cache base.
    pub segment_keys: CudaSlice<u64>,
    pub segment_values: CudaSlice<u64>,
    /// Per segment: first row, tokens, count (position + 1).
    pub segments: CudaSlice<i32>,
    pub rows: usize,
    pub count: usize,
    pub tiles: u32,
}

impl CudaBackend {
    /// Most prompt rows `prefill_slots` takes in one pass; 0 when unsupported.
    pub(super) fn slot_prefill_capacity(&self) -> usize {
        let s = &self.weights.spec;
        let layer_norms = self
            .weights
            .layers
            .iter()
            .all(|l| l.q_norm.is_some() && l.k_norm.is_some());
        let supported = self.parked.len() > 1
            && self.prompt_chunk_invariant()
            && self.matmul == CudaMatmul::Int8Fast
            && self.kv_format == kv::KvFormat::F16
            && self.decode.is_some()
            && s.dim == 128
            && s.rotary_dim == s.dim
            && s.experts == 0
            && s.kv_heads > 0
            && s.heads == 4 * s.kv_heads
            && layer_norms
            && s.attention_scale.is_none()
            && self.weights.rope_factors.is_none()
            && self.weights.embedding_norm.is_none()
            && self.weights.position_embedding.is_none()
            && self.weights.gemma.is_none()
            && self.eagle3.is_none()
            && self.sparse_kv_tokens.is_none()
            && self.k_bounds.is_empty()
            && self.diagnostic.is_none()
            && ["attention_prefill_slots", "qkv_rope_cache_slots"]
                .iter()
                .all(|name| self.functions.contains_key(name))
            && std::env::var_os("PALITO_NO_SLOT_PREFILL").is_none();
        if supported {
            MAX_ROWS.min(super::prefill_capacity(s)).min(2048)
        } else {
            0
        }
    }

    /// Evaluates each row's prompt tokens on its slot (which must be open for a
    /// prompt and at `position`) and returns each slot's greedy next token. On
    /// failure every slot in `rows` is left failed and must be reset.
    pub(super) fn prefill_slots(&mut self, rows: &[PromptRow]) -> Result<Vec<i32>> {
        let total: usize = rows.iter().map(|r| r.tokens.len()).sum();
        if rows.is_empty() || total > self.slot_prefill_capacity() {
            return Err(invalid("slot prompt batch size out of range"));
        }
        let info = self.weights.spec.info.clone();
        for (i, row) in rows.iter().enumerate() {
            if rows[..i].iter().any(|other| other.slot == row.slot) {
                return Err(invalid("slot prompt batch repeats a slot"));
            }
            let open = if row.slot == self.active_slot {
                self.prompt_open
            } else {
                self.parked
                    .get(row.slot)
                    .and_then(Option::as_ref)
                    .is_some_and(|p| p.prompt_open)
            };
            if !open {
                return Err(invalid("slot prompt batch row is not a prompt"));
            }
        }
        self.stream.synchronize().map_err(failure)?;
        for row in rows {
            let (state, prefix, decode) = self.slot_parts(row.slot)?;
            state.begin(row.tokens, row.position, &info)?;
            if let Some(prefix) = prefix {
                prefix.overwrite(row.position as usize);
            }
            if let Some(decode) = decode {
                decode.sampled = None;
            }
        }
        self.prepare_slot_prefill(rows)?;
        let tokens: Vec<i32> = rows.iter().flat_map(|r| r.tokens.iter().copied()).collect();
        self.force_prefill_path = true;
        let result = self.batched_prefill_inner(&tokens, 0, false, None, false, false);
        self.force_prefill_path = false;
        result?;
        let next = self.greedy_segments(rows)?;
        for (row, &token) in rows.iter().zip(&next) {
            let (state, prefix, decode) = self.slot_parts(row.slot)?;
            state.finish(row.tokens.len());
            // No host logits: the slot's next turn evaluates or batches again.
            state.valid = false;
            if let Some(prefix) = prefix {
                prefix.evaluated(row.tokens, row.position as usize);
            }
            if let Some(decode) = decode {
                decode.sampled = Some(token);
            }
        }
        Ok(next)
    }

    fn slot_parts(
        &mut self,
        slot: usize,
    ) -> Result<(
        &mut crate::reference::state::State,
        Option<&mut super::prefix::PrefixCache>,
        Option<&mut super::decode::DecodeState>,
    )> {
        if slot == self.active_slot {
            return Ok((&mut self.state, self.prefix.as_mut(), self.decode.as_mut()));
        }
        let parked = self
            .parked
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| invalid("slot out of range"))?;
        Ok((&mut parked.state, parked.prefix.as_mut(), parked.decode.as_mut()))
    }

    /// The one-slot LM head and greedy pick on each segment's last row.
    fn greedy_segments(&mut self, rows: &[PromptRow]) -> Result<Vec<i32>> {
        let width = self.weights.spec.width;
        let vocabulary = self.weights.spec.info.vocab_tokens;
        let count = vocabulary as i32;
        let blocks = (count as u32).div_ceil(256) as i32;
        let mut picked: CudaSlice<i32> = self.stream.alloc_zeros(rows.len()).map_err(failure)?;
        let mut last = 0usize;
        for (i, row) in rows.iter().enumerate() {
            last += row.tokens.len();
            self.project_logits((last - 1) * width)?;
            // greedy_finish writes tokens[control[2]] and advances the control word.
            let position = row.position as usize + row.tokens.len() - 1;
            self.prepare_decode(0, position, 0)?;
            let decode = self
                .decode
                .as_mut()
                .ok_or_else(|| failure("decode state missing"))?;
            launch!(
                self,
                "greedy_partials",
                (blocks as u32, 1, 1),
                &self.work.logits,
                &count,
                &mut decode.scores,
                &mut decode.ids,
                &mut self.work.status
            );
            launch!(
                self,
                "greedy_finish",
                (1, 1, 1),
                &decode.scores,
                &decode.ids,
                &blocks,
                &mut decode.control,
                &mut decode.tokens,
                &mut self.work.status
            );
            let source = decode.tokens.slice(0..1);
            let mut target = picked.slice_mut(i..i + 1);
            self.stream
                .memcpy_dtod(&source, &mut target)
                .map_err(failure)?;
        }
        let mut next = vec![0i32; rows.len()];
        let mut status = [0i32];
        self.stream.memcpy_dtoh(&picked, &mut next[..]).map_err(failure)?;
        self.stream
            .memcpy_dtoh(&self.work.status, &mut status[..])
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if status[0] != 0 || next.iter().any(|&t| t < 0 || t as u32 >= vocabulary) {
            self.stream
                .memset_zeros(&mut self.work.status)
                .map_err(failure)?;
            return Err(failure(
                "nonfinite router scores/logits or invalid device sample; request poisoned",
            ));
        }
        Ok(next)
    }

    /// Uploads row positions, per-row and per-segment cache tables.
    fn prepare_slot_prefill(&mut self, rows: &[PromptRow]) -> Result<()> {
        let layers = self.keys.len();
        let total: usize = rows.iter().map(|r| r.tokens.len()).sum();
        let segments = rows.len();
        let mut positions = Vec::with_capacity(total);
        let mut row_keys = vec![0u64; layers * total];
        let mut row_values = vec![0u64; layers * total];
        let mut segment_keys = vec![0u64; layers * segments];
        let mut segment_values = vec![0u64; layers * segments];
        let mut table = Vec::with_capacity(3 * segments);
        let mut first = 0usize;
        let mut tiles = 1u32;
        for (s, row) in rows.iter().enumerate() {
            let (k, v) = if row.slot == self.active_slot {
                (&self.keys, &self.values)
            } else {
                let parked = self.parked[row.slot]
                    .as_ref()
                    .ok_or_else(|| invalid("slot out of range"))?;
                (&parked.keys, &parked.values)
            };
            let n = row.tokens.len();
            for layer in 0..layers {
                let (key, value) = (
                    k[layer].device_address(&self.stream),
                    v[layer].device_address(&self.stream),
                );
                segment_keys[layer * segments + s] = key;
                segment_values[layer * segments + s] = value;
                for r in first..first + n {
                    row_keys[layer * total + r] = key;
                    row_values[layer * total + r] = value;
                }
            }
            positions.extend((0..n).map(|i| row.position as i32 + i as i32));
            table.extend([first as i32, n as i32, row.position as i32 + 1]);
            tiles = tiles.max((n as u32).div_ceil(16));
            first += n;
        }
        let upload = |data: &[u64]| self.stream.clone_htod(data).map_err(failure);
        let prefill = SlotPrefill {
            row_keys: upload(&row_keys)?,
            row_values: upload(&row_values)?,
            segment_keys: upload(&segment_keys)?,
            segment_values: upload(&segment_values)?,
            positions: self.stream.clone_htod(&positions).map_err(failure)?,
            segments: self.stream.clone_htod(&table).map_err(failure)?,
            rows: total,
            count: segments,
            tiles,
        };
        self.slot_prefill = Some(prefill);
        Ok(())
    }
}
