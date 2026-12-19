//! Batched prompt chunks across server slots: one forward pass evaluates the
//! next prompt chunks of several slots (intermediate or final, each after its
//! prefix-cache restore) and returns each final chunk's greedy first token.
//!
//! Exact: on a chunk-invariant backend (`prompt_chunk_invariant`) every projection,
//! norm and FFN is per row (integer accumulation, per-row activation scales), and
//! each slot's rows attend its own cache through the same attention tile code as a
//! one-slot prefill, so every row gets the bytes a one-slot prompt chunk gives it.

use super::{CudaBackend, CudaMatmul, decode, failure, invalid, kv};
use crate::{
    Result,
    slots::{PromptChunk, PromptRow},
};
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

/// Most rows (prompt tokens over all slots) in one pass.
const MAX_ROWS: usize = 4096;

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
    /// Per segment: first row, tokens, count (position + 1), shared_prefix (64-aligned).
    pub segments: CudaSlice<i32>,
    pub rows: usize,
    pub count: usize,
    pub tiles: u32,
}

impl CudaBackend {
    /// Most prompt rows `prefill_slots` / `prefill_slot_chunks` takes in one pass; 0 when unsupported.
    pub(super) fn slot_prefill_capacity(&self) -> usize {
        let s = &self.weights.spec;
        let layer_norms = self
            .weights
            .layers
            .iter()
            .all(|l| l.q_norm.is_some() && l.k_norm.is_some());
        let supported = self.parked.len() > 1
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
        if supported { MAX_ROWS } else { 0 }
    }

    /// Lazily grows the shared activation workspace up to `MAX_ROWS` when a multi-slot
    /// prompt pass (or chunk-invariant prompt) exceeds the initial 512-token slot batch.
    pub(super) fn ensure_slot_prefill_workspace(&mut self, needed: usize) -> Result<()> {
        if needed <= super::prefill_capacity(&self.weights.spec) {
            return Ok(());
        }
        let target = MAX_ROWS.max(needed);
        self.stream.synchronize().map_err(failure)?;
        let vocabulary = self.weights.spec.info.vocab_tokens as usize;
        let had_active_graph = self.decode.as_ref().is_some_and(decode::DecodeState::has_graph);
        if had_active_graph {
            self.decode = Some(decode::DecodeState::new(&self.stream, vocabulary)?);
        }
        for parked in self.parked.iter_mut().flatten() {
            if parked.decode.as_ref().is_some_and(decode::DecodeState::has_graph) {
                parked.decode = Some(decode::DecodeState::new(&self.stream, vocabulary)?);
            }
        }
        self.verify_graphs.clear();
        if let Some(sb) = &mut self.slot_batch {
            sb.clear_graphs();
        }
        self.weights.spec.info.batch_tokens = target as u32;
        #[cfg(feature = "qtip-research")]
        let is_plt1 = self.plt1_hyb.is_some();
        #[cfg(not(feature = "qtip-research"))]
        let is_plt1 = false;
        let has_affine = self.weights.layers.iter().any(|l| l.affine.is_some());
        self.work = super::Workspace::new(
            &self.weights.spec,
            &self.stream,
            self.matmul,
            self.kv_format,
            self.sparse_kv_tokens,
            is_plt1 || has_affine,
        )?;
        if had_active_graph {
            self.capture_decode_graph()?;
        }
        Ok(())
    }

    /// Evaluates each row's prompt tokens on its slot (which must be open for a
    /// prompt and at `position`) and returns each slot's greedy next token. On
    /// failure every slot in `rows` is left failed and must be reset.
    pub(super) fn prefill_slots(&mut self, rows: &[PromptRow]) -> Result<Vec<i32>> {
        let chunks: Vec<PromptChunk> = rows
            .iter()
            .map(|r| PromptChunk {
                slot: r.slot,
                position: r.position,
                tokens: r.tokens,
                sample: true,
            })
            .collect();
        self.prefill_slot_chunks(&chunks)?
            .into_iter()
            .map(|tok| tok.ok_or_else(|| failure("missing sampled token from prefill_slots")))
            .collect()
    }

    /// Evaluates intermediate (`sample == false`) and/or final (`sample == true`) prompt
    /// chunks across slots in one pass.
    pub(super) fn prefill_slot_chunks(
        &mut self,
        rows: &[PromptChunk],
    ) -> Result<Vec<Option<i32>>> {
        let total: usize = rows.iter().map(|r| r.tokens.len()).sum();
        if rows.is_empty() || total == 0 || total > self.slot_prefill_capacity() {
            return Err(invalid("slot prompt batch size out of range"));
        }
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
        self.ensure_slot_prefill_workspace(total)?;
        let info = self.weights.spec.info.clone();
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
        if self.q6k_slot_prefill_supported() {
            self.q6k_slot_prefill_forward(&tokens)?;
        } else {
            self.force_prefill_path = true;
            let result = self.batched_prefill_inner(&tokens, 0, false, None, false, false);
            self.force_prefill_path = false;
            result?;
        }
        let next = self.greedy_segments_chunks(rows)?;
        for (row, &token) in rows.iter().zip(&next) {
            let (state, prefix, decode) = self.slot_parts(row.slot)?;
            state.finish(row.tokens.len());
            // No host logits: the slot's next turn evaluates or batches again.
            state.valid = false;
            if let Some(prefix) = prefix {
                prefix.evaluated(row.tokens, row.position as usize);
            }
            if let (Some(decode), Some(tok)) = (decode, token) {
                decode.sampled = Some(tok);
            }
            self.record_slot_live_prompt(row.slot, row.tokens, row.position as usize);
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

    /// Computes greedy next tokens for all segments with `sample == true` (skipping
    /// intermediate chunks completely, and batching 2..=16 Q6_K LM head rows on Tensor Cores).
    fn greedy_segments_chunks(&mut self, rows: &[PromptChunk]) -> Result<Vec<Option<i32>>> {
        let vocabulary = self.weights.spec.info.vocab_tokens;
        let mut sampled_positions: Vec<(usize, usize, u32)> = Vec::new();
        let mut end_row = 0usize;
        for (i, row) in rows.iter().enumerate() {
            end_row += row.tokens.len();
            if row.sample {
                let pos = row.position + row.tokens.len() as u32 - 1;
                sampled_positions.push((i, end_row - 1, pos));
            }
        }

        if sampled_positions.is_empty() {
            let mut status = [0i32];
            self.stream
                .memcpy_dtoh(&self.work.status, &mut status[..])
                .map_err(failure)?;
            self.stream.synchronize().map_err(failure)?;
            if status[0] != 0 {
                self.stream
                    .memset_zeros(&mut self.work.status)
                    .map_err(failure)?;
                return Err(failure(
                    "nonfinite router scores/logits or invalid device sample; request poisoned",
                ));
            }
            return Ok(vec![None; rows.len()]);
        }

        let width = self.weights.spec.width;
        let (out_kind, out_width) = {
            let out_tensor = self
                .weights
                .output
                .as_ref()
                .unwrap_or(&self.weights.embedding);
            (out_tensor.kind, out_tensor.width)
        };
        let k = sampled_positions.len();
        let can_dp4a_head = (1..=8).contains(&k)
            && out_kind == 14
            && out_width % 256 == 0
            && self.weights.output_norm_bias.is_none()
            && std::env::var_os("PALITO_NO_Q6K_DP4A_SLOT").is_none()
            && self.ensure_slot_batch_init().is_ok()
            && self
                .slot_batch
                .as_ref()
                .is_some_and(super::slot_batch::SlotBatch::has_q6k_kernels);
        let can_batch_mma = !can_dp4a_head
            && (2..=super::slot_batch::MAX_ROWS).contains(&k)
            && out_kind == 14
            && out_width % 256 == 0
            && self.functions.contains_key("matvec_q6k_mma16")
            && std::env::var_os("PALITO_NO_Q6K_MMA").is_none();

        if can_dp4a_head || can_batch_mma {
            self.ensure_slot_batch_outputs()?;
            // Gather the k final hidden states into work.x[0 .. k * width].
            // Since src_row >= dst_idx always (every chunk has >= 1 token), ascending
            // copies never clobber an unread source row.
            for (dst_idx, &(_, src_row, _)) in sampled_positions.iter().enumerate() {
                if src_row != dst_idx {
                    let (mut left, right) = self.work.x.split_at_mut(src_row * width);
                    let src = right.slice(..width);
                    let mut dst = left.slice_mut(dst_idx * width..(dst_idx + 1) * width);
                    self.stream.memcpy_dtod(&src, &mut dst).map_err(failure)?;
                }
            }
            let k_i32 = k as i32;
            let width_i32 = width as i32;
            let vocab_i32 = vocabulary as i32;
            let ran_dp4a = can_dp4a_head && self.slot_batch_q6k_lmhead_from_x(k)?;
            if !ran_dp4a {
                transformer_norm!(
                    self,
                    &self.work.x,
                    self.weights.output_norm.as_ref(),
                    self.weights.output_norm_bias.as_ref(),
                    k_i32,
                    width_i32,
                    self.weights.spec.epsilon
                );
                let t = self
                    .weights
                    .output
                    .as_ref()
                    .unwrap_or(&self.weights.embedding);
                let batch_logits = self.work.batch_logits.as_mut().unwrap();
                launch!(
                    self,
                    "matvec_q6k_mma16",
                    ((t.rows as u32).div_ceil(256), 1, 1); 256,
                    &t.bytes,
                    &self.work.normalized,
                    batch_logits,
                    &t.width,
                    &t.rows,
                    &k_i32
                );
            }
            {
                let batch_logits_ref = self.work.batch_logits.as_ref().unwrap();
                let batch_tokens = self.work.batch_tokens.as_mut().unwrap();
                launch!(
                    self,
                    "greedy_batch_argmax",
                    (k as u32, 1, 1),
                    batch_logits_ref,
                    &vocab_i32,
                    batch_tokens,
                    &mut self.work.status
                );
            }
            let mut next = vec![0i32; k];
            let mut status = [0i32];
            let batch_tokens = self.work.batch_tokens.as_ref().unwrap();
            self.stream
                .memcpy_dtoh(&batch_tokens.slice(..k), &mut next[..])
                .map_err(failure)?;
            self.stream
                .memcpy_dtoh(&self.work.status, &mut status[..])
                .map_err(failure)?;
            self.stream.synchronize().map_err(failure)?;
            if status[0] != 0 || next.iter().any(|&tok| tok < 0 || tok as u32 >= vocabulary) {
                self.stream
                    .memset_zeros(&mut self.work.status)
                    .map_err(failure)?;
                return Err(failure(
                    "nonfinite router scores/logits or invalid device sample; request poisoned",
                ));
            }
            let mut out = vec![None; rows.len()];
            for ((seg_idx, _, _), tok) in sampled_positions.into_iter().zip(next) {
                out[seg_idx] = Some(tok);
            }
            return Ok(out);
        }

        let count = vocabulary as i32;
        let blocks = (count as u32).div_ceil(256) as i32;
        let mut picked: CudaSlice<i32> = self.stream.alloc_zeros(k).map_err(failure)?;
        for (dst_idx, &(_, src_row, pos)) in sampled_positions.iter().enumerate() {
            self.project_logits(src_row * width)?;
            self.prepare_decode(0, pos as usize, 0)?;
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
            let mut target = picked.slice_mut(dst_idx..dst_idx + 1);
            self.stream
                .memcpy_dtod(&source, &mut target)
                .map_err(failure)?;
        }
        let mut next = vec![0i32; k];
        let mut status = [0i32];
        self.stream
            .memcpy_dtoh(&picked, &mut next[..])
            .map_err(failure)?;
        self.stream
            .memcpy_dtoh(&self.work.status, &mut status[..])
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if status[0] != 0 || next.iter().any(|&tok| tok < 0 || tok as u32 >= vocabulary) {
            self.stream
                .memset_zeros(&mut self.work.status)
                .map_err(failure)?;
            return Err(failure(
                "nonfinite router scores/logits or invalid device sample; request poisoned",
            ));
        }
        let mut out = vec![None; rows.len()];
        for ((seg_idx, _, _), tok) in sampled_positions.into_iter().zip(next) {
            out[seg_idx] = Some(tok);
        }
        Ok(out)
    }

    /// Leading 64-aligned prefix length shared byte-for-byte across all segments in `rows`.
    fn shared_prefill_prefix(&self, rows: &[PromptChunk]) -> usize {
        if rows.len() < 2 {
            return 0;
        }
        let cache = |slot: usize| {
            if slot == self.active_slot {
                self.prefix.as_ref()
            } else {
                self.parked
                    .get(slot)
                    .and_then(Option::as_ref)
                    .and_then(|p| p.prefix.as_ref())
            }
        };
        let exact = self.exact_slot_prefix();
        let Some(first) = cache(rows[0].slot) else {
            return 0;
        };
        let mut shared = rows.iter().map(|r| r.position as usize).min().unwrap_or(0);
        for row in &rows[1..] {
            let Some(other) = cache(row.slot) else {
                return 0;
            };
            shared = shared.min(first.shared_with(other, exact));
        }
        (shared / 64) * 64
    }

    /// Uploads row positions, per-row and per-segment cache tables.
    fn prepare_slot_prefill(&mut self, rows: &[PromptChunk]) -> Result<()> {
        let layers = self.keys.len();
        let total: usize = rows.iter().map(|r| r.tokens.len()).sum();
        let segments = rows.len();
        let shared_prefix = self.shared_prefill_prefix(rows) as i32;
        let mut positions = Vec::with_capacity(total);
        let mut row_keys = vec![0u64; layers * total];
        let mut row_values = vec![0u64; layers * total];
        let mut segment_keys = vec![0u64; layers * segments];
        let mut segment_values = vec![0u64; layers * segments];
        let mut table = Vec::with_capacity(4 * segments);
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
            let seg_shared = if s == 0 { 0 } else { shared_prefix };
            table.extend([
                first as i32,
                n as i32,
                row.position as i32 + 1,
                seg_shared,
            ]);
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
