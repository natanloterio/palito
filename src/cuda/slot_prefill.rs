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
    slots::{BatchOutput, PromptChunk, PromptRow, RowSample, SampledPromptChunk},
};
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

/// Most rows (prompt tokens over all slots) in one pass.
const MAX_ROWS: usize = 4096;

/// Paged FP16 device tables for one multi-slot prompt pass when `PagedKvArena` is active.
pub(super) struct PagedSlotPrefill {
    /// Per segment: `[segments, max_blocks_per_seq]` physical page IDs.
    pub block_tables: CudaSlice<i32>,
    /// Per row: segment index `0..segments` into `block_tables`.
    pub row_slot_idx: CudaSlice<i32>,
    /// `max(ceil(seg_tokens / 8))` across segments for `paged_attention_prefill_slots_fp16`.
    pub max_q_tiles_8: u32,
}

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
    /// Present when `CudaBackend::paged_kv` is active (replaces contiguous `row_keys`/`segment_keys`).
    pub paged: Option<PagedSlotPrefill>,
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
        } else if self.q8_0_slot_prefill_supported() {
            self.q8_0_slot_prefill_forward(&tokens)?;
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

    /// Evaluates intermediate (`sample == None`) and/or final (`sample == Some(..)`) prompt
    /// chunks across slots in one pass, sampling or returning host logits for final chunks.
    pub(super) fn prefill_slot_chunks_sampled(
        &mut self,
        rows: &[SampledPromptChunk<'_>],
    ) -> Result<Vec<Option<BatchOutput>>> {
        if !self.slot_sample_supported() {
            return Err(invalid("sampled slot batching disabled"));
        }
        let total: usize = rows.iter().map(|r| r.tokens.len()).sum();
        if rows.is_empty() || total == 0 || total > self.slot_prefill_capacity() {
            return Err(invalid("slot prompt batch size out of range"));
        }
        let mask_words = (self.weights.spec.info.vocab_tokens as usize).div_ceil(32);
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
            if let Some(RowSample::Device {
                mask: Some(words), ..
            }) = row.sample
                && words.len() < mask_words
            {
                return Err(invalid("slot sample mask shorter than vocabulary"));
            }
        }
        let any_sampled = rows.iter().any(|r| r.sample.is_some());
        self.ensure_slot_prefill_workspace(total)?;
        if any_sampled {
            self.ensure_slot_batch_outputs()?;
            self.ensure_slot_sample_runtime()?;
        }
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
        let plain_chunks: Vec<PromptChunk<'_>> = rows
            .iter()
            .map(|r| PromptChunk {
                slot: r.slot,
                position: r.position,
                tokens: r.tokens,
                sample: r.sample.is_some(),
            })
            .collect();
        self.prepare_slot_prefill(&plain_chunks)?;
        let tokens: Vec<i32> = rows.iter().flat_map(|r| r.tokens.iter().copied()).collect();
        if self.q6k_slot_prefill_supported() {
            self.q6k_slot_prefill_forward(&tokens)?;
        } else if self.q8_0_slot_prefill_supported() {
            self.q8_0_slot_prefill_forward(&tokens)?;
        } else {
            self.force_prefill_path = true;
            let result = self.batched_prefill_inner(&tokens, 0, false, None, false, false);
            self.force_prefill_path = false;
            result?;
        }

        let mut sampled_positions: Vec<(usize, usize, RowSample<'_>)> = Vec::new();
        let mut end_row = 0usize;
        for (i, row) in rows.iter().enumerate() {
            end_row += row.tokens.len();
            if let Some(sample) = row.sample {
                sampled_positions.push((i, end_row - 1, sample));
            }
        }

        let out = if sampled_positions.is_empty() {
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
            vec![None; rows.len()]
        } else {
            let width = self.weights.spec.width;
            let mut out: Vec<Option<BatchOutput>> = vec![None; rows.len()];
            for chunk in sampled_positions.chunks(super::slot_batch::MAX_ROWS) {
                // Gather this chunk's final hidden states into work.x[0 .. chunk.len() * width].
                // Every prompt chunk has >= 1 token, so src_row >= offset + dst_idx >= dst_idx,
                // and later chunks have src_row >= MAX_ROWS, so copies never clobber unread rows.
                for (dst_idx, &(_, src_row, _)) in chunk.iter().enumerate() {
                    if src_row != dst_idx {
                        let (mut left, right) = self.work.x.split_at_mut(src_row * width);
                        let src = right.slice(..width);
                        let mut dst = left.slice_mut(dst_idx * width..(dst_idx + 1) * width);
                        self.stream.memcpy_dtod(&src, &mut dst).map_err(failure)?;
                    }
                }
                self.slot_batch_lm_head(chunk.len())?;
                let chunk_samples: Vec<RowSample<'_>> =
                    chunk.iter().map(|&(_, _, sample)| sample).collect();
                let batch_out = self.sample_batch_logits(&chunk_samples)?;
                for (&(seg_idx, _, _), output) in chunk.iter().zip(batch_out) {
                    out[seg_idx] = Some(output);
                }
            }
            out
        };

        for (row, output) in rows.iter().zip(&out) {
            let (state, prefix, decode) = self.slot_parts(row.slot)?;
            state.finish(row.tokens.len());
            // No host logits: the slot's next turn evaluates or batches again.
            state.valid = false;
            if let Some(prefix) = prefix {
                prefix.evaluated(row.tokens, row.position as usize);
            }
            if let (Some(decode), Some(BatchOutput::Token(tok))) = (decode, output) {
                decode.sampled = Some(*tok);
            }
            self.record_slot_live_prompt(row.slot, row.tokens, row.position as usize);
        }
        Ok(out)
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
    /// intermediate chunks completely, and batching Q6_K and Q8_0 LM head rows on Tensor Cores).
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
        let out_tensor = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.embedding);
        let k = sampled_positions.len();
        let can_batch_q6k =
            (1..=super::slot_batch::MAX_ROWS).contains(&k) && self.q6k_slot_head_supported();

        let can_batch_mma = !can_batch_q6k
            && (2..=super::slot_batch::MAX_ROWS).contains(&k)
            && out_tensor.kind == 14
            && out_tensor.width % 256 == 0
            && self.functions.contains_key("matvec_q6k_mma16")
            && std::env::var_os("PALITO_NO_Q6K_MMA").is_none();

        let can_batch_q8_0 =
            (1..=super::slot_batch::MAX_ROWS).contains(&k) && self.q8_0_slot_head_supported();

        if can_batch_q6k || can_batch_mma || can_batch_q8_0 {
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
            transformer_norm!(
                self,
                &self.work.x,
                self.weights.output_norm.as_ref(),
                self.weights.output_norm_bias.as_ref(),
                k_i32,
                width_i32,
                self.weights.spec.epsilon
            );
            let fast_head = (can_batch_q8_0 && self.q8_0_slot_head(k)?)
                || (can_batch_q6k && self.q6k_slot_head(k)?);
            let t = self
                .weights
                .output
                .as_ref()
                .unwrap_or(&self.weights.embedding);
            if !fast_head {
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

    /// Uploads row positions, per-row and per-segment cache tables (or paged block tables).
    fn prepare_slot_prefill(&mut self, rows: &[PromptChunk]) -> Result<()> {
        let total: usize = rows.iter().map(|r| r.tokens.len()).sum();
        let segments = rows.len();
        if self.paged_kv.is_some() {
            let max_blocks = self
                .paged_kv
                .as_ref()
                .unwrap()
                .config()
                .max_blocks_per_seq();
            let register_radix = self.paged_prefix_cache;
            let mut positions = Vec::with_capacity(total);
            let mut row_slot_idx = Vec::with_capacity(total);
            let mut block_tables = vec![0i32; segments * max_blocks];
            let mut table = Vec::with_capacity(4 * segments);
            let mut first = 0usize;
            let mut tiles = 1u32;
            let mut max_q_tiles_8 = 1u32;
            for (s, row) in rows.iter().enumerate() {
                let arena = self.paged_kv.as_mut().unwrap();
                let seq = if row.slot == self.active_slot {
                    self.paged_seq
                        .as_mut()
                        .ok_or_else(|| failure("active slot paged KV state missing"))?
                } else {
                    self.parked[row.slot]
                        .as_mut()
                        .and_then(|p| p.paged_seq.as_mut())
                        .ok_or_else(|| invalid("slot out of range"))?
                };
                let pos = row.position as usize;
                if pos < seq.seq_len {
                    arena.rewind_to(seq, pos)?;
                }
                arena.begin_append_with_radix(seq, row.tokens, register_radix)?;
                block_tables[s * max_blocks..s * max_blocks + seq.block_table.len()]
                    .copy_from_slice(&seq.block_table);
                let n = row.tokens.len();
                positions.extend((0..n).map(|i| row.position as i32 + i as i32));
                row_slot_idx.extend(std::iter::repeat_n(s as i32, n));
                table.extend([first as i32, n as i32, row.position as i32 + 1, 0]);
                tiles = tiles.max((n as u32).div_ceil(16));
                max_q_tiles_8 = max_q_tiles_8.max((n as u32).div_ceil(8));
                first += n;
            }
            let paged = PagedSlotPrefill {
                block_tables: self.stream.clone_htod(&block_tables).map_err(failure)?,
                row_slot_idx: self.stream.clone_htod(&row_slot_idx).map_err(failure)?,
                max_q_tiles_8,
            };
            let prefill = SlotPrefill {
                row_keys: self.stream.alloc_zeros(1).map_err(failure)?,
                row_values: self.stream.alloc_zeros(1).map_err(failure)?,
                segment_keys: self.stream.alloc_zeros(1).map_err(failure)?,
                segment_values: self.stream.alloc_zeros(1).map_err(failure)?,
                positions: self.stream.clone_htod(&positions).map_err(failure)?,
                segments: self.stream.clone_htod(&table).map_err(failure)?,
                rows: total,
                count: segments,
                tiles,
                paged: Some(paged),
            };
            self.slot_prefill = Some(prefill);
            return Ok(());
        }

        let layers = self.weights.layers.len();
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
            paged: None,
        };
        self.slot_prefill = Some(prefill);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Config,
        backend::Backend,
        cuda::CudaOptions,
        grammar::{JsonDecoder, JsonSchema},
        sampling::{DeviceSampleParams, Sampler, Sampling},
        slots::{SampledBatchRow, SlotBackend},
    };
    use std::{path::PathBuf, sync::Arc};

    fn test_slot_model() -> PathBuf {
        if let Some(p) = std::env::var_os("PALITO_SLOT_MODEL") {
            return PathBuf::from(p);
        }
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        for rel in [
            "models/compat-qwen3-8b/Qwen3-8B-Q6_K.gguf",
            "../../models/compat-qwen3-8b/Qwen3-8B-Q6_K.gguf",
            "models/compat-qwen3/Qwen3-0.6B-Q4_K_M.gguf",
            "../../models/compat-qwen3/Qwen3-0.6B-Q4_K_M.gguf",
        ] {
            let p = manifest.join(rel);
            if p.exists() {
                return p;
            }
        }
        manifest.join("models/compat-qwen3-8b/Qwen3-8B-Q6_K.gguf")
    }

    #[test]
    #[ignore = "requires an sm_80+ GPU and a local Qwen3 GGUF; verifies prefill_chunks_sampled parity for intermediate + mixed greedy/sampled/masked/host-logits chunks"]
    fn cuda_slot_prefill_sampled_matches_greedy_and_handles_intermediate_and_mixed() -> Result<()> {
        let model = test_slot_model();
        let tokenizer = Arc::new(crate::tokenizer::Tokenizer::open(&model)?);
        let config = Config {
            context_tokens: 512,
            batch_tokens: 256,
            prefill_chunk: 256,
            threads: 4,
        };
        let mut backend = CudaBackend::open(
            &model,
            &config,
            CudaOptions {
                matmul: CudaMatmul::Int8Fast,
                kv_cache: crate::cuda::KvCacheType::F16,
                decode_graph: true,
                prefix_cache: true,
                slots: 4,
                ..CudaOptions::default()
            },
        )?;
        assert!(backend.supports_prompt_chunks());
        assert!(backend.supports_sampled_batch());
        let vocab = backend.info().vocab_tokens as usize;

        let prompts: [Vec<i32>; 4] = [
            tokenizer.tokenize("The capital of France is located on the river Seine, and it is called")?,
            tokenizer.tokenize("Write a short poem about the ocean:")?,
            tokenizer.tokenize("Return JSON with ok=true and n=7:")?,
            tokenizer.tokenize("Count from one to five:")?,
        ];
        assert!(prompts[0].len() >= 4, "need >= 4 tokens to split intermediate chunk");

        // 1. Greedy reference via existing prefill_chunks fast path.
        for s in 0..4 {
            backend.restore_slot_prompt(s, &prompts[s])?;
        }
        let greedy_ref: Vec<i32> = backend
            .prefill_chunks(&[
                PromptChunk { slot: 0, position: 0, tokens: &prompts[0], sample: true },
                PromptChunk { slot: 1, position: 0, tokens: &prompts[1], sample: true },
                PromptChunk { slot: 2, position: 0, tokens: &prompts[2], sample: true },
                PromptChunk { slot: 3, position: 0, tokens: &prompts[3], sample: true },
            ])?
            .into_iter()
            .map(|t| t.expect("final greedy chunk returns token"))
            .collect();

        // 2. Run prefill_chunks_sampled with intermediate chunk on slot 0, then mixed final pass.
        let json_decoder =
            JsonDecoder::with_tokenizer(vocab, tokenizer.clone(), |id| backend.is_eog(id))?;
        let schema = JsonSchema::new(serde_json::json!({
            "type": "object",
            "properties": { "ok": { "type": "boolean" }, "n": { "type": "integer" } },
            "required": ["ok", "n"],
            "additionalProperties": false
        }))?;

        let run_once = |backend: &mut CudaBackend| -> Result<(i32, i32, i32, Vec<f32>)> {
            for s in 0..4 {
                backend.abandon_slot(s)?;
                backend.restore_slot_prompt(s, &prompts[s])?;
            }
            let split = prompts[0].len() / 2;
            let inter = backend.prefill_chunks_sampled(&[SampledPromptChunk {
                slot: 0,
                position: 0,
                tokens: &prompts[0][..split],
                sample: None,
            }])?;
            assert_eq!(inter, vec![None]);

            let mut sampler1 = Sampler::new(Sampling {
                temperature: 0.7,
                top_p: 0.9,
                top_k: 20,
                seed: Some(42),
                ..Sampling::GREEDY
            })?;
            let p1 = sampler1.next_device_params().expect("device sample params");

            let mut grammar2 = json_decoder.constraint(&schema)?;
            let mask2 = grammar2
                .next_mask_words(vocab)?
                .expect("json mask words")
                .to_vec();
            let p2 = DeviceSampleParams {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                uniform: 0.0,
            };

            let out = backend.prefill_chunks_sampled(&[
                SampledPromptChunk {
                    slot: 0,
                    position: split as u32,
                    tokens: &prompts[0][split..],
                    sample: Some(RowSample::Greedy),
                },
                SampledPromptChunk {
                    slot: 1,
                    position: 0,
                    tokens: &prompts[1],
                    sample: Some(RowSample::Device { params: p1, mask: None }),
                },
                SampledPromptChunk {
                    slot: 2,
                    position: 0,
                    tokens: &prompts[2],
                    sample: Some(RowSample::Device { params: p2, mask: Some(&mask2) }),
                },
                SampledPromptChunk {
                    slot: 3,
                    position: 0,
                    tokens: &prompts[3],
                    sample: Some(RowSample::HostLogits),
                },
            ])?;
            assert_eq!(out.len(), 4);
            let t0 = match out[0] {
                Some(BatchOutput::Token(t)) => t,
                _ => panic!("expected token for slot 0"),
            };
            let t1 = match out[1] {
                Some(BatchOutput::Token(t)) => t,
                _ => panic!("expected token for slot 1"),
            };
            let t2 = match out[2] {
                Some(BatchOutput::Token(t)) => t,
                _ => panic!("expected token for slot 2"),
            };
            let logits3 = match &out[3] {
                Some(BatchOutput::Logits(l)) => l.clone(),
                _ => panic!("expected host logits for slot 3"),
            };
            // Verify masked token is allowed by mask2.
            let word = mask2[(t2 as usize) / 32];
            assert_ne!(word & (1u32 << ((t2 as usize) % 32)), 0, "slot 2 token violates grammar mask");
            Ok((t0, t1, t2, logits3))
        };

        let (a0, a1, a2, logits3) = run_once(&mut backend)?;
        let (b0, b1, b2, _) = run_once(&mut backend)?;

        assert_eq!(a0, greedy_ref[0], "slot 0 split-chunk greedy must match reference");
        assert_eq!(a0, b0);
        assert_eq!(a1, b1, "slot 1 seeded device sample must be deterministic");
        assert_eq!(a2, b2, "slot 2 masked greedy must be deterministic");
        assert_eq!(logits3.len(), vocab);
        let argmax3 = logits3
            .iter()
            .enumerate()
            .max_by(|(_, x), (_, y)| x.total_cmp(y))
            .map(|(i, _)| i as i32)
            .unwrap();
        assert_eq!(argmax3, greedy_ref[3], "slot 3 host logits argmax must match reference");

        // 3. Verify seamless transition into decode_batch_sampled on all 4 slots.
        for s in 0..4 {
            backend.finish_slot_prompt(s, &prompts[s])?;
        }
        let decode_out = backend.decode_batch_sampled(&[
            SampledBatchRow {
                slot: 0,
                token: b0,
                position: prompts[0].len() as u32,
                sample: RowSample::Greedy,
            },
            SampledBatchRow {
                slot: 1,
                token: b1,
                position: prompts[1].len() as u32,
                sample: RowSample::Greedy,
            },
            SampledBatchRow {
                slot: 2,
                token: b2,
                position: prompts[2].len() as u32,
                sample: RowSample::Greedy,
            },
            SampledBatchRow {
                slot: 3,
                token: argmax3,
                position: prompts[3].len() as u32,
                sample: RowSample::Greedy,
            },
        ])?;
        assert_eq!(decode_out.len(), 4);
        assert!(decode_out.iter().all(|o| matches!(o, BatchOutput::Token(_))));
        Ok(())
    }
}
