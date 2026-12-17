//! Batched prompt chunks across server slots: one forward pass evaluates the
//! next prompt chunks of several slots (intermediate or final, each after its
//! prefix-cache restore) and returns each final chunk's greedy first token.
//!
//! Exact: on a chunk-invariant backend (`prompt_chunk_invariant`) every projection,
//! norm and FFN is per row (integer accumulation, per-row activation scales), and
//! each slot's rows attend its own cache through the same attention tile code as a
//! one-slot prefill, so every row gets the bytes a one-slot prompt chunk gives it.

use super::{CudaBackend, CudaMatmul, DeviceTensor, PreciseWorkspace, decode, failure, invalid, kv};
use crate::{
    Result,
    slots::{BatchOutput, PromptChunk, PromptRow, RowSample, SampledPromptChunk},
};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
};
use std::{collections::HashMap, sync::Arc};

/// Projects `[n, t.width] -> [n, t.rows]` using the fastest valid dense prefill kernel
/// for `t` (QTIP, FP16/BF16 Tensor-Core GEMM, packed K-quant GEMM, or universal `prefill_matmul`).
#[allow(clippy::too_many_arguments)]
fn launch_generic_slot_proj(
    stream: &Arc<CudaStream>,
    functions: &HashMap<&'static str, CudaFunction>,
    matmul: CudaMatmul,
    #[cfg(feature = "qtip-research")] qtip: Option<&mut super::qtip::QtipKernel>,
    fp8: Option<&super::fp8::Fp8Kernels>,
    fp8_q: Option<&mut CudaSlice<u8>>,
    fp8_scales: Option<&mut CudaSlice<f32>>,
    q8: Option<&mut PreciseWorkspace>,
    ids: &CudaSlice<i32>,
    status: &mut CudaSlice<i32>,
    t: &DeviceTensor,
    input: &CudaSlice<f32>,
    output: &mut CudaSlice<f32>,
    n: i32,
) -> Result<()> {
    #[cfg(feature = "qtip-research")]
    if let Some(qtip) = qtip {
        return qtip.matmul(stream, t, input, output, n as usize, matmul.tensor_prefill());
    }
    if t.kind == crate::gguf::FP8_BLOCK128_KIND as i32 {
        let fp8 = fp8.ok_or_else(|| failure("FP8 kernels missing"))?;
        if n == 1 {
            return fp8.launch_matvec(stream, &t.bytes, input, output, t.rows, t.width, status);
        }
        let fp8_q = fp8_q.ok_or_else(|| failure("FP8 activation workspace missing"))?;
        let fp8_scales = fp8_scales.ok_or_else(|| failure("FP8 scale workspace missing"))?;
        fp8.launch_quantize_128(stream, input, fp8_q, fp8_scales, n * t.width, status)?;
        let w_ptr = t.bytes.device_ptr(stream).0;
        let y_ptr = output.device_ptr_mut(stream).0;
        return fp8.launch_prompt_multi(
            stream,
            &[(w_ptr, y_ptr, t.rows)],
            fp8_q,
            fp8_scales,
            t.width,
            n,
            None,
            status,
        );
    }
    if t.kind == 140 {
        // Q6_K SoA: s8 activations, then the dense MMQ (rows / 64, tokens / 32 tiles).
        let q8 = q8.ok_or_else(|| failure("residual MMA3 workspace missing"))?;
        let kernel = |name: &str| {
            functions
                .get(name)
                .ok_or_else(|| failure(format!("missing CUDA kernel {name}")))
        };
        let config = |grid_dim| LaunchConfig { grid_dim, block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let count = n * t.width;
        let mut quantize = stream.launch_builder(kernel("quantize32_q8")?);
        quantize
            .arg(input)
            .arg(&mut q8.values)
            .arg(&mut q8.scales)
            .arg(&mut q8.sums)
            .arg(&count)
            .arg(&mut *status);
        unsafe { quantize.launch(config(((count as u32).div_ceil(256), 1, 1))) }.map_err(failure)?;
        let (used, zero) = (1i32, 0i32);
        let mut project = stream.launch_builder(kernel("mmq_q6k_soa_32")?);
        project
            .arg(&t.bytes)
            .arg(&t.kind)
            .arg(&q8.values)
            .arg(&q8.scales)
            .arg(&q8.sums)
            .arg(output)
            .arg(&t.width)
            .arg(&t.rows)
            .arg(&n)
            .arg(ids)
            .arg(&used)
            .arg(&zero)
            .arg(&zero)
            .arg(&mut *status);
        let grid = ((t.rows as u32).div_ceil(64), (n as u32).div_ceil(32), 1);
        unsafe { project.launch(config(grid)) }.map_err(failure)?;
        return Ok(());
    }
    let (name, row_tile, token_tile) =
        if matmul.tensor_prefill()
            && n >= 128
            && matches!(t.kind, 1 | 30)
            && t.width % 32 == 0
            && functions.contains_key("gemm_f16")
        {
            ("gemm_f16", 128u32, 128u32)
        } else if matmul.f32_tiled()
            && n >= 64
            && matches!(t.kind, 12 | 14)
            && t.width % 256 == 0
            && functions.contains_key("gemm_packed_dense")
        {
            ("gemm_packed_dense", 64u32, 64u32)
        } else {
            ("prefill_matmul", 1u32, 4u32)
        };
    let func = functions
        .get(name)
        .ok_or_else(|| failure(format!("missing CUDA kernel {name}")))?;
    let cfg = LaunchConfig {
        grid_dim: (
            (t.rows as u32).div_ceil(row_tile),
            (n as u32).div_ceil(token_tile),
            1,
        ),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut builder = stream.launch_builder(func);
    builder
        .arg(&t.bytes)
        .arg(&t.kind)
        .arg(input)
        .arg(output)
        .arg(&t.width)
        .arg(&t.rows)
        .arg(&n);
    unsafe { builder.launch(cfg) }.map_err(failure)?;
    Ok(())
}

/// Kinds `launch_generic_slot_proj` projects; `prefill_matmul` writes nothing for others.
fn generic_slot_kind_ok(kind: i32) -> bool {
    matches!(kind, 0..=3 | 6..=8 | 10..=14 | 20 | 23 | 30 | 39 | 42 | 140)
        || kind == crate::gguf::FP8_BLOCK128_KIND as i32
}

/// Most rows (prompt tokens over all slots) in one pass.
const MAX_ROWS: usize = 4096;

/// Pure model/runtime capability inputs for [`CudaBackend::slot_prefill_capacity`].
///
/// Extracted as a plain value type so multi-slot prefill eligibility across model
/// families (Qwen3, Llama-3.1, Mistral, Qwen2.5, Llama-3.2, MoE, Gemma, quantized KV)
/// is verified deterministically in CPU unit tests without requiring a GPU.
#[derive(Clone, Copy, Debug)]
pub(super) struct SlotPrefillEligibility {
    pub slots: usize,
    pub matmul_int8_fast: bool,
    pub kv_f16: bool,
    pub has_decode: bool,
    pub paged_kv: bool,
    pub dim: usize,
    pub rotary_dim: usize,
    pub experts: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub all_q_k_norm: bool,
    pub has_rope_factors: bool,
    pub has_attention_scale: bool,
    pub has_embedding_norm: bool,
    pub has_position_embedding: bool,
    pub has_gemma: bool,
    pub has_eagle3: bool,
    pub has_sparse_kv: bool,
    pub has_k_bounds: bool,
    pub has_diagnostic: bool,
    pub is_olmo2: bool,
    pub parallel_residual: bool,
    pub unit_residual_scale: bool,
    pub clean_dense_layers: bool,
    pub has_fused_slot_kernels: bool,
    pub has_generic_slot_kernels: bool,
    pub env_disabled: bool,
}

impl SlotPrefillEligibility {
    fn common_ok(&self) -> bool {
        self.slots > 1
            && self.matmul_int8_fast
            && self.kv_f16
            && self.has_decode
            && self.rotary_dim == self.dim
            // MoE routing + grouped expert GEMMs require separate multi-slot kernel work.
            && self.experts == 0
            && self.kv_heads > 0
            && self.heads > 0
            && self.heads % self.kv_heads == 0
            && !self.has_attention_scale
            && !self.has_embedding_norm
            && !self.has_position_embedding
            // Gemma uses sliding-window / softcap / extra norms not in slot prefill kernels.
            && !self.has_gemma
            && !self.has_eagle3
            && !self.has_sparse_kv
            && !self.has_k_bounds
            && !self.has_diagnostic
            && !self.env_disabled
    }

    /// True when the legacy Qwen3 fast paths (`q6k_slot_prefill_forward`,
    /// `q8_0_slot_prefill_forward`, and `batched_prefill_inner`'s fused Q/K-norm RoPE
    /// slot path) are 100% sound for this model.
    pub(super) fn is_legacy_qwen_fast_path(&self) -> bool {
        self.common_ok()
            && self.dim == 128
            && self.all_q_k_norm
            && !self.has_rope_factors
            && self.heads == 4 * self.kv_heads
            && self.has_fused_slot_kernels
    }

    /// True when `generic_slot_prefill_forward` can safely evaluate multi-slot
    /// prompt chunks for this dense GQA model (e.g. Llama-3.1-8B F16/PLT1/GGUF,
    /// Mistral, Qwen2.5, Llama-3.2, with optional `q_norm`/`k_norm`, optional
    /// `rope_factors`, and arbitrary `heads % kv_heads == 0`).
    pub(super) fn is_generic_dense_path(&self) -> bool {
        let dim_ok = if self.paged_kv {
            matches!(self.dim, 64 | 128 | 256)
        } else {
            self.dim > 0 && self.dim <= 128 && self.dim % 4 == 0
        };
        self.common_ok()
            && dim_ok
            && !self.is_olmo2
            && !self.parallel_residual
            && self.unit_residual_scale
            && self.clean_dense_layers
            && self.has_generic_slot_kernels
    }

    pub(super) fn capacity(&self) -> usize {
        if self.is_legacy_qwen_fast_path() || self.is_generic_dense_path() {
            MAX_ROWS
        } else {
            0
        }
    }
}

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
    fn slot_prefill_eligibility(&self) -> SlotPrefillEligibility {
        let s = &self.weights.spec;
        let all_q_k_norm = !self.weights.layers.is_empty()
            && self
                .weights
                .layers
                .iter()
                .all(|l| l.q_norm.is_some() && l.k_norm.is_some());
        let any_q_k_norm = self
            .weights
            .layers
            .iter()
            .any(|l| l.q_norm.is_some() || l.k_norm.is_some());
        let any_qkv_bias = self.weights.layers.iter().any(|l| l.qkv_bias.is_some());
        let clean_dense_layers = !self.weights.layers.is_empty()
            && self
                .weights
                .layers
                .iter()
                .all(|l| l.affine.is_none() && l.post_norms.is_none() && l.gate.is_some());
        #[cfg(feature = "qtip-research")]
        let own_kernels = self.plt1_hyb.is_some() || self.qtip.is_some();
        #[cfg(not(feature = "qtip-research"))]
        let own_kernels = false;
        let known_kinds = own_kernels
            || self.weights.layers.iter().all(|l| {
                [&l.q, &l.k, &l.v, &l.output, &l.up, &l.down]
                    .into_iter()
                    .chain(l.gate.as_ref())
                    .all(|t| generic_slot_kind_ok(t.kind))
            });
        let has_fused_slot_kernels = ["attention_prefill_slots", "qkv_rope_cache_slots"]
            .iter()
            .all(|name| self.functions.contains_key(name));

        let rope_kernel = if self.weights.rope_factors.is_some() {
            "rotary_factored_tree"
        } else {
            "rotary_tree"
        };
        let has_base_generic = ["prefill_embedding", "residual", "swiglu", "check_finite", rope_kernel]
            .iter()
            .all(|name| self.functions.contains_key(name))
            && (!any_q_k_norm || self.functions.contains_key("head_norm"))
            && (!any_qkv_bias || self.functions.contains_key("add_row_bias"))
            && (s.embedding_scale == 1.0 || self.functions.contains_key("gemma_embedding_scale"));
        let has_attn_generic = if self.paged_kv.is_some() {
            true
        } else if !self.functions.contains_key("cache_kv_slots") {
            false
        } else if s.dim == 128 && s.kv_heads > 0 && s.heads == 4 * s.kv_heads {
            self.functions.contains_key("attention_prefill_slots")
                || self.functions.contains_key("attention_prefill_flash4")
        } else if s.dim == 128 {
            self.functions.contains_key("attention_prefill_flash4")
        } else {
            self.functions.contains_key("attention_prefill_flash4_dim")
        };

        SlotPrefillEligibility {
            slots: self.parked.len(),
            matmul_int8_fast: self.matmul == CudaMatmul::Int8Fast,
            kv_f16: self.kv_format == kv::KvFormat::F16,
            has_decode: self.decode.is_some(),
            paged_kv: self.paged_kv.is_some(),
            dim: s.dim,
            rotary_dim: s.rotary_dim,
            experts: s.experts,
            heads: s.heads,
            kv_heads: s.kv_heads,
            all_q_k_norm,
            has_rope_factors: self.weights.rope_factors.is_some(),
            has_attention_scale: s.attention_scale.is_some(),
            has_embedding_norm: self.weights.embedding_norm.is_some(),
            has_position_embedding: self.weights.position_embedding.is_some(),
            has_gemma: self.weights.gemma.is_some(),
            has_eagle3: self.eagle3.is_some(),
            has_sparse_kv: self.sparse_kv_tokens.is_some(),
            has_k_bounds: !self.k_bounds.is_empty(),
            has_diagnostic: self.diagnostic.is_some(),
            is_olmo2: s.info.architecture == "olmo2",
            parallel_residual: s.parallel_residual,
            unit_residual_scale: s.residual_scale == 1.0,
            clean_dense_layers: clean_dense_layers && known_kinds,
            has_fused_slot_kernels,
            has_generic_slot_kernels: has_base_generic && has_attn_generic,
            env_disabled: std::env::var_os("PALITO_NO_SLOT_PREFILL").is_some(),
        }
    }

    pub(super) fn legacy_qwen_slot_prefill_eligible(&self) -> bool {
        self.slot_prefill_eligibility().is_legacy_qwen_fast_path()
    }

    /// Whether slot prompt evaluation is chunk-invariant across split boundaries.
    /// Restricts `exact_slot_prefix()`'s Q6_K/Q8_0 slot-prefill fast paths to models
    /// that actually take those legacy fast paths (while keeping `prompt_chunk_invariant()`
    /// true for all PLT1 dense models, including Llama-3.1-8B PLT1).
    pub(super) fn slot_prefix_is_exact(&self) -> bool {
        if self.prompt_chunk_invariant() {
            return true;
        }
        self.legacy_qwen_slot_prefill_eligible() && self.exact_slot_prefix()
    }

    /// Most prompt rows `prefill_slots` / `prefill_slot_chunks` takes in one pass; 0 when unsupported.
    pub(super) fn slot_prefill_capacity(&self) -> usize {
        if self.weights.spec.mrope_sections.is_some() {
            return 0;
        }
        self.slot_prefill_eligibility().capacity()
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
        self.run_slot_prefill_forward(rows, &tokens)?;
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
        self.run_slot_prefill_forward(&plain_chunks, &tokens)?;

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

    /// Dispatches multi-slot prefill forward pass:
    /// - Legacy Qwen3 fast paths (`q6k_slot_prefill_forward`, `q8_0_slot_prefill_forward`,
    ///   `batched_prefill_inner`) for models with `q_norm && k_norm && rope_factors.is_none()
    ///   && dim == 128 && heads == 4 * kv_heads`.
    /// - `generic_slot_prefill_forward` for all other eligible dense GQA models (Llama-3.1-8B
    ///   F16/PLT1/GGUF, Mistral, Qwen2.5, Llama-3.2, arbitrary `heads % kv_heads == 0`,
    ///   optional `q_norm`/`k_norm`, optional `rope_factors`, contiguous & paged FP16 KV).
    fn run_slot_prefill_forward(&mut self, rows: &[PromptChunk], tokens: &[i32]) -> Result<()> {
        if self.legacy_qwen_slot_prefill_eligible() {
            if self.fp8_slot_prefill_supported() {
                return self.fp8_slot_prefill_forward(tokens);
            }
            if self.q6k_slot_prefill_supported() {
                return self.q6k_slot_prefill_forward(tokens);
            }
            if self.q8_0_slot_prefill_supported() {
                return self.q8_0_slot_prefill_forward(tokens);
            }
            self.force_prefill_path = true;
            let result = self.batched_prefill_inner(tokens, 0, false, None, false, false);
            self.force_prefill_path = false;
            return result;
        }
        self.generic_slot_prefill_forward(rows, tokens)
    }

    /// Generalized multi-slot dense GQA prefill forward pass supporting optional
    /// `q_norm`/`k_norm`, optional `rope_factors` (Llama-3.1 scaling), optional `qkv_bias`
    /// (Qwen2.5), arbitrary `heads % kv_heads == 0`, PLT1/F16/GGUF weights, and both
    /// contiguous and paged FP16 KV caches.
    fn generic_slot_prefill_forward(
        &mut self,
        rows: &[PromptChunk],
        tokens: &[i32],
    ) -> Result<()> {
        let p = self
            .slot_prefill
            .take()
            .ok_or_else(|| failure("slot prefill tables missing"))?;
        if p.rows != tokens.len() {
            return Err(failure("slot prompt batch size mismatch"));
        }

        let s = &self.weights.spec;
        let nt = tokens.len();
        let n = nt as i32;
        let w = s.width as i32;
        let dim = s.dim as i32;
        let heads = s.heads as i32;
        let kv_heads = s.kv_heads as i32;
        let qw = heads * dim;
        let kw = kv_heads * dim;
        let neox = i32::from(s.neox);
        let epsilon = s.epsilon;
        let rope_base = s.rope_base;
        let rope_attn_factor = s.rope_attn_factor;
        let embedding_scale = s.embedding_scale;
        let total_width = w * n;
        let activated = s.hidden as i32 * n;
        let n_layers = self.weights.layers.len();
        let vector = |size: i32| ((size as u32).div_ceil(256), 1, 1);

        // 1. Embedding lookup across all prompt tokens.
        if let Some(def) = self.deferred_embedding.as_mut() {
            def.upload_batch(&self.stream, tokens, &mut self.work.x)?;
        } else {
            let ids = self
                .work
                .tokens
                .as_mut()
                .ok_or_else(|| failure("batched prefill token workspace missing"))?;
            self.stream.memcpy_htod(tokens, ids).map_err(failure)?;
            let t = &self.weights.embedding;
            launch!(
                self,
                "prefill_embedding",
                ((w as u32).div_ceil(256), n as u32, 1),
                &t.bytes,
                &t.kind,
                self.work.tokens.as_ref().unwrap(),
                &mut self.work.x,
                &w
            );
        }
        if embedding_scale != 1.0 {
            launch!(
                self,
                "gemma_embedding_scale",
                vector(total_width),
                &mut self.work.x,
                &total_width,
                &embedding_scale
            );
        }
        #[cfg(feature = "qtip-research")]
        if let Some(plt1) = &self.plt1_hyb {
            plt1.r1_enter(&mut self.work.x, s.width, nt)?;
        }

        #[cfg(feature = "qtip-research")]
        let use_imma = self.matmul.tensor_prefill();
        let mma_fast = self.matmul.tensor_prefill() && self.functions.contains_key("attention_prefill_mma_fast");

        for index in 0..n_layers {
            // 2a. Attention RMSNorm.
            {
                let l = &self.weights.layers[index];
                transformer_norm!(
                    self,
                    &self.work.x,
                    l.norm.as_ref(),
                    None::<&DeviceTensor>,
                    n,
                    w,
                    epsilon
                );
            }

            // 2b. Batched Q, K, V projections.
            #[cfg(feature = "qtip-research")]
            let ran_plt1_qkv = if let Some(plt1) = &mut self.plt1_hyb {
                let (q_ptr, k_ptr, v_ptr) = {
                    let pl = &plt1.layers[index];
                    (&pl.q as *const _, &pl.k as *const _, &pl.v as *const _)
                };
                unsafe {
                    plt1.run_dense_prefill_multi(
                        &[
                            (&*q_ptr, &mut self.work.q),
                            (&*k_ptr, &mut self.work.k),
                            (&*v_ptr, &mut self.work.v),
                        ],
                        &self.work.normalized,
                        None,
                        nt,
                        use_imma,
                    )?;
                }
                true
            } else {
                false
            };
            #[cfg(not(feature = "qtip-research"))]
            let ran_plt1_qkv = false;

            if !ran_plt1_qkv {
                let l = &self.weights.layers[index];
                for (tensor, output) in [
                    (&l.q, &mut self.work.q),
                    (&l.k, &mut self.work.k),
                    (&l.v, &mut self.work.v),
                ] {
                    launch_generic_slot_proj(
                        &self.stream,
                        &self.functions,
                        self.matmul,
                        #[cfg(feature = "qtip-research")]
                        self.qtip.as_mut(),
                        self.fp8.as_ref(),
                        self.work.fp8_q.as_mut(),
                        self.work.fp8_scales.as_mut(),
                        self.work.residual_mma3.as_mut(),
                        &self.work.ids,
                        &mut self.work.status,
                        tensor,
                        &self.work.normalized,
                        output,
                        n,
                    )?;
                }
            }
            if let Some(biases) = &self.weights.layers[index].qkv_bias {
                for (bias, output) in [
                    (&biases[0], &mut self.work.q),
                    (&biases[1], &mut self.work.k),
                    (&biases[2], &mut self.work.v),
                ] {
                    launch!(
                        self,
                        "add_row_bias",
                        ((bias.width as u32).div_ceil(256), n as u32, 1),
                        &mut *output,
                        &bias.bytes,
                        &bias.width
                    );
                }
            }

            // 2c. Optional Q/K head norm + RoPE (with optional rope_factors) + KV cache store.
            {
                let l = &self.weights.layers[index];
                let use_fused_qkv_rope = p.paged.is_none()
                    && l.q_norm.is_some()
                    && l.k_norm.is_some()
                    && self.weights.rope_factors.is_none()
                    && dim == 128
                    && self.functions.contains_key("qkv_rope_cache_slots");
                if use_fused_qkv_rope {
                    let qn = l.q_norm.as_ref().unwrap();
                    let kn = l.k_norm.as_ref().unwrap();
                    let key_table = p.row_keys.slice(index * nt..(index + 1) * nt);
                    let value_table = p.row_values.slice(index * nt..(index + 1) * nt);
                    launch!(
                        self,
                        "qkv_rope_cache_slots",
                        ((heads + kv_heads) as u32, n as u32, 1),
                        &mut self.work.q,
                        &qn.bytes,
                        &heads,
                        &mut self.work.k,
                        &kn.bytes,
                        &self.work.v,
                        &key_table,
                        &value_table,
                        &kv_heads,
                        &epsilon,
                        &p.positions,
                        &rope_base,
                        &neox
                    );
                } else {
                    for (norm, values, size) in [
                        (&l.q_norm, &mut self.work.q, qw),
                        (&l.k_norm, &mut self.work.k, kw),
                    ] {
                        if let Some(norm) = norm {
                            launch!(
                                self,
                                "head_norm",
                                ((size / dim * n) as u32, 1, 1),
                                &mut *values,
                                &norm.bytes,
                                &dim,
                                &epsilon
                            );
                        }
                        let grid = (((size / 2) as u32).div_ceil(256), n as u32, 1);
                        if let Some(factors) = &self.weights.rope_factors {
                            launch!(
                                self,
                                "rotary_factored_tree",
                                grid; 256,
                                values,
                                &size,
                                &dim,
                                &p.positions,
                                &rope_base,
                                &neox,
                                &factors.bytes,
                                &rope_attn_factor
                            );
                        } else {
                            launch!(
                                self,
                                "rotary_tree",
                                grid,
                                values,
                                &size,
                                &dim,
                                &p.positions,
                                &rope_base,
                                &neox
                            );
                        }
                    }
                    if let Some(paged_p) = &p.paged {
                        let arena = self
                            .paged_kv
                            .as_ref()
                            .ok_or_else(|| failure("paged KV arena missing"))?;
                        arena.append_slots_fp16(
                            index,
                            &self.work.k,
                            &self.work.v,
                            &paged_p.block_tables,
                            &paged_p.row_slot_idx,
                            &p.positions,
                            nt,
                        )?;
                    } else {
                        let key_table = p.row_keys.slice(index * nt..(index + 1) * nt);
                        let value_table = p.row_values.slice(index * nt..(index + 1) * nt);
                        launch!(
                            self,
                            "cache_kv_slots",
                            ((kw as u32).div_ceil(256), n as u32, 1),
                            &self.work.k,
                            &self.work.v,
                            &key_table,
                            &value_table,
                            &kw,
                            &p.positions
                        );
                    }
                }
            }

            // 2d. Multi-slot prefill attention.
            if let Some(paged_p) = &p.paged {
                let arena = self
                    .paged_kv
                    .as_ref()
                    .ok_or_else(|| failure("paged KV arena missing"))?;
                arena.attention_prefill_slots_fp16(
                    index,
                    &self.work.q,
                    &paged_p.block_tables,
                    &p.segments,
                    &mut self.work.attended,
                    p.count,
                    paged_p.max_q_tiles_8,
                )?;
            } else if dim == 128
                && heads == 4 * kv_heads
                && self.functions.contains_key("attention_prefill_slots")
            {
                let segments = p.count;
                let key_table = p.segment_keys.slice(index * segments..(index + 1) * segments);
                let value_table = p.segment_values.slice(index * segments..(index + 1) * segments);
                launch!(
                    self,
                    "attention_prefill_slots",
                    (kv_heads as u32, p.tiles, segments as u32); 128,
                    &self.work.q,
                    &key_table,
                    &value_table,
                    &mut self.work.attended,
                    &heads,
                    &kv_heads,
                    &p.segments
                );
            } else {
                // Arbitrary GQA ratio or head_dim <= 128 on contiguous FP16 KV: evaluate each
                // segment's attention against its own slot's KV cache while keeping all GEMMs batched.
                let qw_usize = qw as usize;
                let mut first = 0usize;
                for row in rows {
                    let seg_n = row.tokens.len();
                    let seg_n_i32 = seg_n as i32;
                    let count = row.position as i32 + 1;
                    let (k_buf, v_buf) = if row.slot == self.active_slot {
                        (&self.keys[index], &self.values[index])
                    } else {
                        let parked = self.parked[row.slot]
                            .as_ref()
                            .ok_or_else(|| invalid("slot out of range"))?;
                        (&parked.keys[index], &parked.values[index])
                    };
                    let q_slice = self.work.q.slice(first * qw_usize..(first + seg_n) * qw_usize);
                    let mut out_slice = self
                        .work
                        .attended
                        .slice_mut(first * qw_usize..(first + seg_n) * qw_usize);
                    if dim == 128 {
                        let (name, grid_y, threads) =
                            if mma_fast
                                && heads == 8 * kv_heads
                                && self.functions.contains_key("attention_prefill_mma_fast")
                            {
                                ("attention_prefill_mma_fast", (seg_n as u32).div_ceil(8), 128)
                            } else if mma_fast
                                && heads == kv_heads
                                && self.functions.contains_key("attention_prefill_mma_fast_mha")
                            {
                                ("attention_prefill_mma_fast_mha", (seg_n as u32).div_ceil(64), 128)
                            } else {
                                ("attention_prefill_flash4", (seg_n as u32).div_ceil(4), 512)
                            };
                        launch!(
                            self,
                            name,
                            (kv_heads as u32, grid_y, 1); threads,
                            &q_slice,
                            k_buf,
                            v_buf,
                            &mut out_slice,
                            &heads,
                            &kv_heads,
                            &seg_n_i32,
                            &count
                        );
                    } else if mma_fast
                        && dim == 64
                        && heads == 4 * kv_heads
                        && self.functions.contains_key("attention_prefill_mma_fast_g4d64")
                    {
                        launch!(
                            self,
                            "attention_prefill_mma_fast_g4d64",
                            (kv_heads as u32, (seg_n as u32).div_ceil(16), 1); 128,
                            &q_slice,
                            k_buf,
                            v_buf,
                            &mut out_slice,
                            &heads,
                            &kv_heads,
                            &seg_n_i32,
                            &count
                        );
                    } else if mma_fast
                        && dim == 96
                        && heads == kv_heads
                        && self.functions.contains_key("attention_prefill_mma_fast_mha96")
                    {
                        launch!(
                            self,
                            "attention_prefill_mma_fast_mha96",
                            (kv_heads as u32, (seg_n as u32).div_ceil(64), 1); 128,
                            &q_slice,
                            k_buf,
                            v_buf,
                            &mut out_slice,
                            &heads,
                            &kv_heads,
                            &seg_n_i32,
                            &count
                        );
                    } else {
                        launch!(
                            self,
                            "attention_prefill_flash4_dim",
                            (kv_heads as u32, (seg_n as u32).div_ceil(4), 1); 512,
                            &q_slice,
                            k_buf,
                            v_buf,
                            &mut out_slice,
                            &dim,
                            &heads,
                            &kv_heads,
                            &seg_n_i32,
                            &count
                        );
                    }
                    first += seg_n;
                }
            }

            // 2e. Output projection + residual add.
            #[cfg(feature = "qtip-research")]
            let ran_plt1_o = if let Some(plt1) = &mut self.plt1_hyb {
                let o_ptr = &plt1.layers[index].o as *const _;
                unsafe {
                    plt1.run_dense_prefill_multi(
                        &[(&*o_ptr, &mut self.work.projected)],
                        &self.work.attended,
                        None,
                        nt,
                        use_imma,
                    )?;
                }
                true
            } else {
                false
            };
            #[cfg(not(feature = "qtip-research"))]
            let ran_plt1_o = false;

            if !ran_plt1_o {
                launch_generic_slot_proj(
                    &self.stream,
                    &self.functions,
                    self.matmul,
                    #[cfg(feature = "qtip-research")]
                    self.qtip.as_mut(),
                    self.fp8.as_ref(),
                    self.work.fp8_q.as_mut(),
                    self.work.fp8_scales.as_mut(),
                    self.work.residual_mma3.as_mut(),
                    &self.work.ids,
                    &mut self.work.status,
                    &self.weights.layers[index].output,
                    &self.work.attended,
                    &mut self.work.projected,
                    n,
                )?;
            }
            launch!(
                self,
                "residual",
                vector(total_width),
                &mut self.work.x,
                &self.work.projected,
                &total_width
            );

            // 2f. FFN RMSNorm.
            {
                let l = &self.weights.layers[index];
                transformer_norm!(
                    self,
                    &self.work.x,
                    l.ffn_norm.as_ref(),
                    None::<&DeviceTensor>,
                    n,
                    w,
                    epsilon
                );
            }

            // 2g. Batched SwiGLU FFN + residual add.
            #[cfg(feature = "qtip-research")]
            let ran_plt1_ffn = if let Some(plt1) = &mut self.plt1_hyb {
                let (g_ptr, u_ptr, d_ptr) = {
                    let pl = &plt1.layers[index];
                    (&pl.gate as *const _, &pl.up as *const _, &pl.down as *const _)
                };
                unsafe {
                    plt1.run_dense_prefill_multi(
                        &[(&*g_ptr, &mut self.work.gate), (&*u_ptr, &mut self.work.up)],
                        &self.work.normalized,
                        None,
                        nt,
                        use_imma,
                    )?;
                    plt1.run_dense_prefill_multi(
                        &[(&*d_ptr, &mut self.work.down)],
                        &self.work.gate,
                        Some(&self.work.up),
                        nt,
                        use_imma,
                    )?;
                }
                true
            } else {
                false
            };
            #[cfg(not(feature = "qtip-research"))]
            let ran_plt1_ffn = false;

            if !ran_plt1_ffn {
                let l = &self.weights.layers[index];
                let gate = l
                    .gate
                    .as_ref()
                    .ok_or_else(|| failure("slot prefill requires gated SwiGLU FFN"))?;
                launch_generic_slot_proj(
                    &self.stream,
                    &self.functions,
                    self.matmul,
                    #[cfg(feature = "qtip-research")]
                    self.qtip.as_mut(),
                    self.fp8.as_ref(),
                    self.work.fp8_q.as_mut(),
                    self.work.fp8_scales.as_mut(),
                    self.work.residual_mma3.as_mut(),
                    &self.work.ids,
                    &mut self.work.status,
                    gate,
                    &self.work.normalized,
                    &mut self.work.gate,
                    n,
                )?;
                launch_generic_slot_proj(
                    &self.stream,
                    &self.functions,
                    self.matmul,
                    #[cfg(feature = "qtip-research")]
                    self.qtip.as_mut(),
                    self.fp8.as_ref(),
                    self.work.fp8_q.as_mut(),
                    self.work.fp8_scales.as_mut(),
                    self.work.residual_mma3.as_mut(),
                    &self.work.ids,
                    &mut self.work.status,
                    &l.up,
                    &self.work.normalized,
                    &mut self.work.up,
                    n,
                )?;
                launch!(
                    self,
                    "swiglu",
                    vector(activated),
                    &mut self.work.gate,
                    &self.work.up,
                    &activated
                );
                launch_generic_slot_proj(
                    &self.stream,
                    &self.functions,
                    self.matmul,
                    #[cfg(feature = "qtip-research")]
                    self.qtip.as_mut(),
                    self.fp8.as_ref(),
                    self.work.fp8_q.as_mut(),
                    self.work.fp8_scales.as_mut(),
                    self.work.residual_mma3.as_mut(),
                    &self.work.ids,
                    &mut self.work.status,
                    &self.weights.layers[index].down,
                    &self.work.gate,
                    &mut self.work.down,
                    n,
                )?;
            }
            launch!(
                self,
                "residual",
                vector(total_width),
                &mut self.work.x,
                &self.work.down,
                &total_width
            );
        }

        #[cfg(feature = "qtip-research")]
        if let Some(plt1) = &self.plt1_hyb {
            plt1.r1_exit(&mut self.work.x, s.width, nt)?;
        }
        launch!(
            self,
            "check_finite",
            vector(total_width),
            &self.work.x,
            &total_width,
            &mut self.work.status
        );
        drop(p);
        Ok(())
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

        let can_batch_fp8 =
            (1..=super::slot_batch::MAX_ROWS).contains(&k) && self.fp8_slot_head_supported();

        if can_batch_q6k || can_batch_mma || can_batch_q8_0 || can_batch_fp8 {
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
            let fast_head = (can_batch_fp8 && self.fp8_slot_head(k)?)
                || (can_batch_q8_0 && self.q8_0_slot_head(k)?)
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
        let exact = self.slot_prefix_is_exact();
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

    fn base_eligibility() -> SlotPrefillEligibility {
        SlotPrefillEligibility {
            slots: 8,
            matmul_int8_fast: true,
            kv_f16: true,
            has_decode: true,
            paged_kv: false,
            dim: 128,
            rotary_dim: 128,
            experts: 0,
            heads: 32,
            kv_heads: 8,
            all_q_k_norm: true,
            has_rope_factors: false,
            has_attention_scale: false,
            has_embedding_norm: false,
            has_position_embedding: false,
            has_gemma: false,
            has_eagle3: false,
            has_sparse_kv: false,
            has_k_bounds: false,
            has_diagnostic: false,
            is_olmo2: false,
            parallel_residual: false,
            unit_residual_scale: true,
            clean_dense_layers: true,
            has_fused_slot_kernels: true,
            has_generic_slot_kernels: true,
            env_disabled: false,
        }
    }

    #[test]
    fn slot_prefill_eligibility_supports_qwen3_llama31_and_general_dense_gqa() {
        // 1. Qwen3-8B (heads=32, kv_heads=8, dim=128, q_norm+k_norm, no rope_factors).
        let qwen3 = base_eligibility();
        assert!(qwen3.is_legacy_qwen_fast_path());
        assert_eq!(qwen3.capacity(), MAX_ROWS);

        // 2. Llama-3.1-8B F16/PLT1/GGUF (no q_norm/k_norm, with Llama-3.1 rope_factors).
        let llama31 = SlotPrefillEligibility {
            all_q_k_norm: false,
            has_rope_factors: true,
            ..base_eligibility()
        };
        assert!(!llama31.is_legacy_qwen_fast_path());
        assert!(llama31.is_generic_dense_path());
        assert_eq!(llama31.capacity(), MAX_ROWS);

        // 3. Llama-3.1-8B with --paged-kv FP16.
        let llama31_paged = SlotPrefillEligibility { paged_kv: true, ..llama31 };
        assert_eq!(llama31_paged.capacity(), MAX_ROWS);

        // 4. Mistral-7B / Llama-3-8B (no q_norm/k_norm, no rope_factors).
        let mistral = SlotPrefillEligibility {
            all_q_k_norm: false,
            has_rope_factors: false,
            ..base_eligibility()
        };
        assert_eq!(mistral.capacity(), MAX_ROWS);

        // 5. Qwen2.5-7B (arbitrary GQA ratio 7: heads=28, kv_heads=4, qkv_bias supported).
        let qwen25 = SlotPrefillEligibility {
            heads: 28,
            kv_heads: 4,
            all_q_k_norm: false,
            ..base_eligibility()
        };
        assert!(!qwen25.is_legacy_qwen_fast_path());
        assert!(qwen25.is_generic_dense_path());
        assert_eq!(qwen25.capacity(), MAX_ROWS);

        // 6. Llama-3.2-1B (dim=64, heads=32, kv_heads=8, rope_factors=true).
        let llama32_1b = SlotPrefillEligibility {
            dim: 64,
            rotary_dim: 64,
            all_q_k_norm: false,
            has_rope_factors: true,
            ..base_eligibility()
        };
        assert_eq!(llama32_1b.capacity(), MAX_ROWS);

        // 7. Paged KV supports dim=256 too; contiguous rejects dim=256.
        let dim256_paged = SlotPrefillEligibility {
            dim: 256,
            rotary_dim: 256,
            paged_kv: true,
            all_q_k_norm: false,
            ..base_eligibility()
        };
        assert_eq!(dim256_paged.capacity(), MAX_ROWS);
        assert_eq!(
            SlotPrefillEligibility { paged_kv: false, ..dim256_paged }.capacity(),
            0
        );

        // 8. Unsupported cases remain cleanly rejected.
        assert_eq!(SlotPrefillEligibility { experts: 128, ..base_eligibility() }.capacity(), 0);
        assert_eq!(SlotPrefillEligibility { has_gemma: true, ..base_eligibility() }.capacity(), 0);
        assert_eq!(SlotPrefillEligibility { kv_f16: false, ..base_eligibility() }.capacity(), 0);
        assert_eq!(SlotPrefillEligibility { heads: 30, kv_heads: 8, ..base_eligibility() }.capacity(), 0);
        assert_eq!(SlotPrefillEligibility { env_disabled: true, ..base_eligibility() }.capacity(), 0);
        assert_eq!(SlotPrefillEligibility { slots: 1, ..base_eligibility() }.capacity(), 0);
    }
}
