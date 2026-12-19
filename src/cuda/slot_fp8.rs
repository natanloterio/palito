//! Native `FP8_B128` (`kind == 151`) multi-slot batched decode and prefill paths,
//! mirroring `slot_q8_0.rs` 1-for-1 using `fp8::Fp8Kernels`.

use super::super::{CudaBackend, DeviceTensor, failure, fp8, slot_prefill};
use super::{MAX_ROWS, SlotBatch};
use crate::Result;
use cudarc::driver::{DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};

fn fp8_tensor_ok(t: &DeviceTensor) -> bool {
    t.kind == crate::gguf::FP8_BLOCK128_KIND as i32 && fp8::fp8_shape_ok(t.width, t.rows)
}

fn fp8_splitk4_tensor_ok(t: &DeviceTensor) -> bool {
    t.kind == crate::gguf::FP8_BLOCK128_KIND as i32 && fp8::fp8_splitk4_shape_ok(t.width, t.rows)
}

impl CudaBackend {
    /// Whether every layer projection is `FP8_B128` in a shape the FP8 slot kernels accept.
    pub(super) fn fp8_slot_layers(&self) -> bool {
        #[cfg(feature = "qtip-research")]
        if self.plt1_hyb.is_some() || self.qtip.is_some() {
            return false;
        }
        self.fp8.is_some()
            && self.weights.spec.experts == 0
            && self.work.fp8_q.is_some()
            && self.work.fp8_scales.is_some()
            && self.work.fp8_splitk_partials.is_some()
            && std::env::var_os("PALITO_NO_FP8_SLOT").is_none()
            && !self.weights.layers.is_empty()
            && self.weights.layers.iter().all(|l| {
                l.gate.as_ref().is_some_and(|gate| {
                    [&l.q, &l.k, &l.v, &l.output, gate, &l.up, &l.down]
                        .into_iter()
                        .all(fp8_tensor_ok)
                        && l.q.width == l.k.width
                        && l.q.width == l.v.width
                        && gate.width == l.up.width
                })
            })
    }

    /// Whether `slot_batch_forward_fp8` can run the fused Split-K=4 CUDA-graphed decode path.
    pub(super) fn fp8_slot_decode_fused_supported(&self) -> bool {
        let s = &self.weights.spec;
        self.paged_kv.is_none()
            && self.fp8_slot_layers()
            && s.dim == 128
            && s.width % 512 == 0
            && s.used == 1
            && self.weights.rope_factors.is_none()
            && self.weights.output_norm.is_some()
            && self.weights.layers.iter().all(|l| {
                l.affine.is_none()
                    && l.post_norms.is_none()
                    && l.qkv_bias.is_none()
                    && l.norm.is_some()
                    && l.ffn_norm.is_some()
                    && l.q_norm.is_some()
                    && l.k_norm.is_some()
                    && l.gate.as_ref().is_some_and(|gate| {
                        [&l.q, &l.k, &l.v, &l.output, gate, &l.up, &l.down]
                            .into_iter()
                            .all(fp8_splitk4_tensor_ok)
                            && gate.rows == l.up.rows
                            && gate.rows % 128 == 0
                    })
            })
    }

    /// Whether `fp8_slot_prefill_forward` can run `prefill_slot_chunks`.
    pub(in crate::cuda) fn fp8_slot_prefill_supported(&self) -> bool {
        let s = &self.weights.spec;
        self.paged_kv.is_none()
            && self.slot_prefill_capacity() > 0
            && s.info.architecture != "olmo2"
            && s.width % 128 == 0
            && s.residual_scale == 1.0
            && !s.parallel_residual
            && s.used == 1
            && !self.weights.layers.is_empty()
            && self.weights.layers.iter().all(|l| {
                l.affine.is_none()
                    && l.post_norms.is_none()
                    && l.qkv_bias.is_none()
                    && l.norm.is_some()
                    && l.ffn_norm.is_some()
                    && l.q_norm.is_some()
                    && l.k_norm.is_some()
                    && l.gate
                        .as_ref()
                        .is_some_and(|g| g.rows == l.up.rows && g.rows % 128 == 0)
            })
            && self.fp8_slot_layers()
    }

    /// Whether `fp8_slot_head` can evaluate the LM head (`BF16` via `bf16_slot_lmhead` or `FP8_B128`).
    pub(in crate::cuda) fn fp8_slot_head_supported(&self) -> bool {
        if self.fp8.is_none() {
            return false;
        }
        let t = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.embedding);
        (t.kind == 30 && t.width % 64 == 0) || fp8_tensor_ok(t)
    }

    /// Batched LM head for `tokens` rows in `work.normalized` into `work.batch_logits`.
    /// 100% CUDA-Graph capturable for both greedy (`slot_batch_tail`) and sampled / JSON Schema.
    pub(in crate::cuda) fn fp8_slot_head(&mut self, tokens: usize) -> Result<bool> {
        if tokens == 0 || tokens > MAX_ROWS || !self.fp8_slot_head_supported() {
            return Ok(false);
        }
        let fp8 = self
            .fp8
            .as_ref()
            .ok_or_else(|| failure("FP8 kernels missing"))?;
        let t = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.embedding);
        let logits = self
            .work
            .batch_logits
            .as_mut()
            .ok_or_else(|| failure("slot batch logits missing"))?;
        let n_i32 = tokens as i32;
        if t.kind == 30 {
            fp8.launch_bf16_slot_lmhead(
                &self.stream,
                &t.bytes,
                &self.work.normalized,
                logits,
                t.rows,
                t.width,
                n_i32,
                &mut self.work.status,
            )?;
            return Ok(true);
        }
        if t.kind == crate::gguf::FP8_BLOCK128_KIND as i32 {
            if tokens == 1 {
                fp8.launch_matvec(
                    &self.stream,
                    &t.bytes,
                    &self.work.normalized,
                    logits,
                    t.rows,
                    t.width,
                    &mut self.work.status,
                )?;
            } else {
                let fp8_q = self
                    .work
                    .fp8_q
                    .as_mut()
                    .ok_or_else(|| failure("FP8 activation workspace missing"))?;
                let fp8_scales = self
                    .work
                    .fp8_scales
                    .as_mut()
                    .ok_or_else(|| failure("FP8 scale workspace missing"))?;
                fp8.launch_quantize_128(
                    &self.stream,
                    &self.work.normalized,
                    fp8_q,
                    fp8_scales,
                    n_i32 * t.width,
                    &mut self.work.status,
                )?;
                let w_ptr = t.bytes.device_ptr(&self.stream).0;
                let y_ptr = logits.device_ptr_mut(&self.stream).0;
                fp8.launch_prompt_multi(
                    &self.stream,
                    &[(w_ptr, y_ptr, t.rows)],
                    fp8_q,
                    fp8_scales,
                    t.width,
                    n_i32,
                    None,
                    &mut self.work.status,
                )?;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Fully fused, CUDA-Graph-capturable `FP8_B128` multi-slot decode forward pass (`1 <= n <= 16`).
    pub(super) fn slot_batch_forward_fp8(&mut self, n: usize, batch: &SlotBatch) -> Result<()> {
        let (w, dim, heads, kv_heads, neox, embedding_scale, rope_base, epsilon) = {
            let s = &self.weights.spec;
            (
                s.width as i32,
                s.dim as i32,
                s.heads as i32,
                s.kv_heads as i32,
                i32::from(s.neox),
                s.embedding_scale,
                s.rope_base,
                s.epsilon,
            )
        };
        let n_i32 = n as i32;
        let total_width = w * n_i32;
        let vector = |size: i32| ((size as u32).div_ceil(256), 1, 1);

        let emb = &self.weights.embedding;
        launch!(
            self,
            "prefill_embedding",
            ((w as u32).div_ceil(256), n as u32, 1),
            &emb.bytes,
            &emb.kind,
            self.work.tokens.as_ref().unwrap(),
            &mut self.work.x,
            &w
        );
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

        let n_layers = self.weights.layers.len();

        // Layer 0 fused Attn RMSNorm + 1x128 FP8 quantize.
        {
            let fp8 = self
                .fp8
                .as_ref()
                .ok_or_else(|| failure("FP8 kernels missing"))?;
            let norm0 = self.weights.layers[0]
                .norm
                .as_ref()
                .ok_or_else(|| failure("FP8 fused decode requires layer norm"))?;
            let fp8_q = self
                .work
                .fp8_q
                .as_mut()
                .ok_or_else(|| failure("FP8 activation workspace missing"))?;
            let fp8_scales = self
                .work
                .fp8_scales
                .as_mut()
                .ok_or_else(|| failure("FP8 scale workspace missing"))?;
            fp8.launch_rms_norm_quant_128(
                &self.stream,
                &self.work.x,
                &norm0.bytes,
                epsilon,
                fp8_q,
                fp8_scales,
                n_i32,
                w,
                &mut self.work.status,
            )?;
        }

        for index in 0..n_layers {
            let key_table = batch.keys.slice(index * n..(index + 1) * n);
            let value_table = batch.values.slice(index * n..(index + 1) * n);

            // 1. 4-way Split-K FP8 Q+K+V projection -> fp8_splitk_partials
            {
                let fp8 = self.fp8.as_ref().unwrap();
                let l = &self.weights.layers[index];
                let targets = [
                    (l.q.bytes.device_ptr(&self.stream).0, l.q.rows),
                    (l.k.bytes.device_ptr(&self.stream).0, l.k.rows),
                    (l.v.bytes.device_ptr(&self.stream).0, l.v.rows),
                ];
                let partials = self.work.fp8_splitk_partials.as_mut().unwrap();
                let fp8_q = self.work.fp8_q.as_ref().unwrap();
                let fp8_scales = self.work.fp8_scales.as_ref().unwrap();
                fp8.launch_slot_splitk4(
                    &self.stream,
                    &targets,
                    partials,
                    fp8_q,
                    fp8_scales,
                    l.q.width,
                    n_i32,
                )?;
            }

            // 2. Fused 4-split QKV reduce + Q/K head RMSNorm + RoPE + FP16 KV write
            {
                let fp8 = self.fp8.as_ref().unwrap();
                let l = &self.weights.layers[index];
                let qn = l.q_norm.as_ref().unwrap();
                let kn = l.k_norm.as_ref().unwrap();
                let partials = self.work.fp8_splitk_partials.as_ref().unwrap();
                fp8.launch_slot_splitk4_qkv_rope_cache_f16(
                    &self.stream,
                    partials,
                    &mut self.work.q,
                    &qn.bytes,
                    heads,
                    &kn.bytes,
                    &key_table,
                    &value_table,
                    kv_heads,
                    epsilon,
                    &batch.positions,
                    rope_base,
                    neox,
                    n_i32,
                    &mut self.work.status,
                )?;
            }

            // 3. Multi-slot attention (shared-prefix cascade when prefix_len > 0, else per-slot MMA)
            if batch.prefix_len > 0 {
                let group = (heads / kv_heads) as u32;
                let stride = batch.prefix_chunks + batch.chunks;
                launch!(
                    self,
                    "attention_slots_prefix",
                    (
                        kv_heads as u32,
                        batch.prefix_chunks as u32,
                        (n as u32 * group).div_ceil(64)
                    ); 128,
                    &self.work.q,
                    &key_table,
                    &value_table,
                    &batch.partials,
                    &heads,
                    &kv_heads,
                    &n_i32,
                    &batch.prefix_len,
                    &stride
                );
                launch!(
                    self,
                    "attention_slots_suffix",
                    (kv_heads as u32, batch.chunks as u32, n as u32); 32,
                    &self.work.q,
                    &key_table,
                    &value_table,
                    &batch.partials,
                    &heads,
                    &kv_heads,
                    &batch.positions,
                    &batch.prefix_len,
                    &batch.prefix_chunks
                );
                launch!(
                    self,
                    "attention_combine_rows_slots_cascade",
                    (heads as u32, n as u32, 1); (dim as u32).max(32),
                    &batch.partials,
                    &mut self.work.attended,
                    &heads,
                    &batch.prefix_chunks,
                    &batch.chunks,
                    &batch.prefix_len,
                    &batch.positions
                );
            } else {
                let chunks = batch.chunks;
                launch!(
                    self,
                    "attention_decode_mma_slots",
                    (kv_heads as u32, chunks as u32, n as u32); 32,
                    &self.work.q,
                    &key_table,
                    &value_table,
                    &batch.partials,
                    &heads,
                    &kv_heads,
                    &batch.positions
                );
                launch!(
                    self,
                    "attention_combine_rows_slots",
                    (heads as u32, n as u32, 1); (dim as u32).max(32),
                    &batch.partials,
                    &mut self.work.attended,
                    &heads,
                    &chunks,
                    &batch.positions
                );
            }

            // 4. Quantize attended output -> 4-way Split-K O projection
            {
                let fp8 = self.fp8.as_ref().unwrap();
                let o = &self.weights.layers[index].output;
                let fp8_q = self.work.fp8_q.as_mut().unwrap();
                let fp8_scales = self.work.fp8_scales.as_mut().unwrap();
                fp8.launch_quantize_128(
                    &self.stream,
                    &self.work.attended,
                    fp8_q,
                    fp8_scales,
                    n_i32 * o.width,
                    &mut self.work.status,
                )?;
                let partials = self.work.fp8_splitk_partials.as_mut().unwrap();
                let o_ptr = o.bytes.device_ptr(&self.stream).0;
                fp8.launch_slot_splitk4(
                    &self.stream,
                    &[(o_ptr, o.rows)],
                    partials,
                    fp8_q,
                    fp8_scales,
                    o.width,
                    n_i32,
                )?;
            }

            // 5. Fused Split-K=4 O reduce + residual add + FFN RMSNorm + 1x128 FP8 quantize
            {
                let fp8 = self.fp8.as_ref().unwrap();
                let ffn_norm = self.weights.layers[index].ffn_norm.as_ref().unwrap();
                let partials = self.work.fp8_splitk_partials.as_ref().unwrap();
                let fp8_q = self.work.fp8_q.as_mut().unwrap();
                let fp8_scales = self.work.fp8_scales.as_mut().unwrap();
                fp8.launch_slot_splitk4_reduce_add_norm_quant(
                    &self.stream,
                    &mut self.work.x,
                    partials,
                    &ffn_norm.bytes,
                    epsilon,
                    fp8_q,
                    fp8_scales,
                    w,
                    n_i32,
                    &mut self.work.status,
                )?;
            }

            // 6. 4-way Split-K Gate+Up -> fused reduce + SwiGLU + 1x128 FP8 quantize
            {
                let fp8 = self.fp8.as_ref().unwrap();
                let l = &self.weights.layers[index];
                let gate = l.gate.as_ref().unwrap();
                let targets = [
                    (gate.bytes.device_ptr(&self.stream).0, gate.rows),
                    (l.up.bytes.device_ptr(&self.stream).0, l.up.rows),
                ];
                let partials = self.work.fp8_splitk_partials.as_mut().unwrap();
                let fp8_q = self.work.fp8_q.as_mut().unwrap();
                let fp8_scales = self.work.fp8_scales.as_mut().unwrap();
                fp8.launch_slot_splitk4(
                    &self.stream,
                    &targets,
                    partials,
                    fp8_q,
                    fp8_scales,
                    gate.width,
                    n_i32,
                )?;
                fp8.launch_slot_splitk4_gate_up_swiglu_quant(
                    &self.stream,
                    partials,
                    fp8_q,
                    fp8_scales,
                    gate.rows,
                    n_i32,
                    &mut self.work.status,
                )?;
            }

            // 7. 4-way Split-K Down -> fused reduce + residual add (+ next layer Attn RMSNorm + FP8 quant)
            {
                let fp8 = self.fp8.as_ref().unwrap();
                let down = &self.weights.layers[index].down;
                let partials = self.work.fp8_splitk_partials.as_mut().unwrap();
                let fp8_q = self.work.fp8_q.as_mut().unwrap();
                let fp8_scales = self.work.fp8_scales.as_mut().unwrap();
                let d_ptr = down.bytes.device_ptr(&self.stream).0;
                fp8.launch_slot_splitk4(
                    &self.stream,
                    &[(d_ptr, down.rows)],
                    partials,
                    fp8_q,
                    fp8_scales,
                    down.width,
                    n_i32,
                )?;
                // On the final layer, pass `output_norm` so `work.x += sum(partials)` updates in-place;
                // `slot_batch_lm_head` will run `output_norm` on `work.x` next.
                let next_norm = if index + 1 < n_layers {
                    self.weights.layers[index + 1].norm.as_ref().unwrap()
                } else {
                    self.weights.output_norm.as_ref().unwrap()
                };
                fp8.launch_slot_splitk4_reduce_add_norm_quant(
                    &self.stream,
                    &mut self.work.x,
                    partials,
                    &next_norm.bytes,
                    epsilon,
                    fp8_q,
                    fp8_scales,
                    w,
                    n_i32,
                    &mut self.work.status,
                )?;
            }
        }

        launch!(
            self,
            "check_finite",
            vector(total_width),
            &self.work.x,
            &total_width,
            &mut self.work.status
        );
        Ok(())
    }

    /// `prefill_slot_chunks` forward pass for native `FP8_B128`: leaves hidden states in `work.x`.
    pub(in crate::cuda) fn fp8_slot_prefill_forward(&mut self, tokens: &[i32]) -> Result<()> {
        let prompt = self
            .slot_prefill
            .take()
            .ok_or_else(|| failure("slot prompt batch state missing"))?;
        self.fp8_slot_prefill_inner(tokens, &prompt)
    }

    fn fp8_slot_prefill_inner(
        &mut self,
        tokens: &[i32],
        prompt: &slot_prefill::SlotPrefill,
    ) -> Result<()> {
        let rows = tokens.len();
        let n = rows as i32;
        let (w, heads, kv_heads, embedding_scale, rope_base, neox, epsilon) = {
            let s = &self.weights.spec;
            (
                s.width as i32,
                s.heads as i32,
                s.kv_heads as i32,
                s.embedding_scale,
                s.rope_base,
                i32::from(s.neox),
                s.epsilon,
            )
        };
        let total = w * n;
        let vector = |size: i32| ((size as u32).div_ceil(256), 1, 1);
        {
            let ids = self
                .work
                .tokens
                .as_mut()
                .ok_or_else(|| failure("batched prefill token workspace missing"))?;
            self.stream
                .memcpy_htod(tokens, &mut ids.slice_mut(..rows))
                .map_err(failure)?;
        }
        let embedding = &self.weights.embedding;
        launch!(
            self,
            "prefill_embedding",
            ((w as u32).div_ceil(256), n as u32, 1),
            &embedding.bytes,
            &embedding.kind,
            self.work.tokens.as_ref().unwrap(),
            &mut self.work.x,
            &w
        );
        if embedding_scale != 1.0 {
            launch!(
                self,
                "gemma_embedding_scale",
                vector(total),
                &mut self.work.x,
                &total,
                &embedding_scale
            );
        }

        let n_layers = self.weights.layers.len();
        let segments = prompt.count;

        // Layer 0 fused Attn RMSNorm + 1x128 FP8 quantize.
        {
            let fp8 = self
                .fp8
                .as_ref()
                .ok_or_else(|| failure("FP8 kernels missing"))?;
            let norm0 = self.weights.layers[0].norm.as_ref().unwrap();
            let fp8_q = self.work.fp8_q.as_mut().unwrap();
            let fp8_scales = self.work.fp8_scales.as_mut().unwrap();
            fp8.launch_rms_norm_quant_128(
                &self.stream,
                &self.work.x,
                &norm0.bytes,
                epsilon,
                fp8_q,
                fp8_scales,
                n,
                w,
                &mut self.work.status,
            )?;
        }

        for index in 0..n_layers {
            // 1. Fused single-launch 3-target Q+K+V FP8 Tensor Core GEMM
            {
                let fp8 = self.fp8.as_ref().unwrap();
                let l = &self.weights.layers[index];
                let fp8_q = self.work.fp8_q.as_ref().unwrap();
                let fp8_scales = self.work.fp8_scales.as_ref().unwrap();
                let targets = [
                    (
                        l.q.bytes.device_ptr(&self.stream).0,
                        self.work.q.device_ptr_mut(&self.stream).0,
                        l.q.rows,
                    ),
                    (
                        l.k.bytes.device_ptr(&self.stream).0,
                        self.work.k.device_ptr_mut(&self.stream).0,
                        l.k.rows,
                    ),
                    (
                        l.v.bytes.device_ptr(&self.stream).0,
                        self.work.v.device_ptr_mut(&self.stream).0,
                        l.v.rows,
                    ),
                ];
                fp8.launch_prompt_multi(
                    &self.stream,
                    &targets,
                    fp8_q,
                    fp8_scales,
                    l.q.width,
                    n,
                    None,
                    &mut self.work.status,
                )?;
            }

            // 2. Q/K RMSNorm + RoPE + FP16 KV cache store + Flash Prefill Attention
            {
                let l = &self.weights.layers[index];
                let (Some(q_norm), Some(k_norm)) = (&l.q_norm, &l.k_norm) else {
                    return Err(failure("FP8 slot prompts need Q/K norms"));
                };
                let row_keys = prompt.row_keys.slice(index * rows..(index + 1) * rows);
                let row_values = prompt.row_values.slice(index * rows..(index + 1) * rows);
                launch!(
                    self,
                    "qkv_rope_cache_slots",
                    ((heads + kv_heads) as u32, n as u32, 1),
                    &mut self.work.q,
                    &q_norm.bytes,
                    &heads,
                    &mut self.work.k,
                    &k_norm.bytes,
                    &self.work.v,
                    &row_keys,
                    &row_values,
                    &kv_heads,
                    &epsilon,
                    &prompt.positions,
                    &rope_base,
                    &neox
                );
                let span = index * segments..(index + 1) * segments;
                let keys = prompt.segment_keys.slice(span.clone());
                let values = prompt.segment_values.slice(span);
                launch!(
                    self,
                    "attention_prefill_slots",
                    (kv_heads as u32, prompt.tiles, segments as u32); 128,
                    &self.work.q,
                    &keys,
                    &values,
                    &mut self.work.attended,
                    &heads,
                    &kv_heads,
                    &prompt.segments
                );
            }

            // 3. Quantize attended -> O projection
            {
                let fp8 = self.fp8.as_ref().unwrap();
                let o = &self.weights.layers[index].output;
                let fp8_q = self.work.fp8_q.as_mut().unwrap();
                let fp8_scales = self.work.fp8_scales.as_mut().unwrap();
                fp8.launch_quantize_128(
                    &self.stream,
                    &self.work.attended,
                    fp8_q,
                    fp8_scales,
                    n * o.width,
                    &mut self.work.status,
                )?;
                let o_ptr = o.bytes.device_ptr(&self.stream).0;
                let y_ptr = self.work.projected.device_ptr_mut(&self.stream).0;
                fp8.launch_prompt_multi(
                    &self.stream,
                    &[(o_ptr, y_ptr, o.rows)],
                    fp8_q,
                    fp8_scales,
                    o.width,
                    n,
                    None,
                    &mut self.work.status,
                )?;
            }

            // 4. Fused residual add + FFN RMSNorm + 1x128 FP8 quantize
            {
                let fp8 = self.fp8.as_ref().unwrap();
                let ffn_norm = self.weights.layers[index].ffn_norm.as_ref().unwrap();
                let fp8_q = self.work.fp8_q.as_mut().unwrap();
                let fp8_scales = self.work.fp8_scales.as_mut().unwrap();
                fp8.launch_add_rms_norm_quant_128(
                    &self.stream,
                    &mut self.work.x,
                    &self.work.projected,
                    &ffn_norm.bytes,
                    epsilon,
                    fp8_q,
                    fp8_scales,
                    n,
                    w,
                    &mut self.work.status,
                )?;
            }

            // 5. Fused single-launch 2-target Gate+Up GEMM -> fused SwiGLU+quant -> Down GEMM
            {
                let fp8 = self.fp8.as_ref().unwrap();
                let l = &self.weights.layers[index];
                let gate = l.gate.as_ref().unwrap();
                let fp8_q = self.work.fp8_q.as_mut().unwrap();
                let fp8_scales = self.work.fp8_scales.as_mut().unwrap();
                let targets = [
                    (
                        gate.bytes.device_ptr(&self.stream).0,
                        self.work.gate.device_ptr_mut(&self.stream).0,
                        gate.rows,
                    ),
                    (
                        l.up.bytes.device_ptr(&self.stream).0,
                        self.work.up.device_ptr_mut(&self.stream).0,
                        l.up.rows,
                    ),
                ];
                fp8.launch_prompt_multi(
                    &self.stream,
                    &targets,
                    fp8_q,
                    fp8_scales,
                    gate.width,
                    n,
                    None,
                    &mut self.work.status,
                )?;
                fp8.launch_swiglu_quant_128(
                    &self.stream,
                    &self.work.gate,
                    &self.work.up,
                    fp8_q,
                    fp8_scales,
                    n * l.down.width,
                    &mut self.work.status,
                )?;
                let d_ptr = l.down.bytes.device_ptr(&self.stream).0;
                let y_ptr = self.work.down.device_ptr_mut(&self.stream).0;
                fp8.launch_prompt_multi(
                    &self.stream,
                    &[(d_ptr, y_ptr, l.down.rows)],
                    fp8_q,
                    fp8_scales,
                    l.down.width,
                    n,
                    None,
                    &mut self.work.status,
                )?;
            }

            // 6. Fused post-FFN residual + next layer Attn RMSNorm + FP8 quantize
            if index + 1 < n_layers {
                let fp8 = self.fp8.as_ref().unwrap();
                let next_norm = self.weights.layers[index + 1].norm.as_ref().unwrap();
                let fp8_q = self.work.fp8_q.as_mut().unwrap();
                let fp8_scales = self.work.fp8_scales.as_mut().unwrap();
                fp8.launch_add_rms_norm_quant_128(
                    &self.stream,
                    &mut self.work.x,
                    &self.work.down,
                    &next_norm.bytes,
                    epsilon,
                    fp8_q,
                    fp8_scales,
                    n,
                    w,
                    &mut self.work.status,
                )?;
            } else {
                launch!(
                    self,
                    "residual",
                    vector(total),
                    &mut self.work.x,
                    &self.work.down,
                    &total
                );
            }
        }

        launch!(
            self,
            "check_finite",
            vector(total),
            &self.work.x,
            &total,
            &mut self.work.status
        );
        Ok(())
    }
}
