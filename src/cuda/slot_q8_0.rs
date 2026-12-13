//! Q8_0 projections for server slots on INT8 tensor cores (`slot_q8_0.cu`).
//!
//! - Decode (`q8_0_slot_multi8/16`): one pass over the weights serves up to 16 slots, Q/K/V
//!   and gate/up share a launch, and the pass is captured in the slot CUDA graph.
//! - Prompt chunks (`q8_0_prompt64/128`): `cp.async`-pipelined GEMM for many rows.
//!
//! Activations are the per-32 s8 planes the batched prefill already uses (`quantize32_q8`).
//! All kernels add a row's blocks in one canonical order (see `slot_q8_0.cu`), so a
//! projection's bytes do not depend on the batch it ran in.
//!
//! `PALITO_NO_Q8_0_SLOT=1` restores the previous multi-slot path.

use super::super::{
    CompileOptions, CudaBackend, DeviceTensor, ResidualFormat, cache, failure, slot_prefill,
};
use super::{MAX_ROWS, SlotProj};
use crate::Result;
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig,
    PushKernelArg, sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
};

use std::sync::Arc;

const SOURCE: &str = include_str!("slot_q8_0.cu");
/// GGML type id of Q8_0.
const KIND_Q8_0: i32 = 8;
/// `sizeof(Q8PromptShared<128, 128>)`; asserted in `slot_q8_0.cu`.
const PROMPT_128_SHARED: u32 = 77_824;
/// Most prompt rows evaluated as 16-token decode tiles. Above it the weights would be read
/// more than 4 times per pass and the prompt GEMM has enough blocks to fill the device.
const SMALL_PROMPT_ROWS: i32 = 64;
/// Blocks that occupy every SM of an RTX 5090 (170) at one 128 x 128 tile each.
const FULL_WAVE_BLOCKS: u32 = 170;

/// Shapes the canonical order covers: 8 K segments of whole 128-value steps, 16-row tiles.
pub(super) fn shape_ok(kind: i32, width: i32, rows: i32) -> bool {
    kind == KIND_Q8_0 && width > 0 && width % 1024 == 0 && rows > 0 && rows % 16 == 0
}

fn tensor_ok(t: &DeviceTensor) -> bool {
    shape_ok(t.kind, t.width, t.rows)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PromptKernel {
    /// Decode tiles, 16 tokens each.
    Small,
    Tile64,
    Tile128,
}

/// Kernel and grid for `tokens` prompt rows of a `rows`-row projection.
fn prompt_plan(rows: i32, tokens: i32) -> (PromptKernel, (u32, u32, u32)) {
    let (r, n) = (rows as u32, tokens as u32);
    if tokens <= SMALL_PROMPT_ROWS {
        return (PromptKernel::Small, (r.div_ceil(16), n.div_ceil(16), 1));
    }
    let wide = (r.div_ceil(128), n.div_ceil(128));
    if wide.0 * wide.1 >= FULL_WAVE_BLOCKS {
        (PromptKernel::Tile128, (wide.0, wide.1, 1))
    } else {
        (PromptKernel::Tile64, (r.div_ceil(64), n.div_ceil(64), 1))
    }
}

/// Loads `q8_0_prompt128`, whose dynamic shared memory exceeds the 48 KB default limit.
fn load_prompt128(module: &Arc<CudaModule>) -> Result<CudaFunction> {
    let kernel = module.load_function("q8_0_prompt128").map_err(failure)?;
    kernel
        .set_attribute(
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            PROMPT_128_SHARED as i32,
        )
        .map_err(failure)?;
    Ok(kernel)
}

pub(super) struct Kernels {
    multi8: CudaFunction,
    multi16: CudaFunction,
    prompt64: CudaFunction,
    prompt128: CudaFunction,
}

/// One projection and the device address of its `tokens x rows` output.
type Target<'a> = (&'a DeviceTensor, u64);

impl Kernels {
    /// Up to three projections of the same quantized input in one launch.
    fn launch_multi(
        &self,
        stream: &CudaStream,
        targets: &[Target<'_>],
        values: &CudaSlice<i8>,
        scales: &CudaSlice<f32>,
        tokens: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let &first = targets
            .first()
            .filter(|_| targets.len() <= 3)
            .ok_or_else(|| failure("Q8_0 slot launch takes one to three projections"))?;
        let width = first.0.width;
        let mut weights = [first.0.bytes.device_ptr(stream).0; 3];
        let mut outputs = [first.1; 3];
        let mut rows = [0i32; 3];
        for (i, (t, y)) in targets.iter().enumerate() {
            if !tensor_ok(t) || t.width != width {
                return Err(failure("Q8_0 slot projection shape is not supported"));
            }
            weights[i] = t.bytes.device_ptr(stream).0;
            outputs[i] = *y;
            rows[i] = t.rows;
        }
        let (kernel, tile) = if tokens <= 8 {
            (&self.multi8, 8)
        } else {
            (&self.multi16, 16)
        };
        let mut args = stream.launch_builder(kernel);
        for w in &weights {
            args.arg(w);
        }
        for y in &outputs {
            args.arg(y);
        }
        for r in &rows {
            args.arg(r);
        }
        args.arg(values)
            .arg(scales)
            .arg(&width)
            .arg(&tokens)
            .arg(status);
        let config = LaunchConfig {
            grid_dim: (
                rows.iter().sum::<i32>() as u32 / 16,
                (tokens as u32).div_ceil(tile),
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // Shapes were checked above; outputs hold `tokens * rows` values each.
        unsafe { args.launch(config) }.map(|_| ()).map_err(failure)
    }

    /// One projection of `tokens` quantized prompt rows.
    fn launch_prompt(
        &self,
        stream: &CudaStream,
        target: Target<'_>,
        values: &CudaSlice<i8>,
        scales: &CudaSlice<f32>,
        tokens: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let (t, y) = target;
        let (plan, grid_dim) = prompt_plan(t.rows, tokens);
        let (kernel, shared_mem_bytes) = match plan {
            PromptKernel::Small => {
                return self.launch_multi(stream, &[target], values, scales, tokens, status);
            }
            PromptKernel::Tile64 => (&self.prompt64, 0),
            PromptKernel::Tile128 => (&self.prompt128, PROMPT_128_SHARED),
        };
        if !tensor_ok(t) {
            return Err(failure("Q8_0 prompt projection shape is not supported"));
        }
        let mut args = stream.launch_builder(kernel);
        args.arg(&t.bytes)
            .arg(values)
            .arg(scales)
            .arg(&y)
            .arg(&t.width)
            .arg(&t.rows)
            .arg(&tokens)
            .arg(status);
        let config = LaunchConfig {
            grid_dim,
            block_dim: (256, 1, 1),
            shared_mem_bytes,
        };
        // As launch_multi; the shared size is the one slot_q8_0.cu asserts.
        unsafe { args.launch(config) }.map(|_| ()).map_err(failure)
    }
}

impl CudaBackend {
    /// Whether every layer projection is Q8_0 in a shape the slot kernels take.
    pub(super) fn q8_0_slot_layers(&self) -> bool {
        #[cfg(feature = "qtip-research")]
        if self.plt1_hyb.is_some() || self.qtip.is_some() {
            return false;
        }
        self.compute_cap.0 >= 8
            && self.work.residual_mma3.is_some()
            && ["quantize32_q8", "swiglu_quantize32_q8"]
                .iter()
                .all(|name| self.functions.contains_key(name))
            && std::env::var_os("PALITO_NO_Q8_0_SLOT").is_none()
            && self.weights.layers.iter().all(|l| {
                l.gate.as_ref().is_some_and(|gate| {
                    [&l.q, &l.k, &l.v, &l.output, gate, &l.up, &l.down]
                        .into_iter()
                        .all(tensor_ok)
                        && l.q.width == l.k.width
                        && l.q.width == l.v.width
                        && gate.width == l.up.width
                })
            })
    }

    /// Whether `q8_0_slot_prefill_forward` can run `prefill_slot_chunks`.
    pub(in crate::cuda) fn q8_0_slot_prefill_supported(&self) -> bool {
        let s = &self.weights.spec;
        self.slot_prefill_capacity() > 0
            && s.info.architecture != "olmo2"
            && s.residual_scale == 1.0
            && !s.parallel_residual
            && s.used == 1
            && self
                .weights
                .layers
                .iter()
                .all(|l| l.affine.is_none() && l.post_norms.is_none() && l.qkv_bias.is_none())
            && self.q8_0_slot_layers()
    }

    /// Whether `q8_0_slot_head` can evaluate the LM head.
    pub(in crate::cuda) fn q8_0_slot_head_supported(&self) -> bool {
        tensor_ok(
            self.weights
                .output
                .as_ref()
                .unwrap_or(&self.weights.embedding),
        ) && self.q8_0_slot_layers()
    }

    pub(super) fn compile_q8_0_slot_kernels(&self) -> Result<Option<Kernels>> {
        if !self.q8_0_slot_layers() {
            return Ok(None);
        }
        let ptx = cache::compile(
            self.kernel_cache_dir.as_deref(),
            SOURCE,
            CompileOptions {
                fmad: Some(false),
                options: vec![cache::nvrtc_arch_flag(self.compute_cap, false)],
                ..Default::default()
            },
        )?;
        let module = self.stream.context().load_module(ptx).map_err(failure)?;
        let load = |name: &str| module.load_function(name).map_err(failure);
        Ok(Some(Kernels {
            multi8: load("q8_0_slot_multi8")?,
            multi16: load("q8_0_slot_multi16")?,
            prompt64: load("q8_0_prompt64")?,
            prompt128: load_prompt128(&module)?,
        }))
    }

    /// Projections of one input already quantized in `work.residual_mma3`: one launch when
    /// `tokens` fits decode tiles, else one prompt GEMM each.
    pub(super) fn q8_0_slot_project(
        &mut self,
        kernels: &Kernels,
        layer: usize,
        projections: &[SlotProj],
        tokens: i32,
    ) -> Result<()> {
        let l = &self.weights.layers[layer];
        let work = &mut self.work;
        let mut targets: Vec<Target<'_>> = Vec::with_capacity(projections.len());
        for proj in projections {
            let (t, y) = match proj {
                SlotProj::Q => (&l.q, &mut work.q),
                SlotProj::K => (&l.k, &mut work.k),
                SlotProj::V => (&l.v, &mut work.v),
                SlotProj::Output => (&l.output, &mut work.projected),
                SlotProj::Gate => (
                    l.gate
                        .as_ref()
                        .ok_or_else(|| failure("Q8_0 slot layer has no gate"))?,
                    &mut work.gate,
                ),
                SlotProj::Up => (&l.up, &mut work.up),
                SlotProj::Down => (&l.down, &mut work.down),
            };
            targets.push((t, y.device_ptr_mut(&self.stream).0));
        }
        let x = work
            .residual_mma3
            .as_ref()
            .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
        if tokens <= SMALL_PROMPT_ROWS {
            return kernels.launch_multi(
                &self.stream,
                &targets,
                &x.values,
                &x.scales,
                tokens,
                &mut work.status,
            );
        }
        for target in targets {
            kernels.launch_prompt(
                &self.stream,
                target,
                &x.values,
                &x.scales,
                tokens,
                &mut work.status,
            )?;
        }
        Ok(())
    }

    /// `work.attended` -> s8 planes in `work.residual_mma3`.
    pub(super) fn q8_0_slot_quantize_attended(&mut self, count: i32) -> Result<()> {
        let x = self
            .work
            .residual_mma3
            .as_mut()
            .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
        x.format = ResidualFormat::Single;
        launch!(
            self,
            "quantize32_q8",
            ((count as u32).div_ceil(256), 1, 1),
            &self.work.attended,
            &mut x.values,
            &mut x.scales,
            &mut x.sums,
            &count,
            &mut self.work.status
        );
        Ok(())
    }

    /// Gate + up, then SwiGLU fused with the down input's quantization, then down.
    /// `work.normalized` holds the FFN input.
    pub(super) fn q8_0_slot_ffn(
        &mut self,
        kernels: &Kernels,
        layer: usize,
        tokens: i32,
    ) -> Result<()> {
        self.quantize_slot_q8_from_normalized(tokens * self.weights.layers[layer].up.width)?;
        self.q8_0_slot_project(kernels, layer, &[SlotProj::Gate, SlotProj::Up], tokens)?;
        let count = tokens * self.weights.layers[layer].down.width;
        {
            let x = self
                .work
                .residual_mma3
                .as_mut()
                .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
            launch!(
                self,
                "swiglu_quantize32_q8",
                ((count as u32).div_ceil(256), 1, 1),
                &self.work.gate,
                &self.work.up,
                &mut x.values,
                &mut x.scales,
                &mut x.sums,
                &count,
                &mut self.work.status
            );
        }
        self.q8_0_slot_project(kernels, layer, &[SlotProj::Down], tokens)
    }

    /// LM head of the `tokens <= MAX_ROWS` rows in `work.normalized` into `work.batch_logits`.
    /// False when the head is not Q8_0 (the caller then runs its own).
    pub(in crate::cuda) fn q8_0_slot_head(&mut self, tokens: usize) -> Result<bool> {
        if tokens > MAX_ROWS || !self.q8_0_slot_head_supported() {
            return Ok(false);
        }
        self.ensure_slot_batch_init()?;
        let width = self.weights.spec.width;
        self.quantize_slot_q8_from_normalized((tokens * width) as i32)?;
        let kernels = self
            .slot_batch
            .as_ref()
            .and_then(|batch| batch.q8_0.as_ref())
            .ok_or_else(|| failure("Q8_0 slot kernels missing"))?;
        let t = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.embedding);
        let x = self
            .work
            .residual_mma3
            .as_ref()
            .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
        let logits = self
            .work
            .batch_logits
            .as_mut()
            .ok_or_else(|| failure("slot batch logits missing"))?;
        let y = logits.device_ptr_mut(&self.stream).0;
        kernels.launch_multi(
            &self.stream,
            &[(t, y)],
            &x.values,
            &x.scales,
            tokens as i32,
            &mut self.work.status,
        )?;
        Ok(true)
    }

    /// `prefill_slot_chunks` forward pass: leaves the rows' hidden states in `work.x`.
    pub(in crate::cuda) fn q8_0_slot_prefill_forward(&mut self, tokens: &[i32]) -> Result<()> {
        self.ensure_slot_batch_init()?;
        let prompt = self
            .slot_prefill
            .take()
            .ok_or_else(|| failure("slot prompt batch state missing"))?;
        let batch = self
            .slot_batch
            .take()
            .ok_or_else(|| failure("slot batch state missing"))?;
        let result = match &batch.q8_0 {
            Some(kernels) => self.q8_0_slot_prefill_inner(tokens, &prompt, kernels),
            None => Err(failure("Q8_0 slot kernels missing")),
        };
        self.slot_batch = Some(batch);
        result
    }

    fn q8_0_slot_prefill_inner(
        &mut self,
        tokens: &[i32],
        prompt: &slot_prefill::SlotPrefill,
        kernels: &Kernels,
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
        let segments = prompt.count;
        for index in 0..self.weights.layers.len() {
            transformer_norm!(
                self,
                &self.work.x,
                self.weights.layers[index].norm.as_ref(),
                None::<&DeviceTensor>,
                n,
                w,
                epsilon
            );
            self.quantize_slot_q8_from_normalized(total)?;
            self.q8_0_slot_project(kernels, index, &[SlotProj::Q, SlotProj::K, SlotProj::V], n)?;
            {
                let l = &self.weights.layers[index];
                let (Some(q_norm), Some(k_norm)) = (&l.q_norm, &l.k_norm) else {
                    return Err(failure("Q8_0 slot prompts need Q/K norms"));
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
            self.q8_0_slot_quantize_attended(n * self.weights.layers[index].output.width)?;
            self.q8_0_slot_project(kernels, index, &[SlotProj::Output], n)?;
            launch!(
                self,
                "residual",
                vector(total),
                &mut self.work.x,
                &self.work.projected,
                &total
            );
            transformer_norm!(
                self,
                &self.work.x,
                self.weights.layers[index].ffn_norm.as_ref(),
                None::<&DeviceTensor>,
                n,
                w,
                epsilon
            );
            self.q8_0_slot_ffn(kernels, index, n)?;
            launch!(
                self,
                "combine_batch",
                ((w as u32).div_ceil(256), n as u32, 1),
                &mut self.work.x,
                &self.work.down,
                &self.work.probabilities,
                &w,
                &1i32
            );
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

#[cfg(test)]
#[path = "slot_q8_0_tests.rs"]
mod tests;
