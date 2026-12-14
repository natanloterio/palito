//! Q8_0 projections and fused slot kernels on INT8 tensor cores (`slot_q8_0.cu`).
//!
//! - Decode (`q8_0_slot_lmhead8/16`, `q8_0_slot_multi8/16`, `q8_0_slot_splitk4_8/16`):
//!   128-bit cache-streaming (`ld.global.cs.v4.u32`) weight loads bypassing L1 cache,
//!   shared SMEM activations on LM head (64 rows/CTA, 24 warps/SM), 4-way Split-K on
//!   QKV/O/Down reduced by parallel 256-CTA `q8_0_splitk4_add_residual` or 640-CTA
//!   `q8_0_splitk4_qkv_rope_cache_f16`, fused attention-combine-quantize, and high-occupancy
//!   4-warp key-split non-cascade decode attention, all captured in the slot CUDA graph.
//! - Prompt chunks (`q8_0_prompt_multi64/128`): full `BM = 128` (`128x128x64` at 2 CTAs/SM
//!   and `128x64x64` at 3 CTAs/SM, 0 spills, 36 KB / 27 KB static SMEM), 2-stage pipelined
//!   register-prefetched weights + 16B `cp.async.cg` activations, XOR-swizzled SMEM with
//!   `ldmatrix.m8n8.x4` on BOTH A and B, 8-wide L2 CTA swizzling, multi-matrix Q+K+V and
//!   Gate+Up fusion, plus fused residual+norm+quantize.
//!
//! `PALITO_NO_Q8_0_SLOT=1` restores the previous multi-slot path.
//! `PALITO_NO_Q8_0_ATTN=1` keeps the generic `attention_decode_mma_slots` kernel for PC OFF.

use super::super::{
    CompileOptions, CudaBackend, DeviceTensor, ResidualFormat, cache, failure, slot_prefill,
};
use super::{MAX_ROWS, SlotBatch, SlotProj};
use crate::Result;
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig,
    PushKernelArg, sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
};
use std::sync::Arc;

const SOURCE: &str = include_str!("slot_q8_0.cu");
/// GGML type id of Q8_0.
const KIND_Q8_0: i32 = 8;
/// `sizeof(Q8Prompt128Shared<128, 128>)`; asserted in `slot_q8_0.cu`.
const PROMPT_128_SHARED: u32 = 73_728;
/// Cross-CTA Split-K count for QKV / O / Down decode; matches `Q8S_SPLITK_SPLITS`.
const SPLITK_SPLITS: usize = 4;
/// Most prompt rows evaluated as 16-token decode tiles.
const SMALL_PROMPT_ROWS: i32 = 64;
/// Blocks that fill an RTX 5090 (170 SMs) before switching from 64x64 (2 CTAs/SM) to 128x128.
const FULL_WIDE_WAVE_BLOCKS: u32 = 170;

/// Loads `q8_0_prompt_multi128`, whose dynamic shared memory exceeds the 48 KB default limit.
fn load_prompt_multi128(module: &Arc<CudaModule>) -> Result<CudaFunction> {
    let kernel = module
        .load_function("q8_0_prompt_multi128")
        .map_err(failure)?;
    kernel
        .set_attribute(
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            PROMPT_128_SHARED as i32,
        )
        .map_err(failure)?;
    Ok(kernel)
}

/// Shapes covered by the 128-bit streaming decode & prompt kernels: whole 256-value
/// steps across 4 segments (`width % 1024 == 0`) and 16-row MMA tiles.
pub(super) fn shape_ok(kind: i32, width: i32, rows: i32) -> bool {
    kind == KIND_Q8_0 && width > 0 && width % 1024 == 0 && rows > 0 && rows % 16 == 0
}

fn tensor_ok(t: &DeviceTensor) -> bool {
    shape_ok(t.kind, t.width, t.rows)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PromptKernel {
    /// 128-bit streaming decode tiles, 16 tokens each (`q8_0_slot_multi16`).
    Small,
    /// 128 x 64 x 64, `ldmatrix.x4` A+B, 3 CTAs/SM (`q8_0_prompt_multi64`).
    Tile64,
    /// 128 x 128 x 64, `ldmatrix.x4` A+B, 2 CTAs/SM (`q8_0_prompt_multi128`).
    Tile128,
}

/// Kernel and grid for `tokens` prompt rows over 1..=3 projections sharing the same input.
fn prompt_plan_multi(rows_list: &[i32], tokens: i32) -> (PromptKernel, (u32, u32, u32)) {
    let n = tokens as u32;
    if tokens <= SMALL_PROMPT_ROWS {
        let total_rows: u32 = rows_list.iter().map(|&r| r as u32).sum();
        return (PromptKernel::Small, (total_rows.div_ceil(16), n.div_ceil(16), 1));
    }
    let m_wide: u32 = rows_list.iter().map(|&r| (r as u32).div_ceil(128)).sum();
    let n_wide = n.div_ceil(128);
    if m_wide * n_wide >= FULL_WIDE_WAVE_BLOCKS {
        (PromptKernel::Tile128, (m_wide, n_wide, 1))
    } else {
        let m64: u32 = rows_list.iter().map(|&r| (r as u32).div_ceil(64)).sum();
        (PromptKernel::Tile64, (m64, n.div_ceil(64), 1))
    }
}

pub(super) struct Kernels {
    lmhead8: CudaFunction,
    lmhead16: CudaFunction,
    shared2_8: CudaFunction,
    shared2_16: CudaFunction,
    multi8: CudaFunction,
    multi16: CudaFunction,
    splitk4_8: CudaFunction,
    splitk4_16: CudaFunction,
    prompt_multi64: CudaFunction,
    prompt_multi128: CudaFunction,
    splitk4_add_residual: CudaFunction,
    rms_norm_quant: CudaFunction,
    residual_rms_norm_quant: CudaFunction,
    splitk4_qkv_rope_cache_f16: CudaFunction,
    swiglu_quant: CudaFunction,
    quantize32: CudaFunction,
    attention_decode_g4_f16: CudaFunction,
    attention_combine_quant: CudaFunction,
    /// L2-resident 4-split partials for QKV / O / Down multi-slot decode (`~1.57 MB`).
    partials: CudaSlice<f32>,
}

/// One projection and the device address of its `tokens x rows` output.
type Target<'a> = (&'a DeviceTensor, u64);

impl Kernels {
    /// High-bandwidth LM head (`64` rows/CTA, `x` shared in SMEM, 128-bit streaming weights).
    fn launch_lmhead(
        &self,
        stream: &CudaStream,
        target: Target<'_>,
        values: &CudaSlice<i8>,
        scales: &CudaSlice<f32>,
        tokens: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let (t, y) = target;
        if !tensor_ok(t) {
            return Err(failure("Q8_0 LM head shape is not supported"));
        }
        let (kernel, tile) = if tokens <= 8 {
            (&self.lmhead8, 8u32)
        } else {
            (&self.lmhead16, 16u32)
        };
        let mut args = stream.launch_builder(kernel);
        args.arg(&t.bytes)
            .arg(&y)
            .arg(&t.rows)
            .arg(values)
            .arg(scales)
            .arg(&t.width)
            .arg(&tokens)
            .arg(status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: ((t.rows as u32).div_ceil(64), (tokens as u32).div_ceil(tile), 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    /// Up to three projections of the same quantized input in one single-pass launch
    /// (`q8_0_slot_multi8/16`, 128 threads/CTA, 6 CTAs/SM, 128-bit streaming weights).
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
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(config) }.map(|_| ()).map_err(failure)
    }

    /// Up to three projections of `tokens <= 16` quantized rows into the 4-split L2
    /// `partials` buffer (`q8_0_slot_splitk4_8/16`, 64 threads/CTA, 10–12 CTAs/SM).
    fn launch_splitk4(
        &self,
        stream: &CudaStream,
        targets: &[&DeviceTensor],
        values: &CudaSlice<i8>,
        scales: &CudaSlice<f32>,
        tokens: i32,
    ) -> Result<()> {
        let &first = targets
            .first()
            .filter(|_| targets.len() <= 3 && tokens > 0 && tokens <= MAX_ROWS as i32)
            .ok_or_else(|| {
                failure("Q8_0 split-K4 launch takes 1..=3 projections and 1..=16 tokens")
            })?;
        let width = first.width;
        if width % 2048 != 0 {
            return Err(failure("Q8_0 split-K4 requires width % 2048 == 0"));
        }
        let mut weights = [first.bytes.device_ptr(stream).0; 3];
        let mut rows = [0i32; 3];
        for (i, t) in targets.iter().enumerate() {
            if !tensor_ok(t) || t.width != width {
                return Err(failure("Q8_0 split-K4 projection shape is not supported"));
            }
            weights[i] = t.bytes.device_ptr(stream).0;
            rows[i] = t.rows;
        }
        let total_rows: i32 = rows.iter().sum();
        let needed = SPLITK_SPLITS * tokens as usize * total_rows as usize;
        if needed > self.partials.len() {
            return Err(failure("Q8_0 split-K4 partials buffer too small"));
        }
        let kernel = if tokens <= 8 {
            &self.splitk4_8
        } else {
            &self.splitk4_16
        };
        let mut args = stream.launch_builder(kernel);
        for w in &weights {
            args.arg(w);
        }
        args.arg(&self.partials);
        for r in &rows {
            args.arg(r);
        }
        args.arg(values).arg(scales).arg(&width).arg(&tokens);
        let config = LaunchConfig {
            grid_dim: (total_rows as u32 / 32, SPLITK_SPLITS as u32, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(config) }.map(|_| ()).map_err(failure)
    }

    /// Parallel `(width / 256) x tokens` Split-K=4 residual add (`x += sum_s partials[s]`).
    fn launch_splitk4_add_residual(
        &self,
        stream: &CudaStream,
        x: &mut CudaSlice<f32>,
        width: i32,
        tokens: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let mut args = stream.launch_builder(&self.splitk4_add_residual);
        args.arg(x)
            .arg(&self.partials)
            .arg(&width)
            .arg(&tokens)
            .arg(status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: ((width as u32).div_ceil(256), tokens as u32, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    /// Up to three projections of `tokens` quantized prompt rows in ONE fused launch
    /// (`q8_0_prompt_multi64/128` for `tokens > 64`, `q8_0_slot_multi8/16` otherwise).
    fn launch_prompt_multi(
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
            .ok_or_else(|| failure("Q8_0 prompt launch takes one to three projections"))?;
        let width = first.0.width;
        let mut weights = [first.0.bytes.device_ptr(stream).0; 3];
        let mut outputs = [first.1; 3];
        let mut rows = [0i32; 3];
        let mut active_rows = Vec::with_capacity(targets.len());
        for (i, (t, y)) in targets.iter().enumerate() {
            if !tensor_ok(t) || t.width != width {
                return Err(failure("Q8_0 prompt projection shape is not supported"));
            }
            weights[i] = t.bytes.device_ptr(stream).0;
            outputs[i] = *y;
            rows[i] = t.rows;
            active_rows.push(t.rows);
        }
        let (plan, grid_dim) = prompt_plan_multi(&active_rows, tokens);
        let (kernel, shared_mem_bytes) = match plan {
            PromptKernel::Small => {
                if targets.len() == 2
                    && tokens <= MAX_ROWS as i32
                    && rows[0] % 64 == 0
                    && rows[1] % 64 == 0
                {
                    let (k, tile) = if tokens <= 8 {
                        (&self.shared2_8, 8u32)
                    } else {
                        (&self.shared2_16, 16u32)
                    };
                    let mut args = stream.launch_builder(k);
                    args.arg(&weights[0])
                        .arg(&weights[1])
                        .arg(&outputs[0])
                        .arg(&outputs[1])
                        .arg(&rows[0])
                        .arg(&rows[1])
                        .arg(values)
                        .arg(scales)
                        .arg(&width)
                        .arg(&tokens)
                        .arg(status);
                    let config = LaunchConfig {
                        grid_dim: (
                            (rows[0] as u32).div_ceil(64) + (rows[1] as u32).div_ceil(64),
                            (tokens as u32).div_ceil(tile),
                            1,
                        ),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    return unsafe { args.launch(config) }.map(|_| ()).map_err(failure);
                }
                return self.launch_multi(stream, targets, values, scales, tokens, status);
            }
            PromptKernel::Tile64 => (&self.prompt_multi64, 0u32),
            PromptKernel::Tile128 => (&self.prompt_multi128, PROMPT_128_SHARED),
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
            grid_dim,
            block_dim: (256, 1, 1),
            shared_mem_bytes,
        };
        unsafe { args.launch(config) }.map(|_| ()).map_err(failure)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_rms_norm_quant(
        &self,
        stream: &CudaStream,
        x: &CudaSlice<f32>,
        norm_w: &DeviceTensor,
        values: &mut CudaSlice<i8>,
        scales: &mut CudaSlice<f32>,
        width: i32,
        tokens: i32,
        epsilon: f32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let mut args = stream.launch_builder(&self.rms_norm_quant);
        args.arg(x)
            .arg(&norm_w.bytes)
            .arg(values)
            .arg(scales)
            .arg(&width)
            .arg(&epsilon)
            .arg(status);
        let block_x = if width <= 4096 && width % 128 == 0 {
            (width / 4) as u32
        } else {
            256
        };
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (tokens as u32, 1, 1),
                block_dim: (block_x, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_residual_rms_norm_quant(
        &self,
        stream: &CudaStream,
        x: &mut CudaSlice<f32>,
        delta: &CudaSlice<f32>,
        norm_w: &DeviceTensor,
        values: &mut CudaSlice<i8>,
        scales: &mut CudaSlice<f32>,
        width: i32,
        tokens: i32,
        epsilon: f32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let mut args = stream.launch_builder(&self.residual_rms_norm_quant);
        args.arg(x)
            .arg(delta)
            .arg(&norm_w.bytes)
            .arg(values)
            .arg(scales)
            .arg(&width)
            .arg(&epsilon)
            .arg(status);
        let block_x = if width <= 4096 && width % 128 == 0 {
            (width / 4) as u32
        } else {
            256
        };
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (tokens as u32, 1, 1),
                block_dim: (block_x, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    fn launch_swiglu_quant(
        &self,
        stream: &CudaStream,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        values: &mut CudaSlice<i8>,
        scales: &mut CudaSlice<f32>,
        count: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let mut args = stream.launch_builder(&self.swiglu_quant);
        args.arg(gate)
            .arg(up)
            .arg(values)
            .arg(scales)
            .arg(&count)
            .arg(status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: ((count as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    fn launch_quantize32(
        &self,
        stream: &CudaStream,
        x: &CudaSlice<f32>,
        values: &mut CudaSlice<i8>,
        scales: &mut CudaSlice<f32>,
        count: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let mut args = stream.launch_builder(&self.quantize32);
        args.arg(x)
            .arg(values)
            .arg(scales)
            .arg(&count)
            .arg(status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: ((count as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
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

    /// Whether `slot_batch_forward_q8_0` can run the fused Split-K=4 decode path.
    pub(super) fn q8_0_slot_decode_fused_supported(&self) -> bool {
        let s = &self.weights.spec;
        s.dim == 128
            && s.width % 2048 == 0
            && s.used == 1
            && !self.weights.layers.is_empty()
            && self.weights.rope_factors.is_none()
            && self.weights.layers.iter().all(|l| {
                l.norm.is_some()
                    && l.ffn_norm.is_some()
                    && l.q_norm.is_some()
                    && l.k_norm.is_some()
                    && l.q.width % 2048 == 0
                    && l.output.width % 2048 == 0
                    && l.down.width % 2048 == 0
            })
    }

    /// Whether `q8_0_slot_prefill_forward` can run `prefill_slot_chunks`.
    pub(in crate::cuda) fn q8_0_slot_prefill_supported(&self) -> bool {
        let s = &self.weights.spec;
        self.paged_kv.is_none()
            && self.slot_prefill_capacity() > 0
            && s.info.architecture != "olmo2"
            && s.width % 256 == 0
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
            })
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
        let max_splitk_rows = self
            .weights
            .layers
            .iter()
            .map(|l| {
                let qkv = (l.q.rows + l.k.rows + l.v.rows) as usize;
                qkv.max(l.output.rows as usize).max(l.down.rows as usize)
            })
            .max()
            .unwrap_or(1);
        let partials = self
            .stream
            .alloc_zeros(SPLITK_SPLITS * MAX_ROWS * max_splitk_rows)
            .map_err(failure)?;
        Ok(Some(Kernels {
            lmhead8: load("q8_0_slot_lmhead8")?,
            lmhead16: load("q8_0_slot_lmhead16")?,
            shared2_8: load("q8_0_slot_shared2_8")?,
            shared2_16: load("q8_0_slot_shared2_16")?,
            multi8: load("q8_0_slot_multi8")?,
            multi16: load("q8_0_slot_multi16")?,
            splitk4_8: load("q8_0_slot_splitk4_8")?,
            splitk4_16: load("q8_0_slot_splitk4_16")?,
            prompt_multi64: load("q8_0_prompt_multi64")?,
            prompt_multi128: load_prompt_multi128(&module)?,
            splitk4_add_residual: load("q8_0_splitk4_add_residual")?,
            rms_norm_quant: load("q8_0_rms_norm_quant")?,
            residual_rms_norm_quant: load("q8_0_residual_rms_norm_quant")?,
            splitk4_qkv_rope_cache_f16: load("q8_0_splitk4_qkv_rope_cache_f16")?,
            swiglu_quant: load("q8_0_swiglu_quant")?,
            quantize32: load("q8_0_quantize32")?,
            attention_decode_g4_f16: load("q8_0_attention_decode_slots_g4_f16")?,
            attention_combine_quant: load("q8_0_attention_combine_quant_slots")?,
            partials,
        }))
    }

    /// Projections of one input already quantized in `work.residual_mma3`: one fused
    /// multi-matrix launch for both decode tiles (`<= 64`) and prompt GEMMs (`> 64`).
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
        kernels.launch_prompt_multi(
            &self.stream,
            &targets,
            &x.values,
            &x.scales,
            tokens,
            &mut work.status,
        )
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
    /// `work.normalized` holds the FFN input (fallback decode path without fused norms).
    pub(super) fn q8_0_slot_ffn(
        &mut self,
        kernels: &Kernels,
        layer: usize,
        tokens: i32,
    ) -> Result<()> {
        let up_width = self.weights.layers[layer].up.width;
        {
            let x = self
                .work
                .residual_mma3
                .as_mut()
                .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
            x.format = ResidualFormat::Single;
            kernels.launch_quantize32(
                &self.stream,
                &self.work.normalized,
                &mut x.values,
                &mut x.scales,
                tokens * up_width,
                &mut self.work.status,
            )?;
        }
        self.q8_0_slot_project(kernels, layer, &[SlotProj::Gate, SlotProj::Up], tokens)?;
        let count = tokens * self.weights.layers[layer].down.width;
        {
            let x = self
                .work
                .residual_mma3
                .as_mut()
                .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
            x.format = ResidualFormat::Single;
            kernels.launch_swiglu_quant(
                &self.stream,
                &self.work.gate,
                &self.work.up,
                &mut x.values,
                &mut x.scales,
                count,
                &mut self.work.status,
            )?;
        }
        self.q8_0_slot_project(kernels, layer, &[SlotProj::Down], tokens)
    }

    /// Fully fused, CUDA-Graph-capturable Q8_0 multi-slot decode forward pass (`2 <= n <= 16`).
    pub(super) fn slot_batch_forward_q8_0(
        &mut self,
        n: usize,
        batch: &SlotBatch,
        kernels: &Kernels,
    ) -> Result<()> {
        let (w, heads, kv_heads, neox, embedding_scale, rope_base, epsilon) = {
            let s = &self.weights.spec;
            (
                s.width as i32,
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
        let use_fast_noncascade_attn = heads == 4 * kv_heads
            && std::env::var_os("PALITO_NO_Q8_0_ATTN").is_none();

        // Layer 0 fused Attn RMSNorm + Q8 quantization directly into residual_mma3.
        {
            let norm0 = self.weights.layers[0]
                .norm
                .as_ref()
                .ok_or_else(|| failure("Q8_0 fused decode requires layer norm"))?;
            let q8x = self
                .work
                .residual_mma3
                .as_mut()
                .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
            q8x.format = ResidualFormat::Single;
            kernels.launch_rms_norm_quant(
                &self.stream,
                &self.work.x,
                norm0,
                &mut q8x.values,
                &mut q8x.scales,
                w,
                n_i32,
                epsilon,
                &mut self.work.status,
            )?;
        }

        for index in 0..n_layers {
            let key_table = batch.keys.slice(index * n..(index + 1) * n);
            let value_table = batch.values.slice(index * n..(index + 1) * n);

            // 1. 4-way Split-K Q+K+V projection -> kernels.partials (1,536 CTAs)
            {
                let l = &self.weights.layers[index];
                let q8x = self
                    .work
                    .residual_mma3
                    .as_ref()
                    .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                kernels.launch_splitk4(
                    &self.stream,
                    &[&l.q, &l.k, &l.v],
                    &q8x.values,
                    &q8x.scales,
                    n_i32,
                )?;
            }

            // 2. Fused 4-split QKV reduce + Q/K head norm + RoPE + FP16 KV write (640 CTAs)
            {
                let l = &self.weights.layers[index];
                let qn = l.q_norm.as_ref().unwrap();
                let kn = l.k_norm.as_ref().unwrap();
                let mut args = self.stream.launch_builder(&kernels.splitk4_qkv_rope_cache_f16);
                args.arg(&kernels.partials)
                    .arg(&mut self.work.q)
                    .arg(&qn.bytes)
                    .arg(&heads)
                    .arg(&kn.bytes)
                    .arg(&key_table)
                    .arg(&value_table)
                    .arg(&kv_heads)
                    .arg(&epsilon)
                    .arg(&batch.positions)
                    .arg(&rope_base)
                    .arg(&neox)
                    .arg(&n_i32)
                    .arg(&mut self.work.status);
                unsafe {
                    args.launch(LaunchConfig {
                        grid_dim: ((heads + kv_heads) as u32, n as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map(|_| ())
                .map_err(failure)?;
            }

            // 3. Multi-slot attention: keep proven `attention_slots_suffix` when cascade is
            // active (PC ON), and use high-occupancy 4-warp key-split for non-cascade (PC OFF).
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
            } else if use_fast_noncascade_attn {
                let zero = 0i32;
                let mut args = self.stream.launch_builder(&kernels.attention_decode_g4_f16);
                args.arg(&self.work.q)
                    .arg(&key_table)
                    .arg(&value_table)
                    .arg(&batch.partials)
                    .arg(&heads)
                    .arg(&kv_heads)
                    .arg(&batch.positions)
                    .arg(&zero)
                    .arg(&zero);
                unsafe {
                    args.launch(LaunchConfig {
                        grid_dim: (kv_heads as u32, batch.chunks as u32, n as u32),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map(|_| ())
                .map_err(failure)?;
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
            }

            // Fused attention combine + Q8 quantize directly into residual_mma3.
            {
                let q8x = self
                    .work
                    .residual_mma3
                    .as_mut()
                    .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                q8x.format = ResidualFormat::Single;
                let mut args = self.stream.launch_builder(&kernels.attention_combine_quant);
                args.arg(&batch.partials)
                    .arg(&mut q8x.values)
                    .arg(&mut q8x.scales)
                    .arg(&heads)
                    .arg(&batch.prefix_chunks)
                    .arg(&batch.chunks)
                    .arg(&batch.prefix_len)
                    .arg(&batch.positions)
                    .arg(&mut self.work.status);
                unsafe {
                    args.launch(LaunchConfig {
                        grid_dim: (heads as u32, n as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map(|_| ())
                .map_err(failure)?;
            }

            // 4. 4-way Split-K O projection -> kernels.partials (1,024 CTAs)
            {
                let l = &self.weights.layers[index];
                let q8x = self
                    .work
                    .residual_mma3
                    .as_ref()
                    .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                kernels.launch_splitk4(
                    &self.stream,
                    &[&l.output],
                    &q8x.values,
                    &q8x.scales,
                    n_i32,
                )?;
            }

            // 5. Parallel 256-CTA Split-K=4 residual add + fused FFN RMSNorm + Q8 quantize
            kernels.launch_splitk4_add_residual(
                &self.stream,
                &mut self.work.x,
                w,
                n_i32,
                &mut self.work.status,
            )?;
            {
                let ffn_norm = self.weights.layers[index].ffn_norm.as_ref().unwrap();
                let q8x = self
                    .work
                    .residual_mma3
                    .as_mut()
                    .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                q8x.format = ResidualFormat::Single;
                kernels.launch_rms_norm_quant(
                    &self.stream,
                    &self.work.x,
                    ffn_norm,
                    &mut q8x.values,
                    &mut q8x.scales,
                    w,
                    n_i32,
                    epsilon,
                    &mut self.work.status,
                )?;
            }

            // 6. Single-pass 128-bit streaming Gate+Up (1,536 CTAs, zero partials) -> SwiGLU+quant
            self.q8_0_slot_project(kernels, index, &[SlotProj::Gate, SlotProj::Up], n_i32)?;
            {
                let count = n_i32 * self.weights.layers[index].down.width;
                let q8x = self
                    .work
                    .residual_mma3
                    .as_mut()
                    .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                q8x.format = ResidualFormat::Single;
                kernels.launch_swiglu_quant(
                    &self.stream,
                    &self.work.gate,
                    &self.work.up,
                    &mut q8x.values,
                    &mut q8x.scales,
                    count,
                    &mut self.work.status,
                )?;
            }

            // 7. 4-way Split-K Down projection -> kernels.partials (1,024 CTAs)
            {
                let l = &self.weights.layers[index];
                let q8x = self
                    .work
                    .residual_mma3
                    .as_ref()
                    .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                kernels.launch_splitk4(
                    &self.stream,
                    &[&l.down],
                    &q8x.values,
                    &q8x.scales,
                    n_i32,
                )?;
            }

            // 8. Parallel 256-CTA Split-K=4 residual add (+ next layer Attn norm + quant)
            kernels.launch_splitk4_add_residual(
                &self.stream,
                &mut self.work.x,
                w,
                n_i32,
                &mut self.work.status,
            )?;
            if index + 1 < n_layers {
                let next_norm = self.weights.layers[index + 1].norm.as_ref().unwrap();
                let q8x = self
                    .work
                    .residual_mma3
                    .as_mut()
                    .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                q8x.format = ResidualFormat::Single;
                kernels.launch_rms_norm_quant(
                    &self.stream,
                    &self.work.x,
                    next_norm,
                    &mut q8x.values,
                    &mut q8x.scales,
                    w,
                    n_i32,
                    epsilon,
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

    /// LM head of the `tokens <= MAX_ROWS` rows in `work.normalized` into `work.batch_logits`.
    /// Uses dedicated `q8_0_slot_lmhead8/16` (64 rows/CTA, SMEM-shared `x`, 128-bit streaming W).
    pub(in crate::cuda) fn q8_0_slot_head(&mut self, tokens: usize) -> Result<bool> {
        if tokens > MAX_ROWS || !self.q8_0_slot_head_supported() {
            return Ok(false);
        }
        self.ensure_slot_batch_init()?;
        let width = self.weights.spec.width;
        let kernels = self
            .slot_batch
            .as_ref()
            .and_then(|batch| batch.q8_0.as_ref())
            .ok_or_else(|| failure("Q8_0 slot kernels missing"))?;
        {
            let x = self
                .work
                .residual_mma3
                .as_mut()
                .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
            x.format = ResidualFormat::Single;
            kernels.launch_quantize32(
                &self.stream,
                &self.work.normalized,
                &mut x.values,
                &mut x.scales,
                (tokens * width) as i32,
                &mut self.work.status,
            )?;
        }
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
        kernels.launch_lmhead(
            &self.stream,
            (t, y),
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
        let n_layers = self.weights.layers.len();
        let segments = prompt.count;

        // Layer 0 fused Attn RMSNorm + Q8 quantize (no work.normalized roundtrip).
        {
            let norm0 = self.weights.layers[0].norm.as_ref().unwrap();
            let q8x = self
                .work
                .residual_mma3
                .as_mut()
                .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
            q8x.format = ResidualFormat::Single;
            kernels.launch_rms_norm_quant(
                &self.stream,
                &self.work.x,
                norm0,
                &mut q8x.values,
                &mut q8x.scales,
                w,
                n,
                epsilon,
                &mut self.work.status,
            )?;
        }

        for index in 0..n_layers {
            // Fused single-launch Q+K+V prompt GEMM (BM=128).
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
            {
                let count = n * self.weights.layers[index].output.width;
                let q8x = self
                    .work
                    .residual_mma3
                    .as_mut()
                    .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                q8x.format = ResidualFormat::Single;
                kernels.launch_quantize32(
                    &self.stream,
                    &self.work.attended,
                    &mut q8x.values,
                    &mut q8x.scales,
                    count,
                    &mut self.work.status,
                )?;
            }
            self.q8_0_slot_project(kernels, index, &[SlotProj::Output], n)?;

            // Fused post-attention residual + FFN RMSNorm + Q8 quantize (3 kernels -> 1).
            {
                let ffn_norm = self.weights.layers[index].ffn_norm.as_ref().unwrap();
                let q8x = self
                    .work
                    .residual_mma3
                    .as_mut()
                    .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                q8x.format = ResidualFormat::Single;
                kernels.launch_residual_rms_norm_quant(
                    &self.stream,
                    &mut self.work.x,
                    &self.work.projected,
                    ffn_norm,
                    &mut q8x.values,
                    &mut q8x.scales,
                    w,
                    n,
                    epsilon,
                    &mut self.work.status,
                )?;
            }

            // Fused single-launch Gate+Up prompt GEMM (BM=128) -> SwiGLU+quantize -> Down GEMM.
            self.q8_0_slot_project(kernels, index, &[SlotProj::Gate, SlotProj::Up], n)?;
            {
                let count = n * self.weights.layers[index].down.width;
                let q8x = self
                    .work
                    .residual_mma3
                    .as_mut()
                    .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                q8x.format = ResidualFormat::Single;
                kernels.launch_swiglu_quant(
                    &self.stream,
                    &self.work.gate,
                    &self.work.up,
                    &mut q8x.values,
                    &mut q8x.scales,
                    count,
                    &mut self.work.status,
                )?;
            }
            self.q8_0_slot_project(kernels, index, &[SlotProj::Down], n)?;

            // Fused post-FFN residual + next layer's Attn RMSNorm + Q8 quantize (3 kernels -> 1).
            if index + 1 < n_layers {
                let next_norm = self.weights.layers[index + 1].norm.as_ref().unwrap();
                let q8x = self
                    .work
                    .residual_mma3
                    .as_mut()
                    .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                q8x.format = ResidualFormat::Single;
                kernels.launch_residual_rms_norm_quant(
                    &self.stream,
                    &mut self.work.x,
                    &self.work.down,
                    next_norm,
                    &mut q8x.values,
                    &mut q8x.scales,
                    w,
                    n,
                    epsilon,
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

#[cfg(test)]
#[path = "slot_q8_0_tests.rs"]
mod tests;
