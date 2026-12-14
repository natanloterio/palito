//! Native Blackwell `sm_120` (and Ada/Hopper `sm_89+`) FP8 E4M3FN CUDA kernel wrapper (`fp8.cu`).
//!
//! Matches the exact `FP8_B128` planar device tensor layout:
//! - Plane 0 (`0 .. rows * width`): contiguous row-major `u8` E4M3FN weight codes `[rows, width]`
//! - Plane 1 (`scales_offset = ((rows * width) + 15) & !15`): contiguous row-major `f32`
//!   `weight_scale_inv` `[ceil(rows / 128), width / 128]`
//!
//! All 17 kernels in `fp8.cu` compile via NVRTC (`compute_120` / `compute_89`) with 0 register
//! spills verified by `ptxas --gpu-name=sm_120 -v`.

#![allow(dead_code)]

use super::{CompileOptions, cache, failure};
use crate::Result;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use std::{path::Path, sync::Arc};

const SOURCE: &str = include_str!("fp8.cu");

/// Block size for `1x128` activation quantization and `128x128` weight block scales.
pub const FP8_BLOCK_SIZE: usize = 128;

/// Cross-CTA Split-K count for multi-slot FP8 decode (`fp8_slot_splitk4_{4,8,16}`).
pub const FP8_SPLITK_SPLITS: usize = 4;

/// Blocks that saturate an RTX 5090 (170 SMs) before preferring `128x128` over `64x64`.
const FULL_WIDE_WAVE_BLOCKS: u32 = 170;

/// Byte offset of Plane 1 (`weight_scale_inv` `f32` array) inside an `FP8_B128` device buffer.
#[inline]
pub const fn fp8_scales_offset(rows: usize, width: usize) -> usize {
    (rows * width + 15) & !15
}

/// Total byte size of an `FP8_B128` planar device buffer (`Plane 0` codes + 16B align + `Plane 1` scales).
#[inline]
pub const fn fp8_packed_bytes(rows: usize, width: usize) -> usize {
    let scale_rows = rows.div_ceil(FP8_BLOCK_SIZE);
    let scale_cols = width / FP8_BLOCK_SIZE;
    fp8_scales_offset(rows, width) + scale_rows * scale_cols * 4
}

/// Whether `(width, rows)` is valid for `FP8_B128` prefill and matvec kernels.
#[inline]
pub const fn fp8_shape_ok(width: i32, rows: i32) -> bool {
    width > 0 && width % 128 == 0 && rows > 0
}

/// Whether `(width, rows)` is valid for 4-way Split-K batched decode (`width % 512 == 0`, `rows % 16 == 0`).
#[inline]
pub const fn fp8_splitk4_shape_ok(width: i32, rows: i32) -> bool {
    width > 0 && width % 512 == 0 && rows > 0 && rows % 16 == 0
}

/// Prompt GEMM tile selection (`fp8_prompt_multi64` vs `fp8_prompt_multi128`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fp8PromptTile {
    /// `BM=64, BN=64, BK=64`, 128 threads, 16.5 KB SMEM, 4 CTAs/SM (`16` warps/SM).
    Tile64,
    /// `BM=128, BN=128, BK=64`, 256 threads, 33.0 KB SMEM, 2 CTAs/SM (`16` warps/SM).
    Tile128,
}

/// Selects `Fp8PromptTile` and launch grid `(gx, gy, 1)` for 1..=3 projections sharing the same input.
pub fn fp8_prompt_plan(rows_list: &[i32], tokens: i32) -> (Fp8PromptTile, (u32, u32, u32)) {
    let n = tokens.max(1) as u32;
    let m128: u32 = rows_list.iter().map(|&r| (r as u32).div_ceil(128)).sum();
    let n128 = n.div_ceil(128);
    if m128 * n128 >= FULL_WIDE_WAVE_BLOCKS {
        (Fp8PromptTile::Tile128, (m128, n128, 1))
    } else {
        let m64: u32 = rows_list.iter().map(|&r| (r as u32).div_ceil(64)).sum();
        (Fp8PromptTile::Tile64, (m64, n.div_ceil(64), 1))
    }
}

/// Compiled native FP8 E4M3FN + BF16 LM-head CUDA kernel library.
pub struct Fp8Kernels {
    quantize_128: CudaFunction,
    rms_norm_quant_128: CudaFunction,
    add_rms_norm_quant_128: CudaFunction,
    swiglu_quant_128: CudaFunction,
    prompt_multi128: CudaFunction,
    prompt_multi64: CudaFunction,
    matvec: CudaFunction,
    matvec_qkv: CudaFunction,
    matvec_gate_up_swiglu: CudaFunction,
    slot_splitk4_4: CudaFunction,
    slot_splitk4_8: CudaFunction,
    slot_splitk4_16: CudaFunction,
    slot_splitk4_reduce_add_norm_quant: CudaFunction,
    slot_splitk4_gate_up_swiglu_quant: CudaFunction,
    slot_splitk4_qkv_rope_cache_f16: CudaFunction,
    bf16_slot_lmhead: CudaFunction,
}

impl Fp8Kernels {
    /// Compiles and loads all kernels from `src/cuda/fp8.cu` via NVRTC (`compute_120` / `compute_89`).
    pub fn compile(
        ctx: &Arc<CudaContext>,
        compute_cap: (i32, i32),
        cache_dir: Option<&Path>,
    ) -> Result<Self> {
        if compute_cap < (8, 9) {
            return Err(failure(format!(
                "native FP8 kernels require sm_89+ (got sm_{}{})",
                compute_cap.0, compute_cap.1
            )));
        }
        let ptx = cache::compile(
            cache_dir,
            SOURCE,
            CompileOptions {
                fmad: Some(true),
                options: vec![cache::nvrtc_arch_flag(compute_cap, false)],
                ..Default::default()
            },
        )?;
        let module = ctx.load_module(ptx).map_err(failure)?;
        let load = |name: &str| module.load_function(name).map_err(failure);
        Ok(Self {
            quantize_128: load("fp8_quantize_128")?,
            rms_norm_quant_128: load("fp8_rms_norm_quant_128")?,
            add_rms_norm_quant_128: load("fp8_add_rms_norm_quant_128")?,
            swiglu_quant_128: load("fp8_swiglu_quant_128")?,
            prompt_multi128: load("fp8_prompt_multi128")?,
            prompt_multi64: load("fp8_prompt_multi64")?,
            matvec: load("fp8_matvec")?,
            matvec_qkv: load("fp8_matvec_qkv")?,
            matvec_gate_up_swiglu: load("fp8_matvec_gate_up_swiglu")?,
            slot_splitk4_4: load("fp8_slot_splitk4_4")?,
            slot_splitk4_8: load("fp8_slot_splitk4_8")?,
            slot_splitk4_16: load("fp8_slot_splitk4_16")?,
            slot_splitk4_reduce_add_norm_quant: load("fp8_slot_splitk4_reduce_add_norm_quant")?,
            slot_splitk4_gate_up_swiglu_quant: load("fp8_slot_splitk4_gate_up_swiglu_quant")?,
            slot_splitk4_qkv_rope_cache_f16: load("fp8_slot_splitk4_qkv_rope_cache_f16")?,
            bf16_slot_lmhead: load("bf16_slot_lmhead")?,
        })
    }

    // ------------------------------------------------------------------------
    // Family 1: Dynamic 1x128 Online FP8 Activation Quantizers
    // ------------------------------------------------------------------------

    pub fn launch_quantize_128(
        &self,
        stream: &CudaStream,
        x: &CudaSlice<f32>,
        q: &mut CudaSlice<u8>,
        scales: &mut CudaSlice<f32>,
        count: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        if count <= 0 || count % 128 != 0 {
            return Err(failure("fp8_quantize_128 requires positive count % 128 == 0"));
        }
        let mut args = stream.launch_builder(&self.quantize_128);
        args.arg(x).arg(q).arg(scales).arg(&count).arg(status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: ((count as u32).div_ceil(512), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rms_norm_quant_128<W>(
        &self,
        stream: &CudaStream,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<W>,
        eps: f32,
        q: &mut CudaSlice<u8>,
        scales: &mut CudaSlice<f32>,
        rows: i32,
        width: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        if !fp8_shape_ok(width, rows) {
            return Err(failure("fp8_rms_norm_quant_128 requires width % 128 == 0 and rows > 0"));
        }
        let block_x = if width <= 4096 { (width / 4) as u32 } else { 256 };
        let mut args = stream.launch_builder(&self.rms_norm_quant_128);
        args.arg(x)
            .arg(weight)
            .arg(&eps)
            .arg(q)
            .arg(scales)
            .arg(&rows)
            .arg(&width)
            .arg(status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (block_x, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_add_rms_norm_quant_128<W>(
        &self,
        stream: &CudaStream,
        residual: &mut CudaSlice<f32>,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<W>,
        eps: f32,
        q: &mut CudaSlice<u8>,
        scales: &mut CudaSlice<f32>,
        rows: i32,
        width: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        if !fp8_shape_ok(width, rows) {
            return Err(failure(
                "fp8_add_rms_norm_quant_128 requires width % 128 == 0 and rows > 0",
            ));
        }
        let block_x = if width <= 4096 { (width / 4) as u32 } else { 256 };
        let mut args = stream.launch_builder(&self.add_rms_norm_quant_128);
        args.arg(residual)
            .arg(x)
            .arg(weight)
            .arg(&eps)
            .arg(q)
            .arg(scales)
            .arg(&rows)
            .arg(&width)
            .arg(status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (block_x, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_swiglu_quant_128(
        &self,
        stream: &CudaStream,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        q: &mut CudaSlice<u8>,
        scales: &mut CudaSlice<f32>,
        count: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        if count <= 0 || count % 128 != 0 {
            return Err(failure("fp8_swiglu_quant_128 requires positive count % 128 == 0"));
        }
        let mut args = stream.launch_builder(&self.swiglu_quant_128);
        args.arg(gate)
            .arg(up)
            .arg(q)
            .arg(scales)
            .arg(&count)
            .arg(status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: ((count as u32).div_ceil(512), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    // ------------------------------------------------------------------------
    // Family 2: High-Throughput sm_120 FP8 Tensor Core Prefill GEMM
    // ------------------------------------------------------------------------

    /// Launches `fp8_prompt_multi128` or `fp8_prompt_multi64` for 1..=3 projections sharing `(values, scales)`.
    /// Each entry in `targets` is `(weight_dev_ptr, output_dev_ptr, rows)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_prompt_multi(
        &self,
        stream: &CudaStream,
        targets: &[(u64, u64, i32)],
        values: &CudaSlice<u8>,
        scales: &CudaSlice<f32>,
        width: i32,
        tokens: i32,
        tile_override: Option<Fp8PromptTile>,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let &first = targets
            .first()
            .filter(|_| targets.len() <= 3 && tokens > 0)
            .ok_or_else(|| failure("fp8_prompt_multi takes 1..=3 targets and tokens > 0"))?;
        let mut weights = [first.0; 3];
        let mut outputs = [first.1; 3];
        let mut rows = [0i32; 3];
        let mut rows_vec = [0i32; 3];
        for (i, &(w, y, r)) in targets.iter().enumerate() {
            if !fp8_shape_ok(width, r) {
                return Err(failure("fp8_prompt_multi projection shape is not supported"));
            }
            weights[i] = w;
            outputs[i] = y;
            rows[i] = r;
            rows_vec[i] = r;
        }
        let active_rows = &rows_vec[..targets.len()];
        let (tile, grid_dim) = match tile_override {
            Some(Fp8PromptTile::Tile128) => {
                let m: u32 = active_rows.iter().map(|&r| (r as u32).div_ceil(128)).sum();
                (Fp8PromptTile::Tile128, (m, (tokens as u32).div_ceil(128), 1))
            }
            Some(Fp8PromptTile::Tile64) => {
                let m: u32 = active_rows.iter().map(|&r| (r as u32).div_ceil(64)).sum();
                (Fp8PromptTile::Tile64, (m, (tokens as u32).div_ceil(64), 1))
            }
            None => fp8_prompt_plan(active_rows, tokens),
        };
        let (kernel, block_x) = match tile {
            Fp8PromptTile::Tile128 => (&self.prompt_multi128, 256u32),
            Fp8PromptTile::Tile64 => (&self.prompt_multi64, 128u32),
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
        unsafe {
            args.launch(LaunchConfig {
                grid_dim,
                block_dim: (block_x, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    // ------------------------------------------------------------------------
    // Family 3: High-Bandwidth B = 1 Single-Stream Decode Kernels
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn launch_matvec(
        &self,
        stream: &CudaStream,
        w: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        rows: i32,
        width: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        if !fp8_shape_ok(width, rows) {
            return Err(failure("fp8_matvec requires width % 128 == 0 and rows > 0"));
        }
        let mut args = stream.launch_builder(&self.matvec);
        args.arg(w).arg(x).arg(y).arg(&rows).arg(&width).arg(status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: ((rows as u32).div_ceil(8), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_matvec_qkv(
        &self,
        stream: &CudaStream,
        wq: &CudaSlice<u8>,
        wk: &CudaSlice<u8>,
        wv: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        yq: &mut CudaSlice<f32>,
        yk: &mut CudaSlice<f32>,
        yv: &mut CudaSlice<f32>,
        rq: i32,
        rk: i32,
        rv: i32,
        width: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        if !fp8_shape_ok(width, rq) || !fp8_shape_ok(width, rk) || !fp8_shape_ok(width, rv) {
            return Err(failure("fp8_matvec_qkv requires width % 128 == 0 and positive rows"));
        }
        let gx = (rq as u32).div_ceil(8) + (rk as u32).div_ceil(8) + (rv as u32).div_ceil(8);
        let mut args = stream.launch_builder(&self.matvec_qkv);
        args.arg(wq)
            .arg(wk)
            .arg(wv)
            .arg(x)
            .arg(yq)
            .arg(yk)
            .arg(yv)
            .arg(&rq)
            .arg(&rk)
            .arg(&rv)
            .arg(&width)
            .arg(status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (gx, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_matvec_gate_up_swiglu(
        &self,
        stream: &CudaStream,
        wg: &CudaSlice<u8>,
        wu: &CudaSlice<u8>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        rows: i32,
        width: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        if !fp8_shape_ok(width, rows) {
            return Err(failure(
                "fp8_matvec_gate_up_swiglu requires width % 128 == 0 and rows > 0",
            ));
        }
        let mut args = stream.launch_builder(&self.matvec_gate_up_swiglu);
        args.arg(wg)
            .arg(wu)
            .arg(x)
            .arg(y)
            .arg(&rows)
            .arg(&width)
            .arg(status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: ((rows as u32).div_ceil(4), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    // ------------------------------------------------------------------------
    // Family 4: CUDA-Graphed Multi-Slot Batched Decode + Fused Epilogues + BF16 LM-Head
    // ------------------------------------------------------------------------

    /// Launches 4-way Split-K FP8 MMA decode (`fp8_slot_splitk4_{4,8,16}`) for 1..=3 matrices.
    /// Each entry in `targets` is `(weight_dev_ptr, rows)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_slot_splitk4(
        &self,
        stream: &CudaStream,
        targets: &[(u64, i32)],
        partials: &mut CudaSlice<f32>,
        values: &CudaSlice<u8>,
        scales: &CudaSlice<f32>,
        width: i32,
        tokens: i32,
    ) -> Result<()> {
        let &first = targets
            .first()
            .filter(|_| targets.len() <= 3 && (1..=16).contains(&tokens))
            .ok_or_else(|| {
                failure("fp8_slot_splitk4 takes 1..=3 projections and 1..=16 tokens")
            })?;
        let mut weights = [first.0; 3];
        let mut rows = [0i32; 3];
        let mut total_tiles = 0u32;
        for (i, &(w, r)) in targets.iter().enumerate() {
            if !fp8_splitk4_shape_ok(width, r) {
                return Err(failure("fp8_slot_splitk4 projection shape is not supported"));
            }
            weights[i] = w;
            rows[i] = r;
            total_tiles += (r as u32).div_ceil(32);
        }
        let total_rows: usize = rows.iter().map(|&r| r as usize).sum();
        let needed = FP8_SPLITK_SPLITS * tokens as usize * total_rows;
        if partials.len() < needed {
            return Err(failure("fp8_slot_splitk4 partials buffer too small"));
        }
        let kernel = if tokens <= 4 {
            &self.slot_splitk4_4
        } else if tokens <= 8 {
            &self.slot_splitk4_8
        } else {
            &self.slot_splitk4_16
        };
        let mut args = stream.launch_builder(kernel);
        for w in &weights {
            args.arg(w);
        }
        args.arg(partials);
        for r in &rows {
            args.arg(r);
        }
        args.arg(values).arg(scales).arg(&width).arg(&tokens);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (total_tiles, FP8_SPLITK_SPLITS as u32, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_slot_splitk4_reduce_add_norm_quant<W>(
        &self,
        stream: &CudaStream,
        residual: &mut CudaSlice<f32>,
        partials: &CudaSlice<f32>,
        norm_w: &CudaSlice<W>,
        eps: f32,
        q_out: &mut CudaSlice<u8>,
        scales_out: &mut CudaSlice<f32>,
        width: i32,
        tokens: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        if !fp8_shape_ok(width, tokens) {
            return Err(failure(
                "fp8_slot_splitk4_reduce_add_norm_quant requires width % 128 == 0 and tokens > 0",
            ));
        }
        let block_x = if width <= 4096 { (width / 4) as u32 } else { 256 };
        let mut args = stream.launch_builder(&self.slot_splitk4_reduce_add_norm_quant);
        args.arg(residual)
            .arg(partials)
            .arg(norm_w)
            .arg(&eps)
            .arg(q_out)
            .arg(scales_out)
            .arg(&width)
            .arg(&tokens)
            .arg(status);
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
    pub fn launch_slot_splitk4_gate_up_swiglu_quant(
        &self,
        stream: &CudaStream,
        partials: &CudaSlice<f32>,
        q_out: &mut CudaSlice<u8>,
        scales_out: &mut CudaSlice<f32>,
        inter_width: i32,
        tokens: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        if !fp8_shape_ok(inter_width, tokens) {
            return Err(failure(
                "fp8_slot_splitk4_gate_up_swiglu_quant requires inter_width % 128 == 0 and tokens > 0",
            ));
        }
        let mut args = stream.launch_builder(&self.slot_splitk4_gate_up_swiglu_quant);
        args.arg(partials)
            .arg(q_out)
            .arg(scales_out)
            .arg(&inter_width)
            .arg(&tokens)
            .arg(status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: ((inter_width as u32).div_ceil(512), tokens as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_slot_splitk4_qkv_rope_cache_f16<W, K>(
        &self,
        stream: &CudaStream,
        partials: &CudaSlice<f32>,
        q_out: &mut CudaSlice<f32>,
        q_norm: &CudaSlice<W>,
        heads: i32,
        k_norm: &CudaSlice<W>,
        keys: &K,
        values: &K,
        kv_heads: i32,
        eps: f32,
        positions: &CudaSlice<i32>,
        base: f32,
        neox: i32,
        tokens: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()>
    where
        K: cudarc::driver::DevicePtr<u64>,
    {
        let (keys_ptr, _keys_guard) = keys.device_ptr(stream);
        let (values_ptr, _values_guard) = values.device_ptr(stream);
        let mut args = stream.launch_builder(&self.slot_splitk4_qkv_rope_cache_f16);
        args.arg(partials)
            .arg(q_out)
            .arg(q_norm)
            .arg(&heads)
            .arg(k_norm)
            .arg(&keys_ptr)
            .arg(&values_ptr)
            .arg(&kv_heads)
            .arg(&eps)
            .arg(positions)
            .arg(&base)
            .arg(&neox)
            .arg(&tokens)
            .arg(status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: ((heads + kv_heads) as u32, tokens as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_bf16_slot_lmhead<W>(
        &self,
        stream: &CudaStream,
        w_bf16: &CudaSlice<W>,
        x_f32: &CudaSlice<f32>,
        logits: &mut CudaSlice<f32>,
        rows: i32,
        width: i32,
        tokens: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        if rows <= 0 || width <= 0 || width % 64 != 0 || tokens <= 0 {
            return Err(failure(
                "bf16_slot_lmhead requires rows > 0, width % 64 == 0, tokens > 0",
            ));
        }
        let mut args = stream.launch_builder(&self.bf16_slot_lmhead);
        args.arg(w_bf16)
            .arg(x_f32)
            .arg(logits)
            .arg(&rows)
            .arg(&width)
            .arg(&tokens)
            .arg(status);
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: ((rows as u32).div_ceil(64), (tokens as u32).div_ceil(16), 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }
}

#[cfg(test)]
#[path = "fp8_tests.rs"]
mod tests;
