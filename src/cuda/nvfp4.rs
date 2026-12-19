//! Blackwell `sm_120a` CUDA runtime for `NvFp4Blk16`, `RouterFp16`, `LmHeadTwoStage`, and `Block-TEAL`.

use crate::{
    Error, Result,
    nvfp4::{
        LmHeadTwoStageHost, NVFP4_BLK_SIZE, NvFp4MoeTensorHost, NvFp4TensorHost, RouterFp16Host,
    },
};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, sys,
    },
    nvrtc::CompileOptions,
};
use std::{
    path::Path,
    sync::{Arc, Mutex},
};

fn cuda_err(e: impl std::fmt::Display) -> Error {
    Error::Backend(format!("CUDA NVFP4: {e}"))
}

/// Batched Tensor Core execution mode for `nvfp4_gemm_batched`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvFp4GemmMode {
    /// Automatic policy: lossless `W4A16Mma` for `M <= 64` (`EB-MTP` verification)
    /// and native `sm_120a` `W4A4Omma` (`OMMA.SF.16864`) for `M > 64` prefill when `K % 64 == 0`.
    Auto,
    /// Lossless `cvt.rn.f16x2.e2m1x2 * UE4M3` unpack -> `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`.
    W4A16Mma,
    /// Online GPU `E2M1 + UE4M3` activation quantization -> `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`.
    W4A4Omma,
}

/// Device-resident 2D `NVFP4` (`Codec::NvFp4Blk16`) weight tensor, optionally paired with
/// K-major 128-bit coalesced `Block-TEAL` tiles for zero-divergence slice skipping.
pub struct CudaNvFp4Tensor {
    pub rows: usize,
    pub cols: usize,
    pub global_scale: f32,
    pub packed_e2m1: CudaSlice<u8>,
    pub block_scales_ue4m3: CudaSlice<u8>,
    /// Optional K-major `[cols / 16, ceil(rows / 2)]` `uint4` (`4 * u32`) + `u16` scale pairs
    /// for 128-bit coalesced `Block-TEAL` (`W_down`) execution.
    pub teal_kmajor: Option<(CudaSlice<u32>, CudaSlice<u16>)>,
}

/// Device-resident 3D MoE `NVFP4` expert stack (`[n_experts, rows, cols]`).
pub struct CudaNvFp4MoeTensor {
    pub n_experts: usize,
    pub rows: usize,
    pub cols: usize,
    pub scales: CudaSlice<f32>,
    pub packed_e2m1: CudaSlice<u8>,
    pub block_scales_ue4m3: CudaSlice<u8>,
}

/// Device-resident `Codec::RouterFp16` (`[n_experts, d_model]` IEEE `f16`).
pub struct CudaRouterFp16 {
    pub n_experts: usize,
    pub d_model: usize,
    pub weights_f16: CudaSlice<u16>,
}

/// Device-resident `Codec::LmHeadTwoStage` (`Stage 1` `NVFP4` coarse scan + `Stage 2` `FP16` rows).
pub struct CudaLmHeadTwoStage {
    pub vocab_size: usize,
    pub d_model: usize,
    pub coarse_nvfp4: CudaNvFp4Tensor,
    pub weights_f16: CudaSlice<u16>,
}

struct NvFp4Scratch {
    act_q: CudaSlice<u32>,
    act_sf: CudaSlice<u8>,
    act_gscale: CudaSlice<f32>,
    act_cap_elems: usize,
    act_cap_m: usize,
    moe_inter: CudaSlice<f32>,
    moe_partials: CudaSlice<f32>,
    moe_active_experts: CudaSlice<i32>,
    moe_group_offsets: CudaSlice<i32>,
    moe_sorted_assigns: CudaSlice<i32>,
    moe_num_groups: CudaSlice<i32>,
    moe_cap_experts: usize,
    moe_cap_assigns: usize,
    moe_cap_inter_elems: usize,
    moe_cap_partial_elems: usize,
    lm_shortlist: CudaSlice<i32>,
    lm_shortlist_cap: usize,
}

impl NvFp4Scratch {
    fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        Ok(Self {
            act_q: stream.alloc_zeros::<u32>(1).map_err(cuda_err)?,
            act_sf: stream.alloc_zeros::<u8>(4).map_err(cuda_err)?,
            act_gscale: stream.alloc_zeros::<f32>(1).map_err(cuda_err)?,
            act_cap_elems: 0,
            act_cap_m: 0,
            moe_inter: stream.alloc_zeros::<f32>(1).map_err(cuda_err)?,
            moe_partials: stream.alloc_zeros::<f32>(1).map_err(cuda_err)?,
            moe_active_experts: stream.alloc_zeros::<i32>(1).map_err(cuda_err)?,
            moe_group_offsets: stream.alloc_zeros::<i32>(2).map_err(cuda_err)?,
            moe_sorted_assigns: stream.alloc_zeros::<i32>(1).map_err(cuda_err)?,
            moe_num_groups: stream.alloc_zeros::<i32>(1).map_err(cuda_err)?,
            moe_cap_experts: 0,
            moe_cap_assigns: 0,
            moe_cap_inter_elems: 0,
            moe_cap_partial_elems: 0,
            lm_shortlist: stream.alloc_zeros::<i32>(1).map_err(cuda_err)?,
            lm_shortlist_cap: 0,
        })
    }

    fn ensure_act(&mut self, stream: &Arc<CudaStream>, m: usize, k: usize) -> Result<()> {
        let elems = m * k;
        if elems > self.act_cap_elems {
            self.act_q = stream.alloc_zeros::<u32>(elems / 8).map_err(cuda_err)?;
            self.act_sf = stream.alloc_zeros::<u8>(elems / 16).map_err(cuda_err)?;
            self.act_cap_elems = elems;
        }
        if m > self.act_cap_m {
            self.act_gscale = stream.alloc_zeros::<f32>(m).map_err(cuda_err)?;
            self.act_cap_m = m;
        }
        Ok(())
    }

    fn ensure_moe(
        &mut self,
        stream: &Arc<CudaStream>,
        n_experts: usize,
        total_assigns: usize,
        inter_dim: usize,
        d_model: usize,
    ) -> Result<()> {
        if n_experts > self.moe_cap_experts {
            self.moe_active_experts = stream.alloc_zeros::<i32>(n_experts).map_err(cuda_err)?;
            self.moe_group_offsets = stream.alloc_zeros::<i32>(n_experts + 1).map_err(cuda_err)?;
            self.moe_cap_experts = n_experts;
        }
        if total_assigns > self.moe_cap_assigns {
            self.moe_sorted_assigns = stream.alloc_zeros::<i32>(total_assigns).map_err(cuda_err)?;
            self.moe_cap_assigns = total_assigns;
        }
        let inter_elems = total_assigns * inter_dim;
        if inter_elems > self.moe_cap_inter_elems {
            self.moe_inter = stream.alloc_zeros::<f32>(inter_elems).map_err(cuda_err)?;
            self.moe_cap_inter_elems = inter_elems;
        }
        let partial_elems = total_assigns * d_model;
        if partial_elems > self.moe_cap_partial_elems {
            self.moe_partials = stream.alloc_zeros::<f32>(partial_elems).map_err(cuda_err)?;
            self.moe_cap_partial_elems = partial_elems;
        }
        Ok(())
    }

    fn ensure_shortlist(&mut self, stream: &Arc<CudaStream>, count: usize) -> Result<()> {
        if count > self.lm_shortlist_cap {
            self.lm_shortlist = stream.alloc_zeros::<i32>(count).map_err(cuda_err)?;
            self.lm_shortlist_cap = count;
        }
        Ok(())
    }
}

/// Blackwell `sm_120a` CUDA runtime dispatching `NVFP4` Warp-GEMV (`cvt.rn.f16x2.e2m1x2`),
/// `Block-TEAL` dynamic K-slice skipping, grouped Top-8 MoE, `W4A16` / `OMMA.SF.16864` batched GEMM,
/// fused `RouterFp16`, and `LmHeadTwoStage`.
pub struct CudaNvFp4Runtime {
    stream: Arc<CudaStream>,
    compute_cap: (i32, i32),
    gemv_dense: [CudaFunction; 4],
    gemv_teal_kmajor: CudaFunction,
    gemv_teal_rowmajor: CudaFunction,
    moe_gate_up_swiglu: CudaFunction,
    moe_down_teal: CudaFunction,
    moe_reduce_topk: CudaFunction,
    gemm_w4a16_mma: CudaFunction,
    quantize_act_online: CudaFunction,
    gemm_w4a4_omma: CudaFunction,
    #[cfg(test)]
    probe_omma_sf: CudaFunction,
    moe_group_assignments: CudaFunction,
    moe_batched_gate_up_mma: CudaFunction,
    moe_batched_down_mma: CudaFunction,
    router_fp16_topk8_fn: CudaFunction,
    lm_head_topk_shortlist_fn: CudaFunction,
    lm_head_rescore_fp16_fn: CudaFunction,
    mxfp4_zero_f32_fn: CudaFunction,
    mxfp4_moe_indirect_gate_up_swiglu: CudaFunction,
    mxfp4_moe_indirect_down_accum: CudaFunction,
    scratch: Mutex<NvFp4Scratch>,
}

/// Warps `nvfp4_matvec` spreads over one row; must match `nvfp4_warps_per_row` in nvfp4.cu.
pub(super) fn nvfp4_warps_per_row(rows: u32, width: u32) -> u32 {
    let mut warps = 1;
    while warps < 2 && warps * 64 <= width / 32 && rows * warps < 4096 {
        warps *= 2;
    }
    warps
}

/// Kernel name, grid dimensions, and block threads for batched NVFP4 W4A16 GEMM.
pub(super) fn nvfp4_matmul_launch(rows: u32, tokens: u32) -> (&'static str, (u32, u32, u32), u32) {
    if tokens <= 16 {
        ("nvfp4_matmul", (rows.div_ceil(16), tokens.div_ceil(16), 1), 128)
    } else if tokens <= 32 || rows.div_ceil(128) * tokens.div_ceil(64) < 128 {
        ("nvfp4_matmul_32", (rows.div_ceil(64), tokens.div_ceil(32), 1), 128)
    } else {
        ("nvfp4_matmul_64x128", (rows.div_ceil(128), tokens.div_ceil(64), 1), 256)
    }
}

/// Compiles `nvfp4.cu` and returns the dense projection kernels of the main decoder.
pub(super) fn projection_kernels(
    ctx: &Arc<CudaContext>,
    compute_cap: (i32, i32),
    kernel_cache_dir: Option<&Path>,
) -> Result<[(&'static str, CudaFunction); 6]> {
    let ptx = super::cache::compile(
        kernel_cache_dir,
        include_str!("nvfp4.cu"),
        CompileOptions {
            options: vec![super::cache::nvrtc_arch_flag(compute_cap, true)],
            ..Default::default()
        },
    )?;
    let module = ctx.load_module(ptx).map_err(cuda_err)?;
    let load = |name: &str| module.load_function(name).map_err(cuda_err);
    Ok([
        ("nvfp4_matvec", load("nvfp4_matvec")?),
        ("nvfp4_matvec_qkv", load("nvfp4_matvec_qkv")?),
        ("nvfp4_matvec_gate_up_swiglu", load("nvfp4_matvec_gate_up_swiglu")?),
        ("nvfp4_matmul", load("nvfp4_matmul")?),
        ("nvfp4_matmul_32", load("nvfp4_matmul_32")?),
        ("nvfp4_matmul_64x128", load("nvfp4_matmul_64x128")?),
    ])
}

impl CudaNvFp4Runtime {
    /// Compiles `nvfp4.cu` via `super::cache::compile` using `super::cache::nvrtc_arch_flag(compute_cap, true)`
    /// (`--gpu-architecture=compute_120a` on RTX 5090 SM 12.0) and loads all runtime kernels.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: Arc<CudaStream>,
        compute_cap: (i32, i32),
        kernel_cache_dir: Option<&Path>,
    ) -> Result<Self> {
        super::nvrtc::ensure_libraries().map_err(cuda_err)?;
        let ptx = super::cache::compile(
            kernel_cache_dir,
            include_str!("nvfp4.cu"),
            CompileOptions {
                options: vec![super::cache::nvrtc_arch_flag(compute_cap, true)],
                ..Default::default()
            },
        )?;
        let module = ctx.load_module(ptx).map_err(cuda_err)?;
        let load = |name: &str| module.load_function(name).map_err(cuda_err);

        let gemv_dense = [
            load("nvfp4_gemv_dense_m1")?,
            load("nvfp4_gemv_dense_m2")?,
            load("nvfp4_gemv_dense_m3")?,
            load("nvfp4_gemv_dense_m4")?,
        ];
        let gemv_teal_kmajor = load("nvfp4_gemv_wdown_teal_kmajor")?;
        let gemv_teal_rowmajor = load("nvfp4_gemv_wdown_teal_rowmajor")?;
        let moe_gate_up_swiglu = load("nvfp4_moe_grouped_gate_up_swiglu")?;
        let moe_down_teal = load("nvfp4_moe_grouped_down_teal")?;
        let moe_reduce_topk = load("nvfp4_moe_reduce_topk")?;
        let gemm_w4a16_mma = load("nvfp4_gemm_w4a16_mma")?;
        let quantize_act_online = load("nvfp4_quantize_act_online")?;
        let gemm_w4a4_omma = load("nvfp4_gemm_w4a4_omma")?;
        #[cfg(test)]
        let probe_omma_sf = load("nvfp4_probe_omma_sf")?;
        let moe_group_assignments = load("nvfp4_moe_group_assignments")?;
        let moe_batched_gate_up_mma = load("nvfp4_moe_grouped_batched_gate_up_mma")?;
        let moe_batched_down_mma = load("nvfp4_moe_grouped_batched_down_mma")?;
        let router_fp16_topk8_fn = load("nvfp4_router_fp16_topk8")?;
        let lm_head_topk_shortlist_fn = load("nvfp4_lm_head_topk_shortlist")?;
        let lm_head_rescore_fp16_fn = load("nvfp4_lm_head_rescore_fp16")?;

        let mxfp4_ptx = super::cache::compile(
            kernel_cache_dir,
            include_str!("mxfp4.cu"),
            CompileOptions {
                options: vec![super::cache::nvrtc_arch_flag(compute_cap, true)],
                ..Default::default()
            },
        )?;
        let mxfp4_module = ctx.load_module(mxfp4_ptx).map_err(cuda_err)?;
        let load_mx = |name: &str| mxfp4_module.load_function(name).map_err(cuda_err);
        let mxfp4_zero_f32_fn = load_mx("mxfp4_zero_f32")?;
        let mxfp4_moe_indirect_gate_up_swiglu =
            load_mx("mxfp4_moe_grouped_indirect_gate_up_swiglu")?;
        let mxfp4_moe_indirect_down_accum = load_mx("mxfp4_moe_grouped_indirect_down_accum")?;

        let scratch = Mutex::new(NvFp4Scratch::new(&stream)?);

        Ok(Self {
            stream,
            compute_cap,
            gemv_dense,
            gemv_teal_kmajor,
            gemv_teal_rowmajor,
            moe_gate_up_swiglu,
            moe_down_teal,
            moe_reduce_topk,
            gemm_w4a16_mma,
            quantize_act_online,
            gemm_w4a4_omma,
            #[cfg(test)]
            probe_omma_sf,
            moe_group_assignments,
            moe_batched_gate_up_mma,
            moe_batched_down_mma,
            router_fp16_topk8_fn,
            lm_head_topk_shortlist_fn,
            lm_head_rescore_fp16_fn,
            mxfp4_zero_f32_fn,
            mxfp4_moe_indirect_gate_up_swiglu,
            mxfp4_moe_indirect_down_accum,
            scratch,
        })
    }

    /// Queries the device's `(major, minor)` compute capability and initializes `CudaNvFp4Runtime`
    /// on the context's default stream.
    pub fn for_context(ctx: &Arc<CudaContext>, kernel_cache_dir: Option<&Path>) -> Result<Self> {
        Self::for_context_on_stream(ctx, ctx.default_stream(), kernel_cache_dir)
    }

    /// Queries the device's `(major, minor)` compute capability and initializes `CudaNvFp4Runtime`
    /// on a caller-provided stream (e.g. a dedicated non-default stream for `CudaGraph` capture).
    pub fn for_context_on_stream(
        ctx: &Arc<CudaContext>,
        stream: Arc<CudaStream>,
        kernel_cache_dir: Option<&Path>,
    ) -> Result<Self> {
        let major = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(cuda_err)?;
        let minor = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(cuda_err)?;
        Self::new(ctx, stream, (major, minor), kernel_cache_dir)
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    pub fn compute_cap(&self) -> (i32, i32) {
        self.compute_cap
    }

    /// Uploads a 2D `NvFp4TensorHost` to GDDR7.
    pub fn upload_tensor(&self, host: &NvFp4TensorHost) -> Result<CudaNvFp4Tensor> {
        let packed_e2m1 = self.stream.clone_htod(&host.packed_e2m1).map_err(cuda_err)?;
        let block_scales_ue4m3 = self
            .stream
            .clone_htod(&host.block_scales_ue4m3)
            .map_err(cuda_err)?;
        Ok(CudaNvFp4Tensor {
            rows: host.rows,
            cols: host.cols,
            global_scale: host.global_scale,
            packed_e2m1,
            block_scales_ue4m3,
            teal_kmajor: None,
        })
    }

    /// Uploads a 2D `NvFp4TensorHost` with pre-transposed K-major 128-bit (`uint4`) `Block-TEAL`
    /// slices (`[cols / 16, ceil(rows / 2)]`) for zero-divergence GDDR7 cache-line skipping.
    pub fn upload_wdown_teal(&self, host: &NvFp4TensorHost) -> Result<CudaNvFp4Tensor> {
        let mut tensor = self.upload_tensor(host)?;
        let n_blks = host.cols / NVFP4_BLK_SIZE;
        let num_pairs = host.rows.div_ceil(2);
        let row_packed_len = host.cols / 2;

        let mut teal_words = vec![0u32; n_blks * num_pairs * 4];
        let mut teal_scales = vec![0u16; n_blks * num_pairs];

        for kb in 0..n_blks {
            for p in 0..num_pairs {
                let r0 = p * 2;
                let r1 = r0 + 1;
                let base_w = (kb * num_pairs + p) * 4;
                let p0 = &host.packed_e2m1[r0 * row_packed_len + kb * 8..r0 * row_packed_len + (kb + 1) * 8];
                teal_words[base_w] = u32::from_le_bytes(p0[0..4].try_into().unwrap());
                teal_words[base_w + 1] = u32::from_le_bytes(p0[4..8].try_into().unwrap());
                let s0 = host.block_scales_ue4m3[r0 * n_blks + kb];
                let s1 = if r1 < host.rows {
                    let p1 = &host.packed_e2m1[r1 * row_packed_len + kb * 8..r1 * row_packed_len + (kb + 1) * 8];
                    teal_words[base_w + 2] = u32::from_le_bytes(p1[0..4].try_into().unwrap());
                    teal_words[base_w + 3] = u32::from_le_bytes(p1[4..8].try_into().unwrap());
                    host.block_scales_ue4m3[r1 * n_blks + kb]
                } else {
                    0
                };
                teal_scales[kb * num_pairs + p] = u16::from(s0) | (u16::from(s1) << 8);
            }
        }

        let d_words = self.stream.clone_htod(&teal_words).map_err(cuda_err)?;
        let d_scales = self.stream.clone_htod(&teal_scales).map_err(cuda_err)?;
        tensor.teal_kmajor = Some((d_words, d_scales));
        Ok(tensor)
    }

    pub fn upload_moe_tensor(&self, host: &NvFp4MoeTensorHost) -> Result<CudaNvFp4MoeTensor> {
        Ok(CudaNvFp4MoeTensor {
            n_experts: host.n_experts,
            rows: host.rows,
            cols: host.cols,
            scales: self.stream.clone_htod(&host.scales).map_err(cuda_err)?,
            packed_e2m1: self.stream.clone_htod(&host.packed_e2m1).map_err(cuda_err)?,
            block_scales_ue4m3: self
                .stream
                .clone_htod(&host.block_scales_ue4m3)
                .map_err(cuda_err)?,
        })
    }

    pub fn upload_router_fp16(&self, host: &RouterFp16Host) -> Result<CudaRouterFp16> {
        Ok(CudaRouterFp16 {
            n_experts: host.n_experts,
            d_model: host.d_model,
            weights_f16: self.stream.clone_htod(&host.weights_f16).map_err(cuda_err)?,
        })
    }

    pub fn upload_lm_head_two_stage(&self, host: &LmHeadTwoStageHost) -> Result<CudaLmHeadTwoStage> {
        let coarse_nvfp4 = self.upload_tensor(&host.coarse_nvfp4)?;
        let weights_f16 = self.stream.clone_htod(&host.weights_f16).map_err(cuda_err)?;
        Ok(CudaLmHeadTwoStage {
            vocab_size: host.vocab_size,
            d_model: host.d_model,
            coarse_nvfp4,
            weights_f16,
        })
    }

    /// Dense `NVFP4` Warp-GEMV for `M = 1..=4` (falls back to `nvfp4_gemm_batched` if `M > 4`).
    pub fn nvfp4_gemv_dense(
        &self,
        w: &CudaNvFp4Tensor,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        m: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        if m > 4 {
            return self.nvfp4_gemm_batched(w, x, y, m);
        }
        let rows_i = w.rows as i32;
        let cols_i = w.cols as i32;
        let func = &self.gemv_dense[m - 1];
        let mut b = self.stream.launch_builder(func);
        b.arg(&w.packed_e2m1)
            .arg(&w.block_scales_ue4m3)
            .arg(x)
            .arg(y)
            .arg(&rows_i)
            .arg(&cols_i)
            .arg(&w.global_scale);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (w.rows.div_ceil(8) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(cuda_err)?;
        Ok(())
    }

    /// `Block-TEAL` `NVFP4` `W_down` GEMV (`M = 1..=4`): skips reading 128-bit/cache-aligned
    /// weight slices whenever `K_BLK = 16` input block RMS `< teal_threshold`.
    pub fn nvfp4_gemv_wdown_block_teal(
        &self,
        w: &CudaNvFp4Tensor,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        m: usize,
        teal_threshold: f32,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        let rows_i = w.rows as i32;
        let cols_i = w.cols as i32;
        let m_i = m as i32;

        if let Some((teal_tiles, teal_scales)) = &w.teal_kmajor {
            let num_pairs = w.rows.div_ceil(2);
            let mut b = self.stream.launch_builder(&self.gemv_teal_kmajor);
            b.arg(teal_tiles)
                .arg(teal_scales)
                .arg(x)
                .arg(y)
                .arg(&rows_i)
                .arg(&cols_i)
                .arg(&m_i)
                .arg(&w.global_scale)
                .arg(&teal_threshold);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (num_pairs.div_ceil(256) as u32, m as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        } else {
            let n_blks = w.cols / NVFP4_BLK_SIZE;
            let smem_bytes = n_blks.div_ceil(16) * 16;
            let mut b = self.stream.launch_builder(&self.gemv_teal_rowmajor);
            b.arg(&w.packed_e2m1)
                .arg(&w.block_scales_ue4m3)
                .arg(x)
                .arg(y)
                .arg(&rows_i)
                .arg(&cols_i)
                .arg(&m_i)
                .arg(&w.global_scale)
                .arg(&teal_threshold);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (w.rows.div_ceil(8) as u32, m as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: smem_bytes as u32,
                })
            }
            .map_err(cuda_err)?;
        }
        Ok(())
    }

    /// Grouped Top-K MoE execution for `M = 1..=4`:
    /// Runs `Gate + Up` with inline `SwiGLU` epilogue across all active experts concurrently,
    /// followed by `Down` with optional `Block-TEAL` skipping and deterministic Top-K reduction.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_grouped_gemv(
        &self,
        gate: &CudaNvFp4MoeTensor,
        up: &CudaNvFp4MoeTensor,
        down: &CudaNvFp4MoeTensor,
        x: &CudaSlice<f32>,
        expert_ids: &CudaSlice<i32>,
        expert_weights: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        m: usize,
        top_k: usize,
        teal_threshold: f32,
    ) -> Result<()> {
        if m == 0 || top_k == 0 {
            return Ok(());
        }
        if m > 4 || m * top_k > 32 {
            return self.nvfp4_moe_grouped_batched(
                gate,
                up,
                down,
                x,
                expert_ids,
                expert_weights,
                y,
                m,
                top_k,
            );
        }
        if gate.rows != up.rows
            || gate.cols != up.cols
            || down.cols != gate.rows
            || gate.n_experts != up.n_experts
            || gate.n_experts != down.n_experts
        {
            return Err(Error::Invalid("MoE Gate/Up/Down dimension mismatch".into()));
        }

        let inter_dim = gate.rows;
        let d_model = gate.cols;
        if down.rows != d_model {
            return Err(Error::Invalid("MoE Down output rows != d_model".into()));
        }
        let total_assigns = m * top_k;
        let mut scratch = self.scratch.lock().unwrap();
        scratch.ensure_moe(
            &self.stream,
            gate.n_experts,
            total_assigns,
            inter_dim,
            d_model,
        )?;

        let inter_i = inter_dim as i32;
        let d_model_i = d_model as i32;
        let m_i = m as i32;
        let topk_i = top_k as i32;
        let total_assigns_i = total_assigns as i32;

        // Stage 1: Single-launch grouped Gate + Up + inline SwiGLU across all active experts.
        {
            let mut b = self.stream.launch_builder(&self.moe_gate_up_swiglu);
            b.arg(&gate.packed_e2m1)
                .arg(&gate.block_scales_ue4m3)
                .arg(&gate.scales)
                .arg(&up.packed_e2m1)
                .arg(&up.block_scales_ue4m3)
                .arg(&up.scales)
                .arg(x)
                .arg(expert_ids)
                .arg(&mut scratch.moe_inter)
                .arg(&inter_i)
                .arg(&d_model_i)
                .arg(&m_i)
                .arg(&topk_i);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (inter_dim.div_ceil(8) as u32, total_assigns as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        // Stage 2: Grouped Down with optional Block-TEAL dynamic block skipping.
        {
            let n_blks = inter_dim / NVFP4_BLK_SIZE;
            let smem_bytes = n_blks.div_ceil(16) * 16;
            let NvFp4Scratch {
                ref moe_inter,
                ref mut moe_partials,
                ..
            } = *scratch;
            let mut b = self.stream.launch_builder(&self.moe_down_teal);
            b.arg(&down.packed_e2m1)
                .arg(&down.block_scales_ue4m3)
                .arg(&down.scales)
                .arg(moe_inter)
                .arg(expert_ids)
                .arg(expert_weights)
                .arg(moe_partials)
                .arg(&d_model_i)
                .arg(&inter_i)
                .arg(&total_assigns_i)
                .arg(&teal_threshold);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (d_model.div_ceil(8) as u32, total_assigns as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: smem_bytes as u32,
                })
            }
            .map_err(cuda_err)?;
        }

        // Stage 3: Deterministic Top-K reduction into y [m, d_model].
        {
            let mut b = self.stream.launch_builder(&self.moe_reduce_topk);
            b.arg(&scratch.moe_partials)
                .arg(y)
                .arg(&d_model_i)
                .arg(&m_i)
                .arg(&topk_i);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (d_model.div_ceil(256) as u32, m as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        Ok(())
    }

    /// Pre-allocates internal `moe_inter` scratch space for `mxfp4_moe_grouped_indirect` so
    /// subsequent launches inside a `CudaGraph` stream capture perform zero device allocations.
    pub fn ensure_mxfp4_moe_scratch(&self, total_assigns: usize, inter_dim: usize) -> Result<()> {
        let mut scratch = self.scratch.lock().unwrap();
        let inter_elems = total_assigns * inter_dim;
        if inter_elems > scratch.moe_cap_inter_elems {
            scratch.moe_inter = self
                .stream
                .alloc_zeros::<f32>(inter_elems)
                .map_err(cuda_err)?;
            scratch.moe_cap_inter_elems = inter_elems;
        }
        Ok(())
    }

    /// Indirect-pointer native `sm_120a` `MXFP4` (`E2M1 + UE8M0` block-32) grouped MoE execution:
    /// reads per-expert VRAM / UVA pointers from `slot_table` (`IndirectExpertTable`) so dynamic
    /// LRU / UVA slot swaps never require `CudaGraph` re-capture.
    ///
    /// Schedules cold UVA CTAs (`tier_flag == TIER_UVA_PINNED`) first in `blockIdx.y` to overlap
    /// PCIe 5.0 reads with GDDR7 hot-expert warps.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp4_moe_grouped_indirect(
        &self,
        slot_table: &super::moe_cache::IndirectExpertTable,
        x: &CudaSlice<f32>,
        expert_ids: &CudaSlice<i32>,
        expert_weights: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        inter_dim: usize,
        d_model: usize,
        m: usize,
        top_k: usize,
    ) -> Result<()> {
        if m == 0 || top_k == 0 {
            return Ok(());
        }
        let total_assigns = m * top_k;
        if total_assigns > 64 {
            return Err(Error::Invalid(format!(
                "mxfp4_moe_grouped_indirect supports m * top_k <= 64, got {total_assigns}"
            )));
        }
        if !d_model.is_multiple_of(32) || !inter_dim.is_multiple_of(32) {
            return Err(Error::Invalid(format!(
                "mxfp4_moe_grouped_indirect requires d_model ({d_model}) and inter_dim ({inter_dim}) multiples of 32"
            )));
        }

        let mut scratch = self.scratch.lock().unwrap();
        let inter_elems = total_assigns * inter_dim;
        if inter_elems > scratch.moe_cap_inter_elems {
            scratch.moe_inter = self
                .stream
                .alloc_zeros::<f32>(inter_elems)
                .map_err(cuda_err)?;
            scratch.moe_cap_inter_elems = inter_elems;
        }

        let inter_i = inter_dim as i32;
        let d_model_i = d_model as i32;
        let m_i = m as i32;
        let topk_i = top_k as i32;
        let out_elems_i = (m * d_model) as i32;
        let slot_slice = slot_table.device_slice();

        // Stage 0: Zero output accumulator y [m, d_model] (CudaGraph-safe kernel node).
        {
            let mut bz = self.stream.launch_builder(&self.mxfp4_zero_f32_fn);
            bz.arg(&mut *y).arg(&out_elems_i);
            unsafe {
                bz.launch(LaunchConfig {
                    grid_dim: ((m * d_model).div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        // Stage 1: Indirect grouped MXFP4 Gate + Up + inline SwiGLU (UVA CTAs first in blockIdx.y).
        {
            let mut bgu = self
                .stream
                .launch_builder(&self.mxfp4_moe_indirect_gate_up_swiglu);
            bgu.arg(slot_slice)
                .arg(x)
                .arg(expert_ids)
                .arg(&mut scratch.moe_inter)
                .arg(&inter_i)
                .arg(&d_model_i)
                .arg(&m_i)
                .arg(&topk_i);
            unsafe {
                bgu.launch(LaunchConfig {
                    grid_dim: (inter_dim.div_ceil(8) as u32, total_assigns as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        // Stage 2: Indirect grouped MXFP4 Down + weighted atomic accumulation into y [m, d_model].
        {
            let mut bd = self
                .stream
                .launch_builder(&self.mxfp4_moe_indirect_down_accum);
            bd.arg(slot_slice)
                .arg(&scratch.moe_inter)
                .arg(expert_ids)
                .arg(expert_weights)
                .arg(y)
                .arg(&d_model_i)
                .arg(&inter_i)
                .arg(&m_i)
                .arg(&topk_i);
            unsafe {
                bd.launch(LaunchConfig {
                    grid_dim: (d_model.div_ceil(8) as u32, total_assigns as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        Ok(())
    }

    /// Batched `NVFP4` Tensor Core GEMM (`M >= 8`, also supports `M >= 1`) using `NvFp4GemmMode::Auto`.
    pub fn nvfp4_gemm_batched(
        &self,
        w: &CudaNvFp4Tensor,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        m: usize,
    ) -> Result<()> {
        self.nvfp4_gemm_batched_with_mode(w, x, y, m, NvFp4GemmMode::Auto)
    }

    /// Batched `NVFP4` Tensor Core GEMM supporting both lossless `W4A16Mma` (`m16n8k16` fed by
    /// `cvt.rn.f16x2.e2m1x2`) and native Blackwell `W4A4Omma` (`OMMA.SF.16864` with online GPU
    /// `E2M1 + UE4M3` activation quantization).
    pub fn nvfp4_gemm_batched_with_mode(
        &self,
        w: &CudaNvFp4Tensor,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        m: usize,
        mode: NvFp4GemmMode,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        if mode == NvFp4GemmMode::Auto && m <= 4 {
            return self.nvfp4_gemv_dense(w, x, y, m);
        }

        let resolved = match mode {
            NvFp4GemmMode::Auto => {
                if m > 64 && w.cols.is_multiple_of(64) {
                    NvFp4GemmMode::W4A4Omma
                } else {
                    NvFp4GemmMode::W4A16Mma
                }
            }
            other => other,
        };

        let m_i = m as i32;
        let n_i = w.rows as i32;
        let k_i = w.cols as i32;

        match resolved {
            NvFp4GemmMode::W4A16Mma | NvFp4GemmMode::Auto => {
                let mut b = self.stream.launch_builder(&self.gemm_w4a16_mma);
                b.arg(&w.packed_e2m1)
                    .arg(&w.block_scales_ue4m3)
                    .arg(x)
                    .arg(y)
                    .arg(&m_i)
                    .arg(&n_i)
                    .arg(&k_i)
                    .arg(&w.global_scale);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (w.rows.div_ceil(64) as u32, m.div_ceil(32) as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(cuda_err)?;
            }
            NvFp4GemmMode::W4A4Omma => {
                if !w.cols.is_multiple_of(64) {
                    return Err(Error::Invalid(format!(
                        "W4A4Omma (m16n8k64) requires cols ({}) multiple of 64",
                        w.cols
                    )));
                }
                let mut scratch = self.scratch.lock().unwrap();
                scratch.ensure_act(&self.stream, m, w.cols)?;
                {
                    let NvFp4Scratch {
                        ref mut act_q,
                        ref mut act_sf,
                        ref mut act_gscale,
                        ..
                    } = *scratch;
                    let mut bq = self.stream.launch_builder(&self.quantize_act_online);
                    bq.arg(x)
                        .arg(act_q)
                        .arg(act_sf)
                        .arg(act_gscale)
                        .arg(&m_i)
                        .arg(&k_i);
                    unsafe {
                        bq.launch(LaunchConfig {
                            grid_dim: (m as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(cuda_err)?;
                }
                {
                    let mut bm = self.stream.launch_builder(&self.gemm_w4a4_omma);
                    bm.arg(&scratch.act_q)
                        .arg(&scratch.act_sf)
                        .arg(&scratch.act_gscale)
                        .arg(&w.packed_e2m1)
                        .arg(&w.block_scales_ue4m3)
                        .arg(&w.global_scale)
                        .arg(y)
                        .arg(&m_i)
                        .arg(&n_i)
                        .arg(&k_i);
                    unsafe {
                        bm.launch(LaunchConfig {
                            grid_dim: (w.rows.div_ceil(64) as u32, m.div_ceil(32) as u32, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(cuda_err)?;
                }
            }
        }
        Ok(())
    }

    /// Grouped Batched MoE Tensor Core execution (`M >= 8`, supports arbitrary `M`):
    /// Groups all `M * top_k` routed assignments by active expert on device so each active
    /// expert's `NVFP4` weights are streamed once from GDDR7 and multiplied via Tensor Cores.
    #[allow(clippy::too_many_arguments)]
    pub fn nvfp4_moe_grouped_batched(
        &self,
        gate: &CudaNvFp4MoeTensor,
        up: &CudaNvFp4MoeTensor,
        down: &CudaNvFp4MoeTensor,
        x: &CudaSlice<f32>,
        expert_ids: &CudaSlice<i32>,
        expert_weights: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        m: usize,
        top_k: usize,
    ) -> Result<()> {
        if m == 0 || top_k == 0 {
            return Ok(());
        }
        if gate.rows != up.rows
            || gate.cols != up.cols
            || down.cols != gate.rows
            || down.rows != gate.cols
            || gate.n_experts != up.n_experts
            || gate.n_experts != down.n_experts
        {
            return Err(Error::Invalid("MoE Gate/Up/Down dimension mismatch".into()));
        }

        let n_experts = gate.n_experts;
        let inter_dim = gate.rows;
        let d_model = gate.cols;
        let total_assigns = m * top_k;

        let mut scratch = self.scratch.lock().unwrap();
        scratch.ensure_moe(&self.stream, n_experts, total_assigns, inter_dim, d_model)?;

        let total_assigns_i = total_assigns as i32;
        let n_experts_i = n_experts as i32;
        let inter_i = inter_dim as i32;
        let d_model_i = d_model as i32;
        let m_i = m as i32;
        let topk_i = top_k as i32;
        let max_groups = total_assigns.min(n_experts) as u32;

        // 1. Device assignment grouping by expert.
        {
            let NvFp4Scratch {
                ref mut moe_active_experts,
                ref mut moe_group_offsets,
                ref mut moe_sorted_assigns,
                ref mut moe_num_groups,
                ..
            } = *scratch;
            let mut bg = self.stream.launch_builder(&self.moe_group_assignments);
            bg.arg(expert_ids)
                .arg(&total_assigns_i)
                .arg(&n_experts_i)
                .arg(moe_active_experts)
                .arg(moe_group_offsets)
                .arg(moe_sorted_assigns)
                .arg(moe_num_groups);
            unsafe {
                bg.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: (3 * n_experts * std::mem::size_of::<i32>()) as u32,
                })
            }
            .map_err(cuda_err)?;
        }

        // 2. Grouped Gate + Up Tensor Core MMA + inline SwiGLU.
        {
            let NvFp4Scratch {
                ref moe_active_experts,
                ref moe_group_offsets,
                ref moe_sorted_assigns,
                ref moe_num_groups,
                ref mut moe_inter,
                ..
            } = *scratch;
            let mut bgu = self.stream.launch_builder(&self.moe_batched_gate_up_mma);
            bgu.arg(&gate.packed_e2m1)
                .arg(&gate.block_scales_ue4m3)
                .arg(&gate.scales)
                .arg(&up.packed_e2m1)
                .arg(&up.block_scales_ue4m3)
                .arg(&up.scales)
                .arg(x)
                .arg(moe_active_experts)
                .arg(moe_group_offsets)
                .arg(moe_sorted_assigns)
                .arg(moe_num_groups)
                .arg(moe_inter)
                .arg(&inter_i)
                .arg(&d_model_i)
                .arg(&topk_i);
            unsafe {
                bgu.launch(LaunchConfig {
                    grid_dim: (inter_dim.div_ceil(32) as u32, max_groups, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        // 3. Grouped Down Tensor Core MMA.
        {
            let NvFp4Scratch {
                ref moe_inter,
                ref moe_active_experts,
                ref moe_group_offsets,
                ref moe_sorted_assigns,
                ref moe_num_groups,
                ref mut moe_partials,
                ..
            } = *scratch;
            let mut bd = self.stream.launch_builder(&self.moe_batched_down_mma);
            bd.arg(&down.packed_e2m1)
                .arg(&down.block_scales_ue4m3)
                .arg(&down.scales)
                .arg(moe_inter)
                .arg(moe_active_experts)
                .arg(moe_group_offsets)
                .arg(moe_sorted_assigns)
                .arg(moe_num_groups)
                .arg(expert_weights)
                .arg(moe_partials)
                .arg(&d_model_i)
                .arg(&inter_i);
            unsafe {
                bd.launch(LaunchConfig {
                    grid_dim: (d_model.div_ceil(64) as u32, max_groups, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        // 4. Deterministic Top-K reduction into y [m, d_model].
        {
            let mut br = self.stream.launch_builder(&self.moe_reduce_topk);
            br.arg(&scratch.moe_partials)
                .arg(y)
                .arg(&d_model_i)
                .arg(&m_i)
                .arg(&topk_i);
            unsafe {
                br.launch(LaunchConfig {
                    grid_dim: (d_model.div_ceil(256) as u32, m as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        Ok(())
    }

    /// Single fused kernel computing `[n_experts, d_model]` FP16 dot products, exact Top-8
    /// expert selection, and normalized softmax routing weights on device.
    pub fn router_fp16_topk8(
        &self,
        router: &CudaRouterFp16,
        x: &CudaSlice<f32>,
        out_ids: &mut CudaSlice<i32>,
        out_weights: &mut CudaSlice<f32>,
        m: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        let n_exp_i = router.n_experts as i32;
        let d_mod_i = router.d_model as i32;
        let m_i = m as i32;
        let smem_bytes = (router.d_model + router.n_experts) * std::mem::size_of::<f32>();

        let mut b = self.stream.launch_builder(&self.router_fp16_topk8_fn);
        b.arg(&router.weights_f16)
            .arg(x)
            .arg(out_ids)
            .arg(out_weights)
            .arg(&n_exp_i)
            .arg(&d_mod_i)
            .arg(&m_i);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (m as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: smem_bytes as u32,
            })
        }
        .map_err(cuda_err)?;
        Ok(())
    }

    /// Two-stage LM head forward pass on GPU:
    /// 1. Stage 1a: Computes coarse `NVFP4` logits across all `vocab_size` rows.
    /// 2. Stage 1b: Extracts exact `Top-K` (`shortlist_k`, e.g. `256`) candidate indices per token.
    /// 3. Stage 2:  Reads and evaluates exact `FP16` dot products ONLY on those `shortlist_k`
    ///    rows (`~1.0 MB/tok` at `d_model = 2048`), overwriting their coarse logits in-place!
    pub fn lm_head_two_stage(
        &self,
        lm_head: &CudaLmHeadTwoStage,
        x: &CudaSlice<f32>,
        logits_out: &mut CudaSlice<f32>,
        m: usize,
        shortlist_k: usize,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        // Stage 1a: Full-vocab coarse NVFP4 scan.
        if m <= 4 {
            self.nvfp4_gemv_dense(&lm_head.coarse_nvfp4, x, logits_out, m)?;
        } else {
            self.nvfp4_gemm_batched_with_mode(
                &lm_head.coarse_nvfp4,
                x,
                logits_out,
                m,
                NvFp4GemmMode::W4A16Mma,
            )?;
        }

        let k_eff = shortlist_k.min(lm_head.vocab_size);
        if k_eff == 0 {
            return Ok(());
        }

        let mut scratch = self.scratch.lock().unwrap();
        scratch.ensure_shortlist(&self.stream, m * k_eff)?;

        let vocab_i = lm_head.vocab_size as i32;
        let d_mod_i = lm_head.d_model as i32;
        let k_i = k_eff as i32;
        let m_i = m as i32;

        // Stage 1b: Exact 4-pass 8-bit FP32 radix Top-K shortlist extraction.
        {
            let mut bs = self.stream.launch_builder(&self.lm_head_topk_shortlist_fn);
            bs.arg(&*logits_out)
                .arg(&mut scratch.lm_shortlist)
                .arg(&vocab_i)
                .arg(&k_i)
                .arg(&m_i);
            unsafe {
                bs.launch(LaunchConfig {
                    grid_dim: (m as u32, 1, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        // Stage 2: Exact FP16 re-score ONLY on the shortlisted K rows.
        {
            let mut br = self.stream.launch_builder(&self.lm_head_rescore_fp16_fn);
            br.arg(&lm_head.weights_f16)
                .arg(x)
                .arg(&scratch.lm_shortlist)
                .arg(logits_out)
                .arg(&vocab_i)
                .arg(&d_mod_i)
                .arg(&k_i)
                .arg(&m_i);
            unsafe {
                br.launch(LaunchConfig {
                    grid_dim: (k_eff.div_ceil(8) as u32, m as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(cuda_err)?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        nvfp4::{apply_r1_rotation, calibrate_block_teal_thresholds, fold_rmsnorm_and_r1_into_rows},
        plt2::{apply_swiglu_channel_perm, compute_swiglu_channel_perm},
    };

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn rand_uniform01(state: &mut u64) -> f32 {
        ((splitmix64(state) >> 40) as f32 + 0.5) / ((1u32 << 24) as f32)
    }

    fn rand_normal(state: &mut u64) -> f32 {
        let u1 = rand_uniform01(state).max(1e-7);
        let u2 = rand_uniform01(state);
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    fn rel_err_and_cos(reference: &[f32], candidate: &[f32]) -> (f64, f64) {
        let mut ref_sq = 0.0f64;
        let mut err_sq = 0.0f64;
        let mut cand_sq = 0.0f64;
        let mut dot = 0.0f64;
        for (&r, &c) in reference.iter().zip(candidate) {
            let rf = f64::from(r);
            let cf = f64::from(c);
            let d = rf - cf;
            ref_sq += rf * rf;
            err_sq += d * d;
            cand_sq += cf * cf;
            dot += rf * cf;
        }
        let rel = (err_sq / ref_sq.max(1e-30)).sqrt();
        let cos = dot / (ref_sq * cand_sq).sqrt().max(1e-30);
        (rel, cos)
    }

    #[test]
    fn cuda_nvfp4_gemv_and_block_teal_match_host_reference() {
        let ctx = CudaContext::new(0).expect("RTX 5090 CUDA context");
        let rt = CudaNvFp4Runtime::for_context(&ctx, None).expect("compile sm_120a nvfp4 kernels");
        println!("Initialized CudaNvFp4Runtime on compute_cap = {:?}", rt.compute_cap());

        let d_model = 512usize;
        let inter_k = 768usize;
        let mut rng = 0x1234_5678_9ABC_DEF0u64;

        // 1. Dense M=1 Hadamard-folded NVFP4 GEMV vs host reference & exact FP32.
        let mut w_dense_f32: Vec<f32> = (0..inter_k * d_model)
            .map(|i| rand_normal(&mut rng) * 0.03 * if (i % d_model) % 53 == 0 { 10.0 } else { 1.0 })
            .collect();
        let r1_signs: Vec<f32> = (0..d_model)
            .map(|_| if splitmix64(&mut rng) & 1 == 0 { 1.0 } else { -1.0 })
            .collect();
        let x_raw: Vec<f32> = (0..d_model)
            .map(|c| rand_normal(&mut rng) * if c % 47 == 0 { 8.0 } else { 1.0 })
            .collect();

        let y_f32_exact: Vec<f32> = (0..inter_k)
            .map(|r| (0..d_model).map(|c| w_dense_f32[r * d_model + c] * x_raw[c]).sum())
            .collect();

        fold_rmsnorm_and_r1_into_rows(&mut w_dense_f32, d_model, None, Some(&r1_signs)).unwrap();
        let mut x_rot = x_raw.clone();
        apply_r1_rotation(&mut x_rot, d_model, &r1_signs).unwrap();

        let host_w = NvFp4TensorHost::quantize(&w_dense_f32, inter_k, d_model).unwrap();
        let y_host_ref = host_w.reference_matvec(&x_rot, 0.0);

        let gpu_w = rt.upload_tensor(&host_w).unwrap();
        let d_x = rt.stream().clone_htod(&x_rot).unwrap();
        let mut d_y = rt.stream().alloc_zeros::<f32>(inter_k).unwrap();
        rt.nvfp4_gemv_dense(&gpu_w, &d_x, &mut d_y, 1).unwrap();
        let y_gpu = rt.stream().clone_dtoh(&d_y).unwrap();

        let (rel_vs_ref, _) = rel_err_and_cos(&y_host_ref, &y_gpu);
        let (_, cos_vs_f32) = rel_err_and_cos(&y_f32_exact, &y_gpu);
        println!(
            "Dense M=1 NVFP4 GEMV: rel_err_vs_host_ref = {rel_vs_ref:.3e}, cos_vs_exact_f32 = {cos_vs_f32:.6}"
        );
        assert!(rel_vs_ref < 1e-3, "expected rel_err < 1e-3, got {rel_vs_ref}");
        assert!(cos_vs_f32 > 0.994, "expected cos > 0.994 vs F32, got {cos_vs_f32}");

        // 2. SwiGLU channel-sorted W_down + 40% Block-TEAL sparsity on RTX 5090!
        let mut w_gate = vec![0.0f32; inter_k * d_model];
        let mut w_up = vec![0.0f32; inter_k * d_model];
        let mut w_down = vec![0.0f32; d_model * inter_k];
        // Realistic heavy-tailed expert channel energy distribution (40% cold tail channels).
        for k in 0..inter_k {
            let amp = if k % 5 < 2 { 0.08 } else { 1.25 };
            for d in 0..d_model {
                w_gate[k * d_model + d] = rand_normal(&mut rng) * 0.04 * amp;
                w_up[k * d_model + d] = rand_normal(&mut rng) * 0.04 * amp;
                w_down[d * inter_k + k] = rand_normal(&mut rng) * 0.04 * amp;
            }
        }
        let perm = compute_swiglu_channel_perm(&w_gate, &w_up, &w_down, d_model, inter_k).unwrap();
        apply_swiglu_channel_perm(&mut w_gate, &mut w_up, &mut w_down, d_model, inter_k, &perm)
            .unwrap();

        let silu = |v: f32| v / (1.0 + (-v).exp());
        let mut calib_h = Vec::with_capacity(8 * inter_k);
        for _ in 0..8 {
            let xt: Vec<f32> = (0..d_model).map(|_| rand_normal(&mut rng)).collect();
            for k in 0..inter_k {
                let g: f32 = (0..d_model).map(|d| w_gate[k * d_model + d] * xt[d]).sum();
                let u: f32 = (0..d_model).map(|d| w_up[k * d_model + d] * xt[d]).sum();
                calib_h.push(silu(g) * u);
            }
        }
        let thresholds = calibrate_block_teal_thresholds(&calib_h, inter_k);
        let thresh_40 = thresholds[1]; // 40% Block-TEAL sparsity threshold!

        let h_test = &calib_h[0..inter_k];
        let y_down_exact_f32: Vec<f32> = (0..d_model)
            .map(|r| (0..inter_k).map(|k| w_down[r * inter_k + k] * h_test[k]).sum())
            .collect();

        let host_wdown = NvFp4TensorHost::quantize(&w_down, d_model, inter_k).unwrap();
        let y_teal_host_ref = host_wdown.reference_matvec(h_test, thresh_40);

        let d_h = rt.stream().clone_htod(h_test).unwrap();
        let mut d_y_kmajor = rt.stream().alloc_zeros::<f32>(d_model).unwrap();
        let mut d_y_rowmajor = rt.stream().alloc_zeros::<f32>(d_model).unwrap();

        let gpu_wdown_kmajor = rt.upload_wdown_teal(&host_wdown).unwrap();
        let gpu_wdown_rowmajor = rt.upload_tensor(&host_wdown).unwrap();

        rt.nvfp4_gemv_wdown_block_teal(&gpu_wdown_kmajor, &d_h, &mut d_y_kmajor, 1, thresh_40)
            .unwrap();
        rt.nvfp4_gemv_wdown_block_teal(&gpu_wdown_rowmajor, &d_h, &mut d_y_rowmajor, 1, thresh_40)
            .unwrap();

        let y_kmajor = rt.stream().clone_dtoh(&d_y_kmajor).unwrap();
        let y_rowmajor = rt.stream().clone_dtoh(&d_y_rowmajor).unwrap();

        let (rel_kmajor, _) = rel_err_and_cos(&y_teal_host_ref, &y_kmajor);
        let (rel_rowmajor, _) = rel_err_and_cos(&y_teal_host_ref, &y_rowmajor);
        let (_, cos_teal_vs_f32) = rel_err_and_cos(&y_down_exact_f32, &y_kmajor);
        println!(
            "40% Block-TEAL W_down: rel_kmajor_vs_ref = {rel_kmajor:.3e}, rel_rowmajor_vs_ref = {rel_rowmajor:.3e}, cos_vs_f32 = {cos_teal_vs_f32:.6}"
        );
        assert!(rel_kmajor < 1e-3, "expected K-major TEAL rel_err < 1e-3, got {rel_kmajor}");
        assert!(rel_rowmajor < 1e-3, "expected row-major TEAL rel_err < 1e-3, got {rel_rowmajor}");
        assert!(
            cos_teal_vs_f32 > 0.994,
            "expected 40% Block-TEAL channel-sorted W_down cos > 0.994 vs exact F32, got {cos_teal_vs_f32}"
        );
    }

    #[test]
    fn cuda_nvfp4_batched_gemm_and_grouped_moe_match_host() {
        let ctx = CudaContext::new(0).expect("RTX 5090 CUDA context");
        let rt = CudaNvFp4Runtime::for_context(&ctx, None).expect("compile sm_120a nvfp4 kernels");
        let mut rng = 0xCAFE_BABE_2026_1200u64;

        // Verify sm_120a OMMA.SF.16864 hardware scale-factor lane mapping when on SM 12.0+:
        if rt.compute_cap().0 >= 12 {
            let mut sfa = vec![0x3838_3838u32; 32];
            sfa[1] = 0x4040_4040u32; // lane 1 (group=0, tid4=1) scales row 8 -> regs (2, 3) on lanes 0..4
            let mut sfb = vec![0x3838_3838u32; 32];
            sfb[4] = 0x4040_4040u32; // lane 4 (group=1, tid4=0) scales col 1 -> regs (1, 3) on tid4=0
            let d_sfa = rt.stream().clone_htod(&sfa).unwrap();
            let d_sfb = rt.stream().clone_htod(&sfb).unwrap();
            let mut d_out = rt.stream().alloc_zeros::<f32>(128).unwrap();
            let mut b = rt.stream().launch_builder(&rt.probe_omma_sf);
            b.arg(&d_sfa).arg(&d_sfb).arg(&mut d_out);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .unwrap();
            let out = rt.stream().clone_dtoh(&d_out).unwrap();
            // Row 8, Col 1 -> lane 0, reg 3 has scale 2.0 * 2.0 = 4.0 -> 64 * 4 = 256.0!
            assert!((out[3] - 256.0).abs() < 1e-3, "expected 256.0, got {}", out[3]);
            // Row 0, Col 1 -> lane 0, reg 1 has scale 1.0 * 2.0 = 2.0 -> 64 * 2 = 128.0!
            assert!((out[1] - 128.0).abs() < 1e-3, "expected 128.0, got {}", out[1]);
        }

        // 1. Verify Dense Batched GEMM at M = 1, M = 8, M = 64 (W4A16Mma) and M = 64, 128 (W4A4Omma).
        let n_rows = 384usize;
        let k_cols = 512usize;
        let w_f32: Vec<f32> = (0..n_rows * k_cols).map(|_| rand_normal(&mut rng) * 0.04).collect();
        let host_w = NvFp4TensorHost::quantize(&w_f32, n_rows, k_cols).unwrap();
        let gpu_w = rt.upload_tensor(&host_w).unwrap();

        for m in [1usize, 8, 64] {
            let x_f32: Vec<f32> = (0..m * k_cols).map(|_| rand_normal(&mut rng)).collect();
            let y_ref = host_w.reference_matmul(&x_f32, m, 0.0);
            let d_x = rt.stream().clone_htod(&x_f32).unwrap();
            let mut d_y = rt.stream().alloc_zeros::<f32>(m * n_rows).unwrap();

            rt.nvfp4_gemm_batched(&gpu_w, &d_x, &mut d_y, m).unwrap();
            let y_gpu = rt.stream().clone_dtoh(&d_y).unwrap();
            let (rel, cos) = rel_err_and_cos(&y_ref, &y_gpu);
            println!("Batched GEMM (Auto/W4A16) M={m}: rel_err = {rel:.3e}, cos = {cos:.6}");
            assert!(rel < 1.5e-3, "Batched GEMM M={m} rel_err {rel} >= 1.5e-3");
            assert!(cos > 0.9999, "Batched GEMM M={m} cos {cos} <= 0.9999");
        }

        // Also verify W4A4Omma (OMMA.SF.16864) at M = 64 against exact online W4A4 reference!
        {
            use crate::nvfp4::{decode_e2m1, decode_ue4m3, encode_e2m1, encode_ue4m3};
            let m = 64usize;
            let x_f32: Vec<f32> = (0..m * k_cols).map(|_| rand_normal(&mut rng)).collect();
            let y_ref_w4a16 = host_w.reference_matmul(&x_f32, m, 0.0);
            let mut y_ref_w4a4 = Vec::with_capacity(m * n_rows);
            for tok in 0..m {
                let x_row = &x_f32[tok * k_cols..(tok + 1) * k_cols];
                let rmax = x_row.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
                let gs = if rmax > 0.0 { (rmax / (256.0 * 6.0)).max(1e-30) } else { 1.0 };
                let mut x_q = vec![0.0f32; k_cols];
                for kb in 0..(k_cols / 16) {
                    let blk = &x_row[kb * 16..(kb + 1) * 16];
                    let bmax = blk.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
                    let sc = encode_ue4m3((bmax / 6.0) / gs);
                    let eff_s = decode_ue4m3(sc) * gs;
                    let inv_s = if eff_s > 0.0 { 1.0 / eff_s } else { 0.0 };
                    for j in 0..16 {
                        x_q[kb * 16 + j] = decode_e2m1(encode_e2m1(blk[j] * inv_s)) * eff_s;
                    }
                }
                y_ref_w4a4.extend_from_slice(&host_w.reference_matvec(&x_q, 0.0));
            }
            let d_x = rt.stream().clone_htod(&x_f32).unwrap();
            let mut d_y = rt.stream().alloc_zeros::<f32>(m * n_rows).unwrap();
            rt.nvfp4_gemm_batched_with_mode(&gpu_w, &d_x, &mut d_y, m, NvFp4GemmMode::W4A4Omma)
                .unwrap();
            let y_omma = rt.stream().clone_dtoh(&d_y).unwrap();
            let (rel_w4a4, cos_w4a4) = rel_err_and_cos(&y_ref_w4a4, &y_omma);
            let (_, cos_vs_w4a16) = rel_err_and_cos(&y_ref_w4a16, &y_omma);
            println!(
                "Native sm_120a W4A4Omma (OMMA.SF.16864) M={m}: rel_vs_w4a4 = {rel_w4a4:.3e}, cos_vs_w4a4 = {cos_w4a4:.6}, cos_vs_w4a16 = {cos_vs_w4a16:.6}"
            );
            assert!(rel_w4a4 < 1e-4, "expected exact W4A4Omma rel_err < 1e-4, got {rel_w4a4}");
            assert!(cos_vs_w4a16 > 0.99, "expected W4A4Omma cos > 0.99, got {cos_vs_w4a16}");
        }

        // 2. Verify Grouped Top-8 MoE (Gate+Up+SwiGLU+Down) for M = 1, M = 8, M = 64!
        let n_experts = 16usize;
        let top_k = 8usize;
        let d_model = 256usize;
        let inter_dim = 192usize;

        let gate_f32: Vec<f32> = (0..n_experts * inter_dim * d_model)
            .map(|_| rand_normal(&mut rng) * 0.04)
            .collect();
        let up_f32: Vec<f32> = (0..n_experts * inter_dim * d_model)
            .map(|_| rand_normal(&mut rng) * 0.04)
            .collect();
        let down_f32: Vec<f32> = (0..n_experts * d_model * inter_dim)
            .map(|_| rand_normal(&mut rng) * 0.04)
            .collect();

        let host_gate = NvFp4MoeTensorHost::quantize(&gate_f32, n_experts, inter_dim, d_model).unwrap();
        let host_up = NvFp4MoeTensorHost::quantize(&up_f32, n_experts, inter_dim, d_model).unwrap();
        let host_down = NvFp4MoeTensorHost::quantize(&down_f32, n_experts, d_model, inter_dim).unwrap();

        let gpu_gate = rt.upload_moe_tensor(&host_gate).unwrap();
        let gpu_up = rt.upload_moe_tensor(&host_up).unwrap();
        let gpu_down = rt.upload_moe_tensor(&host_down).unwrap();

        let silu = |v: f32| v / (1.0 + (-v).exp());

        for m in [1usize, 8, 64] {
            let x_f32: Vec<f32> = (0..m * d_model).map(|_| rand_normal(&mut rng)).collect();
            let mut ids = Vec::with_capacity(m * top_k);
            let mut weights = Vec::with_capacity(m * top_k);
            for tok in 0..m {
                let mut pool: Vec<i32> = (0..n_experts as i32).collect();
                for i in 0..top_k {
                    let j = i + (splitmix64(&mut rng) as usize % (n_experts - i));
                    pool.swap(i, j);
                    ids.push(pool[i]);
                }
                let raw_w: Vec<f32> = (0..top_k)
                    .map(|s| ((tok + s + 1) as f32 * 0.17).sin().abs() + 0.1)
                    .collect();
                let sum_w: f32 = raw_w.iter().sum();
                weights.extend(raw_w.into_iter().map(|v| v / sum_w));
            }

            // Host reference over quantized MoE experts:
            let mut y_ref = vec![0.0f32; m * d_model];
            for tok in 0..m {
                let xt = &x_f32[tok * d_model..(tok + 1) * d_model];
                for s in 0..top_k {
                    let e = ids[tok * top_k + s] as usize;
                    let prob = weights[tok * top_k + s];
                    let g = host_gate.expert_tensor(e).reference_matvec(xt, 0.0);
                    let u = host_up.expert_tensor(e).reference_matvec(xt, 0.0);
                    let h: Vec<f32> = g.iter().zip(&u).map(|(&gv, &uv)| silu(gv) * uv).collect();
                    let d = host_down.expert_tensor(e).reference_matvec(&h, 0.0);
                    for r in 0..d_model {
                        y_ref[tok * d_model + r] += prob * d[r];
                    }
                }
            }

            let d_x = rt.stream().clone_htod(&x_f32).unwrap();
            let d_ids = rt.stream().clone_htod(&ids).unwrap();
            let d_w = rt.stream().clone_htod(&weights).unwrap();
            let mut d_y = rt.stream().alloc_zeros::<f32>(m * d_model).unwrap();

            if m <= 4 {
                rt.nvfp4_moe_grouped_gemv(
                    &gpu_gate, &gpu_up, &gpu_down, &d_x, &d_ids, &d_w, &mut d_y, m, top_k, 0.0,
                )
                .unwrap();
            } else {
                rt.nvfp4_moe_grouped_batched(
                    &gpu_gate, &gpu_up, &gpu_down, &d_x, &d_ids, &d_w, &mut d_y, m, top_k,
                )
                .unwrap();
            }

            let y_gpu = rt.stream().clone_dtoh(&d_y).unwrap();
            let (rel, cos) = rel_err_and_cos(&y_ref, &y_gpu);
            println!("Grouped Top-8 MoE M={m}: rel_err = {rel:.3e}, cos = {cos:.6}");
            assert!(rel < 2e-3, "Grouped MoE M={m} rel_err {rel} >= 2e-3");
            assert!(cos > 0.9999, "Grouped MoE M={m} cos {cos} <= 0.9999");
        }
    }

    #[test]
    fn cuda_router_fp16_zero_flips_and_two_stage_lm_head_exact_top5() {
        let ctx = CudaContext::new(0).expect("RTX 5090 CUDA context");
        let rt = CudaNvFp4Runtime::for_context(&ctx, None).expect("compile sm_120a nvfp4 kernels");
        let mut rng = 0x55AA_77CC_99EE_1133u64;

        // Part A: RouterFp16 across 64 realistic outlier-kurtosis hidden states (128 experts x 2048).
        let n_experts = 128usize;
        let d_model = 2048usize;
        let m_tok = 64usize;

        let router_f32: Vec<f32> = (0..n_experts * d_model)
            .map(|_| rand_normal(&mut rng) * 0.025)
            .collect();
        let ffn_norm: Vec<f32> = (0..d_model)
            .map(|c| 0.8 + 0.4 * ((c as f32 * 0.07).cos()))
            .collect();
        let r1_signs: Vec<f32> = (0..d_model)
            .map(|_| if splitmix64(&mut rng) & 1 == 0 { 1.0 } else { -1.0 })
            .collect();

        let host_router = RouterFp16Host::encode_folded(
            &router_f32,
            n_experts,
            d_model,
            Some(&ffn_norm),
            Some(&r1_signs),
        )
        .unwrap();
        assert_eq!(
            host_router,
            RouterFp16Host::from_bytes(&host_router.to_bytes(), n_experts, d_model).unwrap()
        );
        let gpu_router = rt.upload_router_fp16(&host_router).unwrap();

        let mut x_raw = vec![0.0f32; m_tok * d_model];
        for tok in 0..m_tok {
            let mut ss = 0.0f32;
            // Inject realistic expert specialization signal so Top-8 has realistic separation (>1e-3)
            let fav_base = (tok * 7) % n_experts;
            for c in 0..d_model {
                let mut v = rand_normal(&mut rng);
                if c % 37 == 0 {
                    v *= 6.0;
                }
                for s in 0..8 {
                    let e = (fav_base + s * 11) % n_experts;
                    v += router_f32[e * d_model + c] * (6.0 - 0.35 * s as f32);
                }
                x_raw[tok * d_model + c] = v;
                ss += v * v;
            }
            let inv = 1.0 / (ss / d_model as f32 + 1e-6).sqrt();
            for c in 0..d_model {
                x_raw[tok * d_model + c] *= inv;
            }
        }

        let mut x_rot = x_raw.clone();
        apply_r1_rotation(&mut x_rot, d_model, &r1_signs).unwrap();

        let d_x = rt.stream().clone_htod(&x_rot).unwrap();
        let mut d_ids = rt.stream().alloc_zeros::<i32>(m_tok * 8).unwrap();
        let mut d_weights = rt.stream().alloc_zeros::<f32>(m_tok * 8).unwrap();
        rt.router_fp16_topk8(&gpu_router, &d_x, &mut d_ids, &mut d_weights, m_tok)
            .unwrap();

        let gpu_ids = rt.stream().clone_dtoh(&d_ids).unwrap();
        let gpu_weights = rt.stream().clone_dtoh(&d_weights).unwrap();

        let mut f32_flips = 0usize;
        for tok in 0..m_tok {
            // Exact F32 un-folded router reference:
            let xt_raw = &x_raw[tok * d_model..(tok + 1) * d_model];
            let mut f32_scores: Vec<(usize, f32)> = (0..n_experts)
                .map(|e| {
                    let mut s = 0.0f32;
                    for c in 0..d_model {
                        s = (router_f32[e * d_model + c] * ffn_norm[c]).mul_add(xt_raw[c], s);
                    }
                    (e, s)
                })
                .collect();
            f32_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let (ref_ids, ref_w) =
                host_router.route_topk8_ref(&x_rot[tok * d_model..(tok + 1) * d_model]);

            for s in 0..8 {
                assert_eq!(gpu_ids[tok * 8 + s] as usize, ref_ids[s]);
                assert!((gpu_weights[tok * 8 + s] - ref_w[s]).abs() < 1e-5);
                if gpu_ids[tok * 8 + s] as usize != f32_scores[s].0 {
                    f32_flips += 1;
                }
            }
        }
        println!("RouterFp16 Top-8 flips vs exact F32 across {m_tok} tokens: {f32_flips}/{}", m_tok * 8);
        assert_eq!(f32_flips, 0, "expected 0 Top-8 router flips vs exact F32!");

        // Part B: LmHeadTwoStage (vocab = 8192 x d_model = 512, shortlist_k = 256) across 8 tokens:
        // Verify 100% Top-1 & Top-5 match vs exact FP16/FP32 and exact match with forward_two_stage_ref!
        let vocab_size = 8192usize;
        let lm_dim = 512usize;
        let n_lm_tok = 8usize;
        let shortlist_k = 256usize;

        let lm_f32: Vec<f32> = (0..vocab_size * lm_dim)
            .map(|_| rand_normal(&mut rng) * 0.03)
            .collect();
        let lm_r1: Vec<f32> = (0..lm_dim)
            .map(|_| if splitmix64(&mut rng) & 1 == 0 { 1.0 } else { -1.0 })
            .collect();

        let host_lm =
            LmHeadTwoStageHost::encode_folded(&lm_f32, vocab_size, lm_dim, None, Some(&lm_r1))
                .unwrap();
        let lm_roundtrip =
            LmHeadTwoStageHost::from_bytes(&host_lm.to_bytes(), vocab_size, lm_dim).unwrap();
        assert_eq!(host_lm, lm_roundtrip);

        let gpu_lm = rt.upload_lm_head_two_stage(&host_lm).unwrap();

        let mut h_x_raw = vec![0.0f32; n_lm_tok * lm_dim];
        for t in 0..n_lm_tok {
            let mut ss = 0.0f32;
            for d in 0..lm_dim {
                let mut v = rand_normal(&mut rng) * 0.8;
                // Realistic top-5 candidate token alignment:
                for rank in 0..5 {
                    let v_id = (t * 997 + rank * 131 + 19) % vocab_size;
                    v += lm_f32[v_id * lm_dim + d] * (18.0 - 2.0 * rank as f32);
                }
                h_x_raw[t * lm_dim + d] = v;
                ss += v * v;
            }
            let inv = 1.0 / (ss / lm_dim as f32 + 1e-6).sqrt();
            for d in 0..lm_dim {
                h_x_raw[t * lm_dim + d] *= inv;
            }
        }
        let mut h_x_rot = h_x_raw.clone();
        apply_r1_rotation(&mut h_x_rot, lm_dim, &lm_r1).unwrap();

        let d_lm_x = rt.stream().clone_htod(&h_x_rot).unwrap();
        let mut d_logits = rt.stream().alloc_zeros::<f32>(n_lm_tok * vocab_size).unwrap();
        rt.lm_head_two_stage(&gpu_lm, &d_lm_x, &mut d_logits, n_lm_tok, shortlist_k)
            .unwrap();
        let gpu_logits = rt.stream().clone_dtoh(&d_logits).unwrap();

        let mut top1_matches = 0usize;
        let mut top5_matches = 0usize;
        for t in 0..n_lm_tok {
            let xt_raw = &h_x_raw[t * lm_dim..(t + 1) * lm_dim];
            let xt_rot = &h_x_rot[t * lm_dim..(t + 1) * lm_dim];
            let host_2stage = host_lm.forward_two_stage_ref(xt_rot, shortlist_k);
            let gpu_slice = &gpu_logits[t * vocab_size..(t + 1) * vocab_size];

            let (rel_ref, _) = rel_err_and_cos(&host_2stage, gpu_slice);
            assert!(
                rel_ref < 5e-4,
                "GPU TwoStage LM head vs host ref mismatch: {rel_ref}"
            );

            let mut f32_rank: Vec<(usize, f32)> = (0..vocab_size)
                .map(|v| {
                    let s: f32 = (0..lm_dim).map(|d| lm_f32[v * lm_dim + d] * xt_raw[d]).sum();
                    (v, s)
                })
                .collect();
            f32_rank.sort_by(|a, b| b.1.total_cmp(&a.1));

            let mut gpu_rank: Vec<(usize, f32)> =
                gpu_slice.iter().copied().enumerate().collect();
            gpu_rank.sort_by(|a, b| b.1.total_cmp(&a.1));

            if f32_rank[0].0 == gpu_rank[0].0 {
                top1_matches += 1;
            }
            if (0..5).all(|k| f32_rank[k].0 == gpu_rank[k].0) {
                top5_matches += 1;
            }
        }
        println!(
            "LmHeadTwoStage ({vocab_size}x{lm_dim}, K={shortlist_k}): Top-1 exact = {top1_matches}/{n_lm_tok}, Top-5 exact = {top5_matches}/{n_lm_tok}"
        );
        assert_eq!(top1_matches, n_lm_tok, "expected 100% Top-1 exact match");
        assert_eq!(top5_matches, n_lm_tok, "expected 100% Top-5 exact match");
    }

    #[test]
    fn warps_per_row_fill_the_gpu_without_idle_warps() {
        assert_eq!(nvfp4_warps_per_row(4096, 2560), 1);
        assert_eq!(nvfp4_warps_per_row(1024, 2560), 2);
        assert_eq!(nvfp4_warps_per_row(2560, 4096), 2);
        assert_eq!(nvfp4_warps_per_row(2560, 9728), 2);
        assert_eq!(nvfp4_warps_per_row(9728, 2560), 1);
        assert_eq!(nvfp4_warps_per_row(64, 256), 1);
    }

    /// All 6 projection kernels against the host reference, for every warp split, fused QKV,
    /// fused Gate+Up+SwiGLU, and small/medium/large W4A16 GEMMs across molmo3 shapes.
    #[test]
    #[ignore = "requires a free CUDA GPU; run serially in release mode"]
    fn cuda_nvfp4_projection_kernels_match_host_reference() {
        let ctx = CudaContext::new(0).expect("CUDA context");
        let rt = CudaNvFp4Runtime::for_context(&ctx, None).unwrap();
        let stream = rt.stream().clone();
        let kernels = projection_kernels(&ctx, rt.compute_cap(), None).unwrap();
        let by_name = |name: &str| {
            kernels
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, f)| f)
                .unwrap()
        };
        let mut seed = 0x51EE_D150u64;
        for (rows, width) in [
            (67usize, 256usize),
            (1024, 2560),
            (2560, 4096),
            (130, 9728),
            (4096, 512),
        ] {
            let weights: Vec<f32> = (0..rows * width).map(|_| rand_normal(&mut seed) * 0.02).collect();
            let host = NvFp4TensorHost::quantize(&weights, rows, width).unwrap();
            let planes = [
                &host.packed_e2m1[..],
                &host.block_scales_ue4m3[..],
                &host.global_scale.to_le_bytes()[..],
            ]
            .concat();
            let w = stream.clone_htod(&planes).unwrap();
            let ids = stream.clone_htod(&[0i32]).unwrap();
            let (w_i, r_i) = (width as i32, rows as i32);
            for tokens in [1usize, 2, 16, 17, 32, 33, 130] {
                let x: Vec<f32> = (0..tokens * width).map(|_| rand_normal(&mut seed)).collect();
                let want = host.reference_matmul(&x, tokens, 0.0);
                let dx = stream.clone_htod(&x).unwrap();
                let mut dy = stream.alloc_zeros::<f32>(tokens * rows).unwrap();
                let t_i = tokens as i32;
                if tokens == 1 {
                    let warps = nvfp4_warps_per_row(rows as u32, width as u32);
                    let mut b = stream.launch_builder(by_name("nvfp4_matvec"));
                    b.arg(&w).arg(&150i32).arg(&dx).arg(&mut dy).arg(&w_i).arg(&r_i);
                    b.arg(&ids).arg(&0i32).arg(&0i32);
                    unsafe {
                        b.launch(LaunchConfig {
                            grid_dim: ((rows as u32 * warps).div_ceil(8), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .unwrap();
                    let got = stream.clone_dtoh(&dy).unwrap();
                    let (err, cos) = rel_err_and_cos(&want, &got);
                    assert!(err < 2e-3 && cos > 0.999_99, "matvec {rows}x{width}: {err:e}");
                }
                let (kname, grid_dim, threads) = nvfp4_matmul_launch(rows as u32, tokens as u32);
                let mut b = stream.launch_builder(by_name(kname));
                b.arg(&w).arg(&150i32).arg(&dx).arg(&mut dy).arg(&w_i).arg(&r_i).arg(&t_i);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim,
                        block_dim: (threads, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();
                let got = stream.clone_dtoh(&dy).unwrap();
                let (err, cos) = rel_err_and_cos(&want, &got);
                assert!(
                    err < 2e-3 && cos > 0.999_99,
                    "{kname} {rows}x{width}x{tokens}: {err:e}"
                );
            }
        }

        // Verify fused nvfp4_matvec_qkv and nvfp4_matvec_gate_up_swiglu on molmo3-like widths.
        let width = 2560usize;
        let (q_rows, k_rows, v_rows) = (4096usize, 1024usize, 1024usize);
        let mk_tensor = |rows: usize, seed: &mut u64| {
            let weights: Vec<f32> = (0..rows * width).map(|_| rand_normal(seed) * 0.02).collect();
            let host = NvFp4TensorHost::quantize(&weights, rows, width).unwrap();
            let planes = [
                &host.packed_e2m1[..],
                &host.block_scales_ue4m3[..],
                &host.global_scale.to_le_bytes()[..],
            ]
            .concat();
            let dev = stream.clone_htod(&planes).unwrap();
            (host, dev)
        };
        let (hq, dq) = mk_tensor(q_rows, &mut seed);
        let (hk, dk) = mk_tensor(k_rows, &mut seed);
        let (hv, dv) = mk_tensor(v_rows, &mut seed);
        let x: Vec<f32> = (0..width).map(|_| rand_normal(&mut seed)).collect();
        let dx = stream.clone_htod(&x).unwrap();
        let mut yq = stream.alloc_zeros::<f32>(q_rows).unwrap();
        let mut yk = stream.alloc_zeros::<f32>(k_rows).unwrap();
        let mut yv = stream.alloc_zeros::<f32>(v_rows).unwrap();
        let (qi, ki, vi, wi) = (q_rows as i32, k_rows as i32, v_rows as i32, width as i32);
        let mut b = stream.launch_builder(by_name("nvfp4_matvec_qkv"));
        b.arg(&dq).arg(&qi).arg(&mut yq);
        b.arg(&dk).arg(&ki).arg(&mut yk);
        b.arg(&dv).arg(&vi).arg(&mut yv);
        b.arg(&dx).arg(&wi);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (((q_rows + k_rows + v_rows) as u32).div_ceil(8), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .unwrap();
        for (tag, host, got) in [
            ("Q", &hq, stream.clone_dtoh(&yq).unwrap()),
            ("K", &hk, stream.clone_dtoh(&yk).unwrap()),
            ("V", &hv, stream.clone_dtoh(&yv).unwrap()),
        ] {
            let want = host.reference_matmul(&x, 1, 0.0);
            let (err, cos) = rel_err_and_cos(&want, &got);
            assert!(err < 2e-3 && cos > 0.999_99, "qkv {tag}: {err:e}");
        }

        let ffn_rows = 1029usize;
        let (hg, dg) = mk_tensor(ffn_rows, &mut seed);
        let (hu, du) = mk_tensor(ffn_rows, &mut seed);
        let mut y_ffn = stream.alloc_zeros::<f32>(ffn_rows).unwrap();
        let fi = ffn_rows as i32;
        let mut b = stream.launch_builder(by_name("nvfp4_matvec_gate_up_swiglu"));
        b.arg(&dg).arg(&du).arg(&dx).arg(&mut y_ffn).arg(&wi).arg(&fi);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: ((ffn_rows as u32).div_ceil(8), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .unwrap();
        let got_ffn = stream.clone_dtoh(&y_ffn).unwrap();
        let wg_ref = hg.reference_matmul(&x, 1, 0.0);
        let wu_ref = hu.reference_matmul(&x, 1, 0.0);
        let want_ffn: Vec<f32> = wg_ref
            .iter()
            .zip(&wu_ref)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let (err, cos) = rel_err_and_cos(&want_ffn, &got_ffn);
        assert!(err < 2e-3 && cos > 0.999_99, "gate_up_swiglu: {err:e}");
    }
}

