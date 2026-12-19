//! Tier 3: Token-ID deterministic `Engram` DDR5 N-gram conditional memory with async PCIe 5.0 prefetch.
//!
//! Because `EngramTableDesc::bucket_for_tokens` depends strictly on input token IDs (known at `t = 0`
//! before Layer 0 launches on the GPU), `CudaEngramMemory` gathers `[M, n_heads * head_dim]` `FP16`
//! rows from DDR5 into a `cuMemHostAlloc` pinned staging buffer in ~3–5 µs on CPU, enqueues an
//! asynchronous PCIe H2D transfer on a dedicated non-blocking `dma_stream`, records a `CUevent`,
//! and overlaps the transfer with GPU Layers `0 .. inject_layer`. When `compute_stream` reaches an
//! `inject_layer`, `cuStreamWaitEvent` synchronizes purely on the GPU (zero host block) and runs
//! `engram_gated_inject_k`:
//! `x += gate_scale * sigmoid(gate_proj · RMSNorm(x)) * value_proj(engram_vec)`.

use super::{
    cache,
    engram_store::{EngramBackingStore, EngramGatherStats},
    failure, nvrtc,
};
use crate::{Error, Result, plt2::EngramTableDesc};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
        sys,
    },
    nvrtc::CompileOptions,
};
use half::f16;
use std::{
    cell::Cell,
    collections::HashMap,
    ffi::c_void,
    path::Path,
    ptr,
    sync::Arc,
    time::{Duration, Instant},
};

const ENGRAM_CU_SRC: &str = r#"
typedef unsigned short eg_u16;
typedef unsigned int eg_u32;

__device__ __forceinline__ float eg_f16_to_f32(eg_u16 h) {
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h));
    return v;
}

__device__ __forceinline__ float2 eg_f16x2_to_f32x2(eg_u32 packed) {
    float lo, hi;
    asm("{.reg .f16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h;}"
        : "=f"(lo), "=f"(hi) : "r"(packed));
    return make_float2(lo, hi);
}

__device__ __forceinline__ float eg_warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

// Fused Context-Aware Gated Engram Residual Injection:
//   norm_x = RMSNorm(x[m]; norm_w, eps)
//   gate_i = sigmoid(dot(gate_proj[i * gate_rows / d_model], norm_x))
//   val_i  = dot(value_proj[i], engram_vec[m])
//   x[m, i] += gate_scale * gate_i * val_i
//
// Grid:  (M, 1, 1)
// Block: (256, 1, 1) [8 warps]
// Dynamic SMEM: (d_model + engram_dim + 8) * sizeof(float)
extern "C" __global__ void __launch_bounds__(256)
engram_gated_inject_k(
    float *__restrict__ x,                   // [M, d_model] in-place residual stream
    const eg_u16 *__restrict__ engram_f16,   // [M, engram_dim] prefetched FP16 rows
    const float *__restrict__ norm_w,        // [d_model] RMSNorm gamma
    const eg_u16 *__restrict__ gate_proj,    // [gate_rows, d_model] FP16
    const eg_u16 *__restrict__ value_proj,   // [d_model, engram_dim] FP16
    int d_model,
    int engram_dim,
    int gate_rows,
    float rms_eps,
    float gate_scale
) {
    extern __shared__ float smem[];
    float *s_red = smem;                        // [8] warp reduction scratch
    float *s_nx  = smem + 8;                    // [d_model] normalized x
    float *s_eng = smem + 8 + d_model;          // [engram_dim] unpacked engram vector

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float *x_row = x + (size_t)m * (size_t)d_model;
    const eg_u16 *eng_row = engram_f16 + (size_t)m * (size_t)engram_dim;

    // 1. Cooperative RMSNorm(x[m]) into s_nx + unpack engram_f16[m] into s_eng.
    float sq_sum = 0.0f;
    for (int j = tid; j < d_model; j += 256) {
        float v = x_row[j];
        sq_sum += v * v;
    }
    sq_sum = eg_warp_sum(sq_sum);
    if (lane == 0) {
        s_red[warp_id] = sq_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = eg_warp_sum(v);
        if (lane == 0) {
            s_red[0] = rsqrtf(v / (float)d_model + rms_eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_red[0];
    for (int j = tid; j < d_model; j += 256) {
        s_nx[j] = x_row[j] * inv_rms * norm_w[j];
    }
    for (int k = tid; k < engram_dim; k += 256) {
        s_eng[k] = eg_f16_to_f32(eng_row[k]);
    }
    __syncthreads();

    // 2. Each of the 8 warps processes output channels i = warp_id, warp_id + 8, ...
    //    computing both gate_proj dot product and value_proj dot product in FP32 registers,
    //    then writing back x_row[i] += gate_scale * sigmoid(g_dot) * v_dot.
    const int d_pairs = d_model >> 1;
    const int e_pairs = engram_dim >> 1;

    for (int i = warp_id; i < d_model; i += 8) {
        const int g_row_idx = (gate_rows == d_model)
            ? i
            : ((i * gate_rows) / d_model);
        const eg_u16 *gp_row = gate_proj + (size_t)g_row_idx * (size_t)d_model;
        const eg_u16 *vp_row = value_proj + (size_t)i * (size_t)engram_dim;

        float g_acc = 0.0f;
        if ((d_model & 1) == 0) {
            const eg_u32 *gp2 = (const eg_u32 *)gp_row;
            const float2 *nx2 = (const float2 *)s_nx;
            for (int p = lane; p < d_pairs; p += 32) {
                float2 w2 = eg_f16x2_to_f32x2(gp2[p]);
                float2 a2 = nx2[p];
                g_acc = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, g_acc));
            }
        } else {
            for (int j = lane; j < d_model; j += 32) {
                g_acc = fmaf(eg_f16_to_f32(gp_row[j]), s_nx[j], g_acc);
            }
        }
        g_acc = eg_warp_sum(g_acc);

        float v_acc = 0.0f;
        if ((engram_dim & 1) == 0) {
            const eg_u32 *vp2 = (const eg_u32 *)vp_row;
            const float2 *en2 = (const float2 *)s_eng;
            for (int p = lane; p < e_pairs; p += 32) {
                float2 w2 = eg_f16x2_to_f32x2(vp2[p]);
                float2 e2 = en2[p];
                v_acc = fmaf(w2.x, e2.x, fmaf(w2.y, e2.y, v_acc));
            }
        } else {
            for (int k = lane; k < engram_dim; k += 32) {
                v_acc = fmaf(eg_f16_to_f32(vp_row[k]), s_eng[k], v_acc);
            }
        }
        v_acc = eg_warp_sum(v_acc);

        if (lane == 0) {
            float gate = 1.0f / (1.0f + expf(-g_acc));
            x_row[i] += gate_scale * gate * v_acc;
        }
    }
}
"#;

fn drv_err(context: &str, code: sys::cudaError_enum) -> Error {
    Error::Backend(format!("CUDA Engram {context}: {code:?}"))
}

/// Safe RAII wrapper over `cuMemHostAlloc` page-locked DDR5 staging memory.
pub(crate) struct PinnedHostStaging<T: Copy> {
    ptr: *mut T,
    len: usize,
    ctx: Arc<CudaContext>,
}

// Safety: `ptr` is an exclusively owned page-locked host allocation synchronized via CUDA events.
unsafe impl<T: Copy + Send> Send for PinnedHostStaging<T> {}
unsafe impl<T: Copy + Sync> Sync for PinnedHostStaging<T> {}

impl<T: Copy> PinnedHostStaging<T> {
    pub(crate) fn alloc_zeroed(ctx: &Arc<CudaContext>, len: usize) -> Result<Self> {
        ctx.bind_to_thread().map_err(failure)?;
        let alloc_elems = len.max(1);
        let byte_len = alloc_elems
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| Error::Invalid("PinnedHostStaging byte size overflow".into()))?;
        let mut raw: *mut c_void = ptr::null_mut();
        let res = unsafe { sys::cuMemHostAlloc(&mut raw, byte_len, sys::CU_MEMHOSTALLOC_PORTABLE) };
        if res != sys::cudaError_enum::CUDA_SUCCESS {
            return Err(drv_err("cuMemHostAlloc", res));
        }
        unsafe {
            ptr::write_bytes(raw.cast::<u8>(), 0, byte_len);
        }
        Ok(Self {
            ptr: raw.cast::<T>(),
            len: alloc_elems,
            ctx: Arc::clone(ctx),
        })
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self, count: usize) -> &mut [T] {
        assert!(count <= self.len, "PinnedHostStaging slice {count} > {}", self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr, count) }
    }

    #[inline]
    pub(crate) fn as_void_ptr(&self) -> *const c_void {
        self.ptr.cast::<c_void>()
    }

    #[inline]
    pub(crate) fn as_mut_void_ptr(&mut self) -> *mut c_void {
        self.ptr.cast::<c_void>()
    }
}

impl<T: Copy> Drop for PinnedHostStaging<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = self.ctx.bind_to_thread();
            unsafe {
                let _ = sys::cuMemFreeHost(self.ptr.cast::<c_void>());
            }
            self.ptr = ptr::null_mut();
        }
    }
}

/// Safe RAII wrapper over a non-timing `CUevent` (`CU_EVENT_DISABLE_TIMING`) for
/// zero-overhead cross-stream GPU synchronization (`cuEventRecord` + `cuStreamWaitEvent`).
pub(crate) struct RawCudaEvent {
    raw: sys::CUevent,
    ctx: Arc<CudaContext>,
}

unsafe impl Send for RawCudaEvent {}
unsafe impl Sync for RawCudaEvent {}

impl RawCudaEvent {
    pub(crate) fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        ctx.bind_to_thread().map_err(failure)?;
        let mut raw: sys::CUevent = ptr::null_mut();
        let res = unsafe {
            sys::cuEventCreate(
                &mut raw,
                sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32,
            )
        };
        if res != sys::cudaError_enum::CUDA_SUCCESS {
            return Err(drv_err("cuEventCreate", res));
        }
        Ok(Self {
            raw,
            ctx: Arc::clone(ctx),
        })
    }

    #[inline]
    pub(crate) fn record(&self, stream: &CudaStream) -> Result<()> {
        let res = unsafe { sys::cuEventRecord(self.raw, stream.cu_stream()) };
        if res != sys::cudaError_enum::CUDA_SUCCESS {
            return Err(drv_err("cuEventRecord", res));
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn wait_on(&self, stream: &CudaStream) -> Result<()> {
        let res = unsafe { sys::cuStreamWaitEvent(stream.cu_stream(), self.raw, 0) };
        if res != sys::cudaError_enum::CUDA_SUCCESS {
            return Err(drv_err("cuStreamWaitEvent", res));
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn synchronize(&self) -> Result<()> {
        let res = unsafe { sys::cuEventSynchronize(self.raw) };
        if res != sys::cudaError_enum::CUDA_SUCCESS {
            return Err(drv_err("cuEventSynchronize", res));
        }
        Ok(())
    }
}

impl Drop for RawCudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.bind_to_thread();
            unsafe {
                let _ = sys::cuEventDestroy_v2(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

/// Host weights for a single Engram injection layer (`inject_layer`).
#[derive(Clone, Debug)]
pub struct EngramInjectWeightsHost {
    pub layer_idx: u32,
    pub d_model: usize,
    pub engram_dim: usize,
    /// Number of gate rows (`1` = scalar gate, `n_heads` = per-head gate, `d_model` = per-channel gate).
    /// Must divide `d_model`.
    pub gate_rows: usize,
    pub rms_eps: f32,
    pub norm_weight: Vec<f32>,
    pub gate_proj_f16: Vec<u16>,
    pub value_proj_f16: Vec<u16>,
}

impl EngramInjectWeightsHost {
    /// Encodes `f32` gate and value projection matrices to IEEE `FP16` (`u16`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_f32(
        layer_idx: u32,
        d_model: usize,
        engram_dim: usize,
        gate_rows: usize,
        rms_eps: f32,
        norm_weight: Vec<f32>,
        gate_proj_f32: &[f32],
        value_proj_f32: &[f32],
    ) -> Result<Self> {
        if d_model == 0 || engram_dim == 0 || gate_rows == 0 || !d_model.is_multiple_of(gate_rows) {
            return Err(Error::Invalid(format!(
                "EngramInjectWeightsHost invalid dims: d_model={d_model}, engram_dim={engram_dim}, gate_rows={gate_rows}"
            )));
        }
        if norm_weight.len() != d_model
            || gate_proj_f32.len() != gate_rows * d_model
            || value_proj_f32.len() != d_model * engram_dim
        {
            return Err(Error::Invalid(
                "EngramInjectWeightsHost weight slice length mismatch".into(),
            ));
        }
        let gate_proj_f16 = gate_proj_f32
            .iter()
            .map(|&v| f16::from_f32(v).to_bits())
            .collect();
        let value_proj_f16 = value_proj_f32
            .iter()
            .map(|&v| f16::from_f32(v).to_bits())
            .collect();
        Ok(Self {
            layer_idx,
            d_model,
            engram_dim,
            gate_rows,
            rms_eps,
            norm_weight,
            gate_proj_f16,
            value_proj_f16,
        })
    }
}

/// Complete host `Engram` bundle (`DDR5` N-gram table + per-layer gated residual projections).
#[derive(Clone, Debug)]
pub struct EngramHostBundle {
    pub desc: EngramTableDesc,
    pub d_model: usize,
    /// `[num_buckets, n_heads * head_dim]` IEEE `FP16` (`u16`) N-gram lookup table in DDR5.
    pub table_f16: Vec<u16>,
    pub inject_layers: Vec<EngramInjectWeightsHost>,
}

impl EngramHostBundle {
    pub fn new(
        desc: EngramTableDesc,
        d_model: usize,
        table_f16: Vec<u16>,
        inject_layers: Vec<EngramInjectWeightsHost>,
    ) -> Result<Self> {
        let engram_dim = (desc.n_heads as usize) * (desc.head_dim as usize);
        let expected_table = (desc.num_buckets as usize)
            .checked_mul(engram_dim)
            .ok_or_else(|| Error::Invalid("Engram table shape overflow".into()))?;
        if engram_dim == 0 || desc.num_buckets == 0 || table_f16.len() != expected_table {
            return Err(Error::Invalid(format!(
                "EngramHostBundle table_f16 len {} != expected {} ({} * {})",
                table_f16.len(),
                expected_table,
                desc.num_buckets,
                engram_dim
            )));
        }
        for w in &inject_layers {
            if w.d_model != d_model || w.engram_dim != engram_dim {
                return Err(Error::Invalid(
                    "EngramInjectWeightsHost dims do not match EngramHostBundle".into(),
                ));
            }
        }
        Ok(Self {
            desc,
            d_model,
            table_f16,
            inject_layers,
        })
    }

    #[inline]
    pub fn engram_dim(&self) -> usize {
        (self.desc.n_heads as usize) * (self.desc.head_dim as usize)
    }

    /// Gathers `[M, n_heads * head_dim]` decoded `F32` N-gram embeddings on host.
    pub fn gather_engram_f32(&self, token_windows: &[&[u32]]) -> Vec<f32> {
        let n_heads = self.desc.n_heads as usize;
        let head_dim = self.desc.head_dim as usize;
        let engram_dim = n_heads * head_dim;
        let mut out = vec![0.0f32; token_windows.len() * engram_dim];
        for (m, &win) in token_windows.iter().enumerate() {
            for h in 0..n_heads {
                let bucket = self.desc.bucket_for_tokens(win, h as u32) as usize;
                let src_base = bucket * engram_dim + h * head_dim;
                let dst_base = m * engram_dim + h * head_dim;
                for d in 0..head_dim {
                    out[dst_base + d] = f16::from_bits(self.table_f16[src_base + d]).to_f32();
                }
            }
        }
        out
    }

    /// Exact host `F32` reference for `engram_gated_inject_k`:
    /// `x += gate_scale * sigmoid(gate_proj · RMSNorm(x)) * value_proj(engram_vec)`.
    pub fn inject_layer_ref_f32(
        &self,
        layer_idx: u32,
        x: &mut [f32],
        token_windows: &[&[u32]],
    ) -> Result<bool> {
        let Some(lw) = self.inject_layers.iter().find(|w| w.layer_idx == layer_idx) else {
            return Ok(false);
        };
        let m_tokens = token_windows.len();
        if x.len() < m_tokens * self.d_model {
            return Err(Error::Invalid("Engram host x slice too small".into()));
        }
        let engram_dim = self.engram_dim();
        let gathered = self.gather_engram_f32(token_windows);

        for m in 0..m_tokens {
            let x_row = &mut x[m * self.d_model..(m + 1) * self.d_model];
            let eng_row = &gathered[m * engram_dim..(m + 1) * engram_dim];

            let mean_sq: f32 =
                x_row.iter().map(|&v| v * v).sum::<f32>() / (self.d_model as f32);
            let inv_rms = (mean_sq + lw.rms_eps).sqrt().recip();
            let norm_x: Vec<f32> = x_row
                .iter()
                .zip(&lw.norm_weight)
                .map(|(&v, &nw)| v * inv_rms * nw)
                .collect();

            let gates: Vec<f32> = (0..lw.gate_rows)
                .map(|gr| {
                    let gp_slice = &lw.gate_proj_f16[gr * self.d_model..(gr + 1) * self.d_model];
                    let mut dot = 0.0f32;
                    for (&w_bits, &nx) in gp_slice.iter().zip(&norm_x) {
                        dot = f16::from_bits(w_bits).to_f32().mul_add(nx, dot);
                    }
                    1.0 / (1.0 + (-dot).exp())
                })
                .collect();

            for (i, x_slot) in x_row.iter_mut().enumerate() {
                let gr = if lw.gate_rows == self.d_model {
                    i
                } else {
                    (i * lw.gate_rows) / self.d_model
                };
                let vp_slice = &lw.value_proj_f16[i * engram_dim..(i + 1) * engram_dim];
                let mut v_dot = 0.0f32;
                for (&w_bits, &ev) in vp_slice.iter().zip(eng_row) {
                    v_dot = f16::from_bits(w_bits).to_f32().mul_add(ev, v_dot);
                }
                *x_slot += self.desc.gate_scale * gates[gr] * v_dot;
            }
        }
        Ok(true)
    }
}

struct CudaEngramInjectLayer {
    gate_rows: usize,
    rms_eps: f32,
    norm_weight_d: CudaSlice<f32>,
    gate_proj_d: CudaSlice<u16>,
    value_proj_d: CudaSlice<u16>,
}

/// Backing source for [`CudaEngramMemory`] N-gram FP16 table rows.
pub enum EngramSource {
    /// Full `[num_buckets, n_heads * head_dim]` FP16 table resident in host DDR5.
    InMemory(Vec<u16>),
    /// Bounded row-level L1 cache + batched `io_uring` L3 NVMe backing store for 110+ GB tables.
    Tiered(EngramBackingStore),
}

/// Live GPU + DDR5/Tiered `Engram` Conditional Memory engine:
/// - Keeps `[num_buckets, n_heads * head_dim]` `FP16` table either in host DDR5 (`InMemory`)
///   or streamed via bounded L1 + batched `io_uring` (`Tiered`),
/// - Double-buffers `cuMemHostAlloc` pinned staging slots for zero-stall CPU gather (`~3–5 µs`),
/// - Streams prefetched `FP16` rows asynchronously on a dedicated non-blocking `dma_stream`
///   and synchronizes `compute_stream` at `inject_layer` solely via `CUevent` (`cuStreamWaitEvent`).
pub struct CudaEngramMemory {
    ctx: Arc<CudaContext>,
    dma_stream: Arc<CudaStream>,
    desc: EngramTableDesc,
    d_model: usize,
    engram_dim: usize,
    max_batch_tokens: usize,
    source: EngramSource,
    gather_keys_scratch: Vec<(u16, u64)>,
    last_gather_stats: Option<EngramGatherStats>,
    staging_slots: [PinnedHostStaging<u16>; 2],
    slot_events: [RawCudaEvent; 2],
    slot_used: [bool; 2],
    active_slot: usize,
    dma_ready_event: RawCudaEvent,
    compute_consumed_event: RawCudaEvent,
    consumed_event_pending: Cell<bool>,
    prefetch_in_flight: bool,
    prefetched_tokens: usize,
    engram_dev_f16: CudaSlice<u16>,
    inject_layers: HashMap<u32, CudaEngramInjectLayer>,
    fn_gated_inject: CudaFunction,
}

impl CudaEngramMemory {
    /// Compiles `engram_gated_inject_k`, allocates double-buffered `cuMemHostAlloc` staging
    /// buffers + non-blocking `dma_stream` + `CUevent`s, and uploads per-layer gate/value weights.
    pub fn new(
        ctx: &Arc<CudaContext>,
        upload_stream: &Arc<CudaStream>,
        bundle: EngramHostBundle,
        max_batch_tokens: usize,
        kernel_cache_dir: Option<&Path>,
    ) -> Result<Self> {
        let d_model = bundle.d_model;
        Self::from_source(
            ctx,
            upload_stream,
            bundle.desc,
            d_model,
            EngramSource::InMemory(bundle.table_f16),
            bundle.inject_layers,
            max_batch_tokens,
            kernel_cache_dir,
        )
    }

    /// Creates a `CudaEngramMemory` backed by a tiered [`EngramBackingStore`] (bounded L1 cache +
    /// batched `io_uring` L3 NVMe streaming) without loading the full table into host RAM.
    #[allow(clippy::too_many_arguments)]
    pub fn new_tiered(
        ctx: &Arc<CudaContext>,
        upload_stream: &Arc<CudaStream>,
        desc: EngramTableDesc,
        d_model: usize,
        store: EngramBackingStore,
        inject_layers: Vec<EngramInjectWeightsHost>,
        max_batch_tokens: usize,
        kernel_cache_dir: Option<&Path>,
    ) -> Result<Self> {
        let expected_row_bytes = (desc.head_dim as usize) * std::mem::size_of::<u16>();
        if store.row_bytes() != expected_row_bytes {
            return Err(Error::Invalid(format!(
                "CudaEngramMemory::new_tiered store row_bytes {} != head_dim * 2 ({expected_row_bytes})",
                store.row_bytes()
            )));
        }
        if desc.n_heads > u16::MAX as u32 {
            return Err(Error::Invalid(format!(
                "CudaEngramMemory::new_tiered desc.n_heads {} exceeds u16::MAX",
                desc.n_heads
            )));
        }
        if u32::from(store.n_heads()) != desc.n_heads {
            return Err(Error::Invalid(format!(
                "CudaEngramMemory::new_tiered store n_heads {} != desc.n_heads {}",
                store.n_heads(),
                desc.n_heads
            )));
        }
        Self::from_source(
            ctx,
            upload_stream,
            desc,
            d_model,
            EngramSource::Tiered(store),
            inject_layers,
            max_batch_tokens,
            kernel_cache_dir,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_source(
        ctx: &Arc<CudaContext>,
        upload_stream: &Arc<CudaStream>,
        desc: EngramTableDesc,
        d_model: usize,
        source: EngramSource,
        inject_layers_host: Vec<EngramInjectWeightsHost>,
        max_batch_tokens: usize,
        kernel_cache_dir: Option<&Path>,
    ) -> Result<Self> {
        if max_batch_tokens == 0 {
            return Err(Error::Invalid(
                "CudaEngramMemory requires max_batch_tokens >= 1".into(),
            ));
        }
        let engram_dim = (desc.n_heads as usize) * (desc.head_dim as usize);
        if engram_dim == 0 || desc.num_buckets == 0 {
            return Err(Error::Invalid(
                "CudaEngramMemory requires non-zero engram_dim and num_buckets".into(),
            ));
        }
        for w in &inject_layers_host {
            if w.d_model != d_model || w.engram_dim != engram_dim {
                return Err(Error::Invalid(
                    "EngramInjectWeightsHost dims do not match CudaEngramMemory".into(),
                ));
            }
        }
        nvrtc::ensure_libraries().map_err(failure)?;
        let major = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(failure)?;
        let minor = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(failure)?;
        let arch = cache::nvrtc_arch_flag((major, minor), false);
        let ptx = cache::compile(
            kernel_cache_dir,
            ENGRAM_CU_SRC,
            CompileOptions {
                fmad: Some(true),
                options: vec![arch],
                ..Default::default()
            },
        )?;
        let module = ctx.load_module(ptx).map_err(failure)?;
        let fn_gated_inject = module
            .load_function("engram_gated_inject_k")
            .map_err(failure)?;

        let smem_bytes = (d_model + engram_dim + 8) * std::mem::size_of::<f32>();
        if smem_bytes > 48 * 1024 {
            fn_gated_inject
                .set_attribute(
                    sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem_bytes as i32,
                )
                .map_err(failure)?;
        }

        let dma_stream = ctx.new_stream().map_err(failure)?;
        let max_elems = max_batch_tokens
            .checked_mul(engram_dim)
            .ok_or_else(|| Error::Invalid("CudaEngramMemory staging overflow".into()))?;

        let staging_slots = [
            PinnedHostStaging::alloc_zeroed(ctx, max_elems)?,
            PinnedHostStaging::alloc_zeroed(ctx, max_elems)?,
        ];
        let slot_events = [RawCudaEvent::new(ctx)?, RawCudaEvent::new(ctx)?];
        let dma_ready_event = RawCudaEvent::new(ctx)?;
        let compute_consumed_event = RawCudaEvent::new(ctx)?;
        let engram_dev_f16 = upload_stream.alloc_zeros::<u16>(max_elems).map_err(failure)?;

        let mut inject_layers = HashMap::with_capacity(inject_layers_host.len());
        for lw in inject_layers_host {
            let norm_weight_d = upload_stream.clone_htod(&lw.norm_weight).map_err(failure)?;
            let gate_proj_d = upload_stream
                .clone_htod(&lw.gate_proj_f16)
                .map_err(failure)?;
            let value_proj_d = upload_stream
                .clone_htod(&lw.value_proj_f16)
                .map_err(failure)?;
            inject_layers.insert(
                lw.layer_idx,
                CudaEngramInjectLayer {
                    gate_rows: lw.gate_rows,
                    rms_eps: lw.rms_eps,
                    norm_weight_d,
                    gate_proj_d,
                    value_proj_d,
                },
            );
        }

        let max_keys = max_batch_tokens.saturating_mul(desc.n_heads as usize);
        Ok(Self {
            ctx: Arc::clone(ctx),
            dma_stream,
            desc,
            d_model,
            engram_dim,
            max_batch_tokens,
            source,
            gather_keys_scratch: Vec::with_capacity(max_keys),
            last_gather_stats: None,
            staging_slots,
            slot_events,
            slot_used: [false; 2],
            active_slot: 0,
            dma_ready_event,
            compute_consumed_event,
            consumed_event_pending: Cell::new(false),
            prefetch_in_flight: false,
            prefetched_tokens: 0,
            engram_dev_f16,
            inject_layers,
            fn_gated_inject,
        })
    }

    #[inline]
    pub fn last_gather_stats(&self) -> Option<EngramGatherStats> {
        self.last_gather_stats
    }

    #[inline]
    pub fn desc(&self) -> &EngramTableDesc {
        &self.desc
    }

    #[inline]
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    #[inline]
    pub fn engram_dim(&self) -> usize {
        self.engram_dim
    }

    #[inline]
    pub fn dma_stream(&self) -> &Arc<CudaStream> {
        &self.dma_stream
    }

    #[inline]
    pub fn has_inject_layer(&self, layer_idx: u32) -> bool {
        self.inject_layers.contains_key(&layer_idx)
    }

    /// Zero-stall `t = 0` asynchronous DDR5 gather + PCIe H2D prefetch:
    /// 1. Deterministically hashes each token's recent N-gram window via
    ///    `EngramTableDesc::bucket_for_tokens` across all `n_heads` and copies `[M, n_heads * head_dim]`
    ///    `FP16` rows into a page-locked DDR5 staging buffer (`~3–5 µs` on CPU),
    /// 2. Issues `cuMemcpyHtoDAsync_v2` onto `dma_stream`,
    /// 3. Records `dma_ready_event` (`CUevent`) on `dma_stream` so `compute_stream` can wait on GPU.
    ///
    /// Returns the measured CPU gather + async-submit wall duration.
    pub fn prefetch_for_tokens(&mut self, token_windows: &[&[u32]]) -> Result<Duration> {
        let m_tokens = token_windows.len();
        if m_tokens == 0 {
            self.prefetch_in_flight = false;
            self.prefetched_tokens = 0;
            return Ok(Duration::ZERO);
        }
        if m_tokens > self.max_batch_tokens {
            return Err(Error::Invalid(format!(
                "Engram prefetch batch {m_tokens} exceeds max_batch_tokens {}",
                self.max_batch_tokens
            )));
        }

        self.ctx.bind_to_thread().map_err(failure)?;
        let t0 = Instant::now();

        let slot = self.active_slot;
        self.active_slot ^= 1;
        if self.slot_used[slot] {
            self.slot_events[slot].synchronize()?;
        }

        let n_heads = self.desc.n_heads as usize;
        let head_dim = self.desc.head_dim as usize;
        let engram_dim = self.engram_dim;
        let total_elems = m_tokens * engram_dim;

        {
            let dst = self.staging_slots[slot].as_mut_slice(total_elems);
            match &mut self.source {
                EngramSource::InMemory(table_ddr5_f16) => {
                    for (m, &win) in token_windows.iter().enumerate() {
                        let dst_m = &mut dst[m * engram_dim..(m + 1) * engram_dim];
                        for h in 0..n_heads {
                            let bucket = self.desc.bucket_for_tokens(win, h as u32) as usize;
                            let src_off = bucket * engram_dim + h * head_dim;
                            dst_m[h * head_dim..(h + 1) * head_dim]
                                .copy_from_slice(&table_ddr5_f16[src_off..src_off + head_dim]);
                        }
                    }
                    self.last_gather_stats = None;
                }
                EngramSource::Tiered(store) => {
                    self.gather_keys_scratch.clear();
                    for &win in token_windows {
                        for h in 0..n_heads {
                            let bucket = self.desc.bucket_for_tokens(win, h as u32) as u64;
                            self.gather_keys_scratch.push((h as u16, bucket));
                        }
                    }
                    let stats = store.gather_rows(&self.gather_keys_scratch, dst)?;
                    self.last_gather_stats = Some(stats);
                }
            }
        }

        // Ensure any prior compute_stream injection kernel has finished reading `engram_dev_f16`
        // purely on the GPU (zero host block!) before `dma_stream` overwrites `engram_dev_f16`.
        if self.consumed_event_pending.get() {
            self.compute_consumed_event.wait_on(&self.dma_stream)?;
            self.consumed_event_pending.set(false);
        }

        let byte_count = total_elems * std::mem::size_of::<u16>();
        let dst_dev_ptr = self.engram_dev_f16.device_ptr(&self.dma_stream).0;
        let src_host_ptr = self.staging_slots[slot].as_void_ptr();
        let res = unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                dst_dev_ptr,
                src_host_ptr,
                byte_count,
                self.dma_stream.cu_stream(),
            )
        };
        if res != sys::cudaError_enum::CUDA_SUCCESS {
            return Err(drv_err("cuMemcpyHtoDAsync_v2", res));
        }

        self.slot_events[slot].record(&self.dma_stream)?;
        self.dma_ready_event.record(&self.dma_stream)?;
        self.slot_used[slot] = true;
        self.prefetch_in_flight = true;
        self.prefetched_tokens = m_tokens;

        Ok(t0.elapsed())
    }

    /// Convenience helper for contiguous sequence histories: builds N-gram windows for the
    /// trailing `m_tokens` entries of `all_tokens` (`all_tokens.len() >= m_tokens`) and prefetches.
    pub fn prefetch_trailing_tokens(
        &mut self,
        all_tokens: &[u32],
        m_tokens: usize,
    ) -> Result<Duration> {
        if m_tokens == 0 {
            return self.prefetch_for_tokens(&[]);
        }
        if all_tokens.len() < m_tokens {
            return Err(Error::Invalid(format!(
                "prefetch_trailing_tokens all_tokens.len() ({}) < m_tokens ({m_tokens})",
                all_tokens.len()
            )));
        }
        let order = (self.desc.ngram_order as usize).max(1);
        let base = all_tokens.len() - m_tokens;
        let mut windows: Vec<&[u32]> = Vec::with_capacity(m_tokens);
        for i in 0..m_tokens {
            let end_inclusive = base + i + 1;
            let start = end_inclusive.saturating_sub(order);
            windows.push(&all_tokens[start..end_inclusive]);
        }
        self.prefetch_for_tokens(&windows)
    }

    /// Inserts a GPU-side `cuStreamWaitEvent` on `compute_stream` without blocking the host CPU.
    /// Useful right before launching a captured `CudaGraph` whose internal nodes read `engram_dev_f16`.
    pub fn wait_dma_on_stream(&self, compute_stream: &CudaStream) -> Result<()> {
        if self.prefetch_in_flight {
            self.dma_ready_event.wait_on(compute_stream)?;
        }
        Ok(())
    }

    /// Records on `compute_stream` that `engram_dev_f16` reads have completed (used after
    /// launching a captured `CudaGraph` so subsequent `dma_stream` prefetches synchronize cleanly).
    pub fn record_consumed_on_stream(&self, compute_stream: &CudaStream) -> Result<()> {
        self.compute_consumed_event.record(compute_stream)?;
        self.consumed_event_pending.set(true);
        Ok(())
    }

    /// Context-aware gated residual injection at `layer_idx` (eager mode):
    /// Waits on `dma_ready_event` via `cuStreamWaitEvent` (zero host block) and runs
    /// `engram_gated_inject_k`. Returns `Ok(true)` if `layer_idx` was an active `inject_layer`.
    pub fn inject_at_layer(
        &self,
        layer_idx: u32,
        compute_stream: &Arc<CudaStream>,
        x_d: &mut CudaSlice<f32>,
        m_tokens: usize,
    ) -> Result<bool> {
        self.inject_at_layer_with_wait(layer_idx, compute_stream, x_d, m_tokens, true)
    }

    /// Variant of `inject_at_layer` allowing `wait_dma_event = false` while recording a
    /// `CudaGraph` (when `wait_dma_on_stream` is issued immediately prior to `graph.launch()`).
    pub fn inject_at_layer_with_wait(
        &self,
        layer_idx: u32,
        compute_stream: &Arc<CudaStream>,
        x_d: &mut CudaSlice<f32>,
        m_tokens: usize,
        wait_dma_event: bool,
    ) -> Result<bool> {
        let Some(lw) = self.inject_layers.get(&layer_idx) else {
            return Ok(false);
        };
        if m_tokens == 0 {
            return Ok(false);
        }
        if wait_dma_event {
            if !self.prefetch_in_flight || m_tokens > self.prefetched_tokens {
                return Err(Error::Invalid(format!(
                    "Engram inject_at_layer({layer_idx}) called for m={m_tokens} without matching prefetch (prefetched={})",
                    self.prefetched_tokens
                )));
            }
            self.dma_ready_event.wait_on(compute_stream)?;
        }

        let d_model_i = self.d_model as i32;
        let engram_dim_i = self.engram_dim as i32;
        let gate_rows_i = lw.gate_rows as i32;
        let gate_scale = self.desc.gate_scale;
        let smem_bytes = ((self.d_model + self.engram_dim + 8) * std::mem::size_of::<f32>()) as u32;

        let mut b = compute_stream.launch_builder(&self.fn_gated_inject);
        b.arg(x_d)
            .arg(&self.engram_dev_f16)
            .arg(&lw.norm_weight_d)
            .arg(&lw.gate_proj_d)
            .arg(&lw.value_proj_d)
            .arg(&d_model_i)
            .arg(&engram_dim_i)
            .arg(&gate_rows_i)
            .arg(&lw.rms_eps)
            .arg(&gate_scale);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (m_tokens as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: smem_bytes,
            })
        }
        .map_err(failure)?;

        if wait_dma_event {
            self.compute_consumed_event.record(compute_stream)?;
            self.consumed_event_pending.set(true);
        }

        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DetRng(u64);

    impl DetRng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_f32_sym(&mut self, scale: f32) -> f32 {
            let u = ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0);
            (2.0 * u - 1.0) * scale
        }
    }

    #[test]
    fn engram_async_ddr5_prefetch_and_gated_inject_matches_host_reference() {
        let ctx = CudaContext::new(0).expect("CUDA device 0");
        unsafe {
            ctx.disable_event_tracking();
        }
        let compute_stream = ctx.new_stream().expect("compute_stream");

        // Compile a lightweight synthetic Layer 0..1 compute kernel to overlap on compute_stream
        // while dma_stream concurrently transfers the t=0 prefetched Engram rows over PCIe!
        let busy_ptx = cache::compile(
            None,
            r#"
            extern "C" __global__ void synthetic_trunk_work_k(float *x, int n, int iters) {
                int idx = blockIdx.x * blockDim.x + threadIdx.x;
                if (idx >= n) return;
                float v = x[idx];
                for (int i = 0; i < iters; ++i) {
                    v = fmaf(v, 0.999991f, 0.000003f);
                }
                x[idx] = v;
            }
            "#,
            CompileOptions {
                fmad: Some(true),
                ..Default::default()
            },
        )
        .expect("compile synthetic_trunk_work_k");
        let busy_mod = ctx.load_module(busy_ptx).expect("load busy module");
        let busy_fn = busy_mod
            .load_function("synthetic_trunk_work_k")
            .expect("busy_fn");

        let d_model = 512usize;
        let n_heads = 8u32;
        let head_dim = 128u32;
        let engram_dim = (n_heads * head_dim) as usize; // 1024 FP16 = 2 KiB / token
        let num_buckets = 8_191u32;
        let rms_eps = 1.0e-6f32;
        let gate_scale = 0.85f32;

        let desc = EngramTableDesc {
            ngram_order: 3,
            n_heads,
            num_buckets,
            head_dim,
            inject_layers: vec![2, 15],
            gate_scale,
            table_tensor_name: "engram.table.weight".into(),
        };

        let mut rng = DetRng::new(0xE67A_2026_5090);
        let table_f32: Vec<f32> = (0..(num_buckets as usize) * engram_dim)
            .map(|_| rng.next_f32_sym(0.35))
            .collect();
        let table_f16: Vec<u16> = table_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();

        // Layer 2 uses full per-channel gating (gate_rows == d_model);
        // Layer 15 uses per-head gating (gate_rows == n_heads).
        let mut raw_layers_f32 = Vec::new();
        let mut inject_weights = Vec::new();
        for &(layer_idx, gate_rows) in &[(2u32, d_model), (15u32, n_heads as usize)] {
            let norm_w: Vec<f32> = (0..d_model).map(|_| 0.8 + rng.next_f32_sym(0.25)).collect();
            let gate_f32: Vec<f32> = (0..gate_rows * d_model)
                .map(|_| rng.next_f32_sym(0.15))
                .collect();
            let val_f32: Vec<f32> = (0..d_model * engram_dim)
                .map(|_| rng.next_f32_sym(0.12))
                .collect();
            inject_weights.push(
                EngramInjectWeightsHost::from_f32(
                    layer_idx, d_model, engram_dim, gate_rows, rms_eps, norm_w.clone(), &gate_f32,
                    &val_f32,
                )
                .expect("EngramInjectWeightsHost"),
            );
            raw_layers_f32.push((layer_idx, gate_rows, norm_w, gate_f32, val_f32));
        }

        let host_bundle =
            EngramHostBundle::new(desc.clone(), d_model, table_f16, inject_weights).expect("bundle");
        let mut engram_gpu =
            CudaEngramMemory::new(&ctx, &compute_stream, host_bundle.clone(), 16, None)
                .expect("CudaEngramMemory::new");

        // Test both M = 1 (single-token decode) and M = 8 (speculative / chunked batch)
        for &m_tokens in &[1usize, 8usize] {
            let history: Vec<u32> = (0..(m_tokens + 6))
                .map(|i| ((i as u32).wrapping_mul(7919) ^ 0x13579BDF) % 151_936)
                .collect();
            let base = history.len() - m_tokens;
            let windows: Vec<&[u32]> = (0..m_tokens)
                .map(|i| {
                    let end = base + i + 1;
                    &history[end.saturating_sub(3)..end]
                })
                .collect();

            // Verify bucket determinism on 3-gram suffixes: prepending older tokens beyond
            // ngram_order = 3 MUST produce identical bucket IDs!
            for (i, &w) in windows.iter().enumerate() {
                let mut extended = vec![999_991u32, 888_887u32];
                extended.extend_from_slice(w);
                for h in 0..n_heads {
                    assert_eq!(
                        desc.bucket_for_tokens(w, h),
                        desc.bucket_for_tokens(&extended, h),
                        "3-gram bucket must depend only on trailing 3 tokens (step {i}, head {h})"
                    );
                }
            }

            let x_init: Vec<f32> = (0..m_tokens * d_model)
                .map(|_| rng.next_f32_sym(1.25))
                .collect();
            let mut x_d = compute_stream.clone_htod(&x_init).expect("x_d htod");
            let mut dummy_trunk_d = compute_stream
                .alloc_zeros::<f32>(65_536)
                .expect("dummy_trunk_d");

            // 1. Launch synthetic Layers 0..1 compute on compute_stream AND immediately issue
            //    t = 0 CPU DDR5 gather + async dma_stream H2D copy + CUevent record!
            let n_dummy = 65_536i32;
            let iters_dummy = 256i32;
            {
                let mut b = compute_stream.launch_builder(&busy_fn);
                b.arg(&mut dummy_trunk_d).arg(&n_dummy).arg(&iters_dummy);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (256, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .expect("launch synthetic trunk work");
            }
            let cpu_gather_dur = engram_gpu
                .prefetch_trailing_tokens(&history, m_tokens)
                .expect("prefetch_trailing_tokens");

            // Non-inject layers (0, 1) must be no-ops returning Ok(false).
            assert!(
                !engram_gpu
                    .inject_at_layer(0, &compute_stream, &mut x_d, m_tokens)
                    .expect("layer 0 no-op")
            );
            assert!(
                !engram_gpu
                    .inject_at_layer(1, &compute_stream, &mut x_d, m_tokens)
                    .expect("layer 1 no-op")
            );

            // Inject at Layer 2 (waits on CUevent via cuStreamWaitEvent with zero host stall!)
            // and subsequently at Layer 15!
            assert!(
                engram_gpu
                    .inject_at_layer(2, &compute_stream, &mut x_d, m_tokens)
                    .expect("inject layer 2")
            );
            assert!(
                engram_gpu
                    .inject_at_layer(15, &compute_stream, &mut x_d, m_tokens)
                    .expect("inject layer 15")
            );

            let gpu_out = compute_stream.clone_dtoh(&x_d).expect("dtoh gpu_out");

            // Compare against BOTH:
            //   (a) Pure unquantized F32 host reference (verifying FP16 table + FP16 proj error < 1e-3),
            //   (b) Exact FP16->F32 host reference (verifying kernel math parity < 1e-5).
            let mut ref_fp16 = x_init.clone();
            host_bundle
                .inject_layer_ref_f32(2, &mut ref_fp16, &windows)
                .expect("ref layer 2");
            host_bundle
                .inject_layer_ref_f32(15, &mut ref_fp16, &windows)
                .expect("ref layer 15");

            let mut ref_pure_f32 = x_init.clone();
            for (layer_idx, gate_rows, norm_w, gate_f32, val_f32) in &raw_layers_f32 {
                let _ = layer_idx;
                for m in 0..m_tokens {
                    let mut eng_vec = vec![0.0f32; engram_dim];
                    for h in 0..(n_heads as usize) {
                        let bkt = desc.bucket_for_tokens(windows[m], h as u32) as usize;
                        let hd = head_dim as usize;
                        eng_vec[h * hd..(h + 1) * hd].copy_from_slice(
                            &table_f32[bkt * engram_dim + h * hd..bkt * engram_dim + (h + 1) * hd],
                        );
                    }
                    let xr = &mut ref_pure_f32[m * d_model..(m + 1) * d_model];
                    let ms: f32 = xr.iter().map(|&v| v * v).sum::<f32>() / (d_model as f32);
                    let rrms = (ms + rms_eps).sqrt().recip();
                    let nx: Vec<f32> = xr
                        .iter()
                        .zip(norm_w)
                        .map(|(&v, &nw)| v * rrms * nw)
                        .collect();
                    let gates: Vec<f32> = (0..*gate_rows)
                        .map(|gr| {
                            let dot: f32 = gate_f32[gr * d_model..(gr + 1) * d_model]
                                .iter()
                                .zip(&nx)
                                .map(|(&w, &a)| w * a)
                                .sum();
                            1.0 / (1.0 + (-dot).exp())
                        })
                        .collect();
                    for i in 0..d_model {
                        let gr = if *gate_rows == d_model {
                            i
                        } else {
                            (i * *gate_rows) / d_model
                        };
                        let vdot: f32 = val_f32[i * engram_dim..(i + 1) * engram_dim]
                            .iter()
                            .zip(&eng_vec)
                            .map(|(&w, &e)| w * e)
                            .sum();
                        xr[i] += gate_scale * gates[gr] * vdot;
                    }
                }
            }

            let max_err_vs_pure_f32 = gpu_out
                .iter()
                .zip(&ref_pure_f32)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_err_vs_fp16_ref = gpu_out
                .iter()
                .zip(&ref_fp16)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);

            println!(
                "[Engram M={m_tokens}] t=0 CPU gather+DMA submit={:.2} us, max_err_vs_pure_f32={max_err_vs_pure_f32:.3e}, max_err_vs_fp16_ref={max_err_vs_fp16_ref:.3e}",
                cpu_gather_dur.as_secs_f64() * 1.0e6
            );
            assert!(
                max_err_vs_pure_f32 < 1.0e-3,
                "M={m_tokens} max_err_vs_pure_f32 {max_err_vs_pure_f32} >= 1e-3"
            );
            assert!(
                max_err_vs_fp16_ref < 1.0e-5,
                "M={m_tokens} max_err_vs_fp16_ref {max_err_vs_fp16_ref} >= 1e-5"
            );
        }
    }

    #[test]
    fn engram_tiered_store_matches_in_memory_bit_exact() {
        use std::io::Write;

        let ctx = CudaContext::new(0).expect("CUDA device 0");
        unsafe {
            ctx.disable_event_tracking();
        }
        let compute_stream = ctx.new_stream().expect("compute_stream");

        let d_model = 256usize;
        let n_heads = 8u32;
        let head_dim = 64u32;
        let engram_dim = (n_heads * head_dim) as usize;
        let num_buckets = 1024u32;
        let rms_eps = 1.0e-6f32;
        let gate_scale = 0.75f32;

        let desc = EngramTableDesc {
            ngram_order: 3,
            n_heads,
            num_buckets,
            head_dim,
            inject_layers: vec![1],
            gate_scale,
            table_tensor_name: "engram.table.weight".into(),
        };

        let mut rng = DetRng::new(0xD541_2026_1214);
        let table_f16: Vec<u16> = (0..(num_buckets as usize) * engram_dim)
            .map(|_| f16::from_f32(rng.next_f32_sym(0.35)).to_bits())
            .collect();

        let norm_w: Vec<f32> = (0..d_model).map(|_| 0.9 + rng.next_f32_sym(0.2)).collect();
        let gate_f32: Vec<f32> = (0..d_model * d_model)
            .map(|_| rng.next_f32_sym(0.15))
            .collect();
        let val_f32: Vec<f32> = (0..d_model * engram_dim)
            .map(|_| rng.next_f32_sym(0.12))
            .collect();
        let layer1 = EngramInjectWeightsHost::from_f32(
            1, d_model, engram_dim, d_model, rms_eps, norm_w, &gate_f32, &val_f32,
        )
        .expect("layer1");

        // Write raw little-endian FP16 table to a temporary file for the tiered backing store.
        let path = std::env::temp_dir().join(format!(
            "palito_cuda_engram_tiered_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        {
            let mut f = std::fs::File::create(&path).expect("create temp tiered table");
            let mut bytes = Vec::with_capacity(table_f16.len() * 2);
            for &h in &table_f16 {
                bytes.extend_from_slice(&h.to_le_bytes());
            }
            f.write_all(&bytes).expect("write tiered table");
            f.sync_all().expect("sync tiered table");
        }

        let host_bundle =
            EngramHostBundle::new(desc.clone(), d_model, table_f16, vec![layer1.clone()])
                .expect("bundle");
        let mut engram_inmem =
            CudaEngramMemory::new(&ctx, &compute_stream, host_bundle, 16, None)
                .expect("CudaEngramMemory::new");

        let store = EngramBackingStore::open_with_heads(
            &path,
            (head_dim as usize) * 2,
            n_heads as u16,
            128 * 1024,
        )
        .expect("open tiered store");
        let uses_uring = store.uses_io_uring();
        let mut engram_tiered = CudaEngramMemory::new_tiered(
            &ctx,
            &compute_stream,
            desc,
            d_model,
            store,
            vec![layer1],
            16,
            None,
        )
        .expect("CudaEngramMemory::new_tiered");

        // M = 6 tokens * 8 heads = 48 simultaneous rows at L_inj = 1.
        let m_tokens = 6usize;
        let history: Vec<u32> = (0..(m_tokens + 4))
            .map(|i| ((i as u32).wrapping_mul(10_007) ^ 0x2468_ACE1) % 151_936)
            .collect();
        let x_init: Vec<f32> = (0..m_tokens * d_model)
            .map(|_| rng.next_f32_sym(1.0))
            .collect();

        // Pass 1: cold miss storm (48 rows in 1 batched io_uring submit).
        let mut x_inmem_d = compute_stream.clone_htod(&x_init).expect("htod inmem");
        let mut x_tiered_d = compute_stream.clone_htod(&x_init).expect("htod tiered");

        engram_inmem
            .prefetch_trailing_tokens(&history, m_tokens)
            .expect("prefetch inmem");
        engram_tiered
            .prefetch_trailing_tokens(&history, m_tokens)
            .expect("prefetch tiered cold");
        let cold_stats = engram_tiered
            .last_gather_stats()
            .expect("tiered cold stats");
        assert_eq!(cold_stats.l1_hits, 0);
        assert_eq!(cold_stats.l3_misses, 48);
        if uses_uring {
            assert_eq!(cold_stats.io_uring_submits, 1);
        }

        engram_inmem
            .inject_at_layer(1, &compute_stream, &mut x_inmem_d, m_tokens)
            .expect("inject inmem");
        engram_tiered
            .inject_at_layer(1, &compute_stream, &mut x_tiered_d, m_tokens)
            .expect("inject tiered cold");

        let out_inmem = compute_stream.clone_dtoh(&x_inmem_d).expect("dtoh inmem");
        let out_tiered_cold = compute_stream
            .clone_dtoh(&x_tiered_d)
            .expect("dtoh tiered cold");
        assert_eq!(out_tiered_cold, out_inmem, "tiered cold output must be bit-exact with InMemory");

        // Pass 2: warm L1 hits (48/48 hits, 0 L3 misses).
        let mut x_tiered_warm_d = compute_stream.clone_htod(&x_init).expect("htod tiered warm");
        engram_tiered
            .prefetch_trailing_tokens(&history, m_tokens)
            .expect("prefetch tiered warm");
        let warm_stats = engram_tiered
            .last_gather_stats()
            .expect("tiered warm stats");
        assert_eq!(warm_stats.l1_hits, 48);
        assert_eq!(warm_stats.l3_misses, 0);
        assert_eq!(warm_stats.io_uring_submits, 0);

        engram_tiered
            .inject_at_layer(1, &compute_stream, &mut x_tiered_warm_d, m_tokens)
            .expect("inject tiered warm");
        let out_tiered_warm = compute_stream
            .clone_dtoh(&x_tiered_warm_d)
            .expect("dtoh tiered warm");
        assert_eq!(out_tiered_warm, out_inmem, "tiered warm output must be bit-exact with InMemory");

        let _ = std::fs::remove_file(&path);
    }
}

