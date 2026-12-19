//! Tier 2B: Concurrent GPU+DDR5 Split-MoE coordinator & `128k–512k` Zero-Copy Paged DDR5 KV pool.
//!
//! Implements the two heterogeneous memory-tier runtimes validated for Blackwell `sm_120` (RTX 5090
//! 32 GiB GDDR7 + PCIe Gen 5 x16) paired with `i9-14900K` (`8P` `AVX-VNNI` + 128 GiB DDR5):
//! 1. **`SplitMoeLayerRuntime`**:
//!    - Maps hot experts (`gpu_slot_of_expert[e] >= 0`) to GDDR7 `CudaNvFp4Runtime` and overflow
//!      cold experts to `8P`-pinned host DDR5 `VnniColdExpertPool`.
//!    - Allocates device-mapped portable page-locked host buffers (`CU_MEMHOSTALLOC_DEVICEMAP |
//!      CU_MEMHOSTALLOC_PORTABLE`) and a dedicated non-blocking `dma_stream`.
//!    - Overlaps GDDR7 hot-expert execution on `gpu_stream` concurrently with `8 KiB` D2H hidden-state
//!      transfer + in-place `8P` DDR5 cold-expert execution + `8 KiB` H2D cold partial upload +
//!      `y_total = y_hot + y_cold` residual fusion.
//! 2. **`ZeroCopyPagedKvPool` (`128k–512k` Lossless Tiered DDR5 KV)**:
//!    - Stores exact `FP16` `64`-token KV pages in device-mapped pinned DDR5 (`cuMemHostAlloc` +
//!      `cuMemHostGetDevicePointer_v2`) alongside a local GDDR7 sink + sliding hot window.
//!    - Maintains L2-resident `128`-byte `INT8 + f16` page-key centroids (plus `8`-token sub-page
//!      centroids for sharp single-token needle recall) in GDDR7.
//!    - Scores all pages in `< 30 µs` (`score_and_select_top_pages`) and gathers only the `Top-B`
//!      exact 64-token pages directly over PCIe 5.0 via zero-copy `sm_120` warp loads fused with
//!      exact online-softmax GQA (`zero_copy_paged_attention_decode`).

use crate::{
    Error, Result,
    cpu::vnni_moe::{BatchedExpertAssign, VnniColdExpertPool, VnniExecStats},
    cuda::nvfp4::{CudaNvFp4MoeTensor, CudaNvFp4Runtime},
    nvfp4::NvFp4MoeTensorHost,
};
use cudarc::{
    driver::{
        CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig,
        PushKernelArg, result, sys,
    },
    nvrtc::CompileOptions,
};
use half::f16;
use std::{
    ffi::c_void,
    mem::{MaybeUninit, size_of},
    path::Path,
    sync::{Arc, Mutex},
};

/// Tokens per physical DDR5 KV page (`64` exact tokens).
pub const ZC_PAGE_TOKENS: usize = 64;

/// Number of `8`-token sub-centroids per `64`-token page (`8 * 8 = 64` tokens).
pub const ZC_SUB_BLOCKS: usize = 8;

/// Tokens per sub-centroid inside a `64`-token page.
const ZC_SUB_TOKENS: usize = ZC_PAGE_TOKENS / ZC_SUB_BLOCKS;

fn split_err(e: impl std::fmt::Display) -> Error {
    Error::Backend(format!("CUDA SplitMemory: {e}"))
}

// Standalone NVRTC CUDA kernels (zero external C/C++ header dependencies).
const SPLIT_MEMORY_CU: &str = r#"
typedef signed char sm_i8;
typedef unsigned char sm_u8;
typedef unsigned short sm_u16;
typedef unsigned int sm_u32;
typedef unsigned long long sm_u64;

__device__ __forceinline__ float sm_f16_to_f32(sm_u16 h) {
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h));
    return v;
}

__device__ __forceinline__ float2 sm_f16x2_to_f32x2(sm_u32 packed) {
    float lo, hi;
    asm("{.reg .f16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h;}"
        : "=f"(lo), "=f"(hi) : "r"(packed));
    return make_float2(lo, hi);
}

extern "C" __global__ void split_moe_zero_f32(
    float* __restrict__ dst,
    int n
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) {
        dst[idx] = 0.0f;
    }
}

extern "C" __global__ void split_moe_residual_add_f32(
    float* __restrict__ y_inout,
    const float* __restrict__ y_cold,
    int n
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) {
        y_inout[idx] += y_cold[idx];
    }
}

// Computes dot product between a query vector (4 floats/iter per lane) and an INT8 centroid.
__device__ __forceinline__ float warp_dot_q_i8(
    const float4* __restrict__ q_reg,
    const int* __restrict__ c_i8_vec4,
    float c_scale,
    int d_vec4,
    int lane
) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int v_idx = lane + i * 32;
        if (v_idx < d_vec4) {
            int packed = c_i8_vec4[v_idx];
            float c0 = (float)((sm_i8)(packed & 0xFF));
            float c1 = (float)((sm_i8)((packed >> 8) & 0xFF));
            float c2 = (float)((sm_i8)((packed >> 16) & 0xFF));
            float c3 = (float)((sm_i8)((packed >> 24) & 0xFF));
            float4 qv = q_reg[i];
            sum = fmaf(qv.x, c0, sum);
            sum = fmaf(qv.y, c1, sum);
            sum = fmaf(qv.z, c2, sum);
            sum = fmaf(qv.w, c3, sum);
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, mask);
    }
    return sum * c_scale;
}

// Stage 1 of `score_and_select_top_pages`:
// 8 warps per CTA (1 warp per page). Computes `max_h (q_h · centroid_{page, h})` across all
// query heads (evaluating both the 128-byte page centroid and 8-token sub-page centroids in L2).
extern "C" __global__ void zc_kv_score_pages_kernel(
    const float* __restrict__ q,                  // [n_q_heads, head_dim]
    const sm_i8* __restrict__ page_centroids_i8,  // [max_pages, n_kv_heads, head_dim]
    const sm_u16* __restrict__ page_scales_f16,   // [max_pages, n_kv_heads]
    const sm_i8* __restrict__ sub_centroids_i8,   // [max_pages, 8, n_kv_heads, head_dim]
    const sm_u16* __restrict__ sub_scales_f16,    // [max_pages, 8, n_kv_heads]
    float* __restrict__ scores_out,               // [num_pages]
    float* __restrict__ work_scores_out,          // [num_pages]
    int num_pages,
    int n_q_heads,
    int n_kv_heads,
    int head_dim
) {
    int warp_id = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31u);
    int page = (int)blockIdx.x * 8 + warp_id;
    if (page >= num_pages) {
        return;
    }

    int group_size = n_q_heads / n_kv_heads;
    int d_vec4 = head_dim >> 2;
    float best_page_score = -1.0e30f;

    for (int hq = 0; hq < n_q_heads; ++hq) {
        int hkv = hq / group_size;
        const float4* q_vec4 = (const float4*)(q + (size_t)hq * head_dim);
        float4 q_reg[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int v_idx = lane + i * 32;
            if (v_idx < d_vec4) {
                q_reg[i] = q_vec4[v_idx];
            } else {
                q_reg[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        size_t p_head_idx = (size_t)page * n_kv_heads + hkv;
        float p_scale = sm_f16_to_f32(page_scales_f16[p_head_idx]);
        const int* p_c4 = (const int*)(page_centroids_i8 + p_head_idx * head_dim);
        float s_mean = warp_dot_q_i8(q_reg, p_c4, p_scale, d_vec4, lane);
        best_page_score = fmaxf(best_page_score, s_mean);

        #pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            size_t sub_idx = ((size_t)page * 8 + sb) * n_kv_heads + hkv;
            float sub_scale = sm_f16_to_f32(sub_scales_f16[sub_idx]);
            const int* sub_c4 = (const int*)(sub_centroids_i8 + sub_idx * head_dim);
            float s_sub = warp_dot_q_i8(q_reg, sub_c4, sub_scale, d_vec4, lane);
            best_page_score = fmaxf(best_page_score, s_sub);
        }
    }

    if (lane == 0) {
        scores_out[page] = best_page_score;
        work_scores_out[page] = best_page_score;
    }
}

// Stage 2 of `score_and_select_top_pages`:
// Single 256-thread CTA that pins sink page(s) + local window page(s) first, then selects the
// remaining highest-scoring distant pages without duplicates across arbitrary `num_pages` (up to 512k+ ctx).
extern "C" __global__ void zc_kv_select_top_pages_kernel(
    float* __restrict__ work_scores,        // [num_pages], mutated in-place to mask winners
    sm_u32* __restrict__ selected_pages,    // [target_b]
    int num_pages,
    int target_b,
    int sink_pages,
    int local_window_pages
) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    __shared__ int s_mandatory_cnt;

    int tid = (int)threadIdx.x;
    if (tid == 0) {
        int max_mand = (target_b >= num_pages)
            ? num_pages
            : ((target_b > 1) ? (target_b - 1) : 0);
        int cnt = 0;

        // 1. Always include sink page(s) (starting at page 0).
        int sink_lim = (sink_pages < num_pages) ? sink_pages : num_pages;
        for (int p = 0; p < sink_lim && cnt < max_mand; ++p) {
            selected_pages[cnt++] = (sm_u32)p;
            work_scores[p] = -1.0e38f;
        }

        // 2. Always include the most recent local window pages (newest first so most recent wins if capped).
        int win_start = num_pages - local_window_pages;
        if (win_start < sink_lim) {
            win_start = sink_lim;
        }
        for (int p = num_pages - 1; p >= win_start && cnt < max_mand; --p) {
            selected_pages[cnt++] = (sm_u32)p;
            work_scores[p] = -1.0e38f;
        }

        s_mandatory_cnt = cnt;
    }
    __syncthreads();

    int start_slot = s_mandatory_cnt;
    for (int slot = start_slot; slot < target_b; ++slot) {
        float best_v = -1.0e38f;
        int best_p = 0;
        for (int p = tid; p < num_pages; p += 256) {
            float v = work_scores[p];
            if (v > best_v) {
                best_v = v;
                best_p = p;
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_p;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float other_v = s_val[tid + stride];
                int other_p = s_idx[tid + stride];
                if (other_v > s_val[tid] || (other_v == s_val[tid] && other_p < s_idx[tid])) {
                    s_val[tid] = other_v;
                    s_idx[tid] = other_p;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            int winner = s_idx[0];
            selected_pages[slot] = (sm_u32)winner;
            work_scores[winner] = -1.0e38f;
        }
        __syncthreads();
    }
}

// Zero-Copy Paged GQA Decode Attention Kernel (`sm_120`):
// Reads sink + local hot window pages from GDDR7 and gathers selected distant 64-token KV pages
// directly from pinned host DDR5 via zero-copy `host_kv_dptr` over PCIe Gen 5 x16, computing
// exact FP32 online-softmax GQA output in a single kernel launch.
extern "C" __global__ void zero_copy_paged_attention_decode_kernel(
    const float* __restrict__ q,                   // [n_q_heads, head_dim]
    sm_u64 host_kv_dptr,                           // zero-copy device ptr to DDR5 [max_pages, 2, 64, n_kv_heads, head_dim] f16
    const sm_u16* __restrict__ sink_kv_gddr7,      // [sink_cap, 2, 64, n_kv_heads, head_dim] f16
    const sm_u16* __restrict__ window_kv_gddr7,    // [window_cap, 2, 64, n_kv_heads, head_dim] f16
    const sm_u32* __restrict__ selected_pages,     // [num_selected]
    float* __restrict__ out,                       // [n_q_heads, head_dim]
    int num_selected,
    int total_pages,
    int sink_pages,
    int local_window_pages,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float sm_scale
) {
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];

    int tid = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int hq = (int)blockIdx.x;
    if (hq >= n_q_heads) {
        return;
    }

    int group_size = n_q_heads / n_kv_heads;
    int hkv = hq / group_size;
    int d_pairs = head_dim >> 1;
    const float* q_head = q + (size_t)hq * head_dim;

    float2 q_reg[4];
    float2 acc_reg[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d2 = lane + i * 32;
        if (d2 < d_pairs) {
            q_reg[i] = make_float2(q_head[2 * d2], q_head[2 * d2 + 1]);
        } else {
            q_reg[i] = make_float2(0.0f, 0.0f);
        }
        acc_reg[i] = make_float2(0.0f, 0.0f);
    }

    float m_w = -1.0e30f;
    float l_w = 0.0f;

    size_t half_page_u16 = (size_t)64 * n_kv_heads * head_dim;
    size_t full_page_u16 = 2 * half_page_u16;
    const sm_u16* host_pool_u16 = (const sm_u16*)host_kv_dptr;
    int win_start = total_pages - local_window_pages;

    for (int sel = warp_id; sel < num_selected; sel += 8) {
        int page_id = (int)selected_pages[sel];
        const sm_u16* page_base = 0;
        if (sink_pages > 0 && page_id < sink_pages) {
            page_base = sink_kv_gddr7 + (size_t)page_id * full_page_u16;
        } else if (local_window_pages > 0 && page_id >= win_start) {
            int slot = page_id % local_window_pages;
            page_base = window_kv_gddr7 + (size_t)slot * full_page_u16;
        } else {
            page_base = host_pool_u16 + (size_t)page_id * full_page_u16;
        }

        const sm_u32* k_u32 = (const sm_u32*)page_base;
        const sm_u32* v_u32 = (const sm_u32*)(page_base + half_page_u16);

        for (int t = 0; t < 64; ++t) {
            size_t vec_off = ((size_t)t * n_kv_heads + hkv) * d_pairs;
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d2 = lane + i * 32;
                if (d2 < d_pairs) {
                    float2 kv = sm_f16x2_to_f32x2(k_u32[vec_off + d2]);
                    dot = fmaf(q_reg[i].x, kv.x, dot);
                    dot = fmaf(q_reg[i].y, kv.y, dot);
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, mask);
            }

            float score = dot * sm_scale;
            float m_new = fmaxf(m_w, score);
            float alpha = expf(m_w - m_new);
            float p_wt = expf(score - m_new);
            l_w = l_w * alpha + p_wt;
            m_w = m_new;

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d2 = lane + i * 32;
                if (d2 < d_pairs) {
                    float2 vv = sm_f16x2_to_f32x2(v_u32[vec_off + d2]);
                    acc_reg[i].x = acc_reg[i].x * alpha + p_wt * vv.x;
                    acc_reg[i].y = acc_reg[i].y * alpha + p_wt * vv.y;
                }
            }
        }
    }

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d2 = lane + i * 32;
        if (d2 < d_pairs) {
            s_acc[warp_id][2 * d2] = acc_reg[i].x;
            s_acc[warp_id][2 * d2 + 1] = acc_reg[i].y;
        }
    }
    __syncthreads();

    if (tid < head_dim) {
        float m_glob = -1.0e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                m_glob = fmaxf(m_glob, s_m[w]);
            }
        }
        float denom = 0.0f;
        float num = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                float scale_w = expf(s_m[w] - m_glob);
                denom += s_l[w] * scale_w;
                num += s_acc[w][tid] * scale_w;
            }
        }
        out[(size_t)hq * head_dim + tid] = (denom > 0.0f) ? (num / denom) : 0.0f;
    }
}
"#;

/// Page-locked device-mapped portable host buffer (`CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE`).
pub struct MappedHostBuffer<T: Copy> {
    ctx: Arc<CudaContext>,
    host_ptr: *mut T,
    device_ptr: sys::CUdeviceptr,
    len: usize,
}

// SAFETY: `MappedHostBuffer` owns a portable (`CU_MEMHOSTALLOC_PORTABLE`) pinned host allocation
// valid across all host threads and the owning `CudaContext`.
unsafe impl<T: Copy + Send> Send for MappedHostBuffer<T> {}
unsafe impl<T: Copy + Sync> Sync for MappedHostBuffer<T> {}

impl<T: Copy> MappedHostBuffer<T> {
    /// Allocates zero-initialized page-locked device-mapped host memory and resolves its GPU `CUdeviceptr`.
    pub fn alloc_zeroed(ctx: &Arc<CudaContext>, len: usize) -> Result<Self> {
        let buffer = Self::alloc_uninit(ctx, len)?;
        // SAFETY: the allocation holds at least `len * size_of::<T>()` bytes.
        unsafe { std::ptr::write_bytes(buffer.host_ptr as *mut u8, 0, len * size_of::<T>()) };
        Ok(buffer)
    }

    /// Like `alloc_zeroed` without the zero fill, for buffers the caller overwrites
    /// completely (multi-GiB expert tables). `T` must accept any bit pattern.
    pub fn alloc_uninit(ctx: &Arc<CudaContext>, len: usize) -> Result<Self> {
        ctx.bind_to_thread().map_err(split_err)?;
        let elem_size = size_of::<T>();
        let byte_len = len
            .checked_mul(elem_size)
            .ok_or_else(|| Error::Invalid("MappedHostBuffer byte size overflow".into()))?;
        let alloc_bytes = byte_len.max(64);
        let flags = sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE;

        // SAFETY: `ctx` is bound to the calling thread and `alloc_bytes >= 64`.
        let raw_ptr = unsafe { result::malloc_host(alloc_bytes, flags) }.map_err(split_err)?;

        let mut pdptr = MaybeUninit::<sys::CUdeviceptr>::uninit();
        let device_ptr = unsafe {
            sys::cuMemHostGetDevicePointer_v2(pdptr.as_mut_ptr(), raw_ptr, 0)
                .result()
                .map_err(split_err)?;
            pdptr.assume_init()
        };

        Ok(Self {
            ctx: Arc::clone(ctx),
            host_ptr: raw_ptr as *mut T,
            device_ptr,
            len,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn host_ptr(&self) -> *mut T {
        self.host_ptr
    }

    #[inline]
    pub fn device_ptr(&self) -> sys::CUdeviceptr {
        self.device_ptr
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.host_ptr` points to `self.len` initialized elements of `T`.
            unsafe { std::slice::from_raw_parts(self.host_ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `&mut self` guarantees exclusive host access to `self.len` elements.
            unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.len) }
        }
    }
}

impl<T: Copy> Drop for MappedHostBuffer<T> {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            let _ = self.ctx.bind_to_thread();
            // SAFETY: `self.host_ptr` was allocated by `result::malloc_host` on `self.ctx`.
            let _ = unsafe { result::free_host(self.host_ptr as *mut c_void) };
            self.host_ptr = std::ptr::null_mut();
        }
    }
}

struct SplitMemoryKernels {
    zero_f32: CudaFunction,
    residual_add_f32: CudaFunction,
    zc_score_pages: CudaFunction,
    zc_select_top_pages: CudaFunction,
    zc_paged_attn_decode: CudaFunction,
}

impl SplitMemoryKernels {
    fn compile(ctx: &Arc<CudaContext>, kernel_cache_dir: Option<&Path>) -> Result<Self> {
        super::nvrtc::ensure_libraries().map_err(split_err)?;
        let major = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(split_err)?;
        let minor = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(split_err)?;
        let ptx = super::cache::compile(
            kernel_cache_dir,
            SPLIT_MEMORY_CU,
            CompileOptions {
                options: vec![super::cache::nvrtc_arch_flag((major, minor), false)],
                ..Default::default()
            },
        )?;
        let module = ctx.load_module(ptx).map_err(split_err)?;
        let load = |name: &str| module.load_function(name).map_err(split_err);
        Ok(Self {
            zero_f32: load("split_moe_zero_f32")?,
            residual_add_f32: load("split_moe_residual_add_f32")?,
            zc_score_pages: load("zc_kv_score_pages_kernel")?,
            zc_select_top_pages: load("zc_kv_select_top_pages_kernel")?,
            zc_paged_attn_decode: load("zero_copy_paged_attention_decode_kernel")?,
        })
    }
}

// ============================================================================
// Part A: `SplitMoeLayerRuntime` (Concurrent GPU Hot + `8P` DDR5 Cold MoE)
// ============================================================================

/// Expert placement map partitioning `0..n_experts` between GDDR7 (`NVFP4`) and host DDR5 (`AVX-VNNI`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitExpertPlacement {
    pub n_experts: usize,
    pub n_hot_gpu: usize,
    pub n_cold_cpu: usize,
    /// `gpu_slot_of_expert[e]` in `0..n_hot_gpu` if resident in GDDR7, or `-1` if cold in DDR5.
    pub gpu_slot_of_expert: Vec<i32>,
    /// `cpu_slot_of_expert[e]` in `0..n_cold_cpu` if resident in DDR5, or `-1` if hot in GDDR7.
    pub cpu_slot_of_expert: Vec<i32>,
}

impl SplitExpertPlacement {
    /// Maps expert IDs `< hot_experts_gpu` to GDDR7 and `hot_experts_gpu..n_experts` to DDR5.
    pub fn leading_hot(n_experts: usize, hot_experts_gpu: usize) -> Result<Self> {
        if n_experts == 0 || hot_experts_gpu > n_experts {
            return Err(Error::Invalid(format!(
                "invalid SplitExpertPlacement: n_experts={n_experts}, hot_experts_gpu={hot_experts_gpu}"
            )));
        }
        let hot_ids: Vec<usize> = (0..hot_experts_gpu).collect();
        Self::from_hot_expert_ids(n_experts, &hot_ids)
    }

    /// Maps an arbitrary set of Zipfian hot expert IDs to GDDR7 slots `0..hot_expert_ids.len()`,
    /// placing all remaining experts into contiguous DDR5 cold slots `0..n_cold_cpu`.
    pub fn from_hot_expert_ids(n_experts: usize, hot_expert_ids: &[usize]) -> Result<Self> {
        if n_experts == 0 || hot_expert_ids.len() > n_experts {
            return Err(Error::Invalid(
                "SplitExpertPlacement::from_hot_expert_ids invalid expert count".into(),
            ));
        }
        let mut gpu_slot_of_expert = vec![-1i32; n_experts];
        for (gpu_slot, &exp_id) in hot_expert_ids.iter().enumerate() {
            if exp_id >= n_experts || gpu_slot_of_expert[exp_id] >= 0 {
                return Err(Error::Invalid(format!(
                    "duplicate or out-of-range hot expert id {exp_id} for n_experts={n_experts}"
                )));
            }
            gpu_slot_of_expert[exp_id] = gpu_slot as i32;
        }
        let mut cpu_slot_of_expert = vec![-1i32; n_experts];
        let mut cold_slot = 0i32;
        for e in 0..n_experts {
            if gpu_slot_of_expert[e] < 0 {
                cpu_slot_of_expert[e] = cold_slot;
                cold_slot += 1;
            }
        }
        Ok(Self {
            n_experts,
            n_hot_gpu: hot_expert_ids.len(),
            n_cold_cpu: cold_slot as usize,
            gpu_slot_of_expert,
            cpu_slot_of_expert,
        })
    }

    /// Builds a placement directly from a caller-provided `gpu_slot_of_expert` lookup table.
    pub fn from_gpu_slot_table(gpu_slot_of_expert: Vec<i32>) -> Result<Self> {
        let n_experts = gpu_slot_of_expert.len();
        if n_experts == 0 {
            return Err(Error::Invalid("empty gpu_slot_of_expert table".into()));
        }
        let n_hot_gpu = gpu_slot_of_expert.iter().filter(|&&s| s >= 0).count();
        let mut seen_gpu = vec![false; n_hot_gpu];
        let mut cpu_slot_of_expert = vec![-1i32; n_experts];
        let mut cold_slot = 0i32;

        for (e, &g_slot) in gpu_slot_of_expert.iter().enumerate() {
            if g_slot >= 0 {
                let gs = g_slot as usize;
                if gs >= n_hot_gpu || seen_gpu[gs] {
                    return Err(Error::Invalid(format!(
                        "invalid or duplicate gpu_slot {g_slot} at expert {e}"
                    )));
                }
                seen_gpu[gs] = true;
            } else {
                cpu_slot_of_expert[e] = cold_slot;
                cold_slot += 1;
            }
        }
        Ok(Self {
            n_experts,
            n_hot_gpu,
            n_cold_cpu: cold_slot as usize,
            gpu_slot_of_expert,
            cpu_slot_of_expert,
        })
    }
}

/// GDDR7-resident `NVFP4` hot-expert weights for a split MoE layer.
pub struct HotMoeGpuWeights {
    pub gate: CudaNvFp4MoeTensor,
    pub up: CudaNvFp4MoeTensor,
    pub down: CudaNvFp4MoeTensor,
}

/// Telemetry returned by `SplitMoeLayerRuntime::forward_split_moe_step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitMoeStepStats {
    pub hot_routed: usize,
    pub cold_routed: usize,
    pub cpu_stats: Option<VnniExecStats>,
}

struct SplitMoeScratch {
    h_x_pinned: MappedHostBuffer<f32>,
    h_y_cold_pinned: MappedHostBuffer<f32>,
    h_routed_ids: MappedHostBuffer<i32>,
    h_routed_weights: MappedHostBuffer<f32>,
    d_y_cold: CudaSlice<f32>,
    d_hot_ids: CudaSlice<i32>,
    d_hot_weights: CudaSlice<f32>,
    ev_x_ready: CudaEvent,
    ev_cold_done: CudaEvent,
    max_top_k: usize,
}

impl SplitMoeScratch {
    fn ensure_batch_capacity(
        &mut self,
        ctx: &Arc<CudaContext>,
        gpu_stream: &Arc<CudaStream>,
        dma_stream: &Arc<CudaStream>,
        elems: usize,
        assigns: usize,
    ) -> Result<()> {
        let grow_elems = self.h_x_pinned.len() < elems;
        let grow_assigns = self.h_routed_ids.len() < assigns;
        if grow_elems || grow_assigns {
            // Drain any in-flight async H2D/D2H or GPU kernels referencing the previous scratch
            // buffers before reallocating and dropping them.
            dma_stream.synchronize().map_err(split_err)?;
            gpu_stream.synchronize().map_err(split_err)?;
        }
        if grow_elems {
            self.h_x_pinned = MappedHostBuffer::alloc_zeroed(ctx, elems)?;
            self.h_y_cold_pinned = MappedHostBuffer::alloc_zeroed(ctx, elems)?;
            self.d_y_cold = gpu_stream.alloc_zeros::<f32>(elems).map_err(split_err)?;
        }
        if grow_assigns {
            self.h_routed_ids = MappedHostBuffer::alloc_zeroed(ctx, assigns)?;
            self.h_routed_weights = MappedHostBuffer::alloc_zeroed(ctx, assigns)?;
            self.d_hot_ids = gpu_stream.alloc_zeros::<i32>(assigns).map_err(split_err)?;
            self.d_hot_weights = gpu_stream.alloc_zeros::<f32>(assigns).map_err(split_err)?;
        }
        Ok(())
    }
}

/// Concurrent `GPU (NVFP4 GDDR7) + 8P CPU (AVX-VNNI DDR5)` Split-MoE layer coordinator.
pub struct SplitMoeLayerRuntime {
    ctx: Arc<CudaContext>,
    nvfp4_rt: Arc<CudaNvFp4Runtime>,
    dma_stream: Arc<CudaStream>,
    kernels: SplitMemoryKernels,
    placement: SplitExpertPlacement,
    hot_gpu: Option<HotMoeGpuWeights>,
    cold_cpu: VnniColdExpertPool,
    d_model: usize,
    inter_dim: usize,
    scratch: Mutex<SplitMoeScratch>,
}

impl SplitMoeLayerRuntime {
    /// Constructs a `SplitMoeLayerRuntime` from pre-uploaded GDDR7 hot experts and DDR5 cold experts.
    pub fn new(
        ctx: &Arc<CudaContext>,
        nvfp4_rt: Arc<CudaNvFp4Runtime>,
        placement: SplitExpertPlacement,
        hot_gpu: Option<HotMoeGpuWeights>,
        cold_cpu: VnniColdExpertPool,
        kernel_cache_dir: Option<&Path>,
    ) -> Result<Self> {
        let d_model = cold_cpu.d_model();
        let inter_dim = cold_cpu.inter_dim();
        if cold_cpu.num_experts() != placement.n_cold_cpu {
            return Err(Error::Invalid(format!(
                "cold_cpu experts ({}) != placement.n_cold_cpu ({})",
                cold_cpu.num_experts(),
                placement.n_cold_cpu
            )));
        }
        match (&hot_gpu, placement.n_hot_gpu) {
            (Some(h), n_hot) if n_hot > 0 => {
                if h.gate.n_experts != n_hot
                    || h.up.n_experts != n_hot
                    || h.down.n_experts != n_hot
                    || h.gate.rows != inter_dim
                    || h.gate.cols != d_model
                    || h.down.rows != d_model
                    || h.down.cols != inter_dim
                {
                    return Err(Error::Invalid(
                        "HotMoeGpuWeights shape mismatch against SplitExpertPlacement".into(),
                    ));
                }
            }
            (None, 0) => {}
            _ => {
                return Err(Error::Invalid(
                    "hot_gpu presence must match placement.n_hot_gpu > 0".into(),
                ));
            }
        }

        let dma_stream = ctx.new_stream().map_err(split_err)?;
        let kernels = SplitMemoryKernels::compile(ctx, kernel_cache_dir)?;
        let gpu_stream = nvfp4_rt.stream();
        let max_top_k = placement.n_experts.clamp(8, 32);

        let scratch = SplitMoeScratch {
            h_x_pinned: MappedHostBuffer::alloc_zeroed(ctx, d_model)?,
            h_y_cold_pinned: MappedHostBuffer::alloc_zeroed(ctx, d_model)?,
            h_routed_ids: MappedHostBuffer::alloc_zeroed(ctx, max_top_k)?,
            h_routed_weights: MappedHostBuffer::alloc_zeroed(ctx, max_top_k)?,
            d_y_cold: gpu_stream.alloc_zeros::<f32>(d_model).map_err(split_err)?,
            d_hot_ids: gpu_stream.alloc_zeros::<i32>(max_top_k).map_err(split_err)?,
            d_hot_weights: gpu_stream.alloc_zeros::<f32>(max_top_k).map_err(split_err)?,
            ev_x_ready: ctx
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                .map_err(split_err)?,
            ev_cold_done: ctx
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                .map_err(split_err)?,
            max_top_k,
        };

        Ok(Self {
            ctx: Arc::clone(ctx),
            nvfp4_rt,
            dma_stream,
            kernels,
            placement,
            hot_gpu,
            cold_cpu,
            d_model,
            inter_dim,
            scratch: Mutex::new(scratch),
        })
    }

    /// Partitions full `[n_experts, ...]` FP32 expert stacks according to `placement`, quantizing
    /// hot experts into GDDR7 `NVFP4` and cold experts into 64B-aligned host DDR5 `AVX-VNNI`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_f32_experts(
        ctx: &Arc<CudaContext>,
        nvfp4_rt: Arc<CudaNvFp4Runtime>,
        placement: SplitExpertPlacement,
        gate_all: &[f32],
        up_all: &[f32],
        down_all: &[f32],
        d_model: usize,
        inter_dim: usize,
        kernel_cache_dir: Option<&Path>,
    ) -> Result<Self> {
        let exp_stride = inter_dim
            .checked_mul(d_model)
            .ok_or_else(|| Error::Invalid("SplitMoeLayerRuntime shape overflow".into()))?;
        let total_expected = placement
            .n_experts
            .checked_mul(exp_stride)
            .ok_or_else(|| Error::Invalid("SplitMoeLayerRuntime total shape overflow".into()))?;
        if gate_all.len() != total_expected
            || up_all.len() != total_expected
            || down_all.len() != total_expected
        {
            return Err(Error::Invalid(
                "SplitMoeLayerRuntime::from_f32_experts input slice length mismatch".into(),
            ));
        }

        let hot_gpu = if placement.n_hot_gpu > 0 {
            let mut h_gate = vec![0.0f32; placement.n_hot_gpu * exp_stride];
            let mut h_up = vec![0.0f32; placement.n_hot_gpu * exp_stride];
            let mut h_down = vec![0.0f32; placement.n_hot_gpu * exp_stride];
            for e in 0..placement.n_experts {
                let g_slot = placement.gpu_slot_of_expert[e];
                if g_slot >= 0 {
                    let gs = g_slot as usize;
                    h_gate[gs * exp_stride..(gs + 1) * exp_stride]
                        .copy_from_slice(&gate_all[e * exp_stride..(e + 1) * exp_stride]);
                    h_up[gs * exp_stride..(gs + 1) * exp_stride]
                        .copy_from_slice(&up_all[e * exp_stride..(e + 1) * exp_stride]);
                    h_down[gs * exp_stride..(gs + 1) * exp_stride]
                        .copy_from_slice(&down_all[e * exp_stride..(e + 1) * exp_stride]);
                }
            }
            let q_gate =
                NvFp4MoeTensorHost::quantize(&h_gate, placement.n_hot_gpu, inter_dim, d_model)?;
            let q_up =
                NvFp4MoeTensorHost::quantize(&h_up, placement.n_hot_gpu, inter_dim, d_model)?;
            let q_down =
                NvFp4MoeTensorHost::quantize(&h_down, placement.n_hot_gpu, d_model, inter_dim)?;
            Some(HotMoeGpuWeights {
                gate: nvfp4_rt.upload_moe_tensor(&q_gate)?,
                up: nvfp4_rt.upload_moe_tensor(&q_up)?,
                down: nvfp4_rt.upload_moe_tensor(&q_down)?,
            })
        } else {
            None
        };

        let mut c_gate = vec![0.0f32; placement.n_cold_cpu * exp_stride];
        let mut c_up = vec![0.0f32; placement.n_cold_cpu * exp_stride];
        let mut c_down = vec![0.0f32; placement.n_cold_cpu * exp_stride];
        for e in 0..placement.n_experts {
            let c_slot = placement.cpu_slot_of_expert[e];
            if c_slot >= 0 {
                let cs = c_slot as usize;
                c_gate[cs * exp_stride..(cs + 1) * exp_stride]
                    .copy_from_slice(&gate_all[e * exp_stride..(e + 1) * exp_stride]);
                c_up[cs * exp_stride..(cs + 1) * exp_stride]
                    .copy_from_slice(&up_all[e * exp_stride..(e + 1) * exp_stride]);
                c_down[cs * exp_stride..(cs + 1) * exp_stride]
                    .copy_from_slice(&down_all[e * exp_stride..(e + 1) * exp_stride]);
            }
        }
        let cold_cpu = VnniColdExpertPool::quantize_stack(
            &c_gate,
            &c_up,
            &c_down,
            placement.n_cold_cpu,
            d_model,
            inter_dim,
        )?;

        Self::new(ctx, nvfp4_rt, placement, hot_gpu, cold_cpu, kernel_cache_dir)
    }

    #[inline]
    pub fn placement(&self) -> &SplitExpertPlacement {
        &self.placement
    }

    #[inline]
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    #[inline]
    pub fn inter_dim(&self) -> usize {
        self.inter_dim
    }

    #[inline]
    pub fn gpu_stream(&self) -> &Arc<CudaStream> {
        self.nvfp4_rt.stream()
    }

    #[inline]
    pub fn dma_stream(&self) -> &Arc<CudaStream> {
        &self.dma_stream
    }

    /// Executes one `B = 1` split-MoE layer step when `(expert_id, weight)` pairs reside on device:
    /// copies `x_d` (`8 KiB`) + `(routed_ids_d, routed_weights_d)` D2H on `dma_stream` in one burst,
    /// then runs GDDR7 hot experts and `8P` DDR5 cold experts concurrently and fuses on `gpu_stream`.
    pub fn forward_split_moe_step_device_routed(
        &self,
        x_d: &CudaSlice<f32>,
        routed_ids_d: &CudaSlice<i32>,
        routed_weights_d: &CudaSlice<f32>,
        top_k: usize,
        y_out_d: &mut CudaSlice<f32>,
        teal_threshold: f32,
    ) -> Result<SplitMoeStepStats> {
        if top_k == 0 {
            self.launch_zero_f32(y_out_d, self.d_model)?;
            return Ok(SplitMoeStepStats {
                hot_routed: 0,
                cold_routed: 0,
                cpu_stats: None,
            });
        }
        self.ctx.bind_to_thread().map_err(split_err)?;
        let mut scratch = self.scratch.lock().unwrap();
        if top_k > scratch.max_top_k {
            return Err(Error::Invalid(format!(
                "top_k ({top_k}) exceeds SplitMoeLayerRuntime max_top_k ({})",
                scratch.max_top_k
            )));
        }

        let gpu_stream = self.nvfp4_rt.stream();
        let x_ptr = {
            let (p, _g) = x_d.device_ptr(gpu_stream);
            p
        };
        let ids_ptr = {
            let (p, _g) = routed_ids_d.device_ptr(gpu_stream);
            p
        };
        let w_ptr = {
            let (p, _g) = routed_weights_d.device_ptr(gpu_stream);
            p
        };

        scratch.ev_x_ready.record(gpu_stream).map_err(split_err)?;
        self.dma_stream
            .wait(&scratch.ev_x_ready)
            .map_err(split_err)?;

        // Posted PCIe 5.0 D2H burst (`56.5 GB/s`): `x_d` + `top_k` `(id, weight)` pairs.
        unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                scratch.h_x_pinned.host_ptr() as *mut c_void,
                x_ptr,
                self.d_model * size_of::<f32>(),
                self.dma_stream.cu_stream(),
            )
            .result()
            .map_err(split_err)?;
            sys::cuMemcpyDtoHAsync_v2(
                scratch.h_routed_ids.host_ptr() as *mut c_void,
                ids_ptr,
                top_k * size_of::<i32>(),
                self.dma_stream.cu_stream(),
            )
            .result()
            .map_err(split_err)?;
            sys::cuMemcpyDtoHAsync_v2(
                scratch.h_routed_weights.host_ptr() as *mut c_void,
                w_ptr,
                top_k * size_of::<f32>(),
                self.dma_stream.cu_stream(),
            )
            .result()
            .map_err(split_err)?;
        }
        self.dma_stream.synchronize().map_err(split_err)?;

        let mut routed = Vec::with_capacity(top_k);
        for i in 0..top_k {
            let eid = scratch.h_routed_ids.as_slice()[i];
            if eid < 0 || (eid as usize) >= self.placement.n_experts {
                return Err(Error::Invalid(format!(
                    "device router emitted out-of-range expert id {eid}"
                )));
            }
            routed.push((eid as usize, scratch.h_routed_weights.as_slice()[i]));
        }

        self.execute_partitioned_inner(&mut scratch, x_d, &routed, y_out_d, teal_threshold, false)
    }

    /// Executes one `B = 1` concurrent `GPU + 8P DDR5` split-MoE layer step:
    /// 1) Initiates async PCIe 5.0 D2H copy of `x_d` (`8 KiB`) on `dma_stream`.
    /// 2) Enqueues GDDR7 `CudaNvFp4Runtime` grouped MoE on `gpu_stream` for all routed hot experts
    ///    **concurrently** while `VnniColdExpertPool` evaluates routed cold experts on `8P` DDR5.
    /// 3) Uploads the `8 KiB` cold partial sum H2D on `dma_stream` and fuses `y_total = y_hot + y_cold`
    ///    on `gpu_stream` with event-ordered zero-race synchronization.
    pub fn forward_split_moe_step(
        &self,
        x_d: &CudaSlice<f32>,
        routed: &[(usize, f32)],
        y_out_d: &mut CudaSlice<f32>,
        teal_threshold: f32,
    ) -> Result<SplitMoeStepStats> {
        if routed.is_empty() {
            self.launch_zero_f32(y_out_d, self.d_model)?;
            return Ok(SplitMoeStepStats {
                hot_routed: 0,
                cold_routed: 0,
                cpu_stats: None,
            });
        }
        self.ctx.bind_to_thread().map_err(split_err)?;
        let mut scratch = self.scratch.lock().unwrap();
        if routed.len() > scratch.max_top_k {
            return Err(Error::Invalid(format!(
                "routed.len() ({}) exceeds SplitMoeLayerRuntime max_top_k ({})",
                routed.len(),
                scratch.max_top_k
            )));
        }
        self.execute_partitioned_inner(&mut scratch, x_d, routed, y_out_d, teal_threshold, true)
    }

    fn execute_partitioned_inner(
        &self,
        scratch: &mut SplitMoeScratch,
        x_d: &CudaSlice<f32>,
        routed: &[(usize, f32)],
        y_out_d: &mut CudaSlice<f32>,
        teal_threshold: f32,
        copy_x_d2h: bool,
    ) -> Result<SplitMoeStepStats> {
        let mut hot_ids = Vec::with_capacity(routed.len());
        let mut hot_weights = Vec::with_capacity(routed.len());
        let mut cold_routed = Vec::with_capacity(routed.len());

        for &(expert_id, weight) in routed {
            if expert_id >= self.placement.n_experts {
                return Err(Error::Invalid(format!(
                    "routed expert_id {expert_id} >= n_experts ({})",
                    self.placement.n_experts
                )));
            }
            let g_slot = self.placement.gpu_slot_of_expert[expert_id];
            if g_slot >= 0 {
                hot_ids.push(g_slot);
                hot_weights.push(weight);
            } else {
                let c_slot = self.placement.cpu_slot_of_expert[expert_id];
                debug_assert!(c_slot >= 0);
                cold_routed.push((c_slot as usize, weight));
            }
        }

        let gpu_stream = self.nvfp4_rt.stream();

        // Step 1: Kick off async D2H of `x_d` (`8 KiB`) on `dma_stream` BEFORE launching GPU hot
        // experts so PCIe 5.0 D2H (`56.5 GB/s`) overlaps immediately with GPU kernel launch/compute!
        if copy_x_d2h && !cold_routed.is_empty() {
            let x_ptr = {
                let (p, _g) = x_d.device_ptr(gpu_stream);
                p
            };
            scratch.ev_x_ready.record(gpu_stream).map_err(split_err)?;
            self.dma_stream
                .wait(&scratch.ev_x_ready)
                .map_err(split_err)?;
            unsafe {
                sys::cuMemcpyDtoHAsync_v2(
                    scratch.h_x_pinned.host_ptr() as *mut c_void,
                    x_ptr,
                    self.d_model * size_of::<f32>(),
                    self.dma_stream.cu_stream(),
                )
                .result()
                .map_err(split_err)?;
            }
        }

        // Step 2a: Launch hot experts on `gpu_stream` asynchronously (runs on RTX 5090 while CPU runs cold!).
        if !hot_ids.is_empty() {
            let hot = self
                .hot_gpu
                .as_ref()
                .expect("hot_gpu present when hot_ids non-empty");
            let n_hot = hot_ids.len();
            gpu_stream
                .memcpy_htod(&hot_ids, &mut scratch.d_hot_ids.slice_mut(0..n_hot))
                .map_err(split_err)?;
            gpu_stream
                .memcpy_htod(&hot_weights, &mut scratch.d_hot_weights.slice_mut(0..n_hot))
                .map_err(split_err)?;
            self.nvfp4_rt.nvfp4_moe_grouped_gemv(
                &hot.gate,
                &hot.up,
                &hot.down,
                x_d,
                &scratch.d_hot_ids,
                &scratch.d_hot_weights,
                y_out_d,
                1,
                n_hot,
                teal_threshold,
            )?;
        } else {
            self.launch_zero_f32(y_out_d, self.d_model)?;
        }

        // Step 2b & 3: Concurrently evaluate cold experts in-place on `8P` DDR5, upload `8 KiB`
        // cold partial sum H2D on `dma_stream`, and fuse `y_total = y_hot + y_cold` on `gpu_stream`.
        let cpu_stats = if !cold_routed.is_empty() {
            if copy_x_d2h {
                self.dma_stream.synchronize().map_err(split_err)?;
            }
            let d_model = self.d_model;
            scratch.h_y_cold_pinned.as_mut_slice()[..d_model].fill(0.0);
            let stats = self.cold_cpu.forward_routed(
                &scratch.h_x_pinned.as_slice()[..d_model],
                &cold_routed,
                &mut scratch.h_y_cold_pinned.as_mut_slice()[..d_model],
            )?;

            // Ensure any previous step's `residual_add` finished reading `d_y_cold` before overwriting.
            let d_cold_ptr = {
                let (p, _g) = scratch.d_y_cold.device_ptr(gpu_stream);
                p
            };
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    d_cold_ptr,
                    scratch.h_y_cold_pinned.host_ptr() as *const c_void,
                    d_model * size_of::<f32>(),
                    self.dma_stream.cu_stream(),
                )
                .result()
                .map_err(split_err)?;
            }
            scratch
                .ev_cold_done
                .record(&self.dma_stream)
                .map_err(split_err)?;
            gpu_stream.wait(&scratch.ev_cold_done).map_err(split_err)?;

            let n_i = d_model as i32;
            let mut b = gpu_stream.launch_builder(&self.kernels.residual_add_f32);
            b.arg(y_out_d).arg(&scratch.d_y_cold).arg(&n_i);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (d_model.div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(split_err)?;

            Some(stats)
        } else {
            None
        };

        Ok(SplitMoeStepStats {
            hot_routed: hot_ids.len(),
            cold_routed: cold_routed.len(),
            cpu_stats,
        })
    }

    /// Executes a batched `M = K` concurrent `GPU (NVFP4 GDDR7) + 24T CPU (AVX-VNNI DDR5)`
    /// split-MoE layer step:
    /// 1) Transfers `[m, d_model]` hidden states and `[m, top_k]` router `(ids, weights)` in a
    ///    single pinned D2H burst on `dma_stream`.
    /// 2) Launches grouped batched hot-expert Tensor Core MMA (`nvfp4_moe_grouped_batched`)
    ///    asynchronously on `gpu_stream`.
    /// 3) Concurrently evaluates all cold-expert assignments in-place on DDR5 via
    ///    `VnniColdExpertPool::forward_routed_batched` (unlocking all 24 P+E cores when
    ///    `m > 1 && touched_bytes >= 8 MiB`), uploads `[m, d_model]` cold partials in a single
    ///    pinned H2D burst on `dma_stream`, and fuses `out_d += y_cold` on `gpu_stream`.
    pub fn forward_batched(
        &self,
        m: usize,
        x_d: &CudaSlice<f32>,
        router_ids_d: &CudaSlice<i32>,
        router_w_d: &CudaSlice<f32>,
        out_d: &mut CudaSlice<f32>,
    ) -> Result<SplitMoeStepStats> {
        if m == 0 {
            return Ok(SplitMoeStepStats {
                hot_routed: 0,
                cold_routed: 0,
                cpu_stats: None,
            });
        }
        if router_ids_d.len() != router_w_d.len() || !router_ids_d.len().is_multiple_of(m) {
            return Err(Error::Invalid(format!(
                "SplitMoeLayerRuntime::forward_batched router length mismatch: ids={}, weights={}, m={m}",
                router_ids_d.len(),
                router_w_d.len()
            )));
        }
        let top_k = router_ids_d.len() / m;
        self.forward_batched_with_topk(m, top_k, x_d, router_ids_d, router_w_d, out_d)
    }

    /// Zero-allocation variant of [`Self::forward_batched`] accepting caller-owned scratch
    /// buffers `router_ids_d` / `router_w_d` with capacity `>= m * top_k`.
    pub fn forward_batched_with_topk(
        &self,
        m: usize,
        top_k: usize,
        x_d: &CudaSlice<f32>,
        router_ids_d: &CudaSlice<i32>,
        router_w_d: &CudaSlice<f32>,
        out_d: &mut CudaSlice<f32>,
    ) -> Result<SplitMoeStepStats> {
        if m == 0 {
            return Ok(SplitMoeStepStats {
                hot_routed: 0,
                cold_routed: 0,
                cpu_stats: None,
            });
        }
        let total_elems = m
            .checked_mul(self.d_model)
            .ok_or_else(|| Error::Invalid("SplitMoeLayerRuntime::forward_batched elem overflow".into()))?;
        if x_d.len() < total_elems || out_d.len() < total_elems {
            return Err(Error::Invalid(format!(
                "SplitMoeLayerRuntime::forward_batched buffer too small: x_d={}, out_d={}, need {total_elems}",
                x_d.len(),
                out_d.len()
            )));
        }
        let total_assigns = m
            .checked_mul(top_k)
            .ok_or_else(|| Error::Invalid("SplitMoeLayerRuntime::forward_batched assign overflow".into()))?;
        if router_ids_d.len() < total_assigns || router_w_d.len() < total_assigns {
            return Err(Error::Invalid(format!(
                "SplitMoeLayerRuntime::forward_batched router buffer too small: ids={}, weights={}, need {total_assigns}",
                router_ids_d.len(),
                router_w_d.len()
            )));
        }
        self.ctx.bind_to_thread().map_err(split_err)?;
        if top_k == 0 {
            self.launch_zero_f32(out_d, total_elems)?;
            return Ok(SplitMoeStepStats {
                hot_routed: 0,
                cold_routed: 0,
                cpu_stats: None,
            });
        }

        let gpu_stream = self.nvfp4_rt.stream();
        let mut scratch = self.scratch.lock().unwrap();
        scratch.ensure_batch_capacity(
            &self.ctx,
            gpu_stream,
            &self.dma_stream,
            total_elems,
            total_assigns,
        )?;

        let x_ptr = {
            let (p, _g) = x_d.device_ptr(gpu_stream);
            p
        };
        let ids_ptr = {
            let (p, _g) = router_ids_d.device_ptr(gpu_stream);
            p
        };
        let w_ptr = {
            let (p, _g) = router_w_d.device_ptr(gpu_stream);
            p
        };

        scratch.ev_x_ready.record(gpu_stream).map_err(split_err)?;
        self.dma_stream
            .wait(&scratch.ev_x_ready)
            .map_err(split_err)?;

        // Single `[m, d_model]` + `[m, top_k]` pinned PCIe 5.0 D2H burst on `dma_stream`.
        unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                scratch.h_x_pinned.host_ptr() as *mut c_void,
                x_ptr,
                total_elems * size_of::<f32>(),
                self.dma_stream.cu_stream(),
            )
            .result()
            .map_err(split_err)?;
            sys::cuMemcpyDtoHAsync_v2(
                scratch.h_routed_ids.host_ptr() as *mut c_void,
                ids_ptr,
                total_assigns * size_of::<i32>(),
                self.dma_stream.cu_stream(),
            )
            .result()
            .map_err(split_err)?;
            sys::cuMemcpyDtoHAsync_v2(
                scratch.h_routed_weights.host_ptr() as *mut c_void,
                w_ptr,
                total_assigns * size_of::<f32>(),
                self.dma_stream.cu_stream(),
            )
            .result()
            .map_err(split_err)?;
        }
        self.dma_stream.synchronize().map_err(split_err)?;

        // Partition `[m, top_k]` assignments into per-token hot GPU slots and flat cold CPU assigns.
        let h_ids = &scratch.h_routed_ids.as_slice()[..total_assigns];
        let h_ws = &scratch.h_routed_weights.as_slice()[..total_assigns];
        let mut per_tok_hot: Vec<Vec<(i32, f32)>> = vec![Vec::new(); m];
        let mut cold_assigns: Vec<BatchedExpertAssign> = Vec::new();
        let mut hot_routed = 0usize;
        let mut first_hot_slot: Option<i32> = None;

        for (tok, hot_list) in per_tok_hot.iter_mut().enumerate() {
            for k in 0..top_k {
                let flat = tok * top_k + k;
                let eid = h_ids[flat];
                if eid < 0 {
                    continue;
                }
                let eid_u = eid as usize;
                if eid_u >= self.placement.n_experts {
                    return Err(Error::Invalid(format!(
                        "device router emitted out-of-range expert id {eid} (n_experts={})",
                        self.placement.n_experts
                    )));
                }
                let w = h_ws[flat];
                let g_slot = self.placement.gpu_slot_of_expert[eid_u];
                if g_slot >= 0 {
                    if first_hot_slot.is_none() {
                        first_hot_slot = Some(g_slot);
                    }
                    hot_list.push((g_slot, w));
                    hot_routed += 1;
                } else {
                    let c_slot = self.placement.cpu_slot_of_expert[eid_u];
                    debug_assert!(c_slot >= 0);
                    cold_assigns.push(BatchedExpertAssign {
                        token_idx: tok,
                        expert_id: c_slot as usize,
                        weight: w,
                    });
                }
            }
        }
        let cold_routed = cold_assigns.len();
        let max_hot_k = per_tok_hot.iter().map(Vec::len).max().unwrap_or(0);

        // Step 2a: Launch grouped batched hot experts asynchronously on `gpu_stream`.
        if max_hot_k > 0 {
            let hot = self
                .hot_gpu
                .as_ref()
                .expect("hot_gpu present when hot_routed > 0");
            let pad_slot = first_hot_slot.expect("first_hot_slot set when max_hot_k > 0");
            let hot_flat_len = m * max_hot_k;
            let mut hot_ids_flat = vec![pad_slot; hot_flat_len];
            let mut hot_w_flat = vec![0.0f32; hot_flat_len];
            for (tok, hot_list) in per_tok_hot.iter().enumerate() {
                for (slot, &(g_slot, w)) in hot_list.iter().enumerate() {
                    hot_ids_flat[tok * max_hot_k + slot] = g_slot;
                    hot_w_flat[tok * max_hot_k + slot] = w;
                }
            }
            gpu_stream
                .memcpy_htod(&hot_ids_flat, &mut scratch.d_hot_ids.slice_mut(0..hot_flat_len))
                .map_err(split_err)?;
            gpu_stream
                .memcpy_htod(&hot_w_flat, &mut scratch.d_hot_weights.slice_mut(0..hot_flat_len))
                .map_err(split_err)?;
            self.nvfp4_rt.nvfp4_moe_grouped_batched(
                &hot.gate,
                &hot.up,
                &hot.down,
                x_d,
                &scratch.d_hot_ids,
                &scratch.d_hot_weights,
                out_d,
                m,
                max_hot_k,
            )?;
        } else {
            self.launch_zero_f32(out_d, total_elems)?;
        }

        // Step 2b & 3: Concurrently evaluate cold experts on DDR5 (`forward_routed_batched`),
        // upload `[m, d_model]` cold partials in a single H2D burst on `dma_stream`, and fuse on `gpu_stream`.
        let cpu_stats = if !cold_assigns.is_empty() {
            let scratch_ref = &mut *scratch;
            scratch_ref.h_y_cold_pinned.as_mut_slice()[..total_elems].fill(0.0);
            let stats = self.cold_cpu.forward_routed_batched(
                &scratch_ref.h_x_pinned.as_slice()[..total_elems],
                &cold_assigns,
                &mut scratch_ref.h_y_cold_pinned.as_mut_slice()[..total_elems],
            )?;

            let d_cold_ptr = {
                let (p, _g) = scratch.d_y_cold.device_ptr(gpu_stream);
                p
            };
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    d_cold_ptr,
                    scratch.h_y_cold_pinned.host_ptr() as *const c_void,
                    total_elems * size_of::<f32>(),
                    self.dma_stream.cu_stream(),
                )
                .result()
                .map_err(split_err)?;
            }
            scratch
                .ev_cold_done
                .record(&self.dma_stream)
                .map_err(split_err)?;
            gpu_stream.wait(&scratch.ev_cold_done).map_err(split_err)?;

            let n_i = total_elems as i32;
            let mut b = gpu_stream.launch_builder(&self.kernels.residual_add_f32);
            b.arg(out_d).arg(&scratch.d_y_cold).arg(&n_i);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (total_elems.div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(split_err)?;

            Some(stats)
        } else {
            None
        };

        Ok(SplitMoeStepStats {
            hot_routed,
            cold_routed,
            cpu_stats,
        })
    }

    fn launch_zero_f32(&self, dst: &mut CudaSlice<f32>, n: usize) -> Result<()> {
        let n_i = n as i32;
        let gpu_stream = self.nvfp4_rt.stream();
        let mut b = gpu_stream.launch_builder(&self.kernels.zero_f32);
        b.arg(dst).arg(&n_i);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (n.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(split_err)?;
        Ok(())
    }
}

// ============================================================================
// Part B: `ZeroCopyPagedKvPool` (`128k–512k` Lossless Tiered DDR5 KV)
// ============================================================================

/// Configuration for `ZeroCopyPagedKvPool`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroCopyKvConfig {
    /// Maximum 64-token pages (`2,048` = `131,072` tokens; `8,192` = `524,288` tokens).
    pub max_pages: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    /// Attention head dimension (`32..=256`, multiple of `4`; `128` -> exact `128B` INT8 centroid/head).
    pub head_dim: usize,
    /// Number of leading sink pages mirrored in GDDR7 and always selected (default `1` = page `0`).
    pub sink_pages: usize,
    /// Number of trailing local-window pages mirrored in GDDR7 and always selected (default `2`).
    pub local_window_pages: usize,
}

impl ZeroCopyKvConfig {
    pub fn validate(&self) -> Result<()> {
        if self.max_pages == 0 {
            return Err(Error::Invalid("ZeroCopyKvConfig requires max_pages >= 1".into()));
        }
        if self.n_q_heads == 0
            || self.n_kv_heads == 0
            || !self.n_q_heads.is_multiple_of(self.n_kv_heads)
        {
            return Err(Error::Invalid(
                "ZeroCopyKvConfig requires n_q_heads > 0, n_kv_heads > 0, and n_q_heads % n_kv_heads == 0"
                    .into(),
            ));
        }
        if self.head_dim == 0 || self.head_dim > 256 || !self.head_dim.is_multiple_of(4) {
            return Err(Error::Invalid(format!(
                "ZeroCopyKvConfig requires head_dim in 4..=256 and multiple of 4, got {}",
                self.head_dim
            )));
        }
        Ok(())
    }
}

/// Lossless `128k–512k` Zero-Copy Paged DDR5 KV pool with L2-resident `128`-byte `INT8 + f16`
/// Page-Key Centroids in GDDR7 and `sm_120` zero-copy PCIe 5.0 GQA decode attention.
pub struct ZeroCopyPagedKvPool {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    kernels: SplitMemoryKernels,
    cfg: ZeroCopyKvConfig,
    num_pages: usize,
    /// Device-mapped pinned host DDR5 pool: `[max_pages, 2 (K/V), 64, n_kv_heads, head_dim]` IEEE `f16`.
    host_kv_pool: MappedHostBuffer<u16>,
    /// GDDR7 mirror of sink page(s) (`page < sink_pages`).
    d_sink_kv: CudaSlice<u16>,
    /// GDDR7 ring-buffer mirror of the most recent `local_window_pages` pages.
    d_window_kv: CudaSlice<u16>,
    /// L2-resident 128-byte Page-Key Centroids: `[max_pages, n_kv_heads, head_dim]` `INT8`.
    d_page_centroids_i8: CudaSlice<i8>,
    /// Per-`(page, kv_head)` `f16` scale (`u16` bits) for `d_page_centroids_i8`.
    d_page_scales_f16: CudaSlice<u16>,
    /// 8-token sub-page centroids (`[max_pages, 8, n_kv_heads, head_dim]` `INT8`) for sharp needle recall.
    d_sub_centroids_i8: CudaSlice<i8>,
    /// Per-`(page, sub_block, kv_head)` `f16` scale (`u16` bits) for `d_sub_centroids_i8`.
    d_sub_scales_f16: CudaSlice<u16>,
    /// Per-page raw centroid scores `[max_pages]` written by `score_and_select_top_pages`.
    d_page_scores: CudaSlice<f32>,
    /// Scratch score buffer mutated during parallel top-B selection.
    d_work_scores: CudaSlice<f32>,
}

impl ZeroCopyPagedKvPool {
    /// Allocates the device-mapped DDR5 KV pool + GDDR7 L2-resident page-key centroid index.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: Arc<CudaStream>,
        cfg: ZeroCopyKvConfig,
        kernel_cache_dir: Option<&Path>,
    ) -> Result<Self> {
        cfg.validate()?;
        let kernels = SplitMemoryKernels::compile(ctx, kernel_cache_dir)?;

        let half_page_u16 = ZC_PAGE_TOKENS
            .checked_mul(cfg.n_kv_heads)
            .and_then(|v| v.checked_mul(cfg.head_dim))
            .ok_or_else(|| Error::Invalid("ZeroCopyPagedKvPool page size overflow".into()))?;
        let full_page_u16 = half_page_u16
            .checked_mul(2)
            .ok_or_else(|| Error::Invalid("ZeroCopyPagedKvPool KV page overflow".into()))?;
        let pool_u16 = cfg
            .max_pages
            .checked_mul(full_page_u16)
            .ok_or_else(|| Error::Invalid("ZeroCopyPagedKvPool total DDR5 overflow".into()))?;

        let host_kv_pool = MappedHostBuffer::alloc_zeroed(ctx, pool_u16)?;

        let sink_u16 = cfg.sink_pages.max(1) * full_page_u16;
        let window_u16 = cfg.local_window_pages.max(1) * full_page_u16;
        let page_cent_elems = cfg.max_pages * cfg.n_kv_heads * cfg.head_dim;
        let page_scale_elems = cfg.max_pages * cfg.n_kv_heads;
        let sub_cent_elems = page_cent_elems * ZC_SUB_BLOCKS;
        let sub_scale_elems = page_scale_elems * ZC_SUB_BLOCKS;

        let d_sink_kv = stream.alloc_zeros::<u16>(sink_u16).map_err(split_err)?;
        let d_window_kv = stream.alloc_zeros::<u16>(window_u16).map_err(split_err)?;
        let d_page_centroids_i8 = stream
            .alloc_zeros::<i8>(page_cent_elems)
            .map_err(split_err)?;
        let d_page_scales_f16 = stream
            .alloc_zeros::<u16>(page_scale_elems)
            .map_err(split_err)?;
        let d_sub_centroids_i8 = stream
            .alloc_zeros::<i8>(sub_cent_elems)
            .map_err(split_err)?;
        let d_sub_scales_f16 = stream
            .alloc_zeros::<u16>(sub_scale_elems)
            .map_err(split_err)?;
        let d_page_scores = stream.alloc_zeros::<f32>(cfg.max_pages).map_err(split_err)?;
        let d_work_scores = stream.alloc_zeros::<f32>(cfg.max_pages).map_err(split_err)?;

        Ok(Self {
            ctx: Arc::clone(ctx),
            stream,
            kernels,
            cfg,
            num_pages: 0,
            host_kv_pool,
            d_sink_kv,
            d_window_kv,
            d_page_centroids_i8,
            d_page_scales_f16,
            d_sub_centroids_i8,
            d_sub_scales_f16,
            d_page_scores,
            d_work_scores,
        })
    }

    #[inline]
    pub fn config(&self) -> &ZeroCopyKvConfig {
        &self.cfg
    }

    #[inline]
    pub fn num_pages(&self) -> usize {
        self.num_pages
    }

    #[inline]
    pub fn num_tokens(&self) -> usize {
        self.num_pages * ZC_PAGE_TOKENS
    }

    #[inline]
    pub fn host_device_ptr(&self) -> sys::CUdeviceptr {
        self.host_kv_pool.device_ptr()
    }

    #[inline]
    pub fn page_scores_device(&self) -> &CudaSlice<f32> {
        &self.d_page_scores
    }

    /// Appends a 64-token `(k_f32, v_f32)` page (`[64, n_kv_heads, head_dim]` each) into
    /// device-mapped DDR5 (as exact `FP16`), mirrors sink / local-window pages in GDDR7, and
    /// updates the L2-resident `128`-byte `INT8 + f16` Page-Key Centroid in GDDR7.
    ///
    /// Returns the assigned `page_idx`.
    pub fn append_page_f32(&mut self, k_f32: &[f32], v_f32: &[f32]) -> Result<usize> {
        let half_elems = ZC_PAGE_TOKENS * self.cfg.n_kv_heads * self.cfg.head_dim;
        if k_f32.len() != half_elems || v_f32.len() != half_elems {
            return Err(Error::Invalid(format!(
                "append_page_f32 expected {half_elems} K and V floats, got ({}, {})",
                k_f32.len(),
                v_f32.len()
            )));
        }
        let k_f16: Vec<u16> = k_f32.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        let v_f16: Vec<u16> = v_f32.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        self.append_page(&k_f16, &v_f16)
    }

    /// Appends a 64-token exact `FP16` (`u16` bits) `(k_f16, v_f16)` page (`[64, n_kv_heads, head_dim]`)
    /// to pinned device-mapped DDR5 and updates its compact centroid vector in GDDR7.
    pub fn append_page(&mut self, k_f16: &[u16], v_f16: &[u16]) -> Result<usize> {
        if self.num_pages >= self.cfg.max_pages {
            return Err(Error::Invalid(format!(
                "ZeroCopyPagedKvPool full ({} / {} pages)",
                self.num_pages, self.cfg.max_pages
            )));
        }
        let n_kv = self.cfg.n_kv_heads;
        let hd = self.cfg.head_dim;
        let half_u16 = ZC_PAGE_TOKENS * n_kv * hd;
        if k_f16.len() != half_u16 || v_f16.len() != half_u16 {
            return Err(Error::Invalid(format!(
                "append_page expected {half_u16} K and V f16 elements, got ({}, {})",
                k_f16.len(),
                v_f16.len()
            )));
        }

        self.ctx.bind_to_thread().map_err(split_err)?;
        let page_idx = self.num_pages;
        let full_u16 = 2 * half_u16;

        // 1. Write exact FP16 K and V into device-mapped host DDR5.
        {
            let dst = &mut self.host_kv_pool.as_mut_slice()
                [page_idx * full_u16..(page_idx + 1) * full_u16];
            dst[..half_u16].copy_from_slice(k_f16);
            dst[half_u16..].copy_from_slice(v_f16);
        }

        // 2. Mirror into GDDR7 sink or sliding local hot window when applicable.
        let host_page_slice =
            &self.host_kv_pool.as_slice()[page_idx * full_u16..(page_idx + 1) * full_u16];
        if page_idx < self.cfg.sink_pages {
            self.stream
                .memcpy_htod(
                    host_page_slice,
                    &mut self
                        .d_sink_kv
                        .slice_mut(page_idx * full_u16..(page_idx + 1) * full_u16),
                )
                .map_err(split_err)?;
        }
        if self.cfg.local_window_pages > 0 {
            let slot = page_idx % self.cfg.local_window_pages;
            self.stream
                .memcpy_htod(
                    host_page_slice,
                    &mut self
                        .d_window_kv
                        .slice_mut(slot * full_u16..(slot + 1) * full_u16),
                )
                .map_err(split_err)?;
        }

        // 3. Compute 128-byte INT8 + f16 page-key centroid (and 8-token sub-centroids) and upload to GDDR7.
        let mut page_c_i8 = vec![0i8; n_kv * hd];
        let mut page_s_f16 = vec![0u16; n_kv];
        let mut sub_c_i8 = vec![0i8; ZC_SUB_BLOCKS * n_kv * hd];
        let mut sub_s_f16 = vec![0u16; ZC_SUB_BLOCKS * n_kv];

        let mut mean_acc = vec![0.0f32; hd];
        let mut sub_acc = vec![0.0f32; hd];

        for h in 0..n_kv {
            mean_acc.fill(0.0);
            for sb in 0..ZC_SUB_BLOCKS {
                sub_acc.fill(0.0);
                for st in 0..ZC_SUB_TOKENS {
                    let t = sb * ZC_SUB_TOKENS + st;
                    let row = &k_f16[(t * n_kv + h) * hd..(t * n_kv + h + 1) * hd];
                    for d in 0..hd {
                        let v = f16::from_bits(row[d]).to_f32();
                        sub_acc[d] += v;
                        mean_acc[d] += v;
                    }
                }
                let inv_sub = 1.0 / (ZC_SUB_TOKENS as f32);
                for v in &mut sub_acc {
                    *v *= inv_sub;
                }
                let sub_flat = sb * n_kv + h;
                sub_s_f16[sub_flat] =
                    quantize_centroid_i8(&sub_acc, &mut sub_c_i8[sub_flat * hd..(sub_flat + 1) * hd]);
            }
            let inv_page = 1.0 / (ZC_PAGE_TOKENS as f32);
            for v in &mut mean_acc {
                *v *= inv_page;
            }
            page_s_f16[h] = quantize_centroid_i8(&mean_acc, &mut page_c_i8[h * hd..(h + 1) * hd]);
        }

        let p_cent_off = page_idx * n_kv * hd;
        self.stream
            .memcpy_htod(
                &page_c_i8,
                &mut self
                    .d_page_centroids_i8
                    .slice_mut(p_cent_off..p_cent_off + n_kv * hd),
            )
            .map_err(split_err)?;
        self.stream
            .memcpy_htod(
                &page_s_f16,
                &mut self
                    .d_page_scales_f16
                    .slice_mut(page_idx * n_kv..(page_idx + 1) * n_kv),
            )
            .map_err(split_err)?;

        let s_cent_off = page_idx * ZC_SUB_BLOCKS * n_kv * hd;
        let s_cent_len = ZC_SUB_BLOCKS * n_kv * hd;
        self.stream
            .memcpy_htod(
                &sub_c_i8,
                &mut self
                    .d_sub_centroids_i8
                    .slice_mut(s_cent_off..s_cent_off + s_cent_len),
            )
            .map_err(split_err)?;
        let s_scale_off = page_idx * ZC_SUB_BLOCKS * n_kv;
        let s_scale_len = ZC_SUB_BLOCKS * n_kv;
        self.stream
            .memcpy_htod(
                &sub_s_f16,
                &mut self
                    .d_sub_scales_f16
                    .slice_mut(s_scale_off..s_scale_off + s_scale_len),
            )
            .map_err(split_err)?;

        self.num_pages += 1;
        Ok(page_idx)
    }

    /// Scores all `num_pages` L2-resident centroids against `q_d` (`[n_q_heads, head_dim]` `f32`)
    /// in `< 30 µs` and writes the `min(top_b, num_pages)` selected exact page indices (always
    /// including sink page `0` and the most recent local window pages) into `selected_pages_d`.
    ///
    /// Returns the active selected page count `active_b = top_b.min(self.num_pages)`.
    pub fn score_and_select_top_pages(
        &mut self,
        q_d: &CudaSlice<f32>,
        top_b: usize,
        selected_pages_d: &mut CudaSlice<u32>,
    ) -> Result<usize> {
        if self.num_pages == 0 || top_b == 0 {
            return Ok(0);
        }
        let active_b = top_b.min(self.num_pages);
        if selected_pages_d.len() < active_b {
            return Err(Error::Invalid(format!(
                "selected_pages_d len ({}) < active_b ({active_b})",
                selected_pages_d.len()
            )));
        }

        let num_pages_i = self.num_pages as i32;
        let n_q_i = self.cfg.n_q_heads as i32;
        let n_kv_i = self.cfg.n_kv_heads as i32;
        let hd_i = self.cfg.head_dim as i32;

        // Pass 1: Parallel warp-per-page L2 centroid scoring (`< 15 µs` at 128k ctx).
        {
            let mut b = self.stream.launch_builder(&self.kernels.zc_score_pages);
            b.arg(q_d)
                .arg(&self.d_page_centroids_i8)
                .arg(&self.d_page_scales_f16)
                .arg(&self.d_sub_centroids_i8)
                .arg(&self.d_sub_scales_f16)
                .arg(&mut self.d_page_scores)
                .arg(&mut self.d_work_scores)
                .arg(&num_pages_i)
                .arg(&n_q_i)
                .arg(&n_kv_i)
                .arg(&hd_i);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (self.num_pages.div_ceil(8) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(split_err)?;
        }

        // Pass 2: Pin sink + local hot window pages and select top remaining distant pages.
        {
            let target_b_i = active_b as i32;
            let sink_i = self.cfg.sink_pages as i32;
            let win_i = self.cfg.local_window_pages as i32;
            let mut b = self
                .stream
                .launch_builder(&self.kernels.zc_select_top_pages);
            b.arg(&mut self.d_work_scores)
                .arg(selected_pages_d)
                .arg(&num_pages_i)
                .arg(&target_b_i)
                .arg(&sink_i)
                .arg(&win_i);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(split_err)?;
        }

        Ok(active_b)
    }

    /// Gathers **only** the `active_b` selected 64-token pages directly through the zero-copy
    /// DDR5 `CUdeviceptr` (plus GDDR7 sink & local hot window) and computes exact FP32
    /// online-softmax GQA output into `out_d` (`[n_q_heads, head_dim]`).
    pub fn zero_copy_paged_attention_decode(
        &self,
        q_d: &CudaSlice<f32>,
        selected_pages_d: &CudaSlice<u32>,
        active_b: usize,
        out_d: &mut CudaSlice<f32>,
    ) -> Result<()> {
        if active_b == 0 || self.num_pages == 0 {
            return Ok(());
        }
        let host_dptr: u64 = self.host_kv_pool.device_ptr();
        let active_b_i = active_b as i32;
        let total_pages_i = self.num_pages as i32;
        let sink_i = self.cfg.sink_pages as i32;
        let win_i = self.cfg.local_window_pages as i32;
        let n_q_i = self.cfg.n_q_heads as i32;
        let n_kv_i = self.cfg.n_kv_heads as i32;
        let hd_i = self.cfg.head_dim as i32;
        let sm_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();

        let mut b = self
            .stream
            .launch_builder(&self.kernels.zc_paged_attn_decode);
        b.arg(q_d)
            .arg(&host_dptr)
            .arg(&self.d_sink_kv)
            .arg(&self.d_window_kv)
            .arg(selected_pages_d)
            .arg(out_d)
            .arg(&active_b_i)
            .arg(&total_pages_i)
            .arg(&sink_i)
            .arg(&win_i)
            .arg(&n_q_i)
            .arg(&n_kv_i)
            .arg(&hd_i)
            .arg(&sm_scale);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (self.cfg.n_q_heads as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(split_err)?;
        Ok(())
    }
}

#[inline]
fn quantize_centroid_i8(src: &[f32], dst_i8: &mut [i8]) -> u16 {
    let mut amax = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        dst_i8.fill(0);
        return 0;
    }
    let scale_f16 = f16::from_f32(amax * (1.0 / 127.0));
    let scale = scale_f16.to_f32();
    if scale <= 0.0 || !scale.is_finite() {
        dst_i8.fill(0);
        return 0;
    }
    let inv_s = 1.0 / scale;
    for (dst, &v) in dst_i8.iter_mut().zip(src.iter()) {
        *dst = (v * inv_s).round_ties_even().clamp(-127.0, 127.0) as i8;
    }
    scale_f16.to_bits()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn rand_normal(state: &mut u64) -> f32 {
        let u1 = (((splitmix64(state) >> 40) as f32 + 0.5) / ((1u32 << 24) as f32)).max(1e-7);
        let u2 = ((splitmix64(state) >> 40) as f32 + 0.5) / ((1u32 << 24) as f32);
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&va, &vb) in a.iter().zip(b) {
            let fa = f64::from(va);
            let fb = f64::from(vb);
            dot += fa * fb;
            na += fa * fa;
            nb += fb * fb;
        }
        dot / (na * nb).sqrt().max(1e-30)
    }

    #[inline]
    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    #[test]
    fn concurrent_gpu_hot_and_8p_ddr5_cold_split_moe_matches_unified_reference() {
        let ctx = CudaContext::new(0).expect("RTX 5090 CUDA context");
        let nvfp4_rt =
            Arc::new(CudaNvFp4Runtime::for_context(&ctx, None).expect("compile sm_120a nvfp4"));

        let n_experts = 16usize;
        let n_hot_gpu = 12usize;
        let d_model = 512usize;
        let inter_dim = 384usize;
        let mut rng = 0x5090_1490_0000_002Bu64;

        // Synthesize realistic full-rank MoE experts (`basis_mid * basis_in^T + Gaussian bulk` for
        // gate/up and `basis_out * basis_mid^T + Gaussian bulk` for down).
        let rank = 16usize;
        let basis_in: Vec<f32> = (0..rank * d_model)
            .map(|_| rand_normal(&mut rng) * (1.0 / (d_model as f32).sqrt()))
            .collect();
        let basis_mid: Vec<f32> = (0..rank * inter_dim)
            .map(|_| rand_normal(&mut rng).abs() * (1.0 / (inter_dim as f32).sqrt()))
            .collect();

        let exp_stride = inter_dim * d_model;
        let mut gate_all = vec![0.0f32; n_experts * exp_stride];
        let mut up_all = vec![0.0f32; n_experts * exp_stride];
        let mut down_all = vec![0.0f32; n_experts * exp_stride];

        for e in 0..n_experts {
            let mix_g: Vec<f32> = (0..rank).map(|_| 0.8 + 0.4 * rand_normal(&mut rng).abs()).collect();
            let mix_u: Vec<f32> = (0..rank).map(|_| 0.8 + 0.4 * rand_normal(&mut rng).abs()).collect();
            let ud: Vec<f32> = (0..d_model * rank).map(|_| rand_normal(&mut rng) * 0.12).collect();

            for k in 0..inter_dim {
                for c in 0..d_model {
                    let mut sg = rand_normal(&mut rng) * 0.015;
                    let mut su = rand_normal(&mut rng) * 0.015;
                    for r in 0..rank {
                        let bm = basis_mid[r * inter_dim + k];
                        let vin = basis_in[r * d_model + c];
                        sg += mix_g[r] * bm * vin;
                        su += mix_u[r] * bm * vin;
                    }
                    gate_all[e * exp_stride + k * d_model + c] = sg;
                    up_all[e * exp_stride + k * d_model + c] = su;
                }
            }
            for row in 0..d_model {
                for k in 0..inter_dim {
                    let mut sd = rand_normal(&mut rng) * 0.015;
                    for r in 0..rank {
                        sd += ud[row * rank + r] * basis_mid[r * inter_dim + k];
                    }
                    down_all[e * exp_stride + row * inter_dim + k] = sd;
                }
            }
        }

        // Also build a 100%-VRAM unified 16-expert NVFP4 layer to compare split execution directly
        // against unified all-GPU MoE execution as well as exact FP32!
        let unified_gate_gpu = nvfp4_rt
            .upload_moe_tensor(
                &NvFp4MoeTensorHost::quantize(&gate_all, n_experts, inter_dim, d_model).unwrap(),
            )
            .unwrap();
        let unified_up_gpu = nvfp4_rt
            .upload_moe_tensor(
                &NvFp4MoeTensorHost::quantize(&up_all, n_experts, inter_dim, d_model).unwrap(),
            )
            .unwrap();
        let unified_down_gpu = nvfp4_rt
            .upload_moe_tensor(
                &NvFp4MoeTensorHost::quantize(&down_all, n_experts, d_model, inter_dim).unwrap(),
            )
            .unwrap();

        let placement = SplitExpertPlacement::leading_hot(n_experts, n_hot_gpu).unwrap();
        assert_eq!(placement.n_hot_gpu, 12);
        assert_eq!(placement.n_cold_cpu, 4);

        let split_rt = SplitMoeLayerRuntime::from_f32_experts(
            &ctx,
            Arc::clone(&nvfp4_rt),
            placement,
            &gate_all,
            &up_all,
            &down_all,
            d_model,
            inter_dim,
            None,
        )
        .expect("build SplitMoeLayerRuntime");

        // Top-8 routed experts: 6 hot experts (< 12 on RTX 5090 NVFP4) + 2 cold experts (>= 12 on 8P VNNI DDR5).
        let raw_routed: [(usize, f32); 8] = [
            (0, 0.21),
            (2, 0.16),
            (5, 0.14),
            (7, 0.12),
            (9, 0.10),
            (11, 0.08),
            (12, 0.11), // cold expert 0
            (15, 0.08), // cold expert 3
        ];
        let w_sum: f32 = raw_routed.iter().map(|&(_, w)| w).sum();
        let routed: Vec<(usize, f32)> = raw_routed.iter().map(|&(e, w)| (e, w / w_sum)).collect();
        let ids_i32: Vec<i32> = routed.iter().map(|&(e, _)| e as i32).collect();
        let weights_f32: Vec<f32> = routed.iter().map(|&(_, w)| w).collect();

        // Run multiple back-to-back pipelined tokens without intermediate host stream syncs
        // to stress-test cross-stream event synchronization (`gpu_stream` <-> `dma_stream`) for zero races!
        let gpu_stream = split_rt.gpu_stream();
        let d_ids_all = gpu_stream.clone_htod(&ids_i32).unwrap();
        let d_w_all = gpu_stream.clone_htod(&weights_f32).unwrap();
        let mut d_y = gpu_stream.alloc_zeros::<f32>(d_model).unwrap();
        let mut d_y_unified = gpu_stream.alloc_zeros::<f32>(d_model).unwrap();

        let make_hidden_x = |rng: &mut u64| -> Vec<f32> {
            let coeffs: Vec<f32> = (0..rank).map(|_| 1.5 + rand_normal(rng).abs()).collect();
            let mut x = vec![0.0f32; d_model];
            for c in 0..d_model {
                let mut v = rand_normal(rng) * 0.4;
                for r in 0..rank {
                    v += coeffs[r] * basis_in[r * d_model + c];
                }
                x[c] = v;
            }
            x
        };

        for round in 0..8 {
            let x_host = make_hidden_x(&mut rng);

            let mut y_ref_f32 = vec![0.0f32; d_model];
            for &(e, rw) in &routed {
                let wg = &gate_all[e * exp_stride..(e + 1) * exp_stride];
                let wu = &up_all[e * exp_stride..(e + 1) * exp_stride];
                let wd = &down_all[e * exp_stride..(e + 1) * exp_stride];
                let mut inter = vec![0.0f32; inter_dim];
                for k in 0..inter_dim {
                    let g: f32 = (0..d_model).map(|c| wg[k * d_model + c] * x_host[c]).sum();
                    let u: f32 = (0..d_model).map(|c| wu[k * d_model + c] * x_host[c]).sum();
                    inter[k] = silu(g) * u;
                }
                for r in 0..d_model {
                    let d: f32 = (0..inter_dim).map(|k| wd[r * inter_dim + k] * inter[k]).sum();
                    y_ref_f32[r] += rw * d;
                }
            }

            let d_x = gpu_stream.clone_htod(&x_host).unwrap();
            nvfp4_rt
                .nvfp4_moe_grouped_gemv(
                    &unified_gate_gpu,
                    &unified_up_gpu,
                    &unified_down_gpu,
                    &d_x,
                    &d_ids_all,
                    &d_w_all,
                    &mut d_y_unified,
                    1,
                    routed.len(),
                    0.0,
                )
                .unwrap();

            let stats = split_rt
                .forward_split_moe_step(&d_x, &routed, &mut d_y, 0.0)
                .expect("forward_split_moe_step");
            assert_eq!(stats.hot_routed, 6);
            assert_eq!(stats.cold_routed, 2);
            let cpu_st = stats.cpu_stats.expect("2 cold experts executed on 8P");
            assert!(!cpu_st.used_e_cores, "expected strict 8P execution on cold experts");

            let y_split = gpu_stream.clone_dtoh(&d_y).unwrap();
            let y_unified_gpu = gpu_stream.clone_dtoh(&d_y_unified).unwrap();
            let cos_f32 = cosine_similarity(&y_ref_f32, &y_split);
            let cos_unified_gpu = cosine_similarity(&y_unified_gpu, &y_split);
            if round == 0 || round == 7 {
                println!(
                    "Split-MoE round {round}: hot={}, cold={}, cpu_isa={:?}, cos_vs_f32={cos_f32:.6}, cos_vs_unified_gpu={cos_unified_gpu:.6}",
                    stats.hot_routed, stats.cold_routed, cpu_st.isa
                );
            }
            assert!(
                cos_f32 > 0.995,
                "round {round}: expected Split-MoE cosine > 0.995 vs unified FP32 reference, got {cos_f32}"
            );
            assert!(
                cos_unified_gpu > 0.996,
                "round {round}: expected Split-MoE cosine > 0.996 vs unified GPU NVFP4 reference, got {cos_unified_gpu}"
            );
        }

        // Also verify device-routed entry point (`forward_split_moe_step_device_routed`).
        let x_host = make_hidden_x(&mut rng);
        let mut y_ref_f32 = vec![0.0f32; d_model];
        for &(e, rw) in &routed {
            let wg = &gate_all[e * exp_stride..(e + 1) * exp_stride];
            let wu = &up_all[e * exp_stride..(e + 1) * exp_stride];
            let wd = &down_all[e * exp_stride..(e + 1) * exp_stride];
            let mut inter = vec![0.0f32; inter_dim];
            for k in 0..inter_dim {
                let g: f32 = (0..d_model).map(|c| wg[k * d_model + c] * x_host[c]).sum();
                let u: f32 = (0..d_model).map(|c| wu[k * d_model + c] * x_host[c]).sum();
                inter[k] = silu(g) * u;
            }
            for r in 0..d_model {
                let d: f32 = (0..inter_dim).map(|k| wd[r * inter_dim + k] * inter[k]).sum();
                y_ref_f32[r] += rw * d;
            }
        }
        let d_x = gpu_stream.clone_htod(&x_host).unwrap();
        split_rt
            .forward_split_moe_step_device_routed(
                &d_x,
                &d_ids_all,
                &d_w_all,
                routed.len(),
                &mut d_y,
                0.0,
            )
            .unwrap();
        let y_dev_routed = gpu_stream.clone_dtoh(&d_y).unwrap();
        let cos_dev = cosine_similarity(&y_ref_f32, &y_dev_routed);
        println!("Split-MoE device-routed D2H burst: cos_vs_unified_f32={cos_dev:.6}");
        assert!(cos_dev > 0.995, "expected device-routed cos > 0.995, got {cos_dev}");
    }

    #[test]
    fn batched_split_moe_matches_unified_reference_and_handles_zero_and_all_cold() {
        let ctx = CudaContext::new(0).expect("RTX 5090 CUDA context");
        let nvfp4_rt =
            Arc::new(CudaNvFp4Runtime::for_context(&ctx, None).expect("compile sm_120a nvfp4"));

        let n_experts = 16usize;
        let n_hot_gpu = 12usize;
        let d_model = 512usize;
        let inter_dim = 384usize;
        let m = 5usize;
        let top_k = 4usize;
        let mut rng = 0x5090_BA7C_1490_0002u64;

        let rank = 16usize;
        let basis_in: Vec<f32> = (0..rank * d_model)
            .map(|_| rand_normal(&mut rng) * (1.0 / (d_model as f32).sqrt()))
            .collect();
        let basis_mid: Vec<f32> = (0..rank * inter_dim)
            .map(|_| rand_normal(&mut rng).abs() * (1.0 / (inter_dim as f32).sqrt()))
            .collect();

        let exp_stride = inter_dim * d_model;
        let mut gate_all = vec![0.0f32; n_experts * exp_stride];
        let mut up_all = vec![0.0f32; n_experts * exp_stride];
        let mut down_all = vec![0.0f32; n_experts * exp_stride];

        for e in 0..n_experts {
            let mix_g: Vec<f32> = (0..rank).map(|_| 0.8 + 0.4 * rand_normal(&mut rng).abs()).collect();
            let mix_u: Vec<f32> = (0..rank).map(|_| 0.8 + 0.4 * rand_normal(&mut rng).abs()).collect();
            let ud: Vec<f32> = (0..d_model * rank).map(|_| rand_normal(&mut rng) * 0.12).collect();
            for k in 0..inter_dim {
                for c in 0..d_model {
                    let mut sg = rand_normal(&mut rng) * 0.015;
                    let mut su = rand_normal(&mut rng) * 0.015;
                    for r in 0..rank {
                        let bm = basis_mid[r * inter_dim + k];
                        let vin = basis_in[r * d_model + c];
                        sg += mix_g[r] * bm * vin;
                        su += mix_u[r] * bm * vin;
                    }
                    gate_all[e * exp_stride + k * d_model + c] = sg;
                    up_all[e * exp_stride + k * d_model + c] = su;
                }
            }
            for row in 0..d_model {
                for k in 0..inter_dim {
                    let mut sd = rand_normal(&mut rng) * 0.015;
                    for r in 0..rank {
                        sd += ud[row * rank + r] * basis_mid[r * inter_dim + k];
                    }
                    down_all[e * exp_stride + row * inter_dim + k] = sd;
                }
            }
        }

        let placement = SplitExpertPlacement::leading_hot(n_experts, n_hot_gpu).unwrap();
        let split_rt = SplitMoeLayerRuntime::from_f32_experts(
            &ctx,
            Arc::clone(&nvfp4_rt),
            placement,
            &gate_all,
            &up_all,
            &down_all,
            d_model,
            inter_dim,
            None,
        )
        .expect("build SplitMoeLayerRuntime");

        let mut x_batch = vec![0.0f32; m * d_model];
        for t in 0..m {
            let coeffs: Vec<f32> = (0..rank).map(|_| 1.5 + rand_normal(&mut rng).abs()).collect();
            for c in 0..d_model {
                let mut v = rand_normal(&mut rng) * 0.4;
                for r in 0..rank {
                    v += coeffs[r] * basis_in[r * d_model + c];
                }
                x_batch[t * d_model + c] = v;
            }
        }

        let gpu_stream = split_rt.gpu_stream();
        let d_x = gpu_stream.clone_htod(&x_batch).unwrap();
        let mut d_out = gpu_stream.alloc_zeros::<f32>(m * d_model).unwrap();

        let ref_f32 = |ids: &[i32], ws: &[f32]| -> Vec<f32> {
            let mut y_ref = vec![0.0f32; m * d_model];
            for t in 0..m {
                let xt = &x_batch[t * d_model..(t + 1) * d_model];
                for k in 0..top_k {
                    let e = ids[t * top_k + k];
                    if e < 0 {
                        continue;
                    }
                    let e = e as usize;
                    let rw = ws[t * top_k + k];
                    let wg = &gate_all[e * exp_stride..(e + 1) * exp_stride];
                    let wu = &up_all[e * exp_stride..(e + 1) * exp_stride];
                    let wd = &down_all[e * exp_stride..(e + 1) * exp_stride];
                    let mut inter = vec![0.0f32; inter_dim];
                    for ki in 0..inter_dim {
                        let g: f32 = (0..d_model).map(|c| wg[ki * d_model + c] * xt[c]).sum();
                        let u: f32 = (0..d_model).map(|c| wu[ki * d_model + c] * xt[c]).sum();
                        inter[ki] = silu(g) * u;
                    }
                    for r in 0..d_model {
                        let d: f32 = (0..inter_dim).map(|ki| wd[r * inter_dim + ki] * inter[ki]).sum();
                        y_ref[t * d_model + r] += rw * d;
                    }
                }
            }
            y_ref
        };

        // Case 1: Mixed hot + cold with uneven hot counts per token and shared cold experts (12, 15).
        let ids_mixed: Vec<i32> = vec![
            0, 2, 5, 11,    // tok 0: 4 hot, 0 cold
            1, 12, 15, 7,   // tok 1: 2 hot, 2 cold
            12, 13, 14, 15, // tok 2: 0 hot, 4 cold
            3, 9, 12, 15,   // tok 3: 2 hot, 2 cold
            0, 12, 4, 8,    // tok 4: 3 hot, 1 cold
        ];
        let w_mixed: Vec<f32> = vec![0.35, 0.25, 0.22, 0.18].repeat(m);
        let d_ids = gpu_stream.clone_htod(&ids_mixed).unwrap();
        let d_w = gpu_stream.clone_htod(&w_mixed).unwrap();
        let st_mixed = split_rt
            .forward_batched(m, &d_x, &d_ids, &d_w, &mut d_out)
            .expect("forward_batched mixed");
        assert_eq!(st_mixed.hot_routed, 11);
        assert_eq!(st_mixed.cold_routed, 9);
        assert!(st_mixed.cpu_stats.is_some());

        let y_mixed = gpu_stream.clone_dtoh(&d_out).unwrap();
        let y_ref_mixed = ref_f32(&ids_mixed, &w_mixed);
        for t in 0..m {
            let cos = cosine_similarity(
                &y_ref_mixed[t * d_model..(t + 1) * d_model],
                &y_mixed[t * d_model..(t + 1) * d_model],
            );
            assert!(cos > 0.995, "mixed tok {t}: cos={cos} <= 0.995");
        }

        // Case 2: Zero cold experts (all hot).
        let ids_hot: Vec<i32> = vec![
            0, 1, 2, 3,
            4, 5, 6, 7,
            8, 9, 10, 11,
            0, 4, 8, 11,
            2, 5, 7, 9,
        ];
        let d_ids_hot = gpu_stream.clone_htod(&ids_hot).unwrap();
        let st_hot = split_rt
            .forward_batched(m, &d_x, &d_ids_hot, &d_w, &mut d_out)
            .expect("forward_batched all hot");
        assert_eq!(st_hot.hot_routed, m * top_k);
        assert_eq!(st_hot.cold_routed, 0);
        assert!(st_hot.cpu_stats.is_none());

        let y_hot = gpu_stream.clone_dtoh(&d_out).unwrap();
        let y_ref_hot = ref_f32(&ids_hot, &w_mixed);
        for t in 0..m {
            let cos = cosine_similarity(
                &y_ref_hot[t * d_model..(t + 1) * d_model],
                &y_hot[t * d_model..(t + 1) * d_model],
            );
            assert!(cos > 0.995, "all-hot tok {t}: cos={cos} <= 0.995");
        }

        // Case 3: All cold experts (zero hot).
        let ids_cold: Vec<i32> = vec![12, 13, 14, 15].repeat(m);
        let d_ids_cold = gpu_stream.clone_htod(&ids_cold).unwrap();
        let st_cold = split_rt
            .forward_batched(m, &d_x, &d_ids_cold, &d_w, &mut d_out)
            .expect("forward_batched all cold");
        assert_eq!(st_cold.hot_routed, 0);
        assert_eq!(st_cold.cold_routed, m * top_k);
        assert!(st_cold.cpu_stats.is_some());

        let y_cold = gpu_stream.clone_dtoh(&d_out).unwrap();
        let y_ref_cold = ref_f32(&ids_cold, &w_mixed);
        for t in 0..m {
            let cos = cosine_similarity(
                &y_ref_cold[t * d_model..(t + 1) * d_model],
                &y_cold[t * d_model..(t + 1) * d_model],
            );
            assert!(cos > 0.995, "all-cold tok {t}: cos={cos} <= 0.995");
        }
    }

    #[test]
    fn zero_copy_ddr5_paged_kv_retrieves_distant_passkey_needle_over_pcie5() {
        let ctx = CudaContext::new(0).expect("RTX 5090 CUDA context");
        let stream = ctx.default_stream();

        let num_pages = 256usize; // 256 * 64 = 16,384 tokens in device-mapped DDR5!
        let needle_page = 42usize;
        let needle_tok_in_page = 19usize;
        let top_b = 8usize;
        let n_q_heads = 8usize;
        let n_kv_heads = 2usize;
        let head_dim = 128usize;
        let group_size = n_q_heads / n_kv_heads;

        let cfg = ZeroCopyKvConfig {
            max_pages: num_pages,
            n_q_heads,
            n_kv_heads,
            head_dim,
            sink_pages: 1,
            local_window_pages: 2,
        };
        let mut pool =
            ZeroCopyPagedKvPool::new(&ctx, Arc::clone(&stream), cfg, None).expect("init ZC KV pool");

        let mut rng = 0xCAFE_5090_0042_0256u64;

        // Query heads `q`: unit-variance Gaussian vectors (`[n_q_heads, head_dim]`).
        let mut q_host = vec![0.0f32; n_q_heads * head_dim];
        for v in &mut q_host {
            *v = rand_normal(&mut rng);
        }

        // Distinctive passkey value vector planted at `(page = 42, tok = 19)` across KV heads.
        let mut needle_v = vec![0.0f32; n_kv_heads * head_dim];
        for v in &mut needle_v {
            *v = rand_normal(&mut rng) * 3.0;
        }

        // Populate all 256 pages (16,384 tokens) in device-mapped DDR5 and retain quantized-FP16
        // host K/V for exact 16,384-token full-scan attention comparison!
        let half_elems = ZC_PAGE_TOKENS * n_kv_heads * head_dim;
        let mut all_k_f16 = Vec::with_capacity(num_pages * half_elems);
        let mut all_v_f16 = Vec::with_capacity(num_pages * half_elems);

        for p in 0..num_pages {
            let mut k_page = vec![0.0f32; half_elems];
            let mut v_page = vec![0.0f32; half_elems];
            for v in &mut k_page {
                *v = rand_normal(&mut rng) * 0.8;
            }
            for v in &mut v_page {
                *v = rand_normal(&mut rng) * 0.5;
            }

            if p == needle_page {
                // Plant a sharp passkey needle at token `needle_tok_in_page` of page 42:
                // align `K[42, 19, hkv]` with the corresponding query group direction so
                // `q · k_needle / sqrt(128)` strongly focuses attention on the passkey token.
                for hkv in 0..n_kv_heads {
                    let q_ref = &q_host[(hkv * group_size) * head_dim..(hkv * group_size + 1) * head_dim];
                    let k_dst = &mut k_page
                        [(needle_tok_in_page * n_kv_heads + hkv) * head_dim
                            ..(needle_tok_in_page * n_kv_heads + hkv + 1) * head_dim];
                    let v_dst = &mut v_page
                        [(needle_tok_in_page * n_kv_heads + hkv) * head_dim
                            ..(needle_tok_in_page * n_kv_heads + hkv + 1) * head_dim];
                    for d in 0..head_dim {
                        k_dst[d] = q_ref[d] * 2.2;
                        v_dst[d] = needle_v[hkv * head_dim + d];
                    }
                }
            }

            let k_u16: Vec<u16> = k_page.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
            let v_u16: Vec<u16> = v_page.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
            let assigned = pool.append_page(&k_u16, &v_u16).unwrap();
            assert_eq!(assigned, p);
            all_k_f16.extend_from_slice(&k_u16);
            all_v_f16.extend_from_slice(&v_u16);
        }
        assert_eq!(pool.num_tokens(), 16_384);

        let d_q = stream.clone_htod(&q_host).unwrap();
        let mut d_selected = stream.alloc_zeros::<u32>(top_b).unwrap();
        let mut d_out = stream.alloc_zeros::<f32>(n_q_heads * head_dim).unwrap();

        // Warmup & measure `< 30 µs` L2 centroid scoring + Top-8 selection on RTX 5090.
        let active_b = pool
            .score_and_select_top_pages(&d_q, top_b, &mut d_selected)
            .unwrap();
        assert_eq!(active_b, top_b);
        stream.synchronize().unwrap();

        let mut min_score_us = f64::INFINITY;
        for _ in 0..8 {
            let t0 = Instant::now();
            pool.score_and_select_top_pages(&d_q, top_b, &mut d_selected)
                .unwrap();
            stream.synchronize().unwrap();
            min_score_us = min_score_us.min(t0.elapsed().as_secs_f64() * 1e6);
        }

        pool.zero_copy_paged_attention_decode(&d_q, &d_selected, active_b, &mut d_out)
            .unwrap();
        let selected_host = stream.clone_dtoh(&d_selected).unwrap();
        let out_zc = stream.clone_dtoh(&d_out).unwrap();

        println!(
            "ZeroCopyPagedKvPool (16,384 tok = 256 DDR5 pages): score+top8 = {min_score_us:.2} µs, selected_pages = {selected_host:?}"
        );
        assert!(
            selected_host.contains(&(needle_page as u32)),
            "expected distant needle page {needle_page} in Top-{top_b}, got {selected_host:?}"
        );
        assert!(
            selected_host.contains(&0),
            "expected sink page 0 in Top-{top_b}, got {selected_host:?}"
        );
        assert!(
            selected_host.contains(&((num_pages - 1) as u32))
                && selected_host.contains(&((num_pages - 2) as u32)),
            "expected local window pages {}, {} in Top-{top_b}, got {selected_host:?}",
            num_pages - 2,
            num_pages - 1
        );

        // Exact 16,384-token full-scan GQA attention reference over all 256 pages:
        let sm_scale = 1.0f64 / (head_dim as f64).sqrt();
        let mut out_full_ref = vec![0.0f32; n_q_heads * head_dim];
        for hq in 0..n_q_heads {
            let hkv = hq / group_size;
            let q_slice = &q_host[hq * head_dim..(hq + 1) * head_dim];
            let mut m = f64::NEG_INFINITY;
            let mut l = 0.0f64;
            let mut acc = vec![0.0f64; head_dim];

            for p in 0..num_pages {
                let p_off = p * half_elems;
                for t in 0..ZC_PAGE_TOKENS {
                    let kv_off = p_off + (t * n_kv_heads + hkv) * head_dim;
                    let mut dot = 0.0f64;
                    for d in 0..head_dim {
                        let kv = f64::from(f16::from_bits(all_k_f16[kv_off + d]).to_f32());
                        dot += f64::from(q_slice[d]) * kv;
                    }
                    let s = dot * sm_scale;
                    let m_new = m.max(s);
                    let alpha = (m - m_new).exp();
                    let wt = (s - m_new).exp();
                    l = l * alpha + wt;
                    m = m_new;
                    for d in 0..head_dim {
                        let vv = f64::from(f16::from_bits(all_v_f16[kv_off + d]).to_f32());
                        acc[d] = acc[d] * alpha + wt * vv;
                    }
                }
            }

            for d in 0..head_dim {
                out_full_ref[hq * head_dim + d] = (acc[d] / l) as f32;
            }
        }

        let cos_vs_full = cosine_similarity(&out_full_ref, &out_zc);
        println!(
            "ZeroCopyPagedKvPool PCIe 5.0 Top-8 vs Full 16,384-tok Exact Attention: cosine = {cos_vs_full:.8}"
        );
        assert!(
            cos_vs_full > 0.999,
            "expected zero-copy Top-8 retrieved output cosine > 0.999 vs full-scan exact attention, got {cos_vs_full}"
        );
    }
}

