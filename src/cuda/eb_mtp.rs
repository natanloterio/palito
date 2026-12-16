//! Tier 2A: Lossless Two-Tier `EB-MTP` (`E_max = 24`) MoE tree verifier, Shared-KV
//! `FastMtpHeadRuntime` (`SectionKind::FastMtpHead = 12`), and Long-Context Speculative Gate.
//!
//! ### Two-Tier `EB-MTP` Architecture
//! 1. **Tier 1 — Host Pre-Pruner (`EbMtpController`)**:
//!    Uses `TokenExpertCache` historical token -> 128-bit expert masks (`< 2 us` on CPU) to
//!    prune wide drafted `SpecTree` candidates down to `DEFAULT_MOE_EXPERT_BUDGET` (`24`)
//!    before launching GPU verification.
//! 2. **Tier 2 — Device In-Layer Router Budget Pruner (`eb_mtp_router_budget_prune_k`)**:
//!    Single-warp (`uint4` 128-bit expert mask) GPU kernel immediately following
//!    `CudaNvFp4Runtime::router_fp16_topk8`. Unconditionally admits root `node 0` (100%
//!    lossless target guarantee) and walks `m = 1..M` in topological order, admitting `m`
//!    iff `parent[m]` was admitted and `popcount(union_mask | mask_m) <= max_experts`.
//!    Pruned nodes have `alive_mask[m] = 0`, `expert_ids = -1`, and `expert_weights = 0.0`
//!    so `CudaNvFp4Runtime::nvfp4_moe_grouped_batched` skips reading cold experts from GDDR7.
//! 3. **Shared-KV `FastMtpHeadRuntime` (`FastMtpHeadDesc`, `SectionKind::FastMtpHead = 12`)**:
//!    Lightweight 1-layer native Multi-Token Prediction head (`fc_fusion: [d_model, 2 * d_model]`
//!    fusing `[trunk_hidden; token_embed]` -> `q, k, v, o` attending directly to
//!    `PagedKvArena`'s `shared_kv_layer` + `NVFP4` SwiGLU FFN + target `LmHeadTwoStage`),
//!    requiring **zero** separate full-context KV cache allocation and rewinding draft
//!    positions cleanly via `PagedKvArena::rewind_to`.

pub use super::decode::{
    EAGLE3_MAX_AUTO_CONTEXT, EB_MTP_MAX_AUTO_CONTEXT, auto_eagle3_active, auto_eb_mtp_active,
};
pub use crate::speculative::DEFAULT_MOE_EXPERT_BUDGET;

use super::{
    nvfp4::{
        CudaLmHeadTwoStage, CudaNvFp4MoeTensor, CudaNvFp4Runtime, CudaNvFp4Tensor, CudaRouterFp16,
    },
    paged_kv::{HOT_TAIL_CAP, PagedKvArena, SequenceKvState},
};
use crate::{
    Error, Result,
    nvfp4::NvFp4TensorHost,
    plt1::{Plt1Index, Plt1Writer, SectionKind},
    plt2::{FastMtpHeadDesc, Plt2Sections},
    speculative::{MAX_TREE_NODES, SpecTree, TokenExpertCache, mask384_is_zero},
};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
        sys,
    },
    nvrtc::CompileOptions,
};
use std::{
    io::{Read, Seek},
    path::Path,
    sync::{Arc, Mutex},
};

fn eb_cuda_err(e: impl std::fmt::Display) -> Error {
    Error::Backend(format!("CUDA EB-MTP: {e}"))
}

/// Converts a compact `[lo_u64, hi_u64]` device mask pair into a `u128` expert mask.
#[inline]
pub const fn u128_from_u64_pair(pair: [u64; 2]) -> u128 {
    (pair[0] as u128) | ((pair[1] as u128) << 64)
}

/// Splits a `u128` expert mask into `[lo_u64, hi_u64]`.
#[inline]
pub const fn u64_pair_from_u128(mask: u128) -> [u64; 2] {
    [mask as u64, (mask >> 64) as u64]
}

// =============================================================================
// Focused NVRTC CUDA Module: Tier-2 Router Pruner + Shared-KV FastMTP Kernels
// =============================================================================

const EB_MTP_CU: &str = r#"
typedef signed char eb_i8;
typedef unsigned char eb_u8;
typedef unsigned short eb_u16;
typedef unsigned int eb_u32;
typedef unsigned long long eb_u64;

__device__ __forceinline__ float eb_f16_to_f32(eb_u16 h) {
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h));
    return v;
}

__device__ __forceinline__ float eb_silu(float x) {
    return x / (1.0f + expf(-x));
}

struct EbMask384 {
    eb_u64 w[6];
};

__device__ __forceinline__ eb_u32 eb_popc384(EbMask384 m) {
    return (eb_u32)(
        __popcll(m.w[0]) + __popcll(m.w[1]) + __popcll(m.w[2]) +
        __popcll(m.w[3]) + __popcll(m.w[4]) + __popcll(m.w[5])
    );
}

__device__ __forceinline__ EbMask384 eb_warp_mask384(const int* __restrict__ ids, int top_k, int lane) {
    EbMask384 m;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        m.w[i] = 0ULL;
    }
    for (int k = lane; k < top_k; k += 32) {
        int e = ids[k];
        if (e >= 0 && e < 384) {
            int word = e >> 6;
            int bit = e & 63;
            m.w[word] |= (1ULL << bit);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            m.w[i] |= __shfl_xor_sync(0xffffffffu, m.w[i], off);
        }
    }
    return m;
}

// -----------------------------------------------------------------------------
// 1. Tier-2 In-Layer Cache-Aware Router Budget Pruner (Single Warp, 384-bit Mask)
//    Grid: (1, 1, 1), Block: (32, 1, 1)
// -----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(32)
eb_mtp_router_budget_prune_k(
    int* __restrict__ expert_ids,                  // [M, top_k] in/out (-1 when pruned)
    float* __restrict__ expert_weights,            // [M, top_k] in/out (0.0f when pruned)
    const eb_i8* __restrict__ parents,             // [M] (-1 for root 0, 0 <= parent < m)
    eb_u8* __restrict__ alive_mask,                // [M] in/out (1 = admitted, 0 = pruned)
    eb_u32* __restrict__ unique_experts,           // [1] out: popcount(total_union)
    eb_u64* __restrict__ observed_masks,           // [M * 6] out: 384-bit mask per node
    const eb_u64* __restrict__ gpu_resident_mask,  // [6] in: 384-bit VRAM resident mask (nullable -> all hot)
    int m_tokens,
    int top_k,
    eb_u32 e_total_max,
    eb_u32 e_cold_max,
    int chain_alive_in)
{
    __shared__ eb_u8 s_alive[64];
    const int lane = threadIdx.x & 31;

    if (m_tokens <= 0) {
        if (lane == 0) *unique_experts = 0u;
        return;
    }

    EbMask384 res;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        res.w[i] = (gpu_resident_mask != nullptr) ? gpu_resident_mask[i] : ~0ULL;
    }

    // Node 0 (root) is ALWAYS unconditionally admitted — 100% lossless target guarantee!
    EbMask384 total_union = eb_warp_mask384(expert_ids, top_k, lane);
    EbMask384 cold_union;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        cold_union.w[i] = total_union.w[i] & ~res.w[i];
    }
    if (lane == 0) {
        s_alive[0] = 1u;
        alive_mask[0] = 1u;
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            observed_masks[i] = total_union.w[i];
        }
    }
    __syncwarp();

    eb_u32 root_total_cnt = eb_popc384(total_union);
    eb_u32 eff_total_budget = (e_total_max > root_total_cnt) ? e_total_max : root_total_cnt;
    eb_u32 root_cold_cnt = eb_popc384(cold_union);
    eb_u32 eff_cold_budget = (e_cold_max > root_cold_cnt) ? e_cold_max : root_cold_cnt;

    for (int m = 1; m < m_tokens; ++m) {
        bool prior_ok = (!chain_alive_in) || (alive_mask[m] != 0u);
        int p = (int)parents[m];
        bool parent_ok = (p >= 0 && p < m) && (s_alive[p] != 0u);

        int* ids_m = expert_ids + m * top_k;
        float* w_m = expert_weights + m * top_k;
        EbMask384 mask_m = eb_warp_mask384(ids_m, top_k, lane);

        if (lane == 0 && prior_ok) {
            #pragma unroll
            for (int i = 0; i < 6; ++i) {
                observed_masks[m * 6 + i] = mask_m.w[i];
            }
        }

        EbMask384 cand_total;
        EbMask384 cand_cold;
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            cand_total.w[i] = total_union.w[i] | mask_m.w[i];
            cand_cold.w[i] = cold_union.w[i] | (mask_m.w[i] & ~res.w[i]);
        }
        bool admit = prior_ok
            && parent_ok
            && (eb_popc384(cand_cold) <= eff_cold_budget)
            && (eb_popc384(cand_total) <= eff_total_budget);

        if (admit) {
            total_union = cand_total;
            cold_union = cand_cold;
            if (lane == 0) {
                s_alive[m] = 1u;
                alive_mask[m] = 1u;
            }
        } else {
            if (lane == 0) {
                s_alive[m] = 0u;
                alive_mask[m] = 0u;
                if (!prior_ok) {
                    #pragma unroll
                    for (int i = 0; i < 6; ++i) {
                        observed_masks[m * 6 + i] = 0ULL;
                    }
                }
            }
            for (int k = lane; k < top_k; k += 32) {
                ids_m[k] = -1;
                w_m[k] = 0.0f;
            }
        }
        __syncwarp();
    }

    if (lane == 0) {
        *unique_experts = eb_popc384(total_union);
    }
}

// Zeroes output rows of pruned nodes so stale scratch partials never leak.
extern "C" __global__ void __launch_bounds__(256)
eb_mtp_zero_pruned_rows_k(
    float* __restrict__ y,
    const eb_u8* __restrict__ alive_mask,
    int d_model,
    int m_tokens)
{
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    if (tok >= m_tokens || col >= d_model) return;
    if (alive_mask[tok] == 0u) {
        y[(eb_u64)tok * (eb_u64)d_model + (eb_u64)col] = 0.0f;
    }
}

// -----------------------------------------------------------------------------
// 2. Shared-KV FastMtpHead Helper Kernels
// -----------------------------------------------------------------------------

// Fuses [RMSNorm(trunk_hidden[m]); RMSNorm(embed_f16[tokens[m]])] -> fc_in [m, 2 * d_model].
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256)
fast_mtp_fuse_concat_rmsnorm_k(
    const float* __restrict__ trunk_hidden, // [m, d_model]
    const int* __restrict__ token_ids,      // [m]
    const eb_u16* __restrict__ embed_f16,   // [vocab_size, d_model]
    const float* __restrict__ trunk_norm,   // [d_model]
    const float* __restrict__ embed_norm,   // [d_model]
    float* __restrict__ fc_in,              // [m, 2 * d_model]
    int d_model,
    int vocab_size,
    float eps)
{
    __shared__ float s_reduce[8];
    __shared__ float s_inv_h;
    __shared__ float s_inv_e;

    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* h_row = trunk_hidden + (eb_u64)m * (eb_u64)d_model;
    int tok = token_ids[m];
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;
    const eb_u16* e_row = embed_f16 + (eb_u64)tok * (eb_u64)d_model;

    float h_sq = 0.0f;
    float e_sq = 0.0f;
    for (int c = tid; c < d_model; c += 256) {
        float hv = h_row[c];
        float ev = eb_f16_to_f32(e_row[c]);
        h_sq = fmaf(hv, hv, h_sq);
        e_sq = fmaf(ev, ev, e_sq);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        h_sq += __shfl_down_sync(0xffffffffu, h_sq, off);
        e_sq += __shfl_down_sync(0xffffffffu, e_sq, off);
    }
    if (lane == 0) {
        s_reduce[warp] = h_sq;
    }
    __syncthreads();
    if (warp == 0) {
        float sum = (lane < 8) ? s_reduce[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        }
        if (lane == 0) {
            s_inv_h = rsqrtf(sum / (float)d_model + eps);
        }
    }
    __syncthreads();
    if (lane == 0) {
        s_reduce[warp] = e_sq;
    }
    __syncthreads();
    if (warp == 0) {
        float sum = (lane < 8) ? s_reduce[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        }
        if (lane == 0) {
            s_inv_e = rsqrtf(sum / (float)d_model + eps);
        }
    }
    __syncthreads();

    float inv_h = s_inv_h;
    float inv_e = s_inv_e;
    float* dst = fc_in + (eb_u64)m * (eb_u64)(2 * d_model);
    for (int c = tid; c < d_model; c += 256) {
        dst[c] = h_row[c] * inv_h * trunk_norm[c];
        dst[d_model + c] = eb_f16_to_f32(e_row[c]) * inv_e * embed_norm[c];
    }
}

// Standard RMSNorm: out[m, c] = x[m, c] * rsqrt(mean(x^2) + eps) * weight[c].
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256)
fast_mtp_rmsnorm_f32_k(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int d_model,
    float eps)
{
    __shared__ float s_reduce[8];
    __shared__ float s_inv;

    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* x_row = x + (eb_u64)m * (eb_u64)d_model;
    float sq = 0.0f;
    for (int c = tid; c < d_model; c += 256) {
        float v = x_row[c];
        sq = fmaf(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xffffffffu, sq, off);
    }
    if (lane == 0) s_reduce[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float sum = (lane < 8) ? s_reduce[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        }
        if (lane == 0) s_inv = rsqrtf(sum / (float)d_model + eps);
    }
    __syncthreads();

    float inv = s_inv;
    float* dst = out + (eb_u64)m * (eb_u64)d_model;
    for (int c = tid; c < d_model; c += 256) {
        dst[c] = x_row[c] * inv * weight[c];
    }
}

// NeoX split-half RoPE in-place for Q [m, n_q_heads, head_dim] and K [m, n_kv_heads, head_dim]
// using explicit per-node logical positions `positions[m]`.
// Grid: (max(n_q_heads, n_kv_heads), m_tokens, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128)
fast_mtp_rope_positions_k(
    float* __restrict__ q,
    float* __restrict__ k,
    const int* __restrict__ positions,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float rope_theta)
{
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int half = head_dim >> 1;
    const int pair = threadIdx.x;
    if (pair >= half) return;

    const float pos = (float)positions[m];
    const float freq = powf(rope_theta, -((float)(2 * pair)) / (float)head_dim);
    const float angle = pos * freq;
    float s, c;
    sincosf(angle, &s, &c);

    if (h < n_q_heads) {
        float* qh = q + ((eb_u64)m * (eb_u64)n_q_heads + (eb_u64)h) * (eb_u64)head_dim;
        float x0 = qh[pair];
        float x1 = qh[pair + half];
        qh[pair] = x0 * c - x1 * s;
        qh[pair + half] = x0 * s + x1 * c;
    }
    if (h < n_kv_heads) {
        float* kh = k + ((eb_u64)m * (eb_u64)n_kv_heads + (eb_u64)h) * (eb_u64)head_dim;
        float x0 = kh[pair];
        float x1 = kh[pair + half];
        kh[pair] = x0 * c - x1 * s;
        kh[pair + half] = x0 * s + x1 * c;
    }
}

extern "C" __global__ void __launch_bounds__(256)
fast_mtp_swiglu_k(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int total_elems)
{
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < total_elems) {
        out[idx] = eb_silu(gate[idx]) * up[idx];
    }
}

extern "C" __global__ void __launch_bounds__(256)
fast_mtp_add_residual_k(
    float* __restrict__ x,
    const float* __restrict__ delta,
    int total_elems)
{
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < total_elems) {
        x[idx] += delta[idx];
    }
}

// Extracts exact Top-2 (token_id, log_prob) per row from [m, vocab_size] logits
// with deterministic smaller-ID tie-breaking.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256)
fast_mtp_top2_logprobs_k(
    const float* __restrict__ logits, // [m, vocab_size]
    int* __restrict__ out_ids,        // [m, 2]
    float* __restrict__ out_logprobs, // [m, 2]
    int vocab_size)
{
    __shared__ float s_v1[256];
    __shared__ int s_i1[256];
    __shared__ float s_v2[256];
    __shared__ int s_i2[256];
    __shared__ float s_lse[256];

    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + (eb_u64)m * (eb_u64)vocab_size;

    float b1_v = -1e38f, b2_v = -1e38f;
    int b1_i = 0, b2_i = 0;

    for (int i = tid; i < vocab_size; i += 256) {
        float v = row[i];
        if (v > b1_v || (v == b1_v && i < b1_i)) {
            b2_v = b1_v;
            b2_i = b1_i;
            b1_v = v;
            b1_i = i;
        } else if (v > b2_v || (v == b2_v && i < b2_i)) {
            b2_v = v;
            b2_i = i;
        }
    }

    s_v1[tid] = b1_v;
    s_i1[tid] = b1_i;
    s_v2[tid] = b2_v;
    s_i2[tid] = b2_i;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            // Merge (s_v1[tid], s_v2[tid]) with (s_v1[tid + stride], s_v2[tid + stride])
            float cv[2] = {s_v1[tid + stride], s_v2[tid + stride]};
            int ci[2] = {s_i1[tid + stride], s_i2[tid + stride]};
            float a1_v = s_v1[tid], a2_v = s_v2[tid];
            int a1_i = s_i1[tid], a2_i = s_i2[tid];
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                float v = cv[c];
                int idx = ci[c];
                if (idx == a1_i || idx == a2_i) continue;
                if (v > a1_v || (v == a1_v && idx < a1_i)) {
                    a2_v = a1_v;
                    a2_i = a1_i;
                    a1_v = v;
                    a1_i = idx;
                } else if (v > a2_v || (v == a2_v && idx < a2_i)) {
                    a2_v = v;
                    a2_i = idx;
                }
            }
            s_v1[tid] = a1_v;
            s_i1[tid] = a1_i;
            s_v2[tid] = a2_v;
            s_i2[tid] = a2_i;
        }
        __syncthreads();
    }

    const float max_v = s_v1[0];
    float local_exp = 0.0f;
    for (int i = tid; i < vocab_size; i += 256) {
        local_exp += expf(row[i] - max_v);
    }
    s_lse[tid] = local_exp;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_lse[tid] += s_lse[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float lse = max_v + logf(fmaxf(s_lse[0], 1e-20f));
        out_ids[m * 2 + 0] = s_i1[0];
        out_ids[m * 2 + 1] = (vocab_size > 1) ? s_i2[0] : s_i1[0];
        out_logprobs[m * 2 + 0] = s_v1[0] - lse;
        out_logprobs[m * 2 + 1] = ((vocab_size > 1) ? s_v2[0] : s_v1[0]) - lse;
    }
}
"#;

fn compile_eb_mtp_module(
    ctx: &Arc<CudaContext>,
    compute_cap: (i32, i32),
    kernel_cache_dir: Option<&Path>,
) -> Result<Arc<CudaModule>> {
    super::nvrtc::ensure_libraries().map_err(eb_cuda_err)?;
    let ptx = super::cache::compile(
        kernel_cache_dir,
        EB_MTP_CU,
        CompileOptions {
            fmad: Some(true),
            options: vec![super::cache::nvrtc_arch_flag(compute_cap, true)],
            ..Default::default()
        },
    )?;
    ctx.load_module(ptx).map_err(eb_cuda_err)
}

fn query_compute_cap(ctx: &Arc<CudaContext>) -> Result<(i32, i32)> {
    let major = ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .map_err(eb_cuda_err)?;
    let minor = ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .map_err(eb_cuda_err)?;
    Ok((major, minor))
}

// =============================================================================
// 1. Tier-1 Host Pre-Pruner & Lossless Subtree Controller (`EbMtpController`)
// =============================================================================

/// Host-side Two-Tier `EB-MTP` controller wrapping `TokenExpertCache` and the
/// configurable MoE active-expert union budget (`DEFAULT_MOE_EXPERT_BUDGET = 24`).
#[derive(Clone, Debug)]
pub struct EbMtpController {
    pub cache: TokenExpertCache,
    pub expert_union_budget: u32,
    pub default_top_k: u32,
}

impl Default for EbMtpController {
    fn default() -> Self {
        Self::with_default_budget()
    }
}

impl EbMtpController {
    pub fn new(expert_union_budget: u32, default_top_k: u32) -> Self {
        Self {
            cache: TokenExpertCache::new(default_top_k),
            expert_union_budget,
            default_top_k,
        }
    }

    pub fn with_default_budget() -> Self {
        Self::new(DEFAULT_MOE_EXPERT_BUDGET, 8)
    }

    /// Tier-1 host pre-pruner: predicts per-node 384-bit expert masks from `TokenExpertCache`
    /// and prunes wide candidate trees down to `self.expert_union_budget` before GPU launch.
    ///
    /// Returns `(pruned_tree, kept_original_node_indices)`.
    pub fn prepare_tree(
        &self,
        raw_tree: &SpecTree,
        draft_scores: Option<&[f32]>,
    ) -> (SpecTree, Vec<usize>) {
        let predicted = self.cache.predict_tree_masks(raw_tree);
        raw_tree.prune_expert_budget(&predicted, draft_scores, self.expert_union_budget)
    }

    /// Cache-aware Tier-1 host pre-pruner: mutates `tree` in-place to admit only nodes whose
    /// cold-miss expert union (`mask_m & !resident_mask`) stays within `e_cold_max` and whose
    /// total expert union stays within `self.expert_union_budget`.
    ///
    /// Root node `0` is ALWAYS preserved even when its cold misses exceed `e_cold_max`.
    /// Returns the kept original node indices.
    pub fn prune_tree_cache_aware(
        &self,
        tree: &mut SpecTree,
        resident_mask: &[u64; 6],
        e_cold_max: usize,
    ) -> Vec<usize> {
        let predicted = self.cache.predict_tree_masks(tree);
        let (pruned, kept) = tree.prune_expert_budget_cache_aware(
            &predicted,
            None,
            resident_mask,
            e_cold_max,
            self.expert_union_budget,
        );
        *tree = pruned;
        kept
    }

    /// Updates `TokenExpertCache` with all ground-truth 384-bit `[u64; 6]` routed expert
    /// bitmasks observed on GPU (`mask != 0` holds for every node that entered the router
    /// with a valid hidden state, including nodes subsequently pruned by Tier-2 for exceeding
    /// `E_max` / `E_cold_max`, allowing Tier-1 to pre-prune cold tokens on future steps!).
    pub fn observe_verified(
        &mut self,
        tree: &SpecTree,
        _alive_mask: &[u8],
        observed_masks: &[[u64; 6]],
    ) {
        let n = tree.tokens.len().min(observed_masks.len());
        for m in 0..n {
            let mask = observed_masks[m];
            if !mask384_is_zero(mask) {
                self.cache.observe(tree.tokens[m], mask);
            }
        }
    }

    /// Compacts `tree` to the prefix-closed subtree admitted by Tier-2 (`alive_mask[m] != 0`),
    /// returning `(admitted_subtree, sub_to_tree_node_map)`.
    ///
    /// Root `0` is always preserved (`alive_mask[0] != 0`), and any node pruned by Tier-2 on
    /// the GPU is excluded so its skipped MoE hidden state / logits are never read.
    pub fn compact_admitted_subtree(
        tree: &SpecTree,
        alive_mask: &[u8],
    ) -> (SpecTree, Vec<usize>) {
        assert_eq!(alive_mask.len(), tree.tokens.len());
        assert!(!tree.tokens.is_empty() && alive_mask[0] != 0);

        let mut old_to_new = vec![-1i8; tree.tokens.len()];
        let mut nodes = Vec::with_capacity(tree.tokens.len());
        let mut kept = Vec::with_capacity(tree.tokens.len());

        for old_idx in 0..tree.tokens.len() {
            if old_idx > 0 {
                if alive_mask[old_idx] == 0 {
                    continue;
                }
                let p_new = old_to_new[tree.parents[old_idx] as usize];
                if p_new < 0 {
                    continue;
                }
                old_to_new[old_idx] = nodes.len() as i8;
                nodes.push((tree.tokens[old_idx], p_new));
                kept.push(old_idx);
            } else {
                old_to_new[0] = 0;
                nodes.push((tree.tokens[0], -1));
                kept.push(0);
            }
        }
        (SpecTree::from_nodes(&nodes), kept)
    }

    /// Lossless greedy verification over `tree`, automatically restricting candidate
    /// children to nodes that survived Tier-2 in-layer GPU pruning (`alive_mask`).
    ///
    /// Returns `(accepted_tokens, accepted_tree_node_indices)`.
    pub fn verify_greedy(
        &self,
        tree: &SpecTree,
        target_argmax: &[u32],
        alive_mask: Option<&[u8]>,
    ) -> (Vec<u32>, Vec<usize>) {
        assert_eq!(target_argmax.len(), tree.tokens.len());
        let Some(alive) = alive_mask else {
            return tree.verify_greedy(target_argmax);
        };
        if alive.iter().all(|&a| a != 0) {
            return tree.verify_greedy(target_argmax);
        }
        let (sub_tree, map) = Self::compact_admitted_subtree(tree, alive);
        let sub_argmax: Vec<u32> = map.iter().map(|&idx| target_argmax[idx]).collect();
        let (accepted, sub_path) = sub_tree.verify_greedy(&sub_argmax);
        let mapped_path = sub_path.into_iter().map(|s| map[s]).collect();
        (accepted, mapped_path)
    }

    /// Exact distribution-preserving SpecInfer sequential residual rejection sampling over
    /// `tree`, restricting candidate branches to Tier-2 GPU-admitted nodes (`alive_mask`).
    ///
    /// Returns `(accepted_tokens, accepted_tree_node_indices)`.
    pub fn verify_stochastic(
        &self,
        tree: &SpecTree,
        target_probs: &[&[f32]],
        draft_probs: &[&[f32]],
        u_accept: &[f32],
        u_resample: &[f32],
        alive_mask: Option<&[u8]>,
    ) -> (Vec<u32>, Vec<usize>) {
        assert_eq!(target_probs.len(), tree.tokens.len());
        assert_eq!(draft_probs.len(), tree.tokens.len());
        let Some(alive) = alive_mask else {
            return tree.verify_stochastic(target_probs, draft_probs, u_accept, u_resample);
        };
        if alive.iter().all(|&a| a != 0) {
            return tree.verify_stochastic(target_probs, draft_probs, u_accept, u_resample);
        }
        let (sub_tree, map) = Self::compact_admitted_subtree(tree, alive);
        let sub_target: Vec<&[f32]> = map.iter().map(|&idx| target_probs[idx]).collect();
        let sub_draft: Vec<&[f32]> = map.iter().map(|&idx| draft_probs[idx]).collect();
        let (accepted, sub_path) =
            sub_tree.verify_stochastic(&sub_target, &sub_draft, u_accept, u_resample);
        let mapped_path = sub_path.into_iter().map(|s| map[s]).collect();
        (accepted, mapped_path)
    }
}

// =============================================================================
// 2. Tier-2 Device In-Layer Router Budget Pruner + Batched MoE Verifier
// =============================================================================

/// Telemetry and compact masks returned by `CudaEbMtpVerifier::verify_moe_layer_budgeted`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeBudgetVerifyReport {
    /// Total distinct active experts across all admitted nodes (`<= max_experts`).
    pub unique_expert_count: u32,
    /// Per-node admission status (`1` = admitted & computed, `0` = pruned & zeroed).
    pub alive_mask: Vec<u8>,
    /// Compact 384-bit `[u64; 6]` routed expert masks per node for `TokenExpertCache`.
    pub observed_masks: Vec<[u64; 6]>,
}

impl MoeBudgetVerifyReport {
    pub fn observed_384(&self, node: usize) -> [u64; 6] {
        self.observed_masks[node]
    }

    pub fn observed_u128(&self, node: usize) -> u128 {
        let m = self.observed_masks[node];
        u128_from_u64_pair([m[0], m[1]])
    }

    pub fn surviving_count(&self) -> usize {
        self.alive_mask.iter().filter(|&&a| a != 0).count()
    }
}

struct EbMtpDeviceScratch {
    expert_ids_d: CudaSlice<i32>,
    expert_weights_d: CudaSlice<f32>,
    parents_d: CudaSlice<i8>,
    alive_mask_d: CudaSlice<u8>,
    unique_experts_d: CudaSlice<u32>,
    observed_masks_d: CudaSlice<u64>,
    resident_mask_d: CudaSlice<u64>,
    cap_assigns: usize,
}

impl EbMtpDeviceScratch {
    fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        let init_assigns = MAX_TREE_NODES * 8;
        let all_hot = [u64::MAX; 6];
        Ok(Self {
            expert_ids_d: stream.alloc_zeros::<i32>(init_assigns).map_err(eb_cuda_err)?,
            expert_weights_d: stream.alloc_zeros::<f32>(init_assigns).map_err(eb_cuda_err)?,
            parents_d: stream.alloc_zeros::<i8>(MAX_TREE_NODES).map_err(eb_cuda_err)?,
            alive_mask_d: stream.alloc_zeros::<u8>(MAX_TREE_NODES).map_err(eb_cuda_err)?,
            unique_experts_d: stream.alloc_zeros::<u32>(1).map_err(eb_cuda_err)?,
            observed_masks_d: stream
                .alloc_zeros::<u64>(MAX_TREE_NODES * 6)
                .map_err(eb_cuda_err)?,
            resident_mask_d: stream.clone_htod(&all_hot).map_err(eb_cuda_err)?,
            cap_assigns: init_assigns,
        })
    }

    fn ensure_assigns(&mut self, stream: &Arc<CudaStream>, total_assigns: usize) -> Result<()> {
        if total_assigns > self.cap_assigns {
            self.expert_ids_d = stream.alloc_zeros::<i32>(total_assigns).map_err(eb_cuda_err)?;
            self.expert_weights_d = stream.alloc_zeros::<f32>(total_assigns).map_err(eb_cuda_err)?;
            self.cap_assigns = total_assigns;
        }
        Ok(())
    }
}

/// GPU Tier-2 `EB-MTP` MoE verifier combining `RouterFp16` Top-8 routing, single-warp
/// 128-bit `uint4` expert-union pruning, and grouped `NVFP4` Tensor Core / Warp-GEMV MoE.
pub struct CudaEbMtpVerifier {
    stream: Arc<CudaStream>,
    fn_prune_router: CudaFunction,
    fn_zero_pruned: CudaFunction,
    scratch: Mutex<EbMtpDeviceScratch>,
}

impl CudaEbMtpVerifier {
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: Arc<CudaStream>,
        compute_cap: (i32, i32),
        kernel_cache_dir: Option<&Path>,
    ) -> Result<Self> {
        let module = compile_eb_mtp_module(ctx, compute_cap, kernel_cache_dir)?;
        let fn_prune_router = module
            .load_function("eb_mtp_router_budget_prune_k")
            .map_err(eb_cuda_err)?;
        let fn_zero_pruned = module
            .load_function("eb_mtp_zero_pruned_rows_k")
            .map_err(eb_cuda_err)?;
        let scratch = Mutex::new(EbMtpDeviceScratch::new(&stream)?);
        Ok(Self {
            stream,
            fn_prune_router,
            fn_zero_pruned,
            scratch,
        })
    }

    pub fn for_nvfp4(nvfp4: &CudaNvFp4Runtime, kernel_cache_dir: Option<&Path>) -> Result<Self> {
        let ctx = nvfp4.stream().context();
        Self::new(ctx, nvfp4.stream().clone(), nvfp4.compute_cap(), kernel_cache_dir)
    }

    pub fn for_context(ctx: &Arc<CudaContext>, kernel_cache_dir: Option<&Path>) -> Result<Self> {
        let cap = query_compute_cap(ctx)?;
        Self::new(ctx, ctx.default_stream(), cap, kernel_cache_dir)
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Launches 384-bit cache-aware `eb_mtp_router_budget_prune_k` directly on caller-provided
    /// device buffers (`resident_mask_d` holds `[u64; 6]`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_router_budget_prune(
        &self,
        expert_ids_d: &mut CudaSlice<i32>,
        expert_weights_d: &mut CudaSlice<f32>,
        parents_d: &CudaSlice<i8>,
        alive_mask_d: &mut CudaSlice<u8>,
        unique_experts_d: &mut CudaSlice<u32>,
        observed_masks_d: &mut CudaSlice<u64>,
        resident_mask_d: &CudaSlice<u64>,
        m_tokens: usize,
        top_k: usize,
        e_total_max: u32,
        e_cold_max: u32,
        chain_alive_in: bool,
    ) -> Result<()> {
        if m_tokens > MAX_TREE_NODES {
            return Err(Error::Invalid(format!(
                "EB-MTP m_tokens ({m_tokens}) exceeds MAX_TREE_NODES ({MAX_TREE_NODES})"
            )));
        }
        if resident_mask_d.len() < 6 {
            return Err(Error::Invalid(format!(
                "EB-MTP resident_mask_d len ({}) < 6",
                resident_mask_d.len()
            )));
        }
        let m_i = m_tokens as i32;
        let topk_i = top_k as i32;
        let chain_flag = i32::from(chain_alive_in);
        let mut b = self.stream.launch_builder(&self.fn_prune_router);
        b.arg(expert_ids_d)
            .arg(expert_weights_d)
            .arg(parents_d)
            .arg(alive_mask_d)
            .arg(unique_experts_d)
            .arg(observed_masks_d)
            .arg(resident_mask_d)
            .arg(&m_i)
            .arg(&topk_i)
            .arg(&e_total_max)
            .arg(&e_cold_max)
            .arg(&chain_flag);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(eb_cuda_err)?;
        Ok(())
    }

    /// Resets the internal device `parents` and `alive_mask` buffers before a multi-layer
    /// verification pass over `tree`.
    pub fn begin_tree_verification(&self, tree: &SpecTree) -> Result<()> {
        let m = tree.len();
        if m == 0 || m > MAX_TREE_NODES {
            return Err(Error::Invalid(format!("invalid SpecTree length {m}")));
        }
        let mut scratch = self.scratch.lock().unwrap();
        let mut p_slice = scratch.parents_d.slice_mut(0..m);
        self.stream
            .memcpy_htod(&tree.parents, &mut p_slice)
            .map_err(eb_cuda_err)?;
        let ones = vec![1u8; m];
        let mut a_slice = scratch.alive_mask_d.slice_mut(0..m);
        self.stream
            .memcpy_htod(&ones, &mut a_slice)
            .map_err(eb_cuda_err)?;
        Ok(())
    }

    /// Executes one MoE layer under Two-Tier `EB-MTP` budget `max_experts` (chaining
    /// `alive_mask` across layers when `chain_alive_in == true` so zero host sync is needed
    /// between layers!).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_moe_layer_budgeted_device(
        &self,
        nvfp4: &CudaNvFp4Runtime,
        router: &CudaRouterFp16,
        gate: &CudaNvFp4MoeTensor,
        up: &CudaNvFp4MoeTensor,
        down: &CudaNvFp4MoeTensor,
        x: &CudaSlice<f32>,
        y_out: &mut CudaSlice<f32>,
        tree: &SpecTree,
        max_experts: u32,
        teal_threshold: f32,
        chain_alive_in: bool,
    ) -> Result<()> {
        let m = tree.len();
        if m == 0 {
            return Ok(());
        }
        if m > MAX_TREE_NODES {
            return Err(Error::Invalid(format!(
                "SpecTree length {m} exceeds MAX_TREE_NODES ({MAX_TREE_NODES})"
            )));
        }
        if router.n_experts > 384 {
            return Err(Error::Invalid(format!(
                "eb_mtp_router_budget_prune_k supports up to 384 experts, got {}",
                router.n_experts
            )));
        }

        const TOP_K: usize = 8;
        let total_assigns = m * TOP_K;
        let d_model = gate.cols;

        let mut scratch = self.scratch.lock().unwrap();
        scratch.ensure_assigns(&self.stream, total_assigns)?;

        if !chain_alive_in {
            let mut p_slice = scratch.parents_d.slice_mut(0..m);
            self.stream
                .memcpy_htod(&tree.parents, &mut p_slice)
                .map_err(eb_cuda_err)?;
        }

        // 1. Exact FP16 Top-8 MoE router on device.
        {
            let EbMtpDeviceScratch {
                ref mut expert_ids_d,
                ref mut expert_weights_d,
                ..
            } = *scratch;
            nvfp4.router_fp16_topk8(router, x, expert_ids_d, expert_weights_d, m)?;
        }

        // 2. Single-warp 384-bit cache-aware expert-union budget pruner on device.
        {
            let EbMtpDeviceScratch {
                ref mut expert_ids_d,
                ref mut expert_weights_d,
                ref parents_d,
                ref mut alive_mask_d,
                ref mut unique_experts_d,
                ref mut observed_masks_d,
                ref resident_mask_d,
                ..
            } = *scratch;
            let m_i = m as i32;
            let topk_i = TOP_K as i32;
            let e_cold_max: u32 = 384;
            let chain_flag = i32::from(chain_alive_in);
            let mut bp = self.stream.launch_builder(&self.fn_prune_router);
            bp.arg(expert_ids_d)
                .arg(expert_weights_d)
                .arg(parents_d)
                .arg(alive_mask_d)
                .arg(unique_experts_d)
                .arg(observed_masks_d)
                .arg(resident_mask_d)
                .arg(&m_i)
                .arg(&topk_i)
                .arg(&max_experts)
                .arg(&e_cold_max)
                .arg(&chain_flag);
            unsafe {
                bp.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(eb_cuda_err)?;
        }

        // 3. Grouped MoE execution ONLY on admitted experts:
        //    - When `m <= 4`, `!chain_alive_in`, and `m * TOP_K <= max_experts`, all nodes are
        //      guaranteed alive (no `-1` expert IDs), so `nvfp4_moe_grouped_gemv` streams cold
        //      weights via `cvt.rn.f16x2.e2m1x2` Warp-GEMV.
        //    - Otherwise (`M >= 8` or whenever budget pruning can deactivate assignments via `-1`),
        //      `nvfp4_moe_grouped_batched` skips `-1` assignments in `nvfp4_moe_group_assignments`,
        //      reading ZERO cold experts for pruned branches and executing grouped Tensor Core MMA!
        let guaranteed_all_alive = !chain_alive_in && m <= 4 && total_assigns <= max_experts as usize;
        if guaranteed_all_alive {
            nvfp4.nvfp4_moe_grouped_gemv(
                gate,
                up,
                down,
                x,
                &scratch.expert_ids_d,
                &scratch.expert_weights_d,
                y_out,
                m,
                TOP_K,
                teal_threshold,
            )?;
        } else {
            nvfp4.nvfp4_moe_grouped_batched(
                gate,
                up,
                down,
                x,
                &scratch.expert_ids_d,
                &scratch.expert_weights_d,
                y_out,
                m,
                TOP_K,
            )?;

            let d_i = d_model as i32;
            let m_i = m as i32;
            let mut bz = self.stream.launch_builder(&self.fn_zero_pruned);
            bz.arg(&mut *y_out)
                .arg(&scratch.alive_mask_d)
                .arg(&d_i)
                .arg(&m_i);
            unsafe {
                bz.launch(LaunchConfig {
                    grid_dim: (d_model.div_ceil(256) as u32, m as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(eb_cuda_err)?;
        }

        Ok(())
    }

    /// Reads the compact `[unique_expert_count, alive_mask, observed_masks]` report for `m`
    /// tree nodes from device scratch.
    pub fn read_verify_report(&self, m: usize) -> Result<MoeBudgetVerifyReport> {
        let scratch = self.scratch.lock().unwrap();
        let unique_vec = self
            .stream
            .clone_dtoh(&scratch.unique_experts_d)
            .map_err(eb_cuda_err)?;
        let alive_all = self
            .stream
            .clone_dtoh(&scratch.alive_mask_d)
            .map_err(eb_cuda_err)?;
        let masks_raw = self
            .stream
            .clone_dtoh(&scratch.observed_masks_d)
            .map_err(eb_cuda_err)?;

        let mut observed_masks = Vec::with_capacity(m);
        for i in 0..m {
            observed_masks.push([
                masks_raw[i * 6],
                masks_raw[i * 6 + 1],
                masks_raw[i * 6 + 2],
                masks_raw[i * 6 + 3],
                masks_raw[i * 6 + 4],
                masks_raw[i * 6 + 5],
            ]);
        }
        Ok(MoeBudgetVerifyReport {
            unique_expert_count: unique_vec[0],
            alive_mask: alive_all[..m].to_vec(),
            observed_masks,
        })
    }

    /// Runs `router_fp16_topk8` -> `eb_mtp_router_budget_prune_k` -> `nvfp4_moe_grouped_batched`
    /// (or `nvfp4_moe_grouped_gemv` for small unpruned `M`), optionally updating `controller`'s
    /// `TokenExpertCache`, and returns `MoeBudgetVerifyReport`.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_moe_layer_budgeted(
        &self,
        nvfp4: &CudaNvFp4Runtime,
        router: &CudaRouterFp16,
        gate: &CudaNvFp4MoeTensor,
        up: &CudaNvFp4MoeTensor,
        down: &CudaNvFp4MoeTensor,
        x: &CudaSlice<f32>,
        y_out: &mut CudaSlice<f32>,
        tree: &SpecTree,
        max_experts: u32,
        mut controller: Option<&mut EbMtpController>,
    ) -> Result<MoeBudgetVerifyReport> {
        self.verify_moe_layer_budgeted_device(
            nvfp4, router, gate, up, down, x, y_out, tree, max_experts, 0.0, false,
        )?;
        let report = self.read_verify_report(tree.len())?;
        if let Some(ctrl) = controller.as_deref_mut() {
            ctrl.observe_verified(tree, &report.alive_mask, &report.observed_masks);
        }
        Ok(report)
    }
}

// =============================================================================
// 3. Shared-KV `FastMtpHeadRuntime` (`FastMtpHeadDesc`, `SectionKind::FastMtpHead = 12`)
// =============================================================================

/// Speculative tree topology drafted by `FastMtpHeadRuntime`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FastMtpDraftMode {
    /// Linear continuation `[root, d_1, ..., d_k]` (`1 + k` nodes).
    Chain,
    /// `Top-2` branching tree up to `num_draft_steps` (`k = 1..4`) with draft log-prob scores.
    Top2Tree,
}

/// Host weight bundle for a 1-layer shared-KV `FastMtpHead` (`SectionKind::FastMtpHead = 12`).
#[derive(Clone, Debug)]
pub struct FastMtpHeadWeightsHost {
    pub desc: FastMtpHeadDesc,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub inter_dim: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    /// `[d_model, 2 * d_model]` projection fusing `[RMSNorm(trunk_hidden); RMSNorm(token_embed)]`.
    pub fc_fusion: NvFp4TensorHost,
    pub q_proj: NvFp4TensorHost,
    pub k_proj: NvFp4TensorHost,
    pub v_proj: NvFp4TensorHost,
    pub o_proj: NvFp4TensorHost,
    pub gate_proj: NvFp4TensorHost,
    pub up_proj: NvFp4TensorHost,
    pub down_proj: NvFp4TensorHost,
    pub trunk_norm: Vec<f32>,
    pub embed_norm: Vec<f32>,
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub final_norm: Vec<f32>,
}

impl FastMtpHeadWeightsHost {
    /// Writes `self.desc` into `SectionKind::FastMtpHead` (`= 12`) of a `PLT2` writer.
    pub fn write_desc_section(&self, writer: &mut Plt1Writer) -> Result<()> {
        debug_assert_eq!(SectionKind::FastMtpHead as u32, 12);
        Plt2Sections::write_fast_mtp_desc(writer, &self.desc)
    }

    /// Reads `FastMtpHeadDesc` from `SectionKind::FastMtpHead` (`= 12`) of a `PLT2` index.
    pub fn read_desc_section<R: Read + Seek>(
        index: &Plt1Index,
        r: &mut R,
    ) -> Result<Option<FastMtpHeadDesc>> {
        debug_assert_eq!(SectionKind::FastMtpHead as u32, 12);
        Plt2Sections::read_fast_mtp_desc(index, r)
    }
}

struct FastMtpScratch {
    fc_in: CudaSlice<f32>,
    h_cur: CudaSlice<f32>,
    h_branch_save: CudaSlice<f32>,
    norm_buf: CudaSlice<f32>,
    q_buf: CudaSlice<f32>,
    k_buf: CudaSlice<f32>,
    v_buf: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    proj_out: CudaSlice<f32>,
    gate_buf: CudaSlice<f32>,
    up_buf: CudaSlice<f32>,
    swiglu_buf: CudaSlice<f32>,
    mlp_out: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    tok_d: CudaSlice<i32>,
    pos_d: CudaSlice<i32>,
    top2_ids_d: CudaSlice<i32>,
    top2_logprobs_d: CudaSlice<f32>,
    vocab_cap: usize,
}

impl FastMtpScratch {
    fn new(
        stream: &Arc<CudaStream>,
        d_model: usize,
        q_dim: usize,
        kv_dim: usize,
        inter_dim: usize,
        init_vocab: usize,
    ) -> Result<Self> {
        let vcap = init_vocab.max(256);
        Ok(Self {
            fc_in: stream.alloc_zeros::<f32>(2 * d_model).map_err(eb_cuda_err)?,
            h_cur: stream.alloc_zeros::<f32>(d_model).map_err(eb_cuda_err)?,
            h_branch_save: stream.alloc_zeros::<f32>(d_model).map_err(eb_cuda_err)?,
            norm_buf: stream.alloc_zeros::<f32>(d_model).map_err(eb_cuda_err)?,
            q_buf: stream.alloc_zeros::<f32>(q_dim).map_err(eb_cuda_err)?,
            k_buf: stream.alloc_zeros::<f32>(kv_dim).map_err(eb_cuda_err)?,
            v_buf: stream.alloc_zeros::<f32>(kv_dim).map_err(eb_cuda_err)?,
            attn_out: stream.alloc_zeros::<f32>(q_dim).map_err(eb_cuda_err)?,
            proj_out: stream.alloc_zeros::<f32>(d_model).map_err(eb_cuda_err)?,
            gate_buf: stream.alloc_zeros::<f32>(inter_dim).map_err(eb_cuda_err)?,
            up_buf: stream.alloc_zeros::<f32>(inter_dim).map_err(eb_cuda_err)?,
            swiglu_buf: stream.alloc_zeros::<f32>(inter_dim).map_err(eb_cuda_err)?,
            mlp_out: stream.alloc_zeros::<f32>(d_model).map_err(eb_cuda_err)?,
            logits: stream.alloc_zeros::<f32>(vcap).map_err(eb_cuda_err)?,
            tok_d: stream.alloc_zeros::<i32>(1).map_err(eb_cuda_err)?,
            pos_d: stream.alloc_zeros::<i32>(1).map_err(eb_cuda_err)?,
            top2_ids_d: stream.alloc_zeros::<i32>(2).map_err(eb_cuda_err)?,
            top2_logprobs_d: stream.alloc_zeros::<f32>(2).map_err(eb_cuda_err)?,
            vocab_cap: vcap,
        })
    }

    fn ensure_vocab(&mut self, stream: &Arc<CudaStream>, vocab_size: usize) -> Result<()> {
        if vocab_size > self.vocab_cap {
            self.logits = stream.alloc_zeros::<f32>(vocab_size).map_err(eb_cuda_err)?;
            self.vocab_cap = vocab_size;
        }
        Ok(())
    }
}

/// Shared-KV 1-layer Multi-Token Prediction runtime (`SectionKind::FastMtpHead = 12`).
///
/// Reuses `PagedKvArena`'s `shared_kv_layer`, target `embed_f16` (`[vocab, d_model]`), and
/// target `CudaLmHeadTwoStage` with **zero** separate full-context KV cache allocation.
pub struct FastMtpHeadRuntime {
    stream: Arc<CudaStream>,
    pub desc: FastMtpHeadDesc,
    pub d_model: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub inter_dim: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub shortlist_k: usize,
    fc_fusion: CudaNvFp4Tensor,
    q_proj: CudaNvFp4Tensor,
    k_proj: CudaNvFp4Tensor,
    v_proj: CudaNvFp4Tensor,
    o_proj: CudaNvFp4Tensor,
    gate_proj: CudaNvFp4Tensor,
    up_proj: CudaNvFp4Tensor,
    down_proj: CudaNvFp4Tensor,
    trunk_norm: CudaSlice<f32>,
    embed_norm: CudaSlice<f32>,
    attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    final_norm: CudaSlice<f32>,
    fn_fuse_concat: CudaFunction,
    fn_rmsnorm: CudaFunction,
    fn_rope: CudaFunction,
    fn_swiglu: CudaFunction,
    fn_residual: CudaFunction,
    fn_top2: CudaFunction,
    scratch: Mutex<FastMtpScratch>,
}

impl FastMtpHeadRuntime {
    pub fn upload(
        nvfp4: &CudaNvFp4Runtime,
        host: &FastMtpHeadWeightsHost,
        kernel_cache_dir: Option<&Path>,
    ) -> Result<Self> {
        let d_model = host.desc.hidden_dim as usize;
        let q_dim = host.n_q_heads * host.head_dim;
        let kv_dim = host.n_kv_heads * host.head_dim;
        let inter_dim = host.inter_dim;

        if host.fc_fusion.rows != d_model || host.fc_fusion.cols != 2 * d_model {
            return Err(Error::Invalid(format!(
                "FastMtpHead fc_fusion expected [{d_model}, {}], got [{}, {}]",
                2 * d_model,
                host.fc_fusion.rows,
                host.fc_fusion.cols
            )));
        }
        if host.q_proj.rows != q_dim
            || host.q_proj.cols != d_model
            || host.k_proj.rows != kv_dim
            || host.k_proj.cols != d_model
            || host.v_proj.rows != kv_dim
            || host.v_proj.cols != d_model
            || host.o_proj.rows != d_model
            || host.o_proj.cols != q_dim
        {
            return Err(Error::Invalid("FastMtpHead Q/K/V/O projection shape mismatch".into()));
        }
        if host.gate_proj.rows != inter_dim
            || host.gate_proj.cols != d_model
            || host.up_proj.rows != inter_dim
            || host.up_proj.cols != d_model
            || host.down_proj.rows != d_model
            || host.down_proj.cols != inter_dim
        {
            return Err(Error::Invalid("FastMtpHead SwiGLU FFN shape mismatch".into()));
        }
        if host.trunk_norm.len() != d_model
            || host.embed_norm.len() != d_model
            || host.attn_norm.len() != d_model
            || host.ffn_norm.len() != d_model
            || host.final_norm.len() != d_model
        {
            return Err(Error::Invalid("FastMtpHead RMSNorm vector length mismatch".into()));
        }

        let stream = nvfp4.stream().clone();
        let ctx = stream.context();
        let module = compile_eb_mtp_module(ctx, nvfp4.compute_cap(), kernel_cache_dir)?;
        let load = |name: &str| module.load_function(name).map_err(eb_cuda_err);

        let fn_fuse_concat = load("fast_mtp_fuse_concat_rmsnorm_k")?;
        let fn_rmsnorm = load("fast_mtp_rmsnorm_f32_k")?;
        let fn_rope = load("fast_mtp_rope_positions_k")?;
        let fn_swiglu = load("fast_mtp_swiglu_k")?;
        let fn_residual = load("fast_mtp_add_residual_k")?;
        let fn_top2 = load("fast_mtp_top2_logprobs_k")?;

        let fc_fusion = nvfp4.upload_tensor(&host.fc_fusion)?;
        let q_proj = nvfp4.upload_tensor(&host.q_proj)?;
        let k_proj = nvfp4.upload_tensor(&host.k_proj)?;
        let v_proj = nvfp4.upload_tensor(&host.v_proj)?;
        let o_proj = nvfp4.upload_tensor(&host.o_proj)?;
        let gate_proj = nvfp4.upload_tensor(&host.gate_proj)?;
        let up_proj = nvfp4.upload_tensor(&host.up_proj)?;
        let down_proj = nvfp4.upload_wdown_teal(&host.down_proj)?;

        let trunk_norm = stream.clone_htod(&host.trunk_norm).map_err(eb_cuda_err)?;
        let embed_norm = stream.clone_htod(&host.embed_norm).map_err(eb_cuda_err)?;
        let attn_norm = stream.clone_htod(&host.attn_norm).map_err(eb_cuda_err)?;
        let ffn_norm = stream.clone_htod(&host.ffn_norm).map_err(eb_cuda_err)?;
        let final_norm = stream.clone_htod(&host.final_norm).map_err(eb_cuda_err)?;

        let scratch = Mutex::new(FastMtpScratch::new(
            &stream, d_model, q_dim, kv_dim, inter_dim, 1024,
        )?);

        Ok(Self {
            stream,
            desc: host.desc.clone(),
            d_model,
            n_q_heads: host.n_q_heads,
            n_kv_heads: host.n_kv_heads,
            head_dim: host.head_dim,
            inter_dim,
            rope_theta: host.rope_theta,
            rms_eps: host.rms_eps,
            shortlist_k: 256,
            fc_fusion,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            up_proj,
            down_proj,
            trunk_norm,
            embed_norm,
            attn_norm,
            ffn_norm,
            final_norm,
            fn_fuse_concat,
            fn_rmsnorm,
            fn_rope,
            fn_swiglu,
            fn_residual,
            fn_top2,
            scratch,
        })
    }

    /// Executes 1 step (`m = 1`) of `FastMtpHead` at `seq.seq_len`, temporarily appending `tok`
    /// onto `shared_kv_layer` in `PagedKvArena`, updating `scratch.h_cur` in-place to the new
    /// MTP trunk state, and returning `((top1_tok, top1_logprob), (top2_tok, top2_logprob))`.
    ///
    /// Also records whether a temporary page boundary insertion occurred in `arena.radix`
    /// when `hot_tail_enabled == false` so the caller can undo radix registration before rewind.
    fn step_one_on_shared_kv(
        &self,
        nvfp4: &CudaNvFp4Runtime,
        arena: &mut PagedKvArena,
        seq: &mut SequenceKvState,
        trunk_in_is_h_cur: bool,
        external_trunk: Option<&CudaSlice<f32>>,
        tok: u32,
        embed_f16: &CudaSlice<u16>,
        lm_head: &CudaLmHeadTwoStage,
    ) -> Result<([(u32, f32); 2], Option<i32>)> {
        let shared_layer = self.desc.shared_kv_layer as usize;
        if shared_layer >= arena.config().n_layers {
            return Err(Error::Invalid(format!(
                "FastMtpHead shared_kv_layer {} >= arena n_layers {}",
                shared_layer,
                arena.config().n_layers
            )));
        }

        let vocab_size = lm_head.vocab_size;
        let cur_pos = seq.seq_len;
        let d_i = self.d_model as i32;
        let vocab_i = vocab_size as i32;
        let n_qh_i = self.n_q_heads as i32;
        let n_kvh_i = self.n_kv_heads as i32;
        let hdim_i = self.head_dim as i32;
        let inter_i = self.inter_dim as i32;

        let mut sc = self.scratch.lock().unwrap();
        sc.ensure_vocab(&self.stream, vocab_size)?;

        self.stream
            .memcpy_htod(&[tok as i32], &mut sc.tok_d)
            .map_err(eb_cuda_err)?;
        self.stream
            .memcpy_htod(&[cur_pos as i32], &mut sc.pos_d)
            .map_err(eb_cuda_err)?;

        // 1. Fuse [RMSNorm(trunk_hidden); RMSNorm(embed_f16[tok])] -> fc_in [2 * d_model].
        {
            let FastMtpScratch {
                ref h_cur,
                ref tok_d,
                ref mut fc_in,
                ..
            } = *sc;
            let trunk_src = if trunk_in_is_h_cur {
                h_cur
            } else {
                external_trunk.expect("external trunk required on step 0")
            };
            let mut bf = self.stream.launch_builder(&self.fn_fuse_concat);
            bf.arg(trunk_src)
                .arg(tok_d)
                .arg(embed_f16)
                .arg(&self.trunk_norm)
                .arg(&self.embed_norm)
                .arg(fc_in)
                .arg(&d_i)
                .arg(&vocab_i)
                .arg(&self.rms_eps);
            unsafe {
                bf.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(eb_cuda_err)?;
        }

        // 2. fc_fusion: [2 * d_model] -> h_cur [d_model].
        {
            let FastMtpScratch {
                ref fc_in,
                ref mut h_cur,
                ..
            } = *sc;
            nvfp4.nvfp4_gemv_dense(&self.fc_fusion, fc_in, h_cur, 1)?;
        }

        // 3. Pre-attention RMSNorm + Q/K/V projections + RoPE at cur_pos.
        {
            let FastMtpScratch {
                ref h_cur,
                ref mut norm_buf,
                ..
            } = *sc;
            let mut bn = self.stream.launch_builder(&self.fn_rmsnorm);
            bn.arg(h_cur)
                .arg(&self.attn_norm)
                .arg(norm_buf)
                .arg(&d_i)
                .arg(&self.rms_eps);
            unsafe {
                bn.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(eb_cuda_err)?;
        }
        {
            let FastMtpScratch {
                ref norm_buf,
                ref mut q_buf,
                ref mut k_buf,
                ref mut v_buf,
                ref pos_d,
                ..
            } = *sc;
            nvfp4.nvfp4_gemv_dense(&self.q_proj, norm_buf, q_buf, 1)?;
            nvfp4.nvfp4_gemv_dense(&self.k_proj, norm_buf, k_buf, 1)?;
            nvfp4.nvfp4_gemv_dense(&self.v_proj, norm_buf, v_buf, 1)?;

            let max_heads = self.n_q_heads.max(self.n_kv_heads) as u32;
            let mut br = self.stream.launch_builder(&self.fn_rope);
            br.arg(&mut *q_buf)
                .arg(&mut *k_buf)
                .arg(pos_d)
                .arg(&n_qh_i)
                .arg(&n_kvh_i)
                .arg(&hdim_i)
                .arg(&self.rope_theta);
            unsafe {
                br.launch(LaunchConfig {
                    grid_dim: (max_heads, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(eb_cuda_err)?;
        }

        // 4. Append temporary draft KV to shared_kv_layer & run Paged Flash-Decoding!
        let radix_before = arena.radix.cached_pages();
        let old_page_idx = cur_pos / super::paged_kv::PAGE_TOKENS;
        let batch = arena.begin_append(seq, &[tok as i32])?;
        let temp_radix_pid = if !arena.config().hot_tail_enabled
            && arena.radix.cached_pages() > radix_before
        {
            Some(seq.block_table[old_page_idx])
        } else {
            None
        };
        arena.append_layer_f32(shared_layer, seq, &batch, &sc.k_buf, &sc.v_buf)?;
        {
            let FastMtpScratch {
                ref q_buf,
                ref mut attn_out,
                ..
            } = *sc;
            arena.flash_decode_layer(shared_layer, seq, q_buf, attn_out, 1, false)?;
        }

        // 5. O projection + residual into h_cur.
        {
            let FastMtpScratch {
                ref attn_out,
                ref mut proj_out,
                ref mut h_cur,
                ..
            } = *sc;
            nvfp4.nvfp4_gemv_dense(&self.o_proj, attn_out, proj_out, 1)?;
            let mut bres = self.stream.launch_builder(&self.fn_residual);
            bres.arg(&mut *h_cur).arg(&*proj_out).arg(&d_i);
            unsafe {
                bres.launch(LaunchConfig {
                    grid_dim: (self.d_model.div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(eb_cuda_err)?;
        }

        // 6. Pre-FFN RMSNorm + dense NVFP4 SwiGLU FFN + residual into h_cur.
        {
            let FastMtpScratch {
                ref h_cur,
                ref mut norm_buf,
                ref mut gate_buf,
                ref mut up_buf,
                ref mut swiglu_buf,
                ref mut mlp_out,
                ..
            } = *sc;
            let mut bn = self.stream.launch_builder(&self.fn_rmsnorm);
            bn.arg(h_cur)
                .arg(&self.ffn_norm)
                .arg(&mut *norm_buf)
                .arg(&d_i)
                .arg(&self.rms_eps);
            unsafe {
                bn.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(eb_cuda_err)?;

            nvfp4.nvfp4_gemv_dense(&self.gate_proj, norm_buf, gate_buf, 1)?;
            nvfp4.nvfp4_gemv_dense(&self.up_proj, norm_buf, up_buf, 1)?;

            let mut bsw = self.stream.launch_builder(&self.fn_swiglu);
            bsw.arg(&*gate_buf)
                .arg(&*up_buf)
                .arg(&mut *swiglu_buf)
                .arg(&inter_i);
            unsafe {
                bsw.launch(LaunchConfig {
                    grid_dim: (self.inter_dim.div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(eb_cuda_err)?;

            nvfp4.nvfp4_gemv_wdown_block_teal(&self.down_proj, swiglu_buf, mlp_out, 1, 0.0)?;
        }
        {
            let FastMtpScratch {
                ref mut h_cur,
                ref mlp_out,
                ..
            } = *sc;
            let mut bres = self.stream.launch_builder(&self.fn_residual);
            bres.arg(&mut *h_cur).arg(mlp_out).arg(&d_i);
            unsafe {
                bres.launch(LaunchConfig {
                    grid_dim: (self.d_model.div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(eb_cuda_err)?;
        }

        // 7. Final RMSNorm + reused target LmHeadTwoStage + Top-2 log-prob extraction.
        {
            let FastMtpScratch {
                ref h_cur,
                ref mut norm_buf,
                ref mut logits,
                ref mut top2_ids_d,
                ref mut top2_logprobs_d,
                ..
            } = *sc;
            let mut bn = self.stream.launch_builder(&self.fn_rmsnorm);
            bn.arg(h_cur)
                .arg(&self.final_norm)
                .arg(&mut *norm_buf)
                .arg(&d_i)
                .arg(&self.rms_eps);
            unsafe {
                bn.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(eb_cuda_err)?;

            nvfp4.lm_head_two_stage(lm_head, norm_buf, logits, 1, self.shortlist_k)?;

            let mut bt2 = self.stream.launch_builder(&self.fn_top2);
            bt2.arg(&*logits)
                .arg(&mut *top2_ids_d)
                .arg(&mut *top2_logprobs_d)
                .arg(&vocab_i);
            unsafe {
                bt2.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(eb_cuda_err)?;
        }

        let ids = self.stream.clone_dtoh(&sc.top2_ids_d).map_err(eb_cuda_err)?;
        let lps = self
            .stream
            .clone_dtoh(&sc.top2_logprobs_d)
            .map_err(eb_cuda_err)?;

        Ok((
            [(ids[0] as u32, lps[0]), (ids[1] as u32, lps[1])],
            temp_radix_pid,
        ))
    }

    /// Drafts a `SpecTree` (`Chain` or `Top2Tree`) up to `num_steps` (`1..=4` by default)
    /// directly on `PagedKvArena`'s `shared_kv_layer` with **zero** separate KV allocation,
    /// then rewinds all temporary draft KV positions via `PagedKvArena::rewind_to`.
    ///
    /// Returns `(raw_spec_tree, per_node_cumulative_logprob_scores)`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tree(
        &self,
        nvfp4: &CudaNvFp4Runtime,
        arena: &mut PagedKvArena,
        seq: &mut SequenceKvState,
        trunk_hidden_d: &CudaSlice<f32>,
        root_token: u32,
        embed_f16: &CudaSlice<u16>,
        lm_head: &CudaLmHeadTwoStage,
        mode: FastMtpDraftMode,
        override_steps: Option<usize>,
    ) -> Result<(SpecTree, Vec<f32>)> {
        let steps = override_steps
            .unwrap_or(self.desc.num_draft_steps as usize)
            .min(MAX_TREE_NODES - 1);
        if steps == 0 {
            return Ok((SpecTree::from_chain(root_token, &[]), vec![0.0]));
        }

        // Ensure hot-tail ring has ample room (`< 16` unsealed tokens + `<= 16` draft steps < 64)
        // so zero cross-layer hot-ring sealing occurs during single-layer draft appends!
        if arena.config().hot_tail_enabled
            && (seq.seq_len - seq.paged_len) + steps + 2 > HOT_TAIL_CAP
        {
            arena.seal_all_full_pages(seq)?;
        }

        let saved_seq_len = seq.seq_len;
        let saved_radix = arena.radix.clone();
        let mut temp_radix_pids: Vec<i32> = Vec::new();

        // Step 0: Evaluate root_token with target trunk_hidden_d at saved_seq_len.
        let (root_top2, pid0) = self.step_one_on_shared_kv(
            nvfp4,
            arena,
            seq,
            false,
            Some(trunk_hidden_d),
            root_token,
            embed_f16,
            lm_head,
        )?;
        if let Some(pid) = pid0 {
            temp_radix_pids.push(pid);
        }

        let result = match mode {
            FastMtpDraftMode::Chain => {
                let mut draft = Vec::with_capacity(steps);
                let mut scores = Vec::with_capacity(1 + steps);
                scores.push(0.0);

                let (mut next_tok, mut cum_lp) = root_top2[0];
                draft.push(next_tok);
                scores.push(cum_lp);

                for _ in 1..steps {
                    let (top2, rpid) = self.step_one_on_shared_kv(
                        nvfp4, arena, seq, true, None, next_tok, embed_f16, lm_head,
                    )?;
                    if let Some(pid) = rpid {
                        temp_radix_pids.push(pid);
                    }
                    next_tok = top2[0].0;
                    cum_lp += top2[0].1;
                    draft.push(next_tok);
                    scores.push(cum_lp);
                }
                (SpecTree::from_chain(root_token, &draft), scores)
            }
            FastMtpDraftMode::Top2Tree => {
                // Save root MTP hidden state `h_cur` so Branch B can resume cleanly after Branch A!
                {
                    let mut sc = self.scratch.lock().unwrap();
                    let FastMtpScratch {
                        ref h_cur,
                        ref mut h_branch_save,
                        ..
                    } = *sc;
                    self.stream
                        .memcpy_dtod(h_cur, h_branch_save)
                        .map_err(eb_cuda_err)?;
                }

                // Collect (token, parent_raw_idx, depth, cum_score) and sort by depth at the end.
                #[derive(Clone, Copy)]
                struct RawNode {
                    tok: u32,
                    parent_raw: i32,
                    depth: u8,
                    score: f32,
                }

                let mut raw = Vec::with_capacity(1 + steps * 3);
                raw.push(RawNode {
                    tok: root_token,
                    parent_raw: -1,
                    depth: 0,
                    score: 0.0,
                });

                let (b0_tok, b0_lp) = root_top2[0];
                let (b1_tok, b1_lp) = root_top2[1];
                let idx_b0 = raw.len() as i32;
                raw.push(RawNode {
                    tok: b0_tok,
                    parent_raw: 0,
                    depth: 1,
                    score: b0_lp,
                });
                let has_b1 = b1_tok != b0_tok;
                let idx_b1 = if has_b1 {
                    let id = raw.len() as i32;
                    raw.push(RawNode {
                        tok: b1_tok,
                        parent_raw: 0,
                        depth: 1,
                        score: b1_lp,
                    });
                    Some(id)
                } else {
                    None
                };

                // Roll out primary Branch A (`b0_tok`) up to `steps - 1` steps, capturing both
                // top-1 continuation and top-2 sibling leaf at each depth!
                let mut cur_tok = b0_tok;
                let mut cur_raw_idx = idx_b0;
                let mut cur_score = b0_lp;
                let mut branch_a_radix_pids: Vec<i32> = Vec::new();
                for depth in 2..=(steps as u8) {
                    let (top2, rpid) = self.step_one_on_shared_kv(
                        nvfp4, arena, seq, true, None, cur_tok, embed_f16, lm_head,
                    )?;
                    if let Some(pid) = rpid {
                        branch_a_radix_pids.push(pid);
                    }
                    let (t1, lp1) = top2[0];
                    let (t2, lp2) = top2[1];
                    let next_raw = raw.len() as i32;
                    raw.push(RawNode {
                        tok: t1,
                        parent_raw: cur_raw_idx,
                        depth,
                        score: cur_score + lp1,
                    });
                    if t2 != t1 && raw.len() < MAX_TREE_NODES {
                        raw.push(RawNode {
                            tok: t2,
                            parent_raw: cur_raw_idx,
                            depth,
                            score: cur_score + lp2,
                        });
                    }
                    cur_tok = t1;
                    cur_raw_idx = next_raw;
                    cur_score += lp1;
                }

                // Rewind Branch A's KV positions back to `saved_seq_len + 1` (keeping root_token)
                // and roll out secondary Branch B (`b1_tok`)!
                for pid in branch_a_radix_pids.drain(..) {
                    arena.allocator.release(pid);
                }
                arena.rewind_to(seq, saved_seq_len + 1)?;

                if let Some(mut b1_raw_idx) = idx_b1
                    && steps >= 2
                {
                    {
                        let mut sc = self.scratch.lock().unwrap();
                        let FastMtpScratch {
                            ref h_branch_save,
                            ref mut h_cur,
                            ..
                        } = *sc;
                        self.stream
                            .memcpy_dtod(h_branch_save, h_cur)
                            .map_err(eb_cuda_err)?;
                    }
                    let mut b_tok = b1_tok;
                    let mut b_score = b1_lp;
                    let b_max_depth = (steps as u8).min(3);
                    for depth in 2..=b_max_depth {
                        if raw.len() >= MAX_TREE_NODES {
                            break;
                        }
                        let (top2, rpid) = self.step_one_on_shared_kv(
                            nvfp4, arena, seq, true, None, b_tok, embed_f16, lm_head,
                        )?;
                        if let Some(pid) = rpid {
                            temp_radix_pids.push(pid);
                        }
                        let (t1, lp1) = top2[0];
                        let (t2, lp2) = top2[1];
                        let next_raw = raw.len() as i32;
                        raw.push(RawNode {
                            tok: t1,
                            parent_raw: b1_raw_idx,
                            depth,
                            score: b_score + lp1,
                        });
                        if depth == 2 && t2 != t1 && raw.len() < MAX_TREE_NODES {
                            raw.push(RawNode {
                                tok: t2,
                                parent_raw: b1_raw_idx,
                                depth,
                                score: b_score + lp2,
                            });
                        }
                        b_tok = t1;
                        b1_raw_idx = next_raw;
                        b_score += lp1;
                    }
                }

                // Order nodes by (depth, descending score, raw_idx) so topological invariant
                // `0 <= parent < node` always holds in `SpecTree::from_nodes`.
                let mut order: Vec<usize> = (0..raw.len()).collect();
                order[1..].sort_by(|&a, &b| {
                    raw[a]
                        .depth
                        .cmp(&raw[b].depth)
                        .then_with(|| raw[b].score.total_cmp(&raw[a].score))
                        .then_with(|| a.cmp(&b))
                });
                let mut raw_to_tree = vec![0i8; raw.len()];
                for (new_idx, &old_idx) in order.iter().enumerate() {
                    raw_to_tree[old_idx] = new_idx as i8;
                }
                let mut tree_nodes = Vec::with_capacity(order.len());
                let mut tree_scores = Vec::with_capacity(order.len());
                for &old_idx in &order {
                    let n = raw[old_idx];
                    let p = if n.parent_raw < 0 {
                        -1
                    } else {
                        raw_to_tree[n.parent_raw as usize]
                    };
                    tree_nodes.push((n.tok, p));
                    tree_scores.push(n.score);
                }
                (SpecTree::from_nodes(&tree_nodes), tree_scores)
            }
        };

        // Release any temporary non-hot-tail radix retain bumps & rewind PagedKvArena cleanly!
        for pid in temp_radix_pids {
            arena.allocator.release(pid);
        }
        arena.radix = saved_radix;
        arena.rewind_to(seq, saved_seq_len)?;

        Ok(result)
    }

    /// Drafts a candidate `SpecTree` on shared `PagedKvArena`, rewinds draft positions cleanly,
    /// and pre-prunes the tree via `EbMtpController::prepare_tree`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_and_prepare(
        &self,
        nvfp4: &CudaNvFp4Runtime,
        arena: &mut PagedKvArena,
        seq: &mut SequenceKvState,
        controller: &EbMtpController,
        trunk_hidden_d: &CudaSlice<f32>,
        root_token: u32,
        embed_f16: &CudaSlice<u16>,
        lm_head: &CudaLmHeadTwoStage,
        mode: FastMtpDraftMode,
    ) -> Result<(SpecTree, Vec<usize>)> {
        let (raw_tree, scores) = self.draft_tree(
            nvfp4,
            arena,
            seq,
            trunk_hidden_d,
            root_token,
            embed_f16,
            lm_head,
            mode,
            None,
        )?;
        Ok(controller.prepare_tree(&raw_tree, Some(&scores)))
    }
}

// =============================================================================
// Live RTX 5090 (`sm_120a`) Hardware Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cuda::paged_kv::{KvPageFormat, PagedKvConfig},
        nvfp4::{LmHeadTwoStageHost, NvFp4MoeTensorHost, RouterFp16Host},
        plt1::flags,
    };
    use half::f16;
    use std::{collections::HashSet, io::Cursor};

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

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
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

    fn softmax_f32(logits: &[f32], temperature: f32) -> Vec<f32> {
        let inv_t = 1.0 / temperature.max(1e-5);
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = logits.iter().map(|&l| ((l - max_l) * inv_t).exp()).collect();
        let sum: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= sum;
        }
        probs
    }

    #[test]
    fn eb_mtp_caps_unique_experts_at_24_and_preserves_exact_greedy_and_stochastic_verification() {
        let ctx = CudaContext::new(0).expect("RTX 5090 CUDA context");
        let nvfp4 =
            CudaNvFp4Runtime::for_context(&ctx, None).expect("compile sm_120a NVFP4 runtime");
        let verifier = CudaEbMtpVerifier::for_nvfp4(&nvfp4, None)
            .expect("compile sm_120a EB-MTP router pruner");
        let mut controller = EbMtpController::with_default_budget();

        let n_experts = 128usize;
        let top_k = 8usize;
        let d_model = 256usize;
        let inter_dim = 128usize;
        let vocab_size = 512usize;
        let m = 12usize;
        let mut rng = 0x2026_1204_EB24_5090u64;

        // 1. Construct 128-expert Top-8 MoE layer + RouterFp16 + LmHeadTwoStage on RTX 5090.
        //    Set orthogonal/aligned router rows for experts 0..128 so each tree node's
        //    top-8 expert set can be controlled deterministically!
        let mut router_f32 = vec![0.0f32; n_experts * d_model];
        for e in 0..n_experts {
            for c in 0..d_model {
                router_f32[e * d_model + c] = rand_normal(&mut rng) * 0.01;
            }
            // Give expert `e` strong affinity on channel `e` and `e + 128`.
            router_f32[e * d_model + e] = 4.0;
            router_f32[e * d_model + (e + 128)] = 2.5;
        }
        let host_router = RouterFp16Host::quantize(&router_f32, n_experts, d_model).unwrap();
        let gpu_router = nvfp4.upload_router_fp16(&host_router).unwrap();

        let gate_f32: Vec<f32> = (0..n_experts * inter_dim * d_model)
            .map(|_| rand_normal(&mut rng) * 0.05)
            .collect();
        let up_f32: Vec<f32> = (0..n_experts * inter_dim * d_model)
            .map(|_| rand_normal(&mut rng) * 0.05)
            .collect();
        let down_f32: Vec<f32> = (0..n_experts * d_model * inter_dim)
            .map(|_| rand_normal(&mut rng) * 0.05)
            .collect();

        let host_gate =
            NvFp4MoeTensorHost::quantize(&gate_f32, n_experts, inter_dim, d_model).unwrap();
        let host_up =
            NvFp4MoeTensorHost::quantize(&up_f32, n_experts, inter_dim, d_model).unwrap();
        let host_down =
            NvFp4MoeTensorHost::quantize(&down_f32, n_experts, d_model, inter_dim).unwrap();

        let gpu_gate = nvfp4.upload_moe_tensor(&host_gate).unwrap();
        let gpu_up = nvfp4.upload_moe_tensor(&host_up).unwrap();
        let gpu_down = nvfp4.upload_moe_tensor(&host_down).unwrap();

        let lm_f32: Vec<f32> = (0..vocab_size * d_model)
            .map(|_| rand_normal(&mut rng) * 0.06)
            .collect();
        let host_lm = LmHeadTwoStageHost::quantize(&lm_f32, vocab_size, d_model).unwrap();
        let gpu_lm = nvfp4.upload_lm_head_two_stage(&host_lm).unwrap();

        // 2. Construct an M = 12 branching SpecTree:
        //    0 (root)
        //    ├── 1 (sticky: experts 0..4 + 8..12 -> union = 12)
        //    │   ├── 3 (sticky: experts 0..4 + 12..16 -> union = 16)
        //    │   │   ├── 6 (sticky: experts 0..4 + 16..20 -> union = 20)
        //    │   │   │   └── 10 (sticky: experts 0..4 + 20..24 -> union = 24 <= 24 -> ADMITTED!)
        //    │   │   └── 7 (cold: experts 40..48 -> union > 24 -> PRUNED!)
        //    │   └── 4 (cold: experts 48..56 -> PRUNED!)
        //    │       └── 8 (child of pruned 4: even with experts 0..8 -> MUST BE PRUNED!)
        //    └── 2 (cold: experts 56..64 -> +8 experts -> if after 1,3,6? Note topological order!)
        //    Wait: in topological order m = 0..12:
        //    Let's order nodes so sticky chain 0 -> 1 -> 2 -> 3 -> 4 is admitted (union = 24),
        //    while off-budget branches 5..11 activate cold experts up to 64 unique experts total!
        let desired_experts: [[usize; 8]; 12] = [
            [0, 1, 2, 3, 4, 5, 6, 7],           // m=0 (root): union = 8
            [0, 1, 2, 3, 8, 9, 10, 11],         // m=1 (p=0):  union = 12 (admitted)
            [64, 65, 66, 67, 68, 69, 70, 71],   // m=2 (p=0):  union = 20 (admitted)
            [0, 1, 2, 3, 12, 13, 14, 15],       // m=3 (p=1):  union = 24 (admitted, hits 24!)
            [24, 25, 26, 27, 28, 29, 30, 31],   // m=4 (p=1):  would be 32 > 24 (pruned!)
            [32, 33, 34, 35, 36, 37, 38, 39],   // m=5 (p=2):  would be 32 > 24 (pruned!)
            [0, 1, 8, 9, 12, 13, 14, 15],       // m=6 (p=3):  subset of union=24! (admitted!)
            [40, 41, 42, 43, 44, 45, 46, 47],   // m=7 (p=3):  would be 32 > 24 (pruned!)
            [0, 1, 2, 3, 4, 5, 6, 7],           // m=8 (p=4):  parent 4 was pruned -> MUST BE PRUNED!
            [48, 49, 50, 51, 52, 53, 54, 55],   // m=9 (p=6):  would be 32 > 24 (pruned!)
            [56, 57, 58, 59, 60, 61, 62, 63],   // m=10 (p=6): would be 32 > 24 (pruned!)
            [0, 2, 8, 10, 12, 14, 64, 66],      // m=11 (p=6): subset of union=24! (admitted!)
        ];

        let mut x_host = vec![0.0f32; m * d_model];
        for tok in 0..m {
            for c in 0..d_model {
                x_host[tok * d_model + c] = rand_normal(&mut rng) * 0.15;
            }
            for (rank, &exp_id) in desired_experts[tok].iter().enumerate() {
                let boost = 3.2 - (rank as f32) * 0.12;
                x_host[tok * d_model + exp_id] += boost;
                x_host[tok * d_model + exp_id + 128] += boost * 0.8;
            }
        }

        // Verify unconstrained unique experts >= 40 (here = 64 unique experts!).
        let mut unconstrained_set = HashSet::new();
        for tok in 0..m {
            let (ids, _) = host_router.route_topk8_ref(&x_host[tok * d_model..(tok + 1) * d_model]);
            for id in ids {
                unconstrained_set.insert(id);
            }
        }
        println!(
            "Unconstrained M={m} branching tree unique active experts = {} (must be >= 40)",
            unconstrained_set.len()
        );
        assert!(
            unconstrained_set.len() >= 40,
            "expected >= 40 unconstrained experts, got {}",
            unconstrained_set.len()
        );

        // 3. First run M = 1 single-token ground-truth MoE + LmHead on EVERY node so we know
        //    each node's exact M = 1 hidden output AND exact target greedy token!
        let mut y_single_all = vec![0.0f32; m * d_model];
        let mut single_argmax = vec![0u32; m];
        let mut single_logits_all = vec![vec![0.0f32; vocab_size]; m];
        for tok in 0..m {
            let single_tree = SpecTree::from_chain(100 + tok as u32, &[]);
            let d_x1 = nvfp4
                .stream()
                .clone_htod(&x_host[tok * d_model..(tok + 1) * d_model])
                .unwrap();
            let mut d_y1 = nvfp4.stream().alloc_zeros::<f32>(d_model).unwrap();
            let rep1 = verifier
                .verify_moe_layer_budgeted(
                    &nvfp4,
                    &gpu_router,
                    &gpu_gate,
                    &gpu_up,
                    &gpu_down,
                    &d_x1,
                    &mut d_y1,
                    &single_tree,
                    DEFAULT_MOE_EXPERT_BUDGET,
                    None,
                )
                .unwrap();
            assert_eq!(rep1.unique_expert_count, top_k as u32);
            let y1 = nvfp4.stream().clone_dtoh(&d_y1).unwrap();
            y_single_all[tok * d_model..(tok + 1) * d_model].copy_from_slice(&y1);

            let mut d_logits1 = nvfp4.stream().alloc_zeros::<f32>(vocab_size).unwrap();
            nvfp4
                .lm_head_two_stage(&gpu_lm, &d_y1, &mut d_logits1, 1, 256)
                .unwrap();
            let logits1 = nvfp4.stream().clone_dtoh(&d_logits1).unwrap();
            let best_tok = logits1
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .unwrap()
                .0 as u32;
            single_argmax[tok] = best_tok;
            single_logits_all[tok] = logits1;
        }

        // Build the M = 12 SpecTree with 12 distinct token IDs so `TokenExpertCache` maps each
        // token uniquely, matching the ground-truth greedy path 0 -> 1 -> 3 -> 6:
        let parents: [i8; 12] = [-1, 0, 0, 1, 1, 2, 3, 3, 4, 6, 6, 6];
        let mut used_toks = HashSet::new();
        let pick_distinct = |preferred: u32, used: &mut HashSet<u32>| -> u32 {
            let mut cand = preferred % (vocab_size as u32);
            while !used.insert(cand) {
                cand = (cand + 1) % (vocab_size as u32);
            }
            cand
        };
        let mut tree_tokens = [0u32; 12];
        // Reserve greedy-path tokens first so they get their exact `single_argmax` values!
        tree_tokens[1] = pick_distinct(single_argmax[0], &mut used_toks);
        tree_tokens[3] = pick_distinct(single_argmax[1], &mut used_toks);
        tree_tokens[6] = pick_distinct(single_argmax[3], &mut used_toks);
        // Reserve `single_argmax[6]` out of `tree_tokens[11]` so node 6 terminates cleanly at depth 3.
        used_toks.insert(single_argmax[6]);
        tree_tokens[0] = pick_distinct(42, &mut used_toks);
        for slot in [2usize, 4, 5, 7, 8, 9, 10, 11] {
            tree_tokens[slot] = pick_distinct(100 + slot as u32 * 13, &mut used_toks);
        }

        let nodes: Vec<(u32, i8)> = tree_tokens.into_iter().zip(parents).collect();
        let tree = SpecTree::from_nodes(&nodes);

        // 4. Execute M = 12 Two-Tier `verify_moe_layer_budgeted` with `E_max = 24` on RTX 5090!
        let d_x12 = nvfp4.stream().clone_htod(&x_host).unwrap();
        let mut d_y12 = nvfp4.stream().alloc_zeros::<f32>(m * d_model).unwrap();
        let report = verifier
            .verify_moe_layer_budgeted(
                &nvfp4,
                &gpu_router,
                &gpu_gate,
                &gpu_up,
                &gpu_down,
                &d_x12,
                &mut d_y12,
                &tree,
                DEFAULT_MOE_EXPERT_BUDGET,
                Some(&mut controller),
            )
            .unwrap();

        println!(
            "EB-MTP E_max=24 M={m}: unique_expert_count = {}, surviving = {}/{m}, alive_mask = {:?}",
            report.unique_expert_count,
            report.surviving_count(),
            report.alive_mask
        );
        assert!(
            report.unique_expert_count <= DEFAULT_MOE_EXPERT_BUDGET,
            "expected unique_expert_count <= 24, got {}",
            report.unique_expert_count
        );
        assert_eq!(report.alive_mask, vec![1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1]);

        // Verify TokenExpertCache learned exact u128 masks for surviving nodes, and Tier-1
        // `prepare_tree` subsequently prunes the raw M=12 tree within budget 24 on CPU!
        let (tier1_pruned, tier1_kept) = controller.prepare_tree(&tree, None);
        assert!(tier1_pruned.len() <= 7);
        assert!(tier1_kept.contains(&0) && tier1_kept.contains(&1) && tier1_kept.contains(&3));

        // 5. Verify every surviving node's hidden output matches M = 1 single-token execution (`cos > 0.99999`)!
        let y_budgeted = nvfp4.stream().clone_dtoh(&d_y12).unwrap();
        for tok in 0..m {
            let row_b = &y_budgeted[tok * d_model..(tok + 1) * d_model];
            if report.alive_mask[tok] != 0 {
                let row_s = &y_single_all[tok * d_model..(tok + 1) * d_model];
                let cos = cosine_similarity(row_s, row_b);
                println!("  surviving node {tok}: cos_vs_m1 = {cos:.8}");
                assert!(
                    cos > 0.99999,
                    "surviving node {tok} cos {cos} <= 0.99999 vs M=1"
                );
            } else {
                assert!(
                    row_b.iter().all(|&v| v == 0.0),
                    "pruned node {tok} output row must be zeroed"
                );
            }
        }

        // 6. Verify `verify_greedy` produces the 100% exact M = 1 target token sequence!
        let mut d_logits12 = nvfp4.stream().alloc_zeros::<f32>(m * vocab_size).unwrap();
        nvfp4
            .lm_head_two_stage(&gpu_lm, &d_y12, &mut d_logits12, m, 256)
            .unwrap();
        let logits12 = nvfp4.stream().clone_dtoh(&d_logits12).unwrap();
        let mut target_argmax12 = vec![0u32; m];
        for tok in 0..m {
            let slice = &logits12[tok * vocab_size..(tok + 1) * vocab_size];
            target_argmax12[tok] = slice
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .unwrap()
                .0 as u32;
        }

        let (accepted_greedy, greedy_path) =
            controller.verify_greedy(&tree, &target_argmax12, Some(&report.alive_mask));
        // Build exact M=1 greedy chain starting from root 0 along matching tree children:
        let (expected_greedy_sub, expected_sub_path) = {
            let (sub_t, map) = EbMtpController::compact_admitted_subtree(&tree, &report.alive_mask);
            let m1_sub_argmax: Vec<u32> = map.iter().map(|&idx| single_argmax[idx]).collect();
            let (acc, sp) = sub_t.verify_greedy(&m1_sub_argmax);
            let mapped: Vec<usize> = sp.into_iter().map(|i| map[i]).collect();
            (acc, mapped)
        };
        assert_eq!(accepted_greedy, expected_greedy_sub);
        assert_eq!(greedy_path, expected_sub_path);
        assert!(
            accepted_greedy.len() >= 2,
            "expected multi-token greedy acceptance >= 2 tokens, got {:?}",
            accepted_greedy
        );

        // Also explicitly verify that if a PRUNED child (node 9, alive=0) carries `target_argmax12[6]`,
        // `EbMtpController::verify_greedy` ignores pruned node 9 (whose logits are zeroed) and
        // still emits the exact `single_argmax` sequence!
        let mut collision_nodes = nodes.clone();
        collision_nodes[9].0 = target_argmax12[6];
        let collision_tree = SpecTree::from_nodes(&collision_nodes);
        let (acc_coll, path_coll) =
            controller.verify_greedy(&collision_tree, &target_argmax12, Some(&report.alive_mask));
        assert_eq!(acc_coll, expected_greedy_sub);
        assert!(!path_coll.contains(&9), "pruned node 9 must never be traversed");

        // 7. Verify `verify_stochastic` preserves the exact target distribution under EB-MTP pruning!
        //    (a) Full-vocab (V=512) deterministic parity against M=1 ground-truth subtree, and
        //    (b) 16-way Monte Carlo SpecInfer rejection sampling TVD < 0.015!
        let v_stoch = 16usize;
        let temp = 0.2f32;
        let p_vecs: Vec<Vec<f32>> = (0..m)
            .map(|tok| {
                if report.alive_mask[tok] != 0 {
                    softmax_f32(&logits12[tok * vocab_size..tok * vocab_size + v_stoch], temp)
                } else {
                    vec![1.0 / (v_stoch as f32); v_stoch]
                }
            })
            .collect();
        let p_root_exact = softmax_f32(&single_logits_all[0][..v_stoch], temp);

        let q_branch1 = softmax_f32(&single_logits_all[1][..v_stoch], 0.35);
        let q_branch2 = softmax_f32(&single_logits_all[2][..v_stoch], 0.45);
        let q_uniform = vec![1.0 / (v_stoch as f32); v_stoch];

        let sample_cat = |probs: &[f32], u: f32| -> u32 {
            let target = u.clamp(0.0, 0.999_999_94);
            let mut acc = 0.0f32;
            for (i, &p) in probs.iter().enumerate() {
                acc += p;
                if acc >= target {
                    return i as u32;
                }
            }
            (probs.len() - 1) as u32
        };

        let trials = 30_000usize;
        let mut counts = vec![0usize; v_stoch];
        for _ in 0..trials {
            let mut trial_nodes: Vec<(u32, i8)> = nodes
                .iter()
                .map(|&(t, p)| (t % (v_stoch as u32), p))
                .collect();
            trial_nodes[1].0 = sample_cat(&q_branch1, rand_uniform01(&mut rng));
            trial_nodes[2].0 = sample_cat(&q_branch2, rand_uniform01(&mut rng));
            let trial_tree = SpecTree::from_nodes(&trial_nodes);

            let mut q_refs: Vec<&[f32]> = vec![&q_uniform; m];
            q_refs[1] = &q_branch1;
            q_refs[2] = &q_branch2;
            let p_refs: Vec<&[f32]> = p_vecs.iter().map(Vec::as_slice).collect();

            let u_acc = [
                rand_uniform01(&mut rng),
                rand_uniform01(&mut rng),
                rand_uniform01(&mut rng),
                rand_uniform01(&mut rng),
            ];
            let u_res = [
                rand_uniform01(&mut rng),
                rand_uniform01(&mut rng),
                rand_uniform01(&mut rng),
                rand_uniform01(&mut rng),
            ];
            let (acc, path) = controller.verify_stochastic(
                &trial_tree,
                &p_refs,
                &q_refs,
                &u_acc,
                &u_res,
                Some(&report.alive_mask),
            );
            assert!(path.iter().all(|&idx| report.alive_mask[idx] != 0));
            counts[acc[0] as usize] += 1;
        }
        let tvd: f64 = (0..v_stoch)
            .map(|i| ((counts[i] as f64) / (trials as f64) - f64::from(p_root_exact[i])).abs())
            .sum::<f64>()
            * 0.5;
        println!("EB-MTP stochastic rejection sampling TVD vs exact M=1 target = {tvd:.5}");
        assert!(
            tvd < 0.015,
            "expected stochastic TVD < 0.015 vs exact M=1 target, got {tvd}"
        );
    }

    #[test]
    fn fast_mtp_head_drafts_tree_on_shared_paged_kv_and_rewinds_cleanly() {
        let ctx = CudaContext::new(0).expect("RTX 5090 CUDA context");
        let stream = ctx.default_stream();
        let nvfp4 =
            CudaNvFp4Runtime::for_context(&ctx, None).expect("compile sm_120a NVFP4 runtime");
        let verifier = CudaEbMtpVerifier::for_nvfp4(&nvfp4, None)
            .expect("compile sm_120a EB-MTP verifier");
        let mut controller = EbMtpController::with_default_budget();

        let n_layers = 2usize;
        let shared_kv_layer = 1usize;
        let n_q_heads = 8usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;
        let d_model = n_q_heads * head_dim; // 512
        let kv_dim = n_kv_heads * head_dim; // 128
        let inter_dim = 256usize;
        let vocab_size = 384usize;
        let rope_theta = 10_000.0f32;
        let rms_eps = 1e-5f32;
        let mut rng = 0xFA57_0012_2026_5090u64;

        // 1. Verify `FastMtpHeadDesc` + `SectionKind::FastMtpHead = 12` PLT2 container round-trip!
        let desc = FastMtpHeadDesc {
            num_draft_steps: 4,
            hidden_dim: d_model as u32,
            shared_kv_layer: shared_kv_layer as u32,
            expert_union_budget: DEFAULT_MOE_EXPERT_BUDGET,
            proj_prefix: "fast_mtp.".into(),
        };
        assert_eq!(SectionKind::FastMtpHead as u32, 12);
        {
            let hdr = Plt2Sections::new_v2_header(
                120,
                flags::HAS_FAST_MTP,
                n_layers as u32,
                d_model as u32,
                inter_dim as u32,
                vocab_size as u32,
            );
            let mut writer = Plt1Writer::new(hdr);
            Plt2Sections::write_fast_mtp_desc(&mut writer, &desc).unwrap();
            let mut cursor = Cursor::new(Vec::new());
            writer.write_to(&mut cursor).unwrap();
            cursor.set_position(0);
            let idx = Plt1Index::read_from(&mut cursor).unwrap();
            let decoded = FastMtpHeadWeightsHost::read_desc_section(&idx, &mut cursor)
                .unwrap()
                .expect("FastMtpHead section present");
            assert_eq!(decoded, desc);
        }

        // 2. Build shared embeddings, target 1-layer MoE + GQA weights, LmHeadTwoStage, and FastMtpHead!
        let embed_f32: Vec<f32> = (0..vocab_size * d_model)
            .map(|_| rand_normal(&mut rng) * 0.08)
            .collect();
        let embed_f16_host: Vec<u16> = embed_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let embed_f16_d = stream.clone_htod(&embed_f16_host).unwrap();

        let lm_f32: Vec<f32> = (0..vocab_size * d_model)
            .map(|_| rand_normal(&mut rng) * 0.07)
            .collect();
        let host_lm = LmHeadTwoStageHost::quantize(&lm_f32, vocab_size, d_model).unwrap();
        let gpu_lm = nvfp4.upload_lm_head_two_stage(&host_lm).unwrap();

        let q_quant = |rows: usize, cols: usize, rng: &mut u64| -> NvFp4TensorHost {
            let w: Vec<f32> = (0..rows * cols).map(|_| rand_normal(rng) * 0.05).collect();
            NvFp4TensorHost::quantize(&w, rows, cols).unwrap()
        };

        let host_mtp = FastMtpHeadWeightsHost {
            desc: desc.clone(),
            n_q_heads,
            n_kv_heads,
            head_dim,
            inter_dim,
            rope_theta,
            rms_eps,
            fc_fusion: q_quant(d_model, 2 * d_model, &mut rng),
            q_proj: q_quant(d_model, d_model, &mut rng),
            k_proj: q_quant(kv_dim, d_model, &mut rng),
            v_proj: q_quant(kv_dim, d_model, &mut rng),
            o_proj: q_quant(d_model, d_model, &mut rng),
            gate_proj: q_quant(inter_dim, d_model, &mut rng),
            up_proj: q_quant(inter_dim, d_model, &mut rng),
            down_proj: q_quant(d_model, inter_dim, &mut rng),
            trunk_norm: vec![1.0f32; d_model],
            embed_norm: vec![1.0f32; d_model],
            attn_norm: vec![1.0f32; d_model],
            ffn_norm: vec![1.0f32; d_model],
            final_norm: vec![1.0f32; d_model],
        };
        let mtp_rt = FastMtpHeadRuntime::upload(&nvfp4, &host_mtp, None)
            .expect("upload FastMtpHeadRuntime");

        // Test BOTH hot_tail_enabled = false (crossing 16-token boundary 30 -> 35!) and hot_tail_enabled = true!
        for hot_tail_enabled in [false, true] {
            let kv_cfg = PagedKvConfig {
                n_layers,
                n_q_heads,
                n_kv_heads,
                head_dim,
                max_pages: 64,
                max_seq_len: 512,
                format: KvPageFormat::K4V4Hadamard,
                hot_tail_enabled,
                default_splits: 2,
            };
            let mut arena = PagedKvArena::new(ctx.clone(), stream.clone(), kv_cfg, None)
                .expect("create PagedKvArena");
            let mut seq = arena.new_sequence().unwrap();

            // Prefill 30 prompt tokens (deliberately near 32-token page boundary!) across all layers.
            let prompt_len = 30usize;
            let prompt_tokens: Vec<i32> = (0..prompt_len as i32).map(|i| (i * 3 + 5) % 200).collect();
            let batch = arena.begin_append(&mut seq, &prompt_tokens).unwrap();
            for l in 0..n_layers {
                let k_pre: Vec<f32> = (0..prompt_len * kv_dim)
                    .map(|_| rand_normal(&mut rng) * 0.4)
                    .collect();
                let v_pre: Vec<f32> = (0..prompt_len * kv_dim)
                    .map(|_| rand_normal(&mut rng) * 0.4)
                    .collect();
                let d_k = stream.clone_htod(&k_pre).unwrap();
                let d_v = stream.clone_htod(&v_pre).unwrap();
                arena.append_layer_f32(l, &seq, &batch, &d_k, &d_v).unwrap();
            }

            // Snapshot pre-draft KV state & attention outputs across ALL layers!
            let used_pages_before = arena.allocator.used_pages();
            let radix_pages_before = arena.radix.cached_pages();
            let seq_len_before = seq.seq_len;
            let tokens_before = seq.tokens.clone();

            let probe_q_host: Vec<f32> = (0..d_model).map(|_| rand_normal(&mut rng) * 0.5).collect();
            let probe_q_d = stream.clone_htod(&probe_q_host).unwrap();
            let mut baseline_attn = Vec::with_capacity(n_layers);
            for l in 0..n_layers {
                let mut out_d = stream.alloc_zeros::<f32>(d_model).unwrap();
                arena
                    .flash_decode_layer(l, &seq, &probe_q_d, &mut out_d, 1, false)
                    .unwrap();
                baseline_attn.push(stream.clone_dtoh(&out_d).unwrap());
            }

            let trunk_host: Vec<f32> = (0..d_model).map(|_| rand_normal(&mut rng) * 0.3).collect();
            let trunk_d = stream.clone_htod(&trunk_host).unwrap();
            let root_token = 17u32;

            // 3A. Draft a 4-step Chain SpecTree & verify zero KV corruption after rewind!
            let (chain_tree, chain_scores) = mtp_rt
                .draft_tree(
                    &nvfp4,
                    &mut arena,
                    &mut seq,
                    &trunk_d,
                    root_token,
                    &embed_f16_d,
                    &gpu_lm,
                    FastMtpDraftMode::Chain,
                    Some(4),
                )
                .unwrap();
            assert_eq!(chain_tree.len(), 5);
            assert_eq!(chain_scores.len(), 5);
            assert_eq!(chain_tree.tokens[0], root_token);
            assert_eq!(seq.seq_len, seq_len_before);
            assert_eq!(seq.tokens, tokens_before);
            assert_eq!(arena.allocator.used_pages(), used_pages_before);
            assert_eq!(arena.radix.cached_pages(), radix_pages_before);

            // 3B. Draft a 4-step Top-2 Branching SpecTree & verify zero KV corruption after rewind!
            let (branch_tree, branch_scores) = mtp_rt
                .draft_tree(
                    &nvfp4,
                    &mut arena,
                    &mut seq,
                    &trunk_d,
                    root_token,
                    &embed_f16_d,
                    &gpu_lm,
                    FastMtpDraftMode::Top2Tree,
                    Some(4),
                )
                .unwrap();
            println!(
                "FastMtpHead (hot_tail={hot_tail_enabled}) drafted Top2Tree: {} nodes, depths={:?}",
                branch_tree.len(),
                branch_tree.depths
            );
            assert!(
                branch_tree.len() >= 6,
                "expected branching tree >= 6 nodes, got {}",
                branch_tree.len()
            );
            assert_eq!(*branch_tree.depths.iter().max().unwrap(), 4);
            assert_eq!(seq.seq_len, seq_len_before);
            assert_eq!(seq.tokens, tokens_before);
            assert_eq!(arena.allocator.used_pages(), used_pages_before);
            assert_eq!(arena.radix.cached_pages(), radix_pages_before);

            for l in 0..n_layers {
                let mut out_d = stream.alloc_zeros::<f32>(d_model).unwrap();
                arena
                    .flash_decode_layer(l, &seq, &probe_q_d, &mut out_d, 1, false)
                    .unwrap();
                let after = stream.clone_dtoh(&out_d).unwrap();
                let max_diff = baseline_attn[l]
                    .iter()
                    .zip(&after)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert_eq!(
                    max_diff, 0.0,
                    "zero KV corruption check failed on layer {l} (hot_tail={hot_tail_enabled}): max_diff={max_diff}"
                );
            }

            // 4. Full draft -> Tier-1 prepare -> Tier-2 target verify -> greedy accept -> commit cycle!
            let (prepared_tree, _) = controller.prepare_tree(&branch_tree, Some(&branch_scores));
            let m_ver = prepared_tree.len();

            // Target 1-layer GQA + 32-expert Top-8 MoE verifier using shared PagedKvArena!
            let target_router_f32: Vec<f32> = (0..32 * d_model)
                .map(|_| rand_normal(&mut rng) * 0.08)
                .collect();
            let target_router = nvfp4
                .upload_router_fp16(&RouterFp16Host::quantize(&target_router_f32, 32, d_model).unwrap())
                .unwrap();
            let target_gate = nvfp4
                .upload_moe_tensor(
                    &NvFp4MoeTensorHost::quantize(
                        &(0..32 * inter_dim * d_model)
                            .map(|_| rand_normal(&mut rng) * 0.05)
                            .collect::<Vec<_>>(),
                        32,
                        inter_dim,
                        d_model,
                    )
                    .unwrap(),
                )
                .unwrap();
            let target_up = nvfp4
                .upload_moe_tensor(
                    &NvFp4MoeTensorHost::quantize(
                        &(0..32 * inter_dim * d_model)
                            .map(|_| rand_normal(&mut rng) * 0.05)
                            .collect::<Vec<_>>(),
                        32,
                        inter_dim,
                        d_model,
                    )
                    .unwrap(),
                )
                .unwrap();
            let target_down = nvfp4
                .upload_moe_tensor(
                    &NvFp4MoeTensorHost::quantize(
                        &(0..32 * d_model * inter_dim)
                            .map(|_| rand_normal(&mut rng) * 0.05)
                            .collect::<Vec<_>>(),
                        32,
                        d_model,
                        inter_dim,
                    )
                    .unwrap(),
                )
                .unwrap();

            // Build token embeddings for `prepared_tree.tokens`, project Q/K/V, apply depth-aware RoPE,
            // run tree Flash-Decoding on PagedKvArena, then budgeted MoE + LmHeadTwoStage!
            let verify_step = |arena: &mut PagedKvArena,
                               seq: &mut SequenceKvState,
                               tree_in: &SpecTree,
                               ctrl: Option<&mut EbMtpController>|
             -> (Vec<u32>, MoeBudgetVerifyReport) {
                let m_n = tree_in.len();
                let base_pos = seq.seq_len;
                let mut x_in = vec![0.0f32; m_n * d_model];
                for (idx, &t) in tree_in.tokens.iter().enumerate() {
                    let off = (t as usize) * d_model;
                    for c in 0..d_model {
                        x_in[idx * d_model + c] = f16::from_bits(embed_f16_host[off + c]).to_f32();
                    }
                }
                let d_x = stream.clone_htod(&x_in).unwrap();
                let mut d_q = stream.alloc_zeros::<f32>(m_n * d_model).unwrap();
                let mut d_k = stream.alloc_zeros::<f32>(m_n * kv_dim).unwrap();
                let mut d_v = stream.alloc_zeros::<f32>(m_n * kv_dim).unwrap();
                nvfp4.nvfp4_gemv_dense(&mtp_rt.q_proj, &d_x, &mut d_q, m_n).unwrap();
                nvfp4.nvfp4_gemv_dense(&mtp_rt.k_proj, &d_x, &mut d_k, m_n).unwrap();
                nvfp4.nvfp4_gemv_dense(&mtp_rt.v_proj, &d_x, &mut d_v, m_n).unwrap();

                let positions: Vec<i32> = tree_in
                    .depths
                    .iter()
                    .map(|&d| (base_pos + d as usize) as i32)
                    .collect();
                let d_pos = stream.clone_htod(&positions).unwrap();
                let n_qh_i = n_q_heads as i32;
                let n_kvh_i = n_kv_heads as i32;
                let hdim_i = head_dim as i32;
                {
                    let mut br = stream.launch_builder(&mtp_rt.fn_rope);
                    br.arg(&mut d_q)
                        .arg(&mut d_k)
                        .arg(&d_pos)
                        .arg(&n_qh_i)
                        .arg(&n_kvh_i)
                        .arg(&hdim_i)
                        .arg(&rope_theta);
                    unsafe {
                        br.launch(LaunchConfig {
                            grid_dim: (n_q_heads as u32, m_n as u32, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .unwrap();
                }

                let saved_r = arena.radix.clone();
                let r_before = saved_r.cached_pages();
                let old_p = base_pos / super::super::paged_kv::PAGE_TOKENS;
                let toks_i32: Vec<i32> = tree_in.tokens.iter().map(|&t| t as i32).collect();
                let b_app = arena.begin_append(seq, &toks_i32).unwrap();
                let r_pid = if !arena.config().hot_tail_enabled
                    && arena.radix.cached_pages() > r_before
                {
                    Some(seq.block_table[old_p])
                } else {
                    None
                };
                for l in 0..n_layers {
                    arena.append_layer_f32(l, seq, &b_app, &d_k, &d_v).unwrap();
                }
                arena.set_tree_attn_mask(seq, &tree_in.attn_mask).unwrap();
                let mut d_attn = stream.alloc_zeros::<f32>(m_n * d_model).unwrap();
                arena
                    .flash_decode_layer(
                        shared_kv_layer,
                        seq,
                        &d_q,
                        &mut d_attn,
                        m_n,
                        m_n > 1,
                    )
                    .unwrap();
                if let Some(pid) = r_pid {
                    arena.allocator.release(pid);
                }
                arena.radix = saved_r;
                arena.rewind_to(seq, base_pos).unwrap();

                let mut d_moe_out = stream.alloc_zeros::<f32>(m_n * d_model).unwrap();
                let rep = verifier
                    .verify_moe_layer_budgeted(
                        &nvfp4,
                        &target_router,
                        &target_gate,
                        &target_up,
                        &target_down,
                        &d_attn,
                        &mut d_moe_out,
                        tree_in,
                        DEFAULT_MOE_EXPERT_BUDGET,
                        ctrl,
                    )
                    .unwrap();
                let mut d_logits = stream.alloc_zeros::<f32>(m_n * vocab_size).unwrap();
                nvfp4
                    .lm_head_two_stage(&gpu_lm, &d_moe_out, &mut d_logits, m_n, 256)
                    .unwrap();
                let logits = stream.clone_dtoh(&d_logits).unwrap();
                let argmax: Vec<u32> = (0..m_n)
                    .map(|r| {
                        logits[r * vocab_size..(r + 1) * vocab_size]
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                            .unwrap()
                            .0 as u32
                    })
                    .collect();
                (argmax, rep)
            };

            let (tree_argmax, ver_rep) = verify_step(
                &mut arena,
                &mut seq,
                &prepared_tree,
                Some(&mut controller),
            );
            assert!(ver_rep.unique_expert_count <= DEFAULT_MOE_EXPERT_BUDGET);
            assert_eq!(seq.seq_len, seq_len_before);

            let (accepted_toks, accepted_path) = controller.verify_greedy(
                &prepared_tree,
                &tree_argmax,
                Some(&ver_rep.alive_mask),
            );
            assert!(!accepted_toks.is_empty());
            assert_eq!(accepted_toks.len(), accepted_path.len());

            // Verify step-by-step M = 1 autoregressive parity along the accepted sequence!
            let mut cur_tok = root_token;
            for &exp_next in &accepted_toks {
                let m1_tree = SpecTree::from_chain(cur_tok, &[]);
                let (m1_argmax, _) = verify_step(&mut arena, &mut seq, &m1_tree, None);
                assert_eq!(m1_argmax[0], exp_next);
                // Commit `cur_tok` to KV to advance 1 step just like real decoding!
                let x1: Vec<f32> = (0..d_model)
                    .map(|c| f16::from_bits(embed_f16_host[(cur_tok as usize) * d_model + c]).to_f32())
                    .collect();
                let d_x1 = stream.clone_htod(&x1).unwrap();
                let mut d_q1 = stream.alloc_zeros::<f32>(d_model).unwrap();
                let mut d_k1 = stream.alloc_zeros::<f32>(kv_dim).unwrap();
                let mut d_v1 = stream.alloc_zeros::<f32>(kv_dim).unwrap();
                nvfp4.nvfp4_gemv_dense(&mtp_rt.q_proj, &d_x1, &mut d_q1, 1).unwrap();
                nvfp4.nvfp4_gemv_dense(&mtp_rt.k_proj, &d_x1, &mut d_k1, 1).unwrap();
                nvfp4.nvfp4_gemv_dense(&mtp_rt.v_proj, &d_x1, &mut d_v1, 1).unwrap();
                let d_p1 = stream.clone_htod(&[seq.seq_len as i32]).unwrap();
                {
                    let n_qh_i = n_q_heads as i32;
                    let n_kvh_i = n_kv_heads as i32;
                    let hdim_i = head_dim as i32;
                    let mut br = stream.launch_builder(&mtp_rt.fn_rope);
                    br.arg(&mut d_q1)
                        .arg(&mut d_k1)
                        .arg(&d_p1)
                        .arg(&n_qh_i)
                        .arg(&n_kvh_i)
                        .arg(&hdim_i)
                        .arg(&rope_theta);
                    unsafe {
                        br.launch(LaunchConfig {
                            grid_dim: (n_q_heads as u32, 1, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .unwrap();
                }
                let b_commit = arena.begin_append(&mut seq, &[cur_tok as i32]).unwrap();
                for l in 0..n_layers {
                    arena
                        .append_layer_f32(l, &seq, &b_commit, &d_k1, &d_v1)
                        .unwrap();
                }
                cur_tok = exp_next;
            }
            println!(
                "Full FastMtpHead draft -> EB-MTP verify (M={m_ver}) -> accept ({} tok) cycle matched M=1!",
                accepted_toks.len()
            );
        }
    }

    #[test]
    fn auto_eb_mtp_gate_allows_19k_to_64k_opencode_contexts() {
        assert_eq!(EAGLE3_MAX_AUTO_CONTEXT, 4_096);
        assert_eq!(EB_MTP_MAX_AUTO_CONTEXT, 65_536);

        // Two-Tier EB-MTP + PagedK4V4 stays enabled across 19k and 40k OpenCode agentic contexts!
        assert!(auto_eb_mtp_active(true, true, 2_048));
        assert!(auto_eb_mtp_active(true, true, 19_000));
        assert!(auto_eb_mtp_active(true, true, 40_000));
        assert!(auto_eb_mtp_active(true, true, 65_535));
        assert!(!auto_eb_mtp_active(true, true, 65_536));

        // Legacy EAGLE-3 contiguous-FP16 gate turns off at >= 4,096!
        assert!(auto_eagle3_active(true, true, 2_048));
        assert!(!auto_eagle3_active(true, true, 4_096));
        assert!(!auto_eagle3_active(true, true, 19_000));
        assert!(!auto_eagle3_active(true, true, 40_000));

        // Without drafter or without PagedK4V4 above 4k, EB-MTP gates off cleanly.
        assert!(!auto_eb_mtp_active(false, true, 19_000));
        assert!(!auto_eb_mtp_active(true, false, 19_000));
        assert!(!auto_eb_mtp_active(true, false, 40_000));
    }

    #[test]
    fn cache_aware_eb_mtp_384bit_admits_hot_free_and_preserves_root() {
        // E = 384 experts, expert 383 is cold, experts 0..64 are in resident_mask.
        let resident_mask: [u64; 6] = [u64::MAX, 0, 0, 0, 0, 0];

        // --- Part 1: Host Tier-1 `EbMtpController::prune_tree_cache_aware` ---
        let mut controller = EbMtpController::new(24, 8);
        // Root token 10 routes to cold expert 383 (bit 63 of word 5).
        let mut mask_root = [0u64; 6];
        mask_root[383 / 64] |= 1u64 << (383 % 64);
        controller.cache.observe(10, mask_root);

        // Child token 20 routes only to hot experts 0..8 (all inside resident_mask[0]).
        let mask_hot = [0x00FFu64, 0, 0, 0, 0, 0];
        controller.cache.observe(20, mask_hot);

        // Child token 30 routes to cold expert 300 (word 4, bit 44).
        let mut mask_cold_300 = [0u64; 6];
        mask_cold_300[300 / 64] |= 1u64 << (300 % 64);
        controller.cache.observe(30, mask_cold_300);

        // Grandchild token 40 (child of cold node 2) routes to hot experts 0..8,
        // but must be pruned when its parent (node 2) is pruned.
        controller.cache.observe(40, mask_hot);

        let mut tree = SpecTree::from_nodes(&[(10, -1), (20, 0), (30, 0), (40, 2)]);
        controller.prune_tree_cache_aware(&mut tree, &resident_mask, 0);

        // Root m=0 (token 10, cold expert 383) MUST STILL BE ADMITTED even with e_cold_max = 0!
        // Child m=1 (token 20, hot experts 0..8) MUST BE ADMITTED even with e_cold_max = 0!
        // Child m=2 (token 30, cold expert 300) and its child m=3 MUST BE PRUNED!
        assert_eq!(tree.tokens, vec![10, 20]);
        assert_eq!(tree.parents, vec![-1, 0]);

        // --- Part 2: Device Tier-2 384-bit `eb_mtp_router_budget_prune_k` on GPU ---
        let ctx = CudaContext::new(0).expect("CUDA context");
        let verifier = CudaEbMtpVerifier::for_context(&ctx, None)
            .expect("compile 384-bit EB-MTP router pruner");
        let stream = verifier.stream();

        let top_k = 4usize;
        let m_tokens = 4usize;
        let mut ids_host: Vec<i32> = vec![
            383, 0, 1, 2,       // m=0 (root): cold expert 383 + hot 0,1,2
            0, 1, 2, 3,         // m=1 (p=0):  only hot experts in 0..64
            300, 0, 1, 2,       // m=2 (p=0):  cold expert 300 -> pruned when e_cold_max = 0
            0, 1, 2, 3,         // m=3 (p=2):  parent 2 pruned -> must be pruned
        ];
        let weights_host: Vec<f32> = vec![0.25; m_tokens * top_k];
        let parents_host: Vec<i8> = vec![-1, 0, 0, 2];

        let mut ids_d = stream.clone_htod(&ids_host).unwrap();
        let mut weights_d = stream.clone_htod(&weights_host).unwrap();
        let parents_d = stream.clone_htod(&parents_host).unwrap();
        let mut alive_d = stream.clone_htod(&[1u8; 4]).unwrap();
        let mut unique_d = stream.alloc_zeros::<u32>(1).unwrap();
        let mut observed_d = stream.alloc_zeros::<u64>(m_tokens * 6).unwrap();
        let resident_d = stream.clone_htod(&resident_mask).unwrap();

        verifier
            .launch_router_budget_prune(
                &mut ids_d,
                &mut weights_d,
                &parents_d,
                &mut alive_d,
                &mut unique_d,
                &mut observed_d,
                &resident_d,
                m_tokens,
                top_k,
                24, // e_total_max
                0,  // e_cold_max = 0
                false,
            )
            .unwrap();

        let alive = stream.clone_dtoh(&alive_d).unwrap();
        let observed = stream.clone_dtoh(&observed_d).unwrap();
        let ids_after = stream.clone_dtoh(&ids_d).unwrap();
        let weights_after = stream.clone_dtoh(&weights_d).unwrap();

        assert_eq!(alive, vec![1, 1, 0, 0]);
        // Expert 383 must map cleanly into word 5 bit 63 without overflow/UB.
        assert_eq!(observed[5], 1u64 << 63);
        assert_eq!(observed[0], 0b111u64);
        // Pruned node m=2 must have -1 expert IDs and 0.0 weights.
        assert_eq!(&ids_after[2 * top_k..3 * top_k], &[-1, -1, -1, -1]);
        assert_eq!(&weights_after[2 * top_k..3 * top_k], &[0.0, 0.0, 0.0, 0.0]);

        // Now raise e_cold_max = 2: cold union {383, 300} has popcount 2 <= 2 -> m=2 and m=3 admitted!
        ids_host[2 * top_k] = 300;
        let mut ids_d2 = stream.clone_htod(&ids_host).unwrap();
        let mut weights_d2 = stream.clone_htod(&weights_host).unwrap();
        let mut alive_d2 = stream.clone_htod(&[1u8; 4]).unwrap();
        verifier
            .launch_router_budget_prune(
                &mut ids_d2,
                &mut weights_d2,
                &parents_d,
                &mut alive_d2,
                &mut unique_d,
                &mut observed_d,
                &resident_d,
                m_tokens,
                top_k,
                24,
                2, // e_cold_max = 2
                false,
            )
            .unwrap();
        let alive2 = stream.clone_dtoh(&alive_d2).unwrap();
        assert_eq!(alive2, vec![1, 1, 1, 1]);
    }
}

