//! Tier 3: `PLT2` `LayerGraphIr` Hybrid Runtime (`3:1 Gated-DeltaNet` L2-resident `BF16` engine +
//! `4k`-stride DDR5 prefix checkpoints + `PagedK4V4` / `PagedFp8` GQA + `AbsorbedMla` +
//! `DenseSwiGlu` / `SparseMoe` / `SharedPlusSparseMoe` + `Engram` DDR5 conditional memory +
//! persistent `CudaGraph` decode capture/replay).

use super::{
    cache,
    eb_mtp::{EbMtpController, FastMtpDraftMode, FastMtpHeadRuntime},
    engram::{
        CudaEngramMemory, EngramHostBundle, EngramInjectWeightsHost, PinnedHostStaging,
        RawCudaEvent,
    },
    engram_store::EngramBackingStore,
    failure,
    moe_cache::MoeExpertCache,
    nvfp4::{
        CudaLmHeadTwoStage, CudaNvFp4MoeTensor, CudaNvFp4Runtime, CudaNvFp4Tensor, CudaRouterFp16,
    },
    nvrtc,
    paged_kv::{HOT_TAIL_CAP, KvPageFormat, PAGE_TOKENS, PagedKvArena, PagedKvConfig, SequenceKvState},
    split_memory::SplitMoeLayerRuntime,
};
use crate::{
    Error, Result,
    nvfp4::{LmHeadTwoStageHost, NvFp4MoeTensorHost, NvFp4TensorHost, RouterFp16Host},
    plt2::{EngramTableDesc, FfnKind, KvQuantPolicy, LayerDescriptor, LayerGraphIr, SeqMixerKind},
    speculative::{SpecTree, SuffixDrafter},
};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, LaunchConfig,
        PushKernelArg, sys,
    },
    nvrtc::CompileOptions,
};
use std::{ffi::c_void, path::Path, sync::Arc};

/// Chunk size (`C = 64`) for linear-time `O(S)` WY chunkwise `GatedDeltaNet` prefill and
/// multi-token causal `PagedKvArena` prefill batches.
pub const DELTANET_PREFILL_CHUNK: usize = 64;

const PLT2_RUNTIME_CU_SRC: &str = r#"
typedef unsigned char p2_u8;
typedef unsigned short p2_u16;
typedef unsigned int p2_u32;
typedef unsigned long long p2_u64;

#define P2_CHUNK_C 64

// -----------------------------------------------------------------------------
// Low-level IEEE FP16 & BF16 PTX Conversions + Warp Reductions
// -----------------------------------------------------------------------------

__device__ __forceinline__ float p2_f16_to_f32(p2_u16 h) {
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h));
    return v;
}

__device__ __forceinline__ p2_u16 p2_f32_to_f16(float v) {
    p2_u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

__device__ __forceinline__ float2 p2_f16x2_to_f32x2(p2_u32 packed) {
    float lo, hi;
    asm("{.reg .f16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h;}"
        : "=f"(lo), "=f"(hi) : "r"(packed));
    return make_float2(lo, hi);
}

__device__ __forceinline__ p2_u16 p2_f32_to_bf16(float v) {
#if __CUDA_ARCH__ >= 800
    p2_u16 out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(v));
    return out;
#else
    p2_u32 bits = __float_as_uint(v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC0u;
    }
    p2_u32 lsb = (bits >> 16) & 1u;
    return (p2_u16)((bits + 0x7FFFu + lsb) >> 16);
#endif
}

__device__ __forceinline__ float p2_bf16_to_f32(p2_u16 b) {
    return __uint_as_float(((p2_u32)b) << 16);
}

__device__ __forceinline__ float p2_round_bf16(float v) {
    return p2_bf16_to_f32(p2_f32_to_bf16(v));
}

__device__ __forceinline__ float p2_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float p2_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float p2_warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float p2_warp_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
    }
    return v;
}

// -----------------------------------------------------------------------------
// 1. Common Elementwise, Embedding, RMSNorm & Router Kernels
// -----------------------------------------------------------------------------

extern "C" __global__ void plt2_prepare_decode_seq_k(
    const int *__restrict__ ctrl_d,
    int *__restrict__ seq_len_d
) {
    if (threadIdx.x == 0) {
        seq_len_d[0] = ctrl_d[1] + 1;
    }
}

extern "C" __global__ void __launch_bounds__(256)
plt2_embed_batch_f16_k(
    const p2_u16 *__restrict__ embd_f16,
    const int *__restrict__ tokens_d,
    float *__restrict__ x_out,
    int d_model,
    int vocab_size,
    int m_tokens
) {
    const int col = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int m = (int)blockIdx.y;
    if (col >= d_model || m >= m_tokens) return;
    int tok = tokens_d[m];
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;
    x_out[(size_t)m * (size_t)d_model + (size_t)col] =
        p2_f16_to_f32(embd_f16[(size_t)tok * (size_t)d_model + (size_t)col]);
}

extern "C" __global__ void __launch_bounds__(256)
plt2_rmsnorm_k(
    const float *__restrict__ x,
    const float *__restrict__ gamma,
    float *__restrict__ y,
    int d_model,
    float eps
) {
    __shared__ float s_red[8];
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float *xr = x + (size_t)m * (size_t)d_model;
    float *yr = y + (size_t)m * (size_t)d_model;

    float sq = 0.0f;
    for (int i = tid; i < d_model; i += 256) {
        float v = xr[i];
        sq += v * v;
    }
    sq = p2_warp_sum(sq);
    if (lane == 0) s_red[warp_id] = sq;
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = p2_warp_sum(v);
        if (lane == 0) s_red[0] = rsqrtf(v / (float)d_model + eps);
    }
    __syncthreads();

    const float scale = s_red[0];
    for (int i = tid; i < d_model; i += 256) {
        yr[i] = xr[i] * scale * gamma[i];
    }
}

// RMSNorm for PLT2 files converted with R_1 folding (`FOLDED_RESIDUAL_RHT`):
// the converter folded `W * diag(s) * H_256` into every residual-input
// projection (QKV, gate/up, router, LM head), so the runtime feeds them
// `y = H_256 * (gamma' * rmsnorm(x))` with `gamma' = gamma * s` (or `s` alone
// when `FOLDED_RMSNORM` also folded gamma). Same launch shape as
// `plt2_rmsnorm_k`: one 256-thread block per row; d_model % 256 == 0.
extern "C" __global__ void __launch_bounds__(256)
plt2_rmsnorm_r1_k(
    const float *__restrict__ x,
    const float *__restrict__ gamma,
    float *__restrict__ y,
    int d_model,
    float eps
) {
    __shared__ float s_red[8];
    __shared__ float s_h[256];
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float *xr = x + (size_t)m * (size_t)d_model;
    float *yr = y + (size_t)m * (size_t)d_model;

    float sq = 0.0f;
    for (int i = tid; i < d_model; i += 256) {
        float v = xr[i];
        sq += v * v;
    }
    sq = p2_warp_sum(sq);
    if (lane == 0) s_red[warp_id] = sq;
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = p2_warp_sum(v);
        if (lane == 0) s_red[0] = rsqrtf(v / (float)d_model + eps);
    }
    __syncthreads();

    const float scale = s_red[0];
    for (int base = 0; base < d_model; base += 256) {
        const int i = base + tid;
        float v = xr[i] * scale * gamma[i];
        // Orthonormal FWHT-256 (Sylvester order, 1/16), matching
        // `nvfp4::fwht256_slice` used by the converter.
        for (int h = 1; h < 256; h <<= 1) {
            s_h[tid] = v;
            __syncthreads();
            const float other = s_h[tid ^ h];
            v = (tid & h) ? (other - v) : (v + other);
            __syncthreads();
        }
        yr[i] = v * 0.0625f;
    }
}

extern "C" __global__ void __launch_bounds__(256)
plt2_residual_add_k(
    float *__restrict__ x,
    const float *__restrict__ delta,
    int n_elems
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n_elems) {
        x[idx] += delta[idx];
    }
}

extern "C" __global__ void __launch_bounds__(256)
plt2_swiglu_k(
    const float *__restrict__ gate,
    const float *__restrict__ up,
    float *__restrict__ out,
    int n_elems
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n_elems) {
        out[idx] = p2_silu(gate[idx]) * up[idx];
    }
}

extern "C" __global__ void __launch_bounds__(256)
plt2_shared_expert_gate_k(
    const float *__restrict__ norm_x,
    const p2_u16 *__restrict__ gate_w_f16,
    float *__restrict__ shared_out,
    int d_model
) {
    __shared__ float s_red[8];
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float *nx = norm_x + (size_t)m * (size_t)d_model;
    float *so = shared_out + (size_t)m * (size_t)d_model;

    float dot = 0.0f;
    for (int i = tid; i < d_model; i += 256) {
        dot = fmaf(p2_f16_to_f32(gate_w_f16[i]), nx[i], dot);
    }
    dot = p2_warp_sum(dot);
    if (lane == 0) s_red[warp_id] = dot;
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = p2_warp_sum(v);
        if (lane == 0) s_red[0] = p2_sigmoid(v);
    }
    __syncthreads();

    const float g = s_red[0];
    for (int i = tid; i < d_model; i += 256) {
        so[i] *= g;
    }
}

// General FP16 Router for arbitrary 1 <= top_k <= 32 (used when top_k != 8).
extern "C" __global__ void __launch_bounds__(256)
plt2_router_fp16_topk_general_k(
    const p2_u16 *__restrict__ router_f16,
    const float *__restrict__ x,
    int *__restrict__ out_ids,
    float *__restrict__ out_weights,
    int n_experts,
    int d_model,
    int top_k
) {
    extern __shared__ float smem[];
    float *s_x = smem;
    float *s_scores = smem + d_model;

    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float *xr = x + (size_t)m * (size_t)d_model;
    for (int i = tid; i < d_model; i += 256) {
        s_x[i] = xr[i];
    }
    __syncthreads();

    for (int e = warp_id; e < n_experts; e += 8) {
        const p2_u16 *rw = router_f16 + (size_t)e * (size_t)d_model;
        float acc = 0.0f;
        for (int j = lane; j < d_model; j += 32) {
            acc = fmaf(p2_f16_to_f32(rw[j]), s_x[j], acc);
        }
        acc = p2_warp_sum(acc);
        if (lane == 0) s_scores[e] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        int *ids = out_ids + (size_t)m * (size_t)top_k;
        float *wts = out_weights + (size_t)m * (size_t)top_k;
        float max_s = -1.0e30f;
        for (int sel = 0; sel < top_k; ++sel) {
            int best_e = -1;
            float best_v = -1.0e30f;
            for (int e = 0; e < n_experts; ++e) {
                float sv = s_scores[e];
                if (best_e < 0 || sv > best_v) {
                    best_v = sv;
                    best_e = e;
                }
            }
            ids[sel] = best_e;
            wts[sel] = best_v;
            if (sel == 0) max_s = best_v;
            s_scores[best_e] = -3.4e38f;
        }
        float sum_exp = 0.0f;
        for (int sel = 0; sel < top_k; ++sel) {
            float ev = expf(wts[sel] - max_s);
            wts[sel] = ev;
            sum_exp += ev;
        }
        float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : (1.0f / (float)top_k);
        for (int sel = 0; sel < top_k; ++sel) {
            wts[sel] *= inv;
        }
    }
}

// -----------------------------------------------------------------------------
// 2. GQA Softmax & Sliding-Window Helpers (QK-Norm + NeoX RoPE + Dev Hot-Ring)
// -----------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(128)
plt2_qk_norm_rope_k(
    float *__restrict__ q,
    float *__restrict__ k,
    const float *__restrict__ q_norm,
    const float *__restrict__ k_norm,
    const int *__restrict__ ctrl_d,
    int start_pos,
    int use_dev_pos,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int rotary_dim,
    int has_qk_norm,
    int rope_neox,
    float rms_eps,
    float rope_theta
) {
    __shared__ float s_vec[256];
    __shared__ float s_red[4];

    const int head_combo = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const bool is_q = head_combo < n_q_heads;
    const int h = is_q ? head_combo : (head_combo - n_q_heads);
    const int n_h = is_q ? n_q_heads : n_kv_heads;
    float *vec = (is_q ? q : k) + ((size_t)m * (size_t)n_h + (size_t)h) * (size_t)head_dim;
    const float *nw = is_q ? q_norm : k_norm;

    float sq = 0.0f;
    for (int d = tid; d < head_dim; d += 128) {
        float v = vec[d];
        s_vec[d] = v;
        sq += v * v;
    }

    if (has_qk_norm) {
        sq = p2_warp_sum(sq);
        if (lane == 0) s_red[warp_id] = sq;
        __syncthreads();
        if (warp_id == 0) {
            float v = (lane < 4) ? s_red[lane] : 0.0f;
            v = p2_warp_sum(v);
            if (lane == 0) s_red[0] = rsqrtf(v / (float)head_dim + rms_eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];
        for (int d = tid; d < head_dim; d += 128) {
            s_vec[d] = s_vec[d] * inv_rms * nw[d];
        }
    }
    __syncthreads();

    const int abs_pos = (use_dev_pos ? ctrl_d[1] : start_pos) + m;
    const int half_rot = rotary_dim >> 1;
    for (int i = tid; i < half_rot; i += 128) {
        float exponent = (-2.0f * (float)i) / (float)rotary_dim;
        float freq = powf(rope_theta, exponent);
        float angle = (float)abs_pos * freq;
        float cs = cosf(angle);
        float sn = sinf(angle);
        if (rope_neox) {
            float x0 = s_vec[i];
            float x1 = s_vec[i + half_rot];
            vec[i]            = x0 * cs - x1 * sn;
            vec[i + half_rot] = x0 * sn + x1 * cs;
        } else {
            float x0 = s_vec[2 * i];
            float x1 = s_vec[2 * i + 1];
            vec[2 * i]     = x0 * cs - x1 * sn;
            vec[2 * i + 1] = x0 * sn + x1 * cs;
        }
    }
    for (int d = rotary_dim + tid; d < head_dim; d += 128) {
        vec[d] = s_vec[d];
    }
}

// CUDA-Graph safe single-token append into SequenceKvState's 64-token FP16 hot-tail ring.
extern "C" __global__ void __launch_bounds__(128)
plt2_append_hot_f16_dev_k(
    const float *__restrict__ k_new,
    const float *__restrict__ v_new,
    p2_u16 *__restrict__ hot_k_f16,
    p2_u16 *__restrict__ hot_v_f16,
    const int *__restrict__ ctrl_d,
    int n_kv_heads,
    int head_dim
) {
    const int kv_h = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (kv_h >= n_kv_heads) return;

    const int ring_slot = ctrl_d[1] & 63;
    const size_t src_off = (size_t)kv_h * (size_t)head_dim;
    const size_t dst_off = ((size_t)ring_slot * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;

    for (int d = tid; d < head_dim; d += 128) {
        hot_k_f16[dst_off + d] = p2_f32_to_f16(k_new[src_off + d]);
        hot_v_f16[dst_off + d] = p2_f32_to_f16(v_new[src_off + d]);
    }
}

// Exact sliding-window attention over the FP16 64-token hot-tail ring when window_tokens <= 64.
extern "C" __global__ void __launch_bounds__(32)
plt2_sliding_window_hot_attn_k(
    const float *__restrict__ q,
    const p2_u16 *__restrict__ hot_k_f16,
    const p2_u16 *__restrict__ hot_v_f16,
    const int *__restrict__ seq_len_d,
    float *__restrict__ out,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int window_tokens,
    int m_tokens
) {
    const int q_h = (int)blockIdx.x;
    const int m_row = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    if (q_h >= n_q_heads || m_row >= m_tokens) return;

    const int gqa_group = n_q_heads / n_kv_heads;
    const int kv_h = q_h / gqa_group;
    const int seq_len = seq_len_d[0];
    const int q_pos = (seq_len - m_tokens) + m_row;
    const int start_t = (q_pos + 1 > window_tokens) ? (q_pos + 1 - window_tokens) : 0;
    const float scale = rsqrtf((float)head_dim);

    const float *q_vec = q + ((size_t)m_row * (size_t)n_q_heads + (size_t)q_h) * (size_t)head_dim;
    float q_reg[8];
    float acc_o[8];
    const int elems_per_lane = head_dim >> 5;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        q_reg[c] = (c < elems_per_lane) ? q_vec[lane * elems_per_lane + c] : 0.0f;
        acc_o[c] = 0.0f;
    }

    float max_s = -1.0e30f;
    float sum_l = 0.0f;
    for (int t = start_t; t <= q_pos; ++t) {
        const int slot = t & 63;
        const size_t kv_off = ((size_t)slot * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < elems_per_lane) {
                dot += q_reg[c] * p2_f16_to_f32(hot_k_f16[kv_off + lane * elems_per_lane + c]);
            }
        }
        dot = p2_warp_sum(dot) * scale;
        float new_max = fmaxf(max_s, dot);
        float exp_old = expf(max_s - new_max);
        float exp_new = expf(dot - new_max);
        sum_l = sum_l * exp_old + exp_new;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < elems_per_lane) {
                float vv = p2_f16_to_f32(hot_v_f16[kv_off + lane * elems_per_lane + c]);
                acc_o[c] = acc_o[c] * exp_old + exp_new * vv;
            }
        }
        max_s = new_max;
    }

    float inv_l = (sum_l > 0.0f) ? (1.0f / sum_l) : 0.0f;
    float *o_vec = out + ((size_t)m_row * (size_t)n_q_heads + (size_t)q_h) * (size_t)head_dim;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < elems_per_lane) {
            o_vec[lane * elems_per_lane + c] = acc_o[c] * inv_l;
        }
    }
}

// -----------------------------------------------------------------------------
// 3. SeqMixerKind::GatedDeltaNet (L2-Resident BF16 State + Chunkwise C=64 WY)
// -----------------------------------------------------------------------------

// Causal Conv1D + SiLU + Q/K L2-norm + Alpha/Beta Gate Computation (used for M > 8
// chunkwise prefill and when n_v_heads != n_qk_heads).
extern "C" __global__ void __launch_bounds__(256)
deltanet_conv_gates_prep_k(
    float *__restrict__ qkv,                  // [M, qkv_channels] in-place
    float *__restrict__ conv_hist,            // [qkv_channels, conv_kernel - 1]
    const float *__restrict__ conv_weight,    // [qkv_channels, conv_kernel]
    const float *__restrict__ norm_x,         // [M, d_model]
    const p2_u16 *__restrict__ w_ab_f16,      // [2 * n_v_heads, d_model] FP16
    const float *__restrict__ dt_bias,        // [n_v_heads]
    const float *__restrict__ a_decay,        // [n_v_heads]
    float *__restrict__ ab_out,               // [M, 2 * n_v_heads] (alpha_t, beta_t)
    int m_tokens,
    int qkv_channels,
    int conv_kernel,
    int d_model,
    int n_v_heads
) {
    const int ch = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch < qkv_channels) {
        const int hist_len = conv_kernel - 1;
        float *h = conv_hist + (size_t)ch * (size_t)hist_len;
        const float *w = conv_weight + (size_t)ch * (size_t)conv_kernel;
        for (int t = 0; t < m_tokens; ++t) {
            float x = qkv[(size_t)t * (size_t)qkv_channels + (size_t)ch];
            float sum = x * w[hist_len];
            for (int p = 0; p < hist_len; ++p) {
                sum = fmaf(h[p], w[p], sum);
            }
            for (int p = 0; p + 1 < hist_len; ++p) {
                h[p] = h[p + 1];
            }
            if (hist_len > 0) {
                h[hist_len - 1] = x;
            }
            qkv[(size_t)t * (size_t)qkv_channels + (size_t)ch] = p2_silu(sum);
        }
    }

    // First 2 * n_v_heads warps across grid also compute alpha/beta gates? Separate small kernel
    // avoids thread-count coupling when qkv_channels is small; keep gate computation clean below.
    (void)norm_x; (void)w_ab_f16; (void)dt_bias; (void)a_decay; (void)ab_out; (void)d_model; (void)n_v_heads;
}

extern "C" __global__ void __launch_bounds__(128)
deltanet_l2_and_gates_k(
    float *__restrict__ qkv,                  // [M, qkv_channels]
    const float *__restrict__ norm_x,         // [M, d_model]
    const p2_u16 *__restrict__ w_ab_f16,      // [2 * n_v_heads, d_model]
    const float *__restrict__ dt_bias,        // [n_v_heads]
    const float *__restrict__ a_decay,        // [n_v_heads]
    float *__restrict__ ab_out,               // [M, 2 * n_v_heads]
    int qkv_channels,
    int n_qk_heads,
    int n_v_heads,
    int state_dim,
    int d_model,
    float eps
) {
    __shared__ float s_red[4];
    const int item = (int)blockIdx.x; // [0 .. 2*n_qk_heads + 2*n_v_heads)
    const int t = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int n_qk_vecs = 2 * n_qk_heads;
    if (item < n_qk_vecs) {
        float *head = qkv + (size_t)t * (size_t)qkv_channels + (size_t)item * (size_t)state_dim;
        float sq = 0.0f;
        for (int i = tid; i < state_dim; i += 128) {
            float v = head[i];
            sq += v * v;
        }
        sq = p2_warp_sum(sq);
        if (lane == 0) s_red[warp_id] = sq;
        __syncthreads();
        if (warp_id == 0) {
            float v = (lane < 4) ? s_red[lane] : 0.0f;
            v = p2_warp_sum(v);
            if (lane == 0) s_red[0] = rsqrtf(v + eps);
        }
        __syncthreads();
        const float scale = s_red[0];
        for (int i = tid; i < state_dim; i += 128) {
            head[i] *= scale;
        }
    } else {
        const int g_idx = item - n_qk_vecs; // 0 .. 2 * n_v_heads
        const p2_u16 *w_row = w_ab_f16 + (size_t)g_idx * (size_t)d_model;
        const float *nx = norm_x + (size_t)t * (size_t)d_model;
        float dot = 0.0f;
        for (int j = tid; j < d_model; j += 128) {
            dot = fmaf(p2_f16_to_f32(w_row[j]), nx[j], dot);
        }
        dot = p2_warp_sum(dot);
        if (lane == 0) s_red[warp_id] = dot;
        __syncthreads();
        if (warp_id == 0) {
            float v = (lane < 4) ? s_red[lane] : 0.0f;
            v = p2_warp_sum(v);
            if (lane == 0) {
                if (g_idx < n_v_heads) {
                    float u = v + dt_bias[g_idx];
                    float sp = (u > 20.0f) ? u : log1pf(expf(u));
                    ab_out[(size_t)t * (size_t)(2 * n_v_heads) + (size_t)g_idx] =
                        expf(sp * a_decay[g_idx]);
                } else {
                    ab_out[(size_t)t * (size_t)(2 * n_v_heads) + (size_t)g_idx] =
                        p2_sigmoid(v);
                }
            }
        }
    }
}

// Compile-time specialized BF16 Recurrent Step (M = 1..8):
// Keeps S_h[D_STATE, D_STATE] in FP32 warp registers with ZERO local-memory spills,
// fuses Conv1D + Q/K L2-norm + Alpha/Beta gates when `fused_prep == 1` (n_v_heads == n_qk_heads),
// updates BF16 recurrent state, and computes o_t = RMSNorm(S_t q_t / sqrt(d)) * SiLU(z_t) in O(1)!
template <int D_STATE>
__device__ __forceinline__ void deltanet_step_bf16_impl(
    float *__restrict__ qkv,                  // [M, qkv_channels]
    const float *__restrict__ z,              // [M, n_v_heads * D_STATE]
    const float *__restrict__ norm_x,         // [M, d_model]
    const p2_u16 *__restrict__ w_ab_f16,      // [2 * n_v_heads, d_model]
    const float *__restrict__ dt_bias,        // [n_v_heads]
    const float *__restrict__ a_decay,        // [n_v_heads]
    float *__restrict__ conv_hist,            // [qkv_channels, conv_kernel - 1]
    const float *__restrict__ conv_weight,    // [qkv_channels, conv_kernel]
    const float *__restrict__ ssm_norm,       // [D_STATE]
    const float *__restrict__ ab_precomp,     // [M, 2 * n_v_heads] (used when fused_prep == 0)
    p2_u16 *__restrict__ state_bf16,          // [n_v_heads, D_STATE, D_STATE]
    float *__restrict__ out,                  // [M, n_v_heads * D_STATE]
    int m_tokens,
    int n_v_heads,
    int n_qk_heads,
    int conv_kernel,
    int d_model,
    int fused_prep,
    float rms_eps
) {
    constexpr int ROWS_PER_WARP = D_STATE / 8;
    constexpr int COLS_PER_LANE = D_STATE / 32;

    __shared__ float s_q[D_STATE];
    __shared__ float s_k[D_STATE];
    __shared__ float s_v[D_STATE];
    __shared__ float s_m[D_STATE];
    __shared__ float s_red[8];
    __shared__ float s_ab[2];

    const int h = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int v_per_qk = n_v_heads / n_qk_heads;
    const int h_qk = h / v_per_qk;
    const int qk_dim = n_qk_heads * D_STATE;
    const int v_dim = n_v_heads * D_STATE;
    const int qkv_channels = 2 * qk_dim + v_dim;
    const float inv_sqrt_d = rsqrtf((float)D_STATE);

    p2_u16 *S_head = state_bf16 + (size_t)h * (size_t)(D_STATE * D_STATE);

    // 1. Load BF16 recurrent state [D_STATE, D_STATE] into FP32 warp registers.
    float s_reg[ROWS_PER_WARP][COLS_PER_LANE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int row = warp_id * ROWS_PER_WARP + r;
        const size_t row_off = (size_t)row * (size_t)D_STATE + (size_t)(lane * COLS_PER_LANE);
        #pragma unroll
        for (int c = 0; c < COLS_PER_LANE; ++c) {
            s_reg[r][c] = p2_bf16_to_f32(S_head[row_off + c]);
        }
    }

    for (int t = 0; t < m_tokens; ++t) {
        if (fused_prep) {
            // Fused causal Conv1D + SiLU on head h's (q, k, v) channels (3 * D_STATE <= 384).
            const int hist_len = conv_kernel - 1;
            for (int loc = tid; loc < 3 * D_STATE; loc += 256) {
                const int sub = loc / D_STATE; // 0=q, 1=k, 2=v
                const int idx = loc - sub * D_STATE;
                const int ch = (sub == 0)
                    ? (h_qk * D_STATE + idx)
                    : ((sub == 1) ? (qk_dim + h_qk * D_STATE + idx) : (2 * qk_dim + h * D_STATE + idx));
                float *hc = conv_hist + (size_t)ch * (size_t)hist_len;
                const float *wc = conv_weight + (size_t)ch * (size_t)conv_kernel;
                float x_raw = qkv[(size_t)t * (size_t)qkv_channels + (size_t)ch];
                float acc = x_raw * wc[hist_len];
                for (int p = 0; p < hist_len; ++p) {
                    acc = fmaf(hc[p], wc[p], acc);
                }
                for (int p = 0; p + 1 < hist_len; ++p) {
                    hc[p] = hc[p + 1];
                }
                if (hist_len > 0) {
                    hc[hist_len - 1] = x_raw;
                }
                float val = p2_silu(acc);
                if (sub == 0) s_q[idx] = val;
                else if (sub == 1) s_k[idx] = val;
                else s_v[idx] = val;
            }
            __syncthreads();

            // L2-normalize s_q (warps 0..3) and s_k (warps 4..7) + compute alpha/beta gates!
            if (warp_id < 4) {
                float sq = 0.0f;
                for (int i = warp_id * 32 + lane; i < D_STATE; i += 128) {
                    sq += s_q[i] * s_q[i];
                }
                sq = p2_warp_sum(sq);
                if (lane == 0) s_red[warp_id] = sq;
            } else {
                float sk = 0.0f;
                for (int i = (warp_id - 4) * 32 + lane; i < D_STATE; i += 128) {
                    sk += s_k[i] * s_k[i];
                }
                sk = p2_warp_sum(sk);
                if (lane == 0) s_red[warp_id] = sk;
            }
            __syncthreads();

            if (warp_id == 0) {
                float vq = (lane < 4) ? s_red[lane] : 0.0f;
                vq = p2_warp_sum(vq);
                if (lane == 0) s_red[0] = rsqrtf(vq + rms_eps);
            } else if (warp_id == 1) {
                float vk = (lane < 4) ? s_red[4 + lane] : 0.0f;
                vk = p2_warp_sum(vk);
                if (lane == 0) s_red[1] = rsqrtf(vk + rms_eps);
            } else if (warp_id == 2) {
                // Alpha gate for head h
                const p2_u16 *wa = w_ab_f16 + (size_t)h * (size_t)d_model;
                const float *nx = norm_x + (size_t)t * (size_t)d_model;
                float da = 0.0f;
                for (int j = lane; j < d_model; j += 32) {
                    da = fmaf(p2_f16_to_f32(wa[j]), nx[j], da);
                }
                da = p2_warp_sum(da);
                if (lane == 0) {
                    float u = da + dt_bias[h];
                    float sp = (u > 20.0f) ? u : log1pf(expf(u));
                    s_ab[0] = expf(sp * a_decay[h]);
                }
            } else if (warp_id == 3) {
                // Beta gate for head h
                const p2_u16 *wb = w_ab_f16 + (size_t)(n_v_heads + h) * (size_t)d_model;
                const float *nx = norm_x + (size_t)t * (size_t)d_model;
                float db = 0.0f;
                for (int j = lane; j < d_model; j += 32) {
                    db = fmaf(p2_f16_to_f32(wb[j]), nx[j], db);
                }
                db = p2_warp_sum(db);
                if (lane == 0) {
                    s_ab[1] = p2_sigmoid(db);
                }
            }
            __syncthreads();

            const float q_scale = s_red[0];
            const float k_scale = s_red[1];
            if (tid < D_STATE) {
                s_q[tid] *= q_scale;
                s_k[tid] *= k_scale;
            }
        } else {
            const float *t_qkv = qkv + (size_t)t * (size_t)qkv_channels;
            if (tid < D_STATE) {
                s_q[tid] = t_qkv[h_qk * D_STATE + tid];
                s_k[tid] = t_qkv[qk_dim + h_qk * D_STATE + tid];
                s_v[tid] = t_qkv[2 * qk_dim + h * D_STATE + tid];
            }
            if (tid == 0) {
                s_ab[0] = ab_precomp[(size_t)t * (size_t)(2 * n_v_heads) + (size_t)h];
                s_ab[1] = ab_precomp[(size_t)t * (size_t)(2 * n_v_heads) + (size_t)(n_v_heads + h)];
            }
        }
        __syncthreads();

        const float alpha_t = s_ab[0];
        const float beta_t = s_ab[1];

        float q_loc[COLS_PER_LANE];
        float k_loc[COLS_PER_LANE];
        #pragma unroll
        for (int c = 0; c < COLS_PER_LANE; ++c) {
            q_loc[c] = s_q[lane * COLS_PER_LANE + c];
            k_loc[c] = s_k[lane * COLS_PER_LANE + c];
        }

        // Decayed Delta-Rule Recurrence:
        //   S_t = alpha_t * S_{t-1} + beta_t * (v_t - alpha_t * S_{t-1} k_t) k_t^T
        //   m_t = (S_t q_t) / sqrt(D_STATE)
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            const int row = warp_id * ROWS_PER_WARP + r;
            float pred = 0.0f;
            #pragma unroll
            for (int c = 0; c < COLS_PER_LANE; ++c) {
                s_reg[r][c] *= alpha_t;
                pred = fmaf(s_reg[r][c], k_loc[c], pred);
            }
            pred = p2_warp_sum(pred);
            float delta = (s_v[row] - pred) * beta_t;

            float mixed = 0.0f;
            #pragma unroll
            for (int c = 0; c < COLS_PER_LANE; ++c) {
                float updated = p2_round_bf16(fmaf(delta, k_loc[c], s_reg[r][c]));
                s_reg[r][c] = updated;
                mixed = fmaf(updated, q_loc[c], mixed);
            }
            mixed = p2_warp_sum(mixed);
            if (lane == 0) {
                s_m[row] = mixed * inv_sqrt_d;
            }
        }
        __syncthreads();

        // Fused per-head RMSNorm(m_t) * SiLU(z_t)
        float msq = (tid < D_STATE) ? (s_m[tid] * s_m[tid]) : 0.0f;
        msq = p2_warp_sum(msq);
        if (lane == 0) s_red[warp_id] = msq;
        __syncthreads();

        if (warp_id == 0) {
            float v = (lane < 8) ? s_red[lane] : 0.0f;
            v = p2_warp_sum(v);
            if (lane == 0) s_red[0] = rsqrtf(v / (float)D_STATE + rms_eps);
        }
        __syncthreads();

        if (tid < D_STATE) {
            const float inv_rms = s_red[0];
            const size_t oz_idx = (size_t)t * (size_t)v_dim + (size_t)(h * D_STATE + tid);
            out[oz_idx] = s_m[tid] * inv_rms * ssm_norm[tid] * p2_silu(z[oz_idx]);
        }
        __syncthreads();
    }

    // 3. Commit updated state back to L2-resident BF16 state slab.
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int row = warp_id * ROWS_PER_WARP + r;
        const size_t row_off = (size_t)row * (size_t)D_STATE + (size_t)(lane * COLS_PER_LANE);
        #pragma unroll
        for (int c = 0; c < COLS_PER_LANE; ++c) {
            S_head[row_off + c] = p2_f32_to_bf16(s_reg[r][c]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
deltanet_step_bf16_k(
    float *__restrict__ qkv,
    const float *__restrict__ z,
    const float *__restrict__ norm_x,
    const p2_u16 *__restrict__ w_ab_f16,
    const float *__restrict__ dt_bias,
    const float *__restrict__ a_decay,
    float *__restrict__ conv_hist,
    const float *__restrict__ conv_weight,
    const float *__restrict__ ssm_norm,
    const float *__restrict__ ab_precomp,
    p2_u16 *__restrict__ state_bf16,
    float *__restrict__ out,
    int m_tokens,
    int n_v_heads,
    int n_qk_heads,
    int state_dim,
    int conv_kernel,
    int d_model,
    int fused_prep,
    float rms_eps
) {
    if (state_dim == 128) {
        deltanet_step_bf16_impl<128>(
            qkv, z, norm_x, w_ab_f16, dt_bias, a_decay, conv_hist, conv_weight,
            ssm_norm, ab_precomp, state_bf16, out, m_tokens, n_v_heads, n_qk_heads,
            conv_kernel, d_model, fused_prep, rms_eps
        );
    } else if (state_dim == 64) {
        deltanet_step_bf16_impl<64>(
            qkv, z, norm_x, w_ab_f16, dt_bias, a_decay, conv_hist, conv_weight,
            ssm_norm, ab_precomp, state_bf16, out, m_tokens, n_v_heads, n_qk_heads,
            conv_kernel, d_model, fused_prep, rms_eps
        );
    } else if (state_dim == 32) {
        deltanet_step_bf16_impl<32>(
            qkv, z, norm_x, w_ab_f16, dt_bias, a_decay, conv_hist, conv_weight,
            ssm_norm, ab_precomp, state_bf16, out, m_tokens, n_v_heads, n_qk_heads,
            conv_kernel, d_model, fused_prep, rms_eps
        );
    }
}

// WY Chunk Preparation Kernel (Chunk size C = 64):
// Computes cumulative log-decays g_t, lower-triangular decayed Gram matrix A[t, s],
// causal QK^T matrix L_qk[t, s], and solves the 64x64 forward substitution for W_c and U_c!
// Grid: (num_chunks, n_v_heads, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128)
deltanet_wy_prep_k(
    const float *__restrict__ qkv,       // [M, qkv_channels] (convolved + L2-normed)
    const float *__restrict__ ab,        // [M, 2 * n_v_heads] (alpha, beta)
    float *__restrict__ wy_w,            // [M, n_v_heads * state_dim]
    float *__restrict__ wy_u,            // [M, n_v_heads * state_dim]
    float *__restrict__ wy_g,            // [M, n_v_heads] cumulative log-decay per chunk
    float *__restrict__ wy_lqk,          // [num_chunks * n_v_heads, 64 * 64]
    int m_tokens,
    int n_v_heads,
    int n_qk_heads,
    int state_dim
) {
    __shared__ float s_g[P2_CHUNK_C];
    __shared__ float s_beta[P2_CHUNK_C];
    __shared__ float s_A[P2_CHUNK_C * P2_CHUNK_C];    // 16 KiB
    __shared__ float s_w[P2_CHUNK_C * 32];            // 8 KiB
    __shared__ float s_u[P2_CHUNK_C * 32];            // 8 KiB
    // Total static SMEM = 32.5 KiB (< 48 KiB default limit)

    const int chunk_idx = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int c_start = chunk_idx * P2_CHUNK_C;
    const int rem = m_tokens - c_start;
    if (rem <= 0) return;
    const int Lc = (rem < P2_CHUNK_C) ? rem : P2_CHUNK_C;

    const int v_per_qk = n_v_heads / n_qk_heads;
    const int h_qk = h / v_per_qk;
    const int qk_dim = n_qk_heads * state_dim;
    const int v_dim = n_v_heads * state_dim;
    const int qkv_channels = 2 * qk_dim + v_dim;

    if (tid == 0) {
        float acc_g = 0.0f;
        for (int t = 0; t < Lc; ++t) {
            const size_t ab_base = (size_t)(c_start + t) * (size_t)(2 * n_v_heads);
            float a = fmaxf(ab[ab_base + h], 1.0e-30f);
            float b = ab[ab_base + n_v_heads + h];
            acc_g += logf(a);
            s_g[t] = acc_g;
            s_beta[t] = b;
            wy_g[(size_t)(c_start + t) * (size_t)n_v_heads + (size_t)h] = acc_g;
        }
    }
    __syncthreads();

    float *lqk_dst = wy_lqk + ((size_t)chunk_idx * (size_t)n_v_heads + (size_t)h) * (size_t)(P2_CHUNK_C * P2_CHUNK_C);

    // Compute 64x64 causal K*K^T (s_A) and Q*K^T (lqk_dst) using all 4 warps!
    const int total_pairs = Lc * Lc;
    for (int pair = warp_id; pair < total_pairs; pair += 4) {
        const int t = pair / Lc;
        const int s = pair - t * Lc;
        if (s <= t) {
            const float *q_t = qkv + (size_t)(c_start + t) * (size_t)qkv_channels + (size_t)(h_qk * state_dim);
            const float *k_t = qkv + (size_t)(c_start + t) * (size_t)qkv_channels + (size_t)(qk_dim + h_qk * state_dim);
            const float *k_s = qkv + (size_t)(c_start + s) * (size_t)qkv_channels + (size_t)(qk_dim + h_qk * state_dim);
            float dk = 0.0f;
            float dq = 0.0f;
            for (int d = lane; d < state_dim; d += 32) {
                float ks = k_s[d];
                dk = fmaf(k_t[d], ks, dk);
                dq = fmaf(q_t[d], ks, dq);
            }
            dk = p2_warp_sum(dk);
            dq = p2_warp_sum(dq);
            if (lane == 0) {
                float gamma_ts = expf(s_g[t] - s_g[s]);
                s_A[t * P2_CHUNK_C + s] = (s < t) ? (gamma_ts * dk) : 0.0f;
                lqk_dst[t * P2_CHUNK_C + s] = gamma_ts * dq;
            }
        } else if (lane == 0) {
            s_A[t * P2_CHUNK_C + s] = 0.0f;
            lqk_dst[t * P2_CHUNK_C + s] = 0.0f;
        }
    }
    __syncthreads();

    // Forward substitution for W_c and U_c in 32-channel tiles (tid < 32 owns 1 channel):
    for (int ch_base = 0; ch_base < state_dim; ch_base += 32) {
        if (tid < 32 && (ch_base + tid) < state_dim) {
            const int d = ch_base + tid;
            for (int t = 0; t < Lc; ++t) {
                const float *row_qkv = qkv + (size_t)(c_start + t) * (size_t)qkv_channels;
                const float kt = row_qkv[qk_dim + h_qk * state_dim + d];
                const float vt = row_qkv[2 * qk_dim + h * state_dim + d];
                float sum_w = 0.0f;
                float sum_u = 0.0f;
                for (int s = 0; s < t; ++s) {
                    float a_ts = s_A[t * P2_CHUNK_C + s];
                    sum_w = fmaf(a_ts, s_w[s * 32 + tid], sum_w);
                    sum_u = fmaf(a_ts, s_u[s * 32 + tid], sum_u);
                }
                const float bt = s_beta[t];
                const float w_val = bt * (expf(s_g[t]) * kt - sum_w);
                const float u_val = bt * (vt - sum_u);
                s_w[t * 32 + tid] = w_val;
                s_u[t * 32 + tid] = u_val;

                const size_t dst_idx = (size_t)(c_start + t) * (size_t)v_dim + (size_t)(h * state_dim + d);
                wy_w[dst_idx] = w_val;
                wy_u[dst_idx] = u_val;
            }
        }
        __syncthreads();
    }
}

// Linear-Time O(S) Chunkwise Prefill Kernel (C = 64):
// Keeps S_h[D_STATE, D_STATE] in FP32 warp registers across all chunks,
// computes inter-chunk + intra-chunk outputs, applies RMSNorm * SiLU(z), and updates BF16 state!
template <int D_STATE>
__device__ __forceinline__ void deltanet_chunk_prefill_bf16_impl(
    const float *__restrict__ qkv,       // [M, qkv_channels]
    const float *__restrict__ z,         // [M, n_v_heads * D_STATE]
    const float *__restrict__ wy_w,      // [M, n_v_heads * D_STATE]
    const float *__restrict__ wy_u,      // [M, n_v_heads * D_STATE]
    const float *__restrict__ wy_g,      // [M, n_v_heads]
    const float *__restrict__ wy_lqk,    // [num_chunks * n_v_heads, 64 * 64]
    const float *__restrict__ ssm_norm,  // [D_STATE]
    p2_u16 *__restrict__ state_bf16,     // [n_v_heads, D_STATE, D_STATE]
    float *__restrict__ out,             // [M, n_v_heads * D_STATE]
    int m_tokens,
    int n_v_heads,
    int n_qk_heads,
    float rms_eps
) {
    constexpr int ROWS_PER_WARP = D_STATE / 8;
    constexpr int COLS_PER_LANE = D_STATE / 32;

    __shared__ float smem_delta[P2_CHUNK_C * D_STATE]; // <= 32 KiB
    __shared__ float smem_m[D_STATE];
    __shared__ float smem_red[8];

    const int h = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int v_per_qk = n_v_heads / n_qk_heads;
    const int h_qk = h / v_per_qk;
    const int qk_dim = n_qk_heads * D_STATE;
    const int v_dim = n_v_heads * D_STATE;
    const int qkv_channels = 2 * qk_dim + v_dim;
    const int num_chunks = (m_tokens + P2_CHUNK_C - 1) / P2_CHUNK_C;
    const float inv_sqrt_d = rsqrtf((float)D_STATE);

    p2_u16 *S_head = state_bf16 + (size_t)h * (size_t)(D_STATE * D_STATE);

    float s_reg[ROWS_PER_WARP][COLS_PER_LANE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int row = warp_id * ROWS_PER_WARP + r;
        const size_t row_off = (size_t)row * (size_t)D_STATE + (size_t)(lane * COLS_PER_LANE);
        #pragma unroll
        for (int c = 0; c < COLS_PER_LANE; ++c) {
            s_reg[r][c] = p2_bf16_to_f32(S_head[row_off + c]);
        }
    }

    for (int chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
        const int c_start = chunk_idx * P2_CHUNK_C;
        const int rem = m_tokens - c_start;
        const int Lc = (rem < P2_CHUNK_C) ? rem : P2_CHUNK_C;
        const float *lqk = wy_lqk + ((size_t)chunk_idx * (size_t)n_v_heads + (size_t)h) * (size_t)(P2_CHUNK_C * P2_CHUNK_C);

        // 1. Compute Delta[t, row] = U[t, row] - dot(S_init[row, :], W[t, :]) for t in 0..Lc
        for (int t = 0; t < Lc; ++t) {
            const float *w_vec = wy_w + (size_t)(c_start + t) * (size_t)v_dim + (size_t)(h * D_STATE);
            const float *u_vec = wy_u + (size_t)(c_start + t) * (size_t)v_dim + (size_t)(h * D_STATE);
            float w_loc[COLS_PER_LANE];
            #pragma unroll
            for (int c = 0; c < COLS_PER_LANE; ++c) {
                w_loc[c] = w_vec[lane * COLS_PER_LANE + c];
            }
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const int row = warp_id * ROWS_PER_WARP + r;
                float sw = 0.0f;
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    sw = fmaf(s_reg[r][c], w_loc[c], sw);
                }
                sw = p2_warp_sum(sw);
                if (lane == 0) {
                    smem_delta[t * D_STATE + row] = u_vec[row] - sw;
                }
            }
        }
        __syncthreads();

        // 2. Inter-chunk + Intra-chunk Readout + Fused RMSNorm * SiLU(z)
        for (int t = 0; t < Lc; ++t) {
            const float g_t = wy_g[(size_t)(c_start + t) * (size_t)n_v_heads + (size_t)h];
            const float gamma_t = expf(g_t);
            const float *q_vec = qkv + (size_t)(c_start + t) * (size_t)qkv_channels + (size_t)(h_qk * D_STATE);
            const float *lqk_row = lqk + t * P2_CHUNK_C;

            float q_loc[COLS_PER_LANE];
            #pragma unroll
            for (int c = 0; c < COLS_PER_LANE; ++c) {
                q_loc[c] = q_vec[lane * COLS_PER_LANE + c];
            }

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const int row = warp_id * ROWS_PER_WARP + r;
                float sq = 0.0f;
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    sq = fmaf(s_reg[r][c], q_loc[c], sq);
                }
                sq = p2_warp_sum(sq);

                float intra = 0.0f;
                for (int s = lane; s <= t; s += 32) {
                    intra = fmaf(lqk_row[s], smem_delta[s * D_STATE + row], intra);
                }
                intra = p2_warp_sum(intra);

                if (lane == 0) {
                    smem_m[row] = (gamma_t * sq + intra) * inv_sqrt_d;
                }
            }
            __syncthreads();

            float msq = (tid < D_STATE) ? (smem_m[tid] * smem_m[tid]) : 0.0f;
            msq = p2_warp_sum(msq);
            if (lane == 0) smem_red[warp_id] = msq;
            __syncthreads();

            if (warp_id == 0) {
                float v = (lane < 8) ? smem_red[lane] : 0.0f;
                v = p2_warp_sum(v);
                if (lane == 0) smem_red[0] = rsqrtf(v / (float)D_STATE + rms_eps);
            }
            __syncthreads();

            if (tid < D_STATE) {
                const float inv_rms = smem_red[0];
                const size_t oz_idx = (size_t)(c_start + t) * (size_t)v_dim + (size_t)(h * D_STATE + tid);
                out[oz_idx] = smem_m[tid] * inv_rms * ssm_norm[tid] * p2_silu(z[oz_idx]);
            }
            __syncthreads();
        }

        // 3. Chunk-end Rank-Lc State Update:
        //    S_end = exp(g_{Lc-1}) * S_init + sum_{s=0..Lc-1} exp(g_{Lc-1} - g_s) * Delta[s] * K[s]^T
        const float g_end = wy_g[(size_t)(c_start + Lc - 1) * (size_t)n_v_heads + (size_t)h];
        const float gamma_end = expf(g_end);
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            #pragma unroll
            for (int c = 0; c < COLS_PER_LANE; ++c) {
                s_reg[r][c] *= gamma_end;
            }
        }
        for (int s = 0; s < Lc; ++s) {
            const float g_s = wy_g[(size_t)(c_start + s) * (size_t)n_v_heads + (size_t)h];
            const float decay_s = expf(g_end - g_s);
            const float *k_vec = qkv + (size_t)(c_start + s) * (size_t)qkv_channels + (size_t)(qk_dim + h_qk * D_STATE);
            float k_loc[COLS_PER_LANE];
            #pragma unroll
            for (int c = 0; c < COLS_PER_LANE; ++c) {
                k_loc[c] = k_vec[lane * COLS_PER_LANE + c];
            }
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const int row = warp_id * ROWS_PER_WARP + r;
                const float d_val = decay_s * smem_delta[s * D_STATE + row];
                #pragma unroll
                for (int c = 0; c < COLS_PER_LANE; ++c) {
                    s_reg[r][c] = fmaf(d_val, k_loc[c], s_reg[r][c]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            #pragma unroll
            for (int c = 0; c < COLS_PER_LANE; ++c) {
                s_reg[r][c] = p2_round_bf16(s_reg[r][c]);
            }
        }
        __syncthreads();
    }

    // Store final BF16 state back to L2-resident state buffer.
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int row = warp_id * ROWS_PER_WARP + r;
        const size_t row_off = (size_t)row * (size_t)D_STATE + (size_t)(lane * COLS_PER_LANE);
        #pragma unroll
        for (int c = 0; c < COLS_PER_LANE; ++c) {
            S_head[row_off + c] = p2_f32_to_bf16(s_reg[r][c]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
deltanet_chunk_prefill_bf16_k(
    const float *__restrict__ qkv,
    const float *__restrict__ z,
    const float *__restrict__ wy_w,
    const float *__restrict__ wy_u,
    const float *__restrict__ wy_g,
    const float *__restrict__ wy_lqk,
    const float *__restrict__ ssm_norm,
    p2_u16 *__restrict__ state_bf16,
    float *__restrict__ out,
    int m_tokens,
    int n_v_heads,
    int n_qk_heads,
    int state_dim,
    float rms_eps
) {
    if (state_dim == 128) {
        deltanet_chunk_prefill_bf16_impl<128>(
            qkv, z, wy_w, wy_u, wy_g, wy_lqk, ssm_norm, state_bf16, out,
            m_tokens, n_v_heads, n_qk_heads, rms_eps
        );
    } else if (state_dim == 64) {
        deltanet_chunk_prefill_bf16_impl<64>(
            qkv, z, wy_w, wy_u, wy_g, wy_lqk, ssm_norm, state_bf16, out,
            m_tokens, n_v_heads, n_qk_heads, rms_eps
        );
    } else if (state_dim == 32) {
        deltanet_chunk_prefill_bf16_impl<32>(
            qkv, z, wy_w, wy_u, wy_g, wy_lqk, ssm_norm, state_bf16, out,
            m_tokens, n_v_heads, n_qk_heads, rms_eps
        );
    }
}

// -----------------------------------------------------------------------------
// 4. SeqMixerKind::AbsorbedMla (Compressed [kv_lora_rank + qk_rope_dim] Latent)
// -----------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256)
mla_norm_rope_append_k(
    const float *__restrict__ kv_a_raw,      // [M, kv_lora_rank + qk_rope_dim]
    float *__restrict__ q_rope,              // [M, n_q_heads * qk_rope_dim] in-place RoPE
    const float *__restrict__ kv_a_norm,     // [kv_lora_rank]
    p2_u16 *__restrict__ latent_cache_f16,   // [max_seq_len, kv_lora_rank + qk_rope_dim]
    const int *__restrict__ ctrl_d,
    int *__restrict__ mla_seq_len_d,
    int start_pos,
    int use_dev_pos,
    int m_tokens,
    int n_q_heads,
    int kv_lora_rank,
    int qk_rope_dim,
    float rms_eps,
    float rope_theta
) {
    __shared__ float s_red[8];
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int latent_stride = kv_lora_rank + qk_rope_dim;
    const int base_pos = use_dev_pos ? ctrl_d[1] : start_pos;
    const int abs_pos = base_pos + m;

    const float *kv_in = kv_a_raw + (size_t)m * (size_t)latent_stride;
    p2_u16 *kv_dst = latent_cache_f16 + (size_t)abs_pos * (size_t)latent_stride;

    // 1. RMSNorm on compressed c_kv [0 .. kv_lora_rank) -> store FP16 into latent_cache_f16.
    float sq = 0.0f;
    for (int i = tid; i < kv_lora_rank; i += 256) {
        float v = kv_in[i];
        sq += v * v;
    }
    sq = p2_warp_sum(sq);
    if (lane == 0) s_red[warp_id] = sq;
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = p2_warp_sum(v);
        if (lane == 0) s_red[0] = rsqrtf(v / (float)kv_lora_rank + rms_eps);
    }
    __syncthreads();

    const float inv_rms = s_red[0];
    for (int i = tid; i < kv_lora_rank; i += 256) {
        kv_dst[i] = p2_f32_to_f16(kv_in[i] * inv_rms * kv_a_norm[i]);
    }

    // 2. Decoupled NeoX RoPE on k_rope [kv_lora_rank .. kv_lora_rank + qk_rope_dim).
    const int half_r = qk_rope_dim >> 1;
    const float *kr_in = kv_in + kv_lora_rank;
    p2_u16 *kr_dst = kv_dst + kv_lora_rank;
    for (int i = tid; i < half_r; i += 256) {
        float freq = powf(rope_theta, (-2.0f * (float)i) / (float)qk_rope_dim);
        float angle = (float)abs_pos * freq;
        float cs = cosf(angle);
        float sn = sinf(angle);
        float x0 = kr_in[i];
        float x1 = kr_in[i + half_r];
        kr_dst[i]          = p2_f32_to_f16(x0 * cs - x1 * sn);
        kr_dst[i + half_r] = p2_f32_to_f16(x0 * sn + x1 * cs);
    }

    // 3. NeoX RoPE on all n_q_heads of q_rope [m, n_q_heads, qk_rope_dim].
    float *qr_m = q_rope + (size_t)m * (size_t)(n_q_heads * qk_rope_dim);
    const int total_q_pairs = n_q_heads * half_r;
    for (int idx = tid; idx < total_q_pairs; idx += 256) {
        const int h = idx / half_r;
        const int i = idx - h * half_r;
        float freq = powf(rope_theta, (-2.0f * (float)i) / (float)qk_rope_dim);
        float angle = (float)abs_pos * freq;
        float cs = cosf(angle);
        float sn = sinf(angle);
        float *qh = qr_m + h * qk_rope_dim;
        float x0 = qh[i];
        float x1 = qh[i + half_r];
        qh[i]          = x0 * cs - x1 * sn;
        qh[i + half_r] = x0 * sn + x1 * cs;
    }

    if (m == 0 && tid == 0) {
        mla_seq_len_d[0] = base_pos + m_tokens;
    }
}

// Absorbed Latent Decode & Causal Prefill Attention Kernel:
//   score(t, s) = (q_abs[h] · c_kv[s] + q_rope[h] · k_rope[s]) / sqrt(qk_nope_dim + qk_rope_dim)
//   o_lat[h]    = sum_{s <= t} softmax(score(t, s)) * c_kv[s]
//   o_v[h]      = W_uv[h] @ o_lat[h]
//
// Grid:  (n_q_heads, m_tokens, 1)
// Block: (128, 1, 1) [4 warps]
// Dynamic SMEM: (5 * kv_lora_rank + 8) * sizeof(float)
extern "C" __global__ void __launch_bounds__(128)
mla_absorbed_decode_k(
    const float *__restrict__ q_abs,         // [M, n_q_heads * kv_lora_rank]
    const float *__restrict__ q_rope,        // [M, n_q_heads * qk_rope_dim]
    const p2_u16 *__restrict__ latent_f16,   // [max_seq_len, kv_lora_rank + qk_rope_dim]
    const p2_u16 *__restrict__ w_uv_f16,     // [n_q_heads, v_head_dim, kv_lora_rank]
    const int *__restrict__ mla_seq_len_d,
    float *__restrict__ out_v,               // [M, n_q_heads * v_head_dim]
    int n_q_heads,
    int kv_lora_rank,
    int qk_rope_dim,
    int qk_nope_dim,
    int v_head_dim,
    int m_tokens
) {
    extern __shared__ float smem[];
    float *s_m_warp = smem;                                // [4]
    float *s_l_warp = smem + 4;                            // [4]
    float *s_o_warp = smem + 8;                            // [4, kv_lora_rank]
    float *s_olat   = smem + 8 + 4 * kv_lora_rank;         // [kv_lora_rank]

    const int h = (int)blockIdx.x;
    const int m_row = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int seq_len = mla_seq_len_d[0];
    const int q_pos = (seq_len - m_tokens) + m_row;
    const int latent_stride = kv_lora_rank + qk_rope_dim;
    const float scale = rsqrtf((float)(qk_nope_dim + qk_rope_dim));

    const float *qa_h = q_abs  + ((size_t)m_row * (size_t)n_q_heads + (size_t)h) * (size_t)kv_lora_rank;
    const float *qr_h = q_rope + ((size_t)m_row * (size_t)n_q_heads + (size_t)h) * (size_t)qk_rope_dim;
    float *ow = s_o_warp + warp_id * kv_lora_rank;

    for (int i = lane; i < kv_lora_rank; i += 32) {
        ow[i] = 0.0f;
    }

    float m_cur = -1.0e30f;
    float l_cur = 0.0f;

    for (int s = warp_id; s <= q_pos; s += 4) {
        const p2_u16 *lat_s = latent_f16 + (size_t)s * (size_t)latent_stride;
        const p2_u16 *ckv_s = lat_s;
        const p2_u16 *kr_s  = lat_s + kv_lora_rank;

        float dot = 0.0f;
        for (int i = lane; i < kv_lora_rank; i += 32) {
            dot = fmaf(qa_h[i], p2_f16_to_f32(ckv_s[i]), dot);
        }
        for (int r = lane; r < qk_rope_dim; r += 32) {
            dot = fmaf(qr_h[r], p2_f16_to_f32(kr_s[r]), dot);
        }
        dot = p2_warp_sum(dot) * scale;

        float m_next = fmaxf(m_cur, dot);
        float alpha_old = expf(m_cur - m_next);
        float p_new = expf(dot - m_next);
        l_cur = l_cur * alpha_old + p_new;
        for (int i = lane; i < kv_lora_rank; i += 32) {
            ow[i] = fmaf(p_new, p2_f16_to_f32(ckv_s[i]), ow[i] * alpha_old);
        }
        m_cur = m_next;
    }

    if (lane == 0) {
        s_m_warp[warp_id] = m_cur;
        s_l_warp[warp_id] = l_cur;
    }
    __syncthreads();

    // Exact online LSE reduction across the 4 warps into s_olat[0..kv_lora_rank]
    float m_glob = fmaxf(fmaxf(s_m_warp[0], s_m_warp[1]), fmaxf(s_m_warp[2], s_m_warp[3]));
    float w0 = s_l_warp[0] > 0.0f ? expf(s_m_warp[0] - m_glob) : 0.0f;
    float w1 = s_l_warp[1] > 0.0f ? expf(s_m_warp[1] - m_glob) : 0.0f;
    float w2 = s_l_warp[2] > 0.0f ? expf(s_m_warp[2] - m_glob) : 0.0f;
    float w3 = s_l_warp[3] > 0.0f ? expf(s_m_warp[3] - m_glob) : 0.0f;
    float l_glob = s_l_warp[0] * w0 + s_l_warp[1] * w1 + s_l_warp[2] * w2 + s_l_warp[3] * w3;
    float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;

    for (int i = tid; i < kv_lora_rank; i += 128) {
        float acc = s_o_warp[0 * kv_lora_rank + i] * w0
                  + s_o_warp[1 * kv_lora_rank + i] * w1
                  + s_o_warp[2 * kv_lora_rank + i] * w2
                  + s_o_warp[3 * kv_lora_rank + i] * w3;
        s_olat[i] = acc * inv_l;
    }
    __syncthreads();

    // Fused per-head W_uv up-projection [v_head_dim, kv_lora_rank] -> out_v[m_row, h, :]
    const p2_u16 *uv_head = w_uv_f16 + (size_t)h * (size_t)(v_head_dim * kv_lora_rank);
    float *ov_dst = out_v + ((size_t)m_row * (size_t)n_q_heads + (size_t)h) * (size_t)v_head_dim;

    for (int j = warp_id; j < v_head_dim; j += 4) {
        const p2_u16 *uv_row = uv_head + (size_t)j * (size_t)kv_lora_rank;
        float v_acc = 0.0f;
        for (int i = lane; i < kv_lora_rank; i += 32) {
            v_acc = fmaf(p2_f16_to_f32(uv_row[i]), s_olat[i], v_acc);
        }
        v_acc = p2_warp_sum(v_acc);
        if (lane == 0) {
            ov_dst[j] = v_acc;
        }
    }
}
"#;

fn drv_err(context: &str, code: sys::cudaError_enum) -> Error {
    Error::Backend(format!("CUDA PLT2 {context}: {code:?}"))
}

// =============================================================================
// Host Model Descriptors & Weight Bundles for CudaPlt2Runtime
// =============================================================================

/// Host weights for `SeqMixerKind::GatedDeltaNet`.
#[derive(Clone, Debug)]
pub struct GatedDeltaNetWeightsHost {
    pub w_qkv: NvFp4TensorHost,
    pub w_z: NvFp4TensorHost,
    /// `[2 * n_v_heads, d_model]` IEEE `FP16` (`alpha` rows followed by `beta` rows).
    pub w_ab_f16: Vec<u16>,
    pub dt_bias: Vec<f32>,
    /// Negative decay rates `a` (`<= 0`, e.g. `-exp(a_log)`).
    pub a_decay: Vec<f32>,
    /// `[qkv_channels, conv_kernel]` causal 1D depthwise convolution weights.
    pub conv_weight: Vec<f32>,
    /// `[state_dim]` per-head RMSNorm weights.
    pub ssm_norm: Vec<f32>,
    pub w_out: NvFp4TensorHost,
}

/// Host weights for `SeqMixerKind::GqaSoftmax` and `SeqMixerKind::SlidingWindowGqa`.
#[derive(Clone, Debug)]
pub struct GqaWeightsHost {
    pub w_q: NvFp4TensorHost,
    pub w_k: NvFp4TensorHost,
    pub w_v: NvFp4TensorHost,
    pub w_o: NvFp4TensorHost,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
}

/// Host weights for `SeqMixerKind::AbsorbedMla`.
#[derive(Clone, Debug)]
pub struct AbsorbedMlaWeightsHost {
    /// `[n_q_heads * kv_lora_rank, d_model]` (`W_UK^T * W_Q_nope` absorbed query projection).
    pub w_q_absorbed: NvFp4TensorHost,
    /// `[n_q_heads * qk_rope_dim, d_model]` decoupled query RoPE projection.
    pub w_q_rope: NvFp4TensorHost,
    /// `[kv_lora_rank + qk_rope_dim, d_model]` compressed KV latent + decoupled key RoPE projection.
    pub w_kv_a: NvFp4TensorHost,
    /// `[kv_lora_rank]` RMSNorm applied to `c_kv` before caching.
    pub kv_a_norm: Vec<f32>,
    /// `[n_q_heads, v_head_dim, kv_lora_rank]` IEEE `FP16` per-head latent-to-value projection.
    pub w_uv_f16: Vec<u16>,
    /// `[d_model, n_q_heads * v_head_dim]` output projection.
    pub w_o: NvFp4TensorHost,
}

#[derive(Clone, Debug)]
pub enum Plt2SeqMixerWeightsHost {
    GatedDeltaNet(GatedDeltaNetWeightsHost),
    Gqa(GqaWeightsHost),
    AbsorbedMla(AbsorbedMlaWeightsHost),
}

#[derive(Clone, Debug)]
pub enum Plt2FfnWeightsHost {
    DenseSwiGlu {
        w_gate: NvFp4TensorHost,
        w_up: NvFp4TensorHost,
        w_down: NvFp4TensorHost,
    },
    SparseMoe {
        router: RouterFp16Host,
        gate_moe: NvFp4MoeTensorHost,
        up_moe: NvFp4MoeTensorHost,
        down_moe: NvFp4MoeTensorHost,
    },
    SharedPlusSparseMoe {
        shared_gate: NvFp4TensorHost,
        shared_up: NvFp4TensorHost,
        shared_down: NvFp4TensorHost,
        /// Optional `[d_model]` IEEE `FP16` sigmoid gate on the shared expert output (`Qwen3.5`/`Qwen3-Next`).
        shared_expert_gate_f16: Option<Vec<u16>>,
        router: RouterFp16Host,
        routed_gate: NvFp4MoeTensorHost,
        routed_up: NvFp4MoeTensorHost,
        routed_down: NvFp4MoeTensorHost,
    },
}

#[derive(Clone, Debug)]
pub struct Plt2LayerWeightsHost {
    pub input_norm: Vec<f32>,
    pub seq_mixer: Plt2SeqMixerWeightsHost,
    pub post_attn_norm: Vec<f32>,
    pub ffn: Plt2FfnWeightsHost,
}

/// Complete host model bundle for instantiating `CudaPlt2Runtime`.
#[derive(Clone, Debug)]
pub struct Plt2ModelHost {
    pub ir: LayerGraphIr,
    pub d_model: usize,
    pub vocab_size: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub token_embd_f16: Vec<u16>,
    pub layers: Vec<Plt2LayerWeightsHost>,
    pub final_norm: Vec<f32>,
    pub lm_head: LmHeadTwoStageHost,
    pub engram: Option<EngramHostBundle>,
}

/// Runtime sizing and execution configuration for `CudaPlt2Runtime`.
#[derive(Clone, Debug)]
pub struct Plt2RuntimeConfig {
    pub max_seq_len: usize,
    pub max_batch_tokens: usize,
    pub max_kv_pages: usize,
    pub kv_splits: usize,
    pub lm_head_shortlist_k: usize,
    pub teal_threshold: f32,
    /// Ring capacity (number of `state_checkpoint_stride` snapshots kept in pinned DDR5).
    pub max_delta_checkpoints: usize,
    /// Optional override for `ir.state_checkpoint_stride` (`None` uses `ir.state_checkpoint_stride`).
    pub checkpoint_stride_override: Option<usize>,
}

impl Default for Plt2RuntimeConfig {
    fn default() -> Self {
        Self {
            max_seq_len: 4096,
            max_batch_tokens: DELTANET_PREFILL_CHUNK,
            max_kv_pages: 512,
            kv_splits: 8,
            lm_head_shortlist_k: 256,
            teal_threshold: 0.0,
            max_delta_checkpoints: 16,
            checkpoint_stride_override: None,
        }
    }
}

// =============================================================================
// DeltaStateCheckpointer (Async D2H @ 56.5 GB/s into Pinned DDR5 Ring Buffer)
// =============================================================================

#[derive(Clone, Copy, Debug)]
struct RecurrentLayerSlice {
    layer_idx: usize,
    state_offset_bytes: usize,
    state_bytes: usize,
    hist_offset_bytes: usize,
    hist_bytes: usize,
}

#[derive(Clone, Debug)]
struct CheckpointEntry {
    token_len: usize,
    prefix_hash: u64,
    tokens: Vec<i32>,
    last_tick: u64,
}

/// Multi-turn `opencode` prefix checkpointer for `SeqMixerKind::GatedDeltaNet` layers:
/// - Snapshots all recurrent layers' `BF16` matrix states + `conv1d` histories asynchronously
///   (`cuMemcpyDtoHAsync_v2` on a dedicated non-blocking `checkpoint_stream`) into a `cuMemHostAlloc`
///   pinned DDR5 ring buffer at every `checkpoint_stride` boundary (`4,096` tokens in production,
///   configurable down to `64` tokens for tests).
/// - Restores exact `BF16` states + `conv1d` histories keyed by chained 64-bit token-prefix hash.
pub struct DeltaStateCheckpointer {
    ctx: Arc<CudaContext>,
    checkpoint_stream: Arc<CudaStream>,
    stride: usize,
    slices: Vec<RecurrentLayerSlice>,
    slab_bytes: usize,
    staging_dev: CudaSlice<u8>,
    staging_free_event: RawCudaEvent,
    staging_in_flight: bool,
    pinned_ring: Vec<PinnedHostStaging<u8>>,
    slot_ready_events: Vec<RawCudaEvent>,
    compute_ready_event: RawCudaEvent,
    entries: Vec<Option<CheckpointEntry>>,
    next_slot: usize,
    clock: u64,
}

impl DeltaStateCheckpointer {
    fn new(
        ctx: &Arc<CudaContext>,
        stride: usize,
        max_slots: usize,
        recurrent_dims: &[(usize, usize, usize)], // (layer_idx, state_u16_len, hist_f32_len)
    ) -> Result<Self> {
        let checkpoint_stream = ctx.new_stream().map_err(failure)?;
        let mut offset = 0usize;
        let mut slices = Vec::with_capacity(recurrent_dims.len());
        for &(layer_idx, state_u16_len, hist_f32_len) in recurrent_dims {
            let state_bytes = state_u16_len * std::mem::size_of::<u16>();
            let state_offset_bytes = (offset + 15) & !15;
            offset = state_offset_bytes + state_bytes;

            let hist_bytes = hist_f32_len * std::mem::size_of::<f32>();
            let hist_offset_bytes = (offset + 15) & !15;
            offset = hist_offset_bytes + hist_bytes;

            slices.push(RecurrentLayerSlice {
                layer_idx,
                state_offset_bytes,
                state_bytes,
                hist_offset_bytes,
                hist_bytes,
            });
        }
        let slab_bytes = offset.max(16);
        let cap = if recurrent_dims.is_empty() || stride == 0 {
            0
        } else {
            max_slots.max(2)
        };

        let staging_dev = checkpoint_stream
            .alloc_zeros::<u8>(slab_bytes)
            .map_err(failure)?;
        let staging_free_event = RawCudaEvent::new(ctx)?;

        let mut pinned_ring = Vec::with_capacity(cap);
        let mut slot_ready_events = Vec::with_capacity(cap);
        for _ in 0..cap {
            pinned_ring.push(PinnedHostStaging::alloc_zeroed(ctx, slab_bytes)?);
            slot_ready_events.push(RawCudaEvent::new(ctx)?);
        }
        let compute_ready_event = RawCudaEvent::new(ctx)?;

        Ok(Self {
            ctx: Arc::clone(ctx),
            checkpoint_stream,
            stride,
            slices,
            slab_bytes,
            staging_dev,
            staging_free_event,
            staging_in_flight: false,
            pinned_ring,
            slot_ready_events,
            compute_ready_event,
            entries: vec![None; cap],
            next_slot: 0,
            clock: 0,
        })
    }

    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    #[inline]
    pub fn slab_bytes(&self) -> usize {
        self.slab_bytes
    }

    #[inline]
    pub fn cached_checkpoints(&self) -> usize {
        self.entries.iter().filter(|e| e.is_some()).count()
    }

    pub fn clear(&mut self) -> Result<()> {
        self.checkpoint_stream.synchronize().map_err(failure)?;
        self.staging_in_flight = false;
        for e in &mut self.entries {
            *e = None;
        }
        self.next_slot = 0;
        Ok(())
    }

    /// Deterministic 64-bit token-prefix hash over `tokens`.
    pub fn hash_token_prefix(tokens: &[i32]) -> u64 {
        const P0: u64 = 0x9E37_79B9_7F4A_7C15;
        const P1: u64 = 0xBF58_476D_1CE4_E5B9;
        const P2: u64 = 0x94D0_49BB_1331_11EB;
        let mut h = (tokens.len() as u64).wrapping_mul(P0) ^ 0x517C_C1B7_2722_0A95;
        for &tok in tokens {
            let v = (tok as u32 as u64).wrapping_add(1).wrapping_mul(P1);
            h = (h ^ v).rotate_left(23).wrapping_mul(P2);
        }
        h ^= h >> 32;
        h
    }

    fn has_exact_prefix(&self, prefix: &[i32], hash: u64) -> Option<usize> {
        for (slot, entry_opt) in self.entries.iter().enumerate() {
            if let Some(entry) = entry_opt
                && entry.token_len == prefix.len()
                && entry.prefix_hash == hash
                && entry.tokens == prefix
            {
                return Some(slot);
            }
        }
        None
    }

    /// Asynchronously snapshots all `BF16` recurrent states and `conv1d` histories:
    /// 1. Captures an L2-fast device staging copy on `compute_stream` so subsequent chunks or
    ///    `reset_state()` can immediately mutate live `state_bf16` with zero multi-stream race,
    /// 2. Streams the staged slab D2H at `56.5 GB/s` on `checkpoint_stream` into a pinned DDR5
    ///    ring slot without stalling `compute_stream`!
    fn snapshot_async(&mut self, compute_stream: &CudaStream, layers: &[CudaPlt2Layer], prefix: &[i32]) -> Result<()> {
        if self.pinned_ring.is_empty() || self.slices.is_empty() || prefix.is_empty() {
            return Ok(());
        }
        let hash = Self::hash_token_prefix(prefix);
        if let Some(existing_slot) = self.has_exact_prefix(prefix, hash) {
            self.clock += 1;
            if let Some(entry) = &mut self.entries[existing_slot] {
                entry.last_tick = self.clock;
            }
            return Ok(());
        }

        self.ctx.bind_to_thread().map_err(failure)?;
        let slot = self.next_slot;
        self.next_slot = (self.next_slot + 1) % self.pinned_ring.len();
        if self.entries[slot].is_some() {
            self.slot_ready_events[slot].synchronize()?;
        }

        // Ensure previous checkpoint_stream D2H from `staging_dev` has completed on GPU.
        if self.staging_in_flight {
            self.staging_free_event.wait_on(compute_stream)?;
        }

        let staging_base = self.staging_dev.device_ptr(compute_stream).0;
        for sl in &self.slices {
            let CudaSeqMixer::GatedDeltaNet(dn) = &layers[sl.layer_idx].seq_mixer else {
                continue;
            };
            if sl.state_bytes > 0 {
                let src_state = dn.state_bf16.device_ptr(compute_stream).0;
                let dst_state = staging_base + (sl.state_offset_bytes as u64);
                let res = unsafe {
                    sys::cuMemcpyDtoDAsync_v2(
                        dst_state,
                        src_state,
                        sl.state_bytes,
                        compute_stream.cu_stream(),
                    )
                };
                if res != sys::cudaError_enum::CUDA_SUCCESS {
                    return Err(drv_err("cuMemcpyDtoDAsync_v2(state_bf16)", res));
                }
            }
            if sl.hist_bytes > 0 {
                let src_hist = dn.conv_hist.device_ptr(compute_stream).0;
                let dst_hist = staging_base + (sl.hist_offset_bytes as u64);
                let res = unsafe {
                    sys::cuMemcpyDtoDAsync_v2(
                        dst_hist,
                        src_hist,
                        sl.hist_bytes,
                        compute_stream.cu_stream(),
                    )
                };
                if res != sys::cudaError_enum::CUDA_SUCCESS {
                    return Err(drv_err("cuMemcpyDtoDAsync_v2(conv_hist)", res));
                }
            }
        }

        // Hand off `staging_dev -> DDR5 pinned_ring[slot]` to dedicated `checkpoint_stream`!
        self.compute_ready_event.record(compute_stream)?;
        self.compute_ready_event.wait_on(&self.checkpoint_stream)?;

        let host_base = self.pinned_ring[slot].as_mut_void_ptr();
        let res = unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                host_base,
                staging_base,
                self.slab_bytes,
                self.checkpoint_stream.cu_stream(),
            )
        };
        if res != sys::cudaError_enum::CUDA_SUCCESS {
            return Err(drv_err("cuMemcpyDtoHAsync_v2(slab)", res));
        }

        self.staging_free_event.record(&self.checkpoint_stream)?;
        self.slot_ready_events[slot].record(&self.checkpoint_stream)?;
        self.staging_in_flight = true;
        self.clock += 1;
        self.entries[slot] = Some(CheckpointEntry {
            token_len: prefix.len(),
            prefix_hash: hash,
            tokens: prefix.to_vec(),
            last_tick: self.clock,
        });
        Ok(())
    }

    /// Restores the snapshot at `slot` back into GPU `BF16` recurrent states and `conv1d` histories.
    fn restore_slot_to_gpu(
        &mut self,
        slot: usize,
        compute_stream: &CudaStream,
        layers: &mut [CudaPlt2Layer],
    ) -> Result<()> {
        self.ctx.bind_to_thread().map_err(failure)?;
        // Ensure the async D2H snapshot into `pinned_ring[slot]` has retired before H2D read.
        self.slot_ready_events[slot].wait_on(compute_stream)?;
        let host_base = self.pinned_ring[slot].as_void_ptr().cast::<u8>();

        for sl in &self.slices {
            let CudaSeqMixer::GatedDeltaNet(dn) = &mut layers[sl.layer_idx].seq_mixer else {
                continue;
            };
            if sl.state_bytes > 0 {
                let dst_state = dn.state_bf16.device_ptr(compute_stream).0;
                let src_state = unsafe { host_base.add(sl.state_offset_bytes).cast::<c_void>() };
                let res = unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        dst_state,
                        src_state,
                        sl.state_bytes,
                        compute_stream.cu_stream(),
                    )
                };
                if res != sys::cudaError_enum::CUDA_SUCCESS {
                    return Err(drv_err("cuMemcpyHtoDAsync_v2(state_bf16)", res));
                }
            }
            if sl.hist_bytes > 0 {
                let dst_hist = dn.conv_hist.device_ptr(compute_stream).0;
                let src_hist = unsafe { host_base.add(sl.hist_offset_bytes).cast::<c_void>() };
                let res = unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        dst_hist,
                        src_hist,
                        sl.hist_bytes,
                        compute_stream.cu_stream(),
                    )
                };
                if res != sys::cudaError_enum::CUDA_SUCCESS {
                    return Err(drv_err("cuMemcpyHtoDAsync_v2(conv_hist)", res));
                }
            }
        }
        self.clock += 1;
        if let Some(entry) = &mut self.entries[slot] {
            entry.last_tick = self.clock;
        }
        Ok(())
    }
}

// =============================================================================
// Device-Resident Layer Graph Structures & Workspace
// =============================================================================

struct CudaDeltaNetMixer {
    n_v_heads: usize,
    n_qk_heads: usize,
    state_dim: usize,
    conv_kernel: usize,
    w_qkv: CudaNvFp4Tensor,
    w_z: CudaNvFp4Tensor,
    w_ab_f16: CudaSlice<u16>,
    dt_bias: CudaSlice<f32>,
    a_decay: CudaSlice<f32>,
    conv_weight: CudaSlice<f32>,
    ssm_norm: CudaSlice<f32>,
    w_out: CudaNvFp4Tensor,
    /// L2-resident `BF16` (`u16`) recurrent state `[n_v_heads, state_dim, state_dim]`.
    state_bf16: CudaSlice<u16>,
    /// Causal 1D convolution history `[qkv_channels, conv_kernel - 1]`.
    conv_hist: CudaSlice<f32>,
}

struct CudaGqaMixer {
    kv_layer_idx: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    window_tokens: Option<usize>,
    w_q: CudaNvFp4Tensor,
    w_k: CudaNvFp4Tensor,
    w_v: CudaNvFp4Tensor,
    w_o: CudaNvFp4Tensor,
    q_norm: Option<CudaSlice<f32>>,
    k_norm: Option<CudaSlice<f32>>,
}

struct CudaAbsorbedMlaMixer {
    n_q_heads: usize,
    kv_lora_rank: usize,
    qk_rope_dim: usize,
    qk_nope_dim: usize,
    v_head_dim: usize,
    w_q_absorbed: CudaNvFp4Tensor,
    w_q_rope: CudaNvFp4Tensor,
    w_kv_a: CudaNvFp4Tensor,
    kv_a_norm: CudaSlice<f32>,
    w_uv_f16: CudaSlice<u16>,
    w_o: CudaNvFp4Tensor,
    /// Compressed `[max_seq_len, kv_lora_rank + qk_rope_dim]` FP16 latent KV cache.
    latent_cache_f16: CudaSlice<u16>,
    mla_seq_len_d: CudaSlice<i32>,
}

enum CudaSeqMixer {
    GatedDeltaNet(CudaDeltaNetMixer),
    Gqa(CudaGqaMixer),
    AbsorbedMla(CudaAbsorbedMlaMixer),
}

enum CudaFfnBlock {
    DenseSwiGlu {
        inter_dim: usize,
        block_teal: bool,
        w_gate: CudaNvFp4Tensor,
        w_up: CudaNvFp4Tensor,
        w_down: CudaNvFp4Tensor,
    },
    SparseMoe {
        n_experts: usize,
        top_k: usize,
        block_teal: bool,
        router: CudaRouterFp16,
        gate_moe: CudaNvFp4MoeTensor,
        up_moe: CudaNvFp4MoeTensor,
        down_moe: CudaNvFp4MoeTensor,
    },
    SharedPlusSparseMoe {
        shared_inter_dim: usize,
        n_routed_experts: usize,
        top_k: usize,
        block_teal: bool,
        shared_gate: CudaNvFp4Tensor,
        shared_up: CudaNvFp4Tensor,
        shared_down: CudaNvFp4Tensor,
        shared_expert_gate_f16: Option<CudaSlice<u16>>,
        router: CudaRouterFp16,
        routed_gate: CudaNvFp4MoeTensor,
        routed_up: CudaNvFp4MoeTensor,
        routed_down: CudaNvFp4MoeTensor,
    },
}

struct CudaPlt2Layer {
    desc: LayerDescriptor,
    input_norm: CudaSlice<f32>,
    seq_mixer: CudaSeqMixer,
    post_attn_norm: CudaSlice<f32>,
    ffn: CudaFfnBlock,
}

struct Plt2Workspace {
    x: CudaSlice<f32>,
    norm: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attn_mid: CudaSlice<f32>,
    dn_qkv: CudaSlice<f32>,
    dn_z: CudaSlice<f32>,
    dn_ab: CudaSlice<f32>,
    dn_wy_w: CudaSlice<f32>,
    dn_wy_u: CudaSlice<f32>,
    dn_wy_g: CudaSlice<f32>,
    dn_wy_lqk: CudaSlice<f32>,
    mla_q_abs: CudaSlice<f32>,
    mla_q_rope: CudaSlice<f32>,
    mla_kv_a: CudaSlice<f32>,
    mla_out_v: CudaSlice<f32>,
    ffn_gate: CudaSlice<f32>,
    ffn_up: CudaSlice<f32>,
    ffn_inter: CudaSlice<f32>,
    ffn_out: CudaSlice<f32>,
    ffn_shared_out: CudaSlice<f32>,
    moe_ids: CudaSlice<i32>,
    moe_weights: CudaSlice<f32>,
    batch_tokens_d: CudaSlice<i32>,
    decode_ctrl_d: CudaSlice<i32>, // [token_id, pos]
    logits_d: CudaSlice<f32>,
    last_hidden_d: CudaSlice<f32>,
    dummy_f32: CudaSlice<f32>,
}

struct Plt2Kernels {
    prepare_decode_seq: CudaFunction,
    embed_batch_f16: CudaFunction,
    rmsnorm: CudaFunction,
    /// `plt2_rmsnorm_r1_k`; swapped into `rmsnorm` for R_1-folded files.
    rmsnorm_r1: CudaFunction,
    residual_add: CudaFunction,
    swiglu: CudaFunction,
    shared_expert_gate: CudaFunction,
    router_fp16_general: CudaFunction,
    qk_norm_rope: CudaFunction,
    append_hot_f16_dev: CudaFunction,
    sliding_window_hot_attn: CudaFunction,
    deltanet_conv_prep: CudaFunction,
    deltanet_l2_and_gates: CudaFunction,
    deltanet_step_bf16: CudaFunction,
    deltanet_wy_prep: CudaFunction,
    deltanet_chunk_prefill_bf16: CudaFunction,
    mla_norm_rope_append: CudaFunction,
    mla_absorbed_decode: CudaFunction,
}

// =============================================================================
// CudaPlt2Runtime — Heterogeneous LayerGraphIr Execution Engine
// =============================================================================

/// Typed operator-graph CUDA runtime executing `.palito v2` (`PLT2`) `LayerGraphIr` stacks:
/// - `3:1 GatedDeltaNet` (`BF16` L2-resident state + `C = 64` chunkwise prefill + async DDR5 checkpoints),
/// - `GqaSoftmax` & `SlidingWindowGqa` (`PagedK4V4TokHadamard` / `PagedFp8E4M3Hadamard`),
/// - `AbsorbedMla` (`[kv_lora_rank + qk_rope_dim]` compressed FP16 latent cache),
/// - `DenseSwiGlu`, `SparseMoe`, and `SharedPlusSparseMoe`,
/// - `Engram` `t = 0` async DDR5 lookup & context-gated residual injection,
/// - Persistent `CudaGraph` decode capture & zero-overhead replay.
pub struct CudaPlt2Runtime {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    ir: LayerGraphIr,
    cfg: Plt2RuntimeConfig,
    d_model: usize,
    vocab_size: usize,
    rms_eps: f32,
    rope_theta: f32,
    rope_neox: i32,
    nvfp4_rt: CudaNvFp4Runtime,
    kernels: Plt2Kernels,
    token_embd_f16: CudaSlice<u16>,
    layers: Vec<CudaPlt2Layer>,
    final_norm: CudaSlice<f32>,
    lm_head: CudaLmHeadTwoStage,
    paged_kv: Option<(PagedKvArena, SequenceKvState)>,
    checkpointer: DeltaStateCheckpointer,
    engram: Option<CudaEngramMemory>,
    split_moe_layers: Vec<Option<SplitMoeLayerRuntime>>,
    moe_caches: Vec<Option<MoeExpertCache>>,
    fast_mtp: Option<FastMtpHeadRuntime>,
    suffix_drafter: SuffixDrafter,
    eb_mtp_controller: EbMtpController,
    capture_expert_masks: bool,
    last_step_expert_masks: Vec<[u64; 6]>,
    work: Plt2Workspace,
    seq_tokens: Vec<i32>,
    last_chunk_tokens: usize,
    decode_graph: Option<CudaGraph>,
}

impl Drop for CudaPlt2Runtime {
    fn drop(&mut self) {
        // Ensure any captured CudaGraph finishes executing before device slices are freed.
        let _ = self.stream.synchronize();
    }
}

impl CudaPlt2Runtime {
    /// Switches every residual RMSNorm (attention input, FFN input, final) to
    /// `plt2_rmsnorm_r1_k`, which applies the online `H_256 * diag(s)` rotation
    /// matching weights converted with R_1 folding. The norm vectors must
    /// already be multiplied by the R_1 signs (`Plt2ModelHost::from_palito_file`
    /// does that). Call before the first decode so a captured graph never
    /// mixes both kernels.
    pub(crate) fn enable_residual_r1_rotation(&mut self) -> Result<()> {
        if !self.d_model.is_multiple_of(256) {
            return Err(Error::Invalid(format!(
                "R_1-folded PLT2 needs d_model % 256 == 0, got {}",
                self.d_model
            )));
        }
        self.decode_graph = None;
        self.kernels.rmsnorm = self.kernels.rmsnorm_r1.clone();
        Ok(())
    }

    /// Opens a `CudaPlt2Runtime` on `device` (e.g. `0` for RTX 5090 `sm_120a`).
    pub fn open_on_device(
        device: usize,
        model: Plt2ModelHost,
        cfg: Plt2RuntimeConfig,
        kernel_cache_dir: Option<&Path>,
    ) -> Result<Self> {
        nvrtc::ensure_libraries().map_err(failure)?;
        let ctx = CudaContext::new(device).map_err(failure)?;
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream().map_err(failure)?;
        Self::new(ctx, stream, model, cfg, kernel_cache_dir)
    }

    /// Initializes `CudaPlt2Runtime` on an existing `CudaContext` and `CudaStream`.
    pub fn new(
        ctx: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        model: Plt2ModelHost,
        cfg: Plt2RuntimeConfig,
        kernel_cache_dir: Option<&Path>,
    ) -> Result<Self> {
        unsafe {
            ctx.disable_event_tracking();
        }
        if model.ir.layers.len() != model.layers.len() {
            return Err(Error::Invalid(format!(
                "LayerGraphIr layers ({}) != Plt2ModelHost layers ({})",
                model.ir.layers.len(),
                model.layers.len()
            )));
        }
        if model.d_model == 0 || model.vocab_size == 0 || cfg.max_batch_tokens == 0 {
            return Err(Error::Invalid("CudaPlt2Runtime requires non-zero model dims".into()));
        }
        if model.token_embd_f16.len() != model.vocab_size * model.d_model
            || model.final_norm.len() != model.d_model
        {
            return Err(Error::Invalid("CudaPlt2Runtime embedding or final_norm shape mismatch".into()));
        }

        let major = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(failure)?;
        let minor = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(failure)?;
        let compute_cap = (major, minor);

        let nvfp4_rt = CudaNvFp4Runtime::new(&ctx, Arc::clone(&stream), compute_cap, kernel_cache_dir)?;

        let ptx = cache::compile(
            kernel_cache_dir,
            PLT2_RUNTIME_CU_SRC,
            CompileOptions {
                fmad: Some(true),
                options: vec![cache::nvrtc_arch_flag(compute_cap, true)],
                ..Default::default()
            },
        )?;
        let module = ctx.load_module(ptx).map_err(failure)?;
        let load = |name: &str| module.load_function(name).map_err(failure);

        let kernels = Plt2Kernels {
            prepare_decode_seq: load("plt2_prepare_decode_seq_k")?,
            embed_batch_f16: load("plt2_embed_batch_f16_k")?,
            rmsnorm: load("plt2_rmsnorm_k")?,
            rmsnorm_r1: load("plt2_rmsnorm_r1_k")?,
            residual_add: load("plt2_residual_add_k")?,
            swiglu: load("plt2_swiglu_k")?,
            shared_expert_gate: load("plt2_shared_expert_gate_k")?,
            router_fp16_general: load("plt2_router_fp16_topk_general_k")?,
            qk_norm_rope: load("plt2_qk_norm_rope_k")?,
            append_hot_f16_dev: load("plt2_append_hot_f16_dev_k")?,
            sliding_window_hot_attn: load("plt2_sliding_window_hot_attn_k")?,
            deltanet_conv_prep: load("deltanet_conv_gates_prep_k")?,
            deltanet_l2_and_gates: load("deltanet_l2_and_gates_k")?,
            deltanet_step_bf16: load("deltanet_step_bf16_k")?,
            deltanet_wy_prep: load("deltanet_wy_prep_k")?,
            deltanet_chunk_prefill_bf16: load("deltanet_chunk_prefill_bf16_k")?,
            mla_norm_rope_append: load("mla_norm_rope_append_k")?,
            mla_absorbed_decode: load("mla_absorbed_decode_k")?,
        };

        let d_model = model.d_model;
        let max_m = cfg.max_batch_tokens.max(DELTANET_PREFILL_CHUNK);

        let mut max_q_elems = 1usize;
        let mut max_kv_elems = 1usize;
        let mut max_dn_qkv = 1usize;
        let mut max_dn_v = 1usize;
        let mut max_dn_v_heads = 1usize;
        let mut max_mla_q_abs = 1usize;
        let mut max_mla_q_rope = 1usize;
        let mut max_mla_kv_a = 1usize;
        let mut max_mla_out_v = 1usize;
        let mut max_mla_lora = 0usize;
        let mut max_ffn_inter = 1usize;
        let mut max_topk = 1usize;
        let mut max_router_experts = 0usize;

        let mut gqa_spec: Option<(usize, usize, usize, KvPageFormat)> = None;
        let mut n_gqa_layers = 0usize;
        let mut recurrent_ckpt_dims = Vec::new();
        let mut cuda_layers = Vec::with_capacity(model.layers.len());

        for (layer_idx, (desc, host_lw)) in model
            .ir
            .layers
            .iter()
            .cloned()
            .zip(model.layers.into_iter())
            .enumerate()
        {
            if host_lw.input_norm.len() != d_model || host_lw.post_attn_norm.len() != d_model {
                return Err(Error::Invalid(format!("Layer {layer_idx} RMSNorm len != d_model")));
            }
            let input_norm = stream.clone_htod(&host_lw.input_norm).map_err(failure)?;
            let post_attn_norm = stream.clone_htod(&host_lw.post_attn_norm).map_err(failure)?;

            let seq_mixer = match (&desc.seq_mixer, host_lw.seq_mixer) {
                (
                    &SeqMixerKind::GatedDeltaNet {
                        n_v_heads,
                        n_qk_heads,
                        state_dim,
                        conv_kernel,
                    },
                    Plt2SeqMixerWeightsHost::GatedDeltaNet(dn),
                ) => {
                    let n_vh = n_v_heads as usize;
                    let n_qkh = n_qk_heads as usize;
                    let s_dim = state_dim as usize;
                    let c_kern = conv_kernel as usize;
                    if n_vh == 0
                        || n_qkh == 0
                        || !n_vh.is_multiple_of(n_qkh)
                        || !matches!(s_dim, 32 | 64 | 128)
                        || c_kern < 1
                    {
                        return Err(Error::Invalid(format!(
                            "Layer {layer_idx} unsupported GatedDeltaNet geometry: H_v={n_vh}, H_qk={n_qkh}, state_dim={s_dim}, conv={c_kern}"
                        )));
                    }
                    let qk_dim = n_qkh * s_dim;
                    let v_dim = n_vh * s_dim;
                    let qkv_ch = 2 * qk_dim + v_dim;
                    if dn.w_qkv.rows != qkv_ch
                        || dn.w_qkv.cols != d_model
                        || dn.w_z.rows != v_dim
                        || dn.w_z.cols != d_model
                        || dn.w_out.rows != d_model
                        || dn.w_out.cols != v_dim
                        || dn.w_ab_f16.len() != 2 * n_vh * d_model
                        || dn.dt_bias.len() != n_vh
                        || dn.a_decay.len() != n_vh
                        || dn.conv_weight.len() != qkv_ch * c_kern
                        || dn.ssm_norm.len() != s_dim
                    {
                        return Err(Error::Invalid(format!(
                            "Layer {layer_idx} GatedDeltaNet tensor shape mismatch"
                        )));
                    }

                    max_dn_qkv = max_dn_qkv.max(qkv_ch);
                    max_dn_v = max_dn_v.max(v_dim);
                    max_dn_v_heads = max_dn_v_heads.max(n_vh);

                    let state_elems = n_vh * s_dim * s_dim;
                    let hist_elems = qkv_ch * c_kern.saturating_sub(1);
                    recurrent_ckpt_dims.push((layer_idx, state_elems, hist_elems));

                    CudaSeqMixer::GatedDeltaNet(CudaDeltaNetMixer {
                        n_v_heads: n_vh,
                        n_qk_heads: n_qkh,
                        state_dim: s_dim,
                        conv_kernel: c_kern,
                        w_qkv: nvfp4_rt.upload_tensor(&dn.w_qkv)?,
                        w_z: nvfp4_rt.upload_tensor(&dn.w_z)?,
                        w_ab_f16: stream.clone_htod(&dn.w_ab_f16).map_err(failure)?,
                        dt_bias: stream.clone_htod(&dn.dt_bias).map_err(failure)?,
                        a_decay: stream.clone_htod(&dn.a_decay).map_err(failure)?,
                        conv_weight: stream.clone_htod(&dn.conv_weight).map_err(failure)?,
                        ssm_norm: stream.clone_htod(&dn.ssm_norm).map_err(failure)?,
                        w_out: nvfp4_rt.upload_tensor(&dn.w_out)?,
                        state_bf16: stream.alloc_zeros::<u16>(state_elems).map_err(failure)?,
                        conv_hist: stream.alloc_zeros::<f32>(hist_elems.max(1)).map_err(failure)?,
                    })
                }
                (
                    &SeqMixerKind::GqaSoftmax {
                        n_q_heads,
                        n_kv_heads,
                        head_dim,
                        rotary_dim,
                        qk_norm,
                    },
                    Plt2SeqMixerWeightsHost::Gqa(gqa),
                ) => {
                    let n_qh = n_q_heads as usize;
                    let n_kvh = n_kv_heads as usize;
                    let h_dim = head_dim as usize;
                    let r_dim = rotary_dim as usize;
                    let fmt = match desc.kv_policy {
                        KvQuantPolicy::PagedFp8E4M3Hadamard => KvPageFormat::Fp8E4M3Hadamard,
                        _ => KvPageFormat::K4V4Hadamard,
                    };
                    if let Some((eq_q, eq_kv, eq_d, _)) = gqa_spec {
                        if (eq_q, eq_kv, eq_d) != (n_qh, n_kvh, h_dim) {
                            return Err(Error::Invalid(
                                "All GQA layers sharing PagedKvArena must have matching head geometry".into(),
                            ));
                        }
                    } else {
                        gqa_spec = Some((n_qh, n_kvh, h_dim, fmt));
                    }
                    let kv_layer_idx = n_gqa_layers;
                    n_gqa_layers += 1;

                    max_q_elems = max_q_elems.max(n_qh * h_dim);
                    max_kv_elems = max_kv_elems.max(n_kvh * h_dim);

                    let q_norm_d = if qk_norm {
                        let qn = gqa
                            .q_norm
                            .ok_or_else(|| Error::Invalid("missing q_norm for qk_norm=true".into()))?;
                        Some(stream.clone_htod(&qn).map_err(failure)?)
                    } else {
                        None
                    };
                    let k_norm_d = if qk_norm {
                        let kn = gqa
                            .k_norm
                            .ok_or_else(|| Error::Invalid("missing k_norm for qk_norm=true".into()))?;
                        Some(stream.clone_htod(&kn).map_err(failure)?)
                    } else {
                        None
                    };

                    CudaSeqMixer::Gqa(CudaGqaMixer {
                        kv_layer_idx,
                        n_q_heads: n_qh,
                        n_kv_heads: n_kvh,
                        head_dim: h_dim,
                        rotary_dim: r_dim,
                        window_tokens: None,
                        w_q: nvfp4_rt.upload_tensor(&gqa.w_q)?,
                        w_k: nvfp4_rt.upload_tensor(&gqa.w_k)?,
                        w_v: nvfp4_rt.upload_tensor(&gqa.w_v)?,
                        w_o: nvfp4_rt.upload_tensor(&gqa.w_o)?,
                        q_norm: q_norm_d,
                        k_norm: k_norm_d,
                    })
                }
                (
                    &SeqMixerKind::SlidingWindowGqa {
                        n_q_heads,
                        n_kv_heads,
                        head_dim,
                        window_tokens,
                        qk_norm,
                    },
                    Plt2SeqMixerWeightsHost::Gqa(gqa),
                ) => {
                    let n_qh = n_q_heads as usize;
                    let n_kvh = n_kv_heads as usize;
                    let h_dim = head_dim as usize;
                    let fmt = match desc.kv_policy {
                        KvQuantPolicy::PagedFp8E4M3Hadamard => KvPageFormat::Fp8E4M3Hadamard,
                        _ => KvPageFormat::K4V4Hadamard,
                    };
                    if let Some((eq_q, eq_kv, eq_d, _)) = gqa_spec {
                        if (eq_q, eq_kv, eq_d) != (n_qh, n_kvh, h_dim) {
                            return Err(Error::Invalid(
                                "All GQA layers sharing PagedKvArena must have matching head geometry".into(),
                            ));
                        }
                    } else {
                        gqa_spec = Some((n_qh, n_kvh, h_dim, fmt));
                    }
                    let kv_layer_idx = n_gqa_layers;
                    n_gqa_layers += 1;

                    max_q_elems = max_q_elems.max(n_qh * h_dim);
                    max_kv_elems = max_kv_elems.max(n_kvh * h_dim);

                    let q_norm_d = if qk_norm {
                        let qn = gqa
                            .q_norm
                            .ok_or_else(|| Error::Invalid("missing q_norm for qk_norm=true".into()))?;
                        Some(stream.clone_htod(&qn).map_err(failure)?)
                    } else {
                        None
                    };
                    let k_norm_d = if qk_norm {
                        let kn = gqa
                            .k_norm
                            .ok_or_else(|| Error::Invalid("missing k_norm for qk_norm=true".into()))?;
                        Some(stream.clone_htod(&kn).map_err(failure)?)
                    } else {
                        None
                    };

                    CudaSeqMixer::Gqa(CudaGqaMixer {
                        kv_layer_idx,
                        n_q_heads: n_qh,
                        n_kv_heads: n_kvh,
                        head_dim: h_dim,
                        rotary_dim: h_dim,
                        window_tokens: Some(window_tokens as usize),
                        w_q: nvfp4_rt.upload_tensor(&gqa.w_q)?,
                        w_k: nvfp4_rt.upload_tensor(&gqa.w_k)?,
                        w_v: nvfp4_rt.upload_tensor(&gqa.w_v)?,
                        w_o: nvfp4_rt.upload_tensor(&gqa.w_o)?,
                        q_norm: q_norm_d,
                        k_norm: k_norm_d,
                    })
                }
                (
                    &SeqMixerKind::AbsorbedMla {
                        n_q_heads,
                        kv_lora_rank,
                        qk_rope_dim,
                        qk_nope_dim,
                        v_head_dim,
                    },
                    Plt2SeqMixerWeightsHost::AbsorbedMla(mla),
                ) => {
                    let n_qh = n_q_heads as usize;
                    let d_c = kv_lora_rank as usize;
                    let d_r = qk_rope_dim as usize;
                    let d_nope = qk_nope_dim as usize;
                    let d_v = v_head_dim as usize;
                    let lat_stride = d_c + d_r;
                    if mla.w_q_absorbed.rows != n_qh * d_c
                        || mla.w_q_absorbed.cols != d_model
                        || mla.w_q_rope.rows != n_qh * d_r
                        || mla.w_q_rope.cols != d_model
                        || mla.w_kv_a.rows != lat_stride
                        || mla.w_kv_a.cols != d_model
                        || mla.kv_a_norm.len() != d_c
                        || mla.w_uv_f16.len() != n_qh * d_v * d_c
                        || mla.w_o.rows != d_model
                        || mla.w_o.cols != n_qh * d_v
                    {
                        return Err(Error::Invalid(format!(
                            "Layer {layer_idx} AbsorbedMla tensor shape mismatch"
                        )));
                    }

                    max_mla_q_abs = max_mla_q_abs.max(n_qh * d_c);
                    max_mla_q_rope = max_mla_q_rope.max(n_qh * d_r);
                    max_mla_kv_a = max_mla_kv_a.max(lat_stride);
                    max_mla_out_v = max_mla_out_v.max(n_qh * d_v);
                    max_mla_lora = max_mla_lora.max(d_c);

                    CudaSeqMixer::AbsorbedMla(CudaAbsorbedMlaMixer {
                        n_q_heads: n_qh,
                        kv_lora_rank: d_c,
                        qk_rope_dim: d_r,
                        qk_nope_dim: d_nope,
                        v_head_dim: d_v,
                        w_q_absorbed: nvfp4_rt.upload_tensor(&mla.w_q_absorbed)?,
                        w_q_rope: nvfp4_rt.upload_tensor(&mla.w_q_rope)?,
                        w_kv_a: nvfp4_rt.upload_tensor(&mla.w_kv_a)?,
                        kv_a_norm: stream.clone_htod(&mla.kv_a_norm).map_err(failure)?,
                        w_uv_f16: stream.clone_htod(&mla.w_uv_f16).map_err(failure)?,
                        w_o: nvfp4_rt.upload_tensor(&mla.w_o)?,
                        latent_cache_f16: stream
                            .alloc_zeros::<u16>(cfg.max_seq_len * lat_stride)
                            .map_err(failure)?,
                        mla_seq_len_d: stream.alloc_zeros::<i32>(1).map_err(failure)?,
                    })
                }
                _ => {
                    return Err(Error::Invalid(format!(
                        "Layer {layer_idx} SeqMixerKind does not match provided Plt2SeqMixerWeightsHost"
                    )));
                }
            };

            let ffn = match (&desc.ffn, host_lw.ffn) {
                (
                    &FfnKind::DenseSwiGlu { intermediate_dim },
                    Plt2FfnWeightsHost::DenseSwiGlu {
                        w_gate,
                        w_up,
                        w_down,
                    },
                ) => {
                    let inter = intermediate_dim as usize;
                    max_ffn_inter = max_ffn_inter.max(inter);
                    let down_d = if desc.block_teal_k16 {
                        nvfp4_rt.upload_wdown_teal(&w_down)?
                    } else {
                        nvfp4_rt.upload_tensor(&w_down)?
                    };
                    CudaFfnBlock::DenseSwiGlu {
                        inter_dim: inter,
                        block_teal: desc.block_teal_k16,
                        w_gate: nvfp4_rt.upload_tensor(&w_gate)?,
                        w_up: nvfp4_rt.upload_tensor(&w_up)?,
                        w_down: down_d,
                    }
                }
                (
                    &FfnKind::SparseMoe {
                        n_experts,
                        top_k,
                        expert_inter_dim,
                    },
                    Plt2FfnWeightsHost::SparseMoe {
                        router,
                        gate_moe,
                        up_moe,
                        down_moe,
                    },
                ) => {
                    let n_exp = n_experts as usize;
                    let tk = top_k as usize;
                    max_ffn_inter = max_ffn_inter.max(expert_inter_dim as usize);
                    max_topk = max_topk.max(tk);
                    max_router_experts = max_router_experts.max(n_exp);
                    CudaFfnBlock::SparseMoe {
                        n_experts: n_exp,
                        top_k: tk,
                        block_teal: desc.block_teal_k16,
                        router: nvfp4_rt.upload_router_fp16(&router)?,
                        gate_moe: nvfp4_rt.upload_moe_tensor(&gate_moe)?,
                        up_moe: nvfp4_rt.upload_moe_tensor(&up_moe)?,
                        down_moe: nvfp4_rt.upload_moe_tensor(&down_moe)?,
                    }
                }
                (
                    &FfnKind::SharedPlusSparseMoe {
                        n_shared_experts,
                        shared_inter_dim,
                        n_routed_experts,
                        top_k,
                        routed_inter_dim,
                    },
                    Plt2FfnWeightsHost::SharedPlusSparseMoe {
                        shared_gate,
                        shared_up,
                        shared_down,
                        shared_expert_gate_f16,
                        router,
                        routed_gate,
                        routed_up,
                        routed_down,
                    },
                ) => {
                    let total_shared = (n_shared_experts * shared_inter_dim) as usize;
                    let n_exp = n_routed_experts as usize;
                    let tk = top_k as usize;
                    max_ffn_inter = max_ffn_inter
                        .max(total_shared)
                        .max(routed_inter_dim as usize);
                    max_topk = max_topk.max(tk);
                    max_router_experts = max_router_experts.max(n_exp);

                    let shared_down_d = if desc.block_teal_k16 {
                        nvfp4_rt.upload_wdown_teal(&shared_down)?
                    } else {
                        nvfp4_rt.upload_tensor(&shared_down)?
                    };
                    let seg_d = match shared_expert_gate_f16 {
                        Some(v) => {
                            if v.len() != d_model {
                                return Err(Error::Invalid("shared_expert_gate_f16 len != d_model".into()));
                            }
                            Some(stream.clone_htod(&v).map_err(failure)?)
                        }
                        None => None,
                    };

                    CudaFfnBlock::SharedPlusSparseMoe {
                        shared_inter_dim: total_shared,
                        n_routed_experts: n_exp,
                        top_k: tk,
                        block_teal: desc.block_teal_k16,
                        shared_gate: nvfp4_rt.upload_tensor(&shared_gate)?,
                        shared_up: nvfp4_rt.upload_tensor(&shared_up)?,
                        shared_down: shared_down_d,
                        shared_expert_gate_f16: seg_d,
                        router: nvfp4_rt.upload_router_fp16(&router)?,
                        routed_gate: nvfp4_rt.upload_moe_tensor(&routed_gate)?,
                        routed_up: nvfp4_rt.upload_moe_tensor(&routed_up)?,
                        routed_down: nvfp4_rt.upload_moe_tensor(&routed_down)?,
                    }
                }
                _ => {
                    return Err(Error::Invalid(format!(
                        "Layer {layer_idx} FfnKind does not match provided Plt2FfnWeightsHost"
                    )));
                }
            };

            cuda_layers.push(CudaPlt2Layer {
                desc,
                input_norm,
                seq_mixer,
                post_attn_norm,
                ffn,
            });
        }

        if max_mla_lora > 0 {
            let mla_smem = (5 * max_mla_lora + 8) * std::mem::size_of::<f32>();
            if mla_smem > 48 * 1024 {
                kernels
                    .mla_absorbed_decode
                    .set_attribute(
                        sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        mla_smem as i32,
                    )
                    .map_err(failure)?;
            }
        }
        if max_router_experts > 0 {
            let rtr_smem = (d_model + max_router_experts) * std::mem::size_of::<f32>();
            if rtr_smem > 48 * 1024 {
                kernels
                    .router_fp16_general
                    .set_attribute(
                        sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        rtr_smem as i32,
                    )
                    .map_err(failure)?;
            }
        }

        let paged_kv = if let Some((n_q_heads, n_kv_heads, head_dim, format)) = gqa_spec {
            let pkv_cfg = PagedKvConfig {
                n_layers: n_gqa_layers,
                n_q_heads,
                n_kv_heads,
                head_dim,
                max_pages: cfg.max_kv_pages,
                max_seq_len: cfg.max_seq_len,
                format,
                // Keep 64-token FP16 hot-tail ring enabled so single-token decode is 100%
                // CUDA-Graph capturable via device position pointers without host reallocation.
                hot_tail_enabled: true,
                default_splits: cfg.kv_splits,
            };
            let arena = PagedKvArena::new(
                Arc::clone(&ctx),
                Arc::clone(&stream),
                pkv_cfg,
                kernel_cache_dir,
            )?;
            let seq = arena.new_sequence()?;
            Some((arena, seq))
        } else {
            None
        };

        let effective_stride = cfg
            .checkpoint_stride_override
            .unwrap_or(model.ir.state_checkpoint_stride as usize);
        if effective_stride > 0 && paged_kv.is_some() && !effective_stride.is_multiple_of(PAGE_TOKENS) {
            return Err(Error::Invalid(format!(
                "checkpoint_stride ({effective_stride}) must be a multiple of PAGE_TOKENS ({PAGE_TOKENS})"
            )));
        }

        let checkpointer = DeltaStateCheckpointer::new(
            &ctx,
            effective_stride,
            cfg.max_delta_checkpoints,
            &recurrent_ckpt_dims,
        )?;

        let engram = match model.engram {
            Some(bundle) => Some(CudaEngramMemory::new(
                &ctx,
                &stream,
                bundle,
                max_m,
                kernel_cache_dir,
            )?),
            None => None,
        };

        let max_chunks = max_m.div_ceil(DELTANET_PREFILL_CHUNK).max(1);
        let alloc_f32 = |n: usize| stream.alloc_zeros::<f32>(n.max(1)).map_err(failure);

        let work = Plt2Workspace {
            x: alloc_f32(max_m * d_model)?,
            norm: alloc_f32(max_m * d_model)?,
            attn_out: alloc_f32(max_m * d_model)?,
            q: alloc_f32(max_m * max_q_elems)?,
            k: alloc_f32(max_m * max_kv_elems)?,
            v: alloc_f32(max_m * max_kv_elems)?,
            attn_mid: alloc_f32(max_m * max_q_elems)?,
            dn_qkv: alloc_f32(max_m * max_dn_qkv)?,
            dn_z: alloc_f32(max_m * max_dn_v)?,
            dn_ab: alloc_f32(max_m * 2 * max_dn_v_heads)?,
            dn_wy_w: alloc_f32(max_m * max_dn_v)?,
            dn_wy_u: alloc_f32(max_m * max_dn_v)?,
            dn_wy_g: alloc_f32(max_m * max_dn_v_heads)?,
            dn_wy_lqk: alloc_f32(
                max_chunks
                    * max_dn_v_heads
                    * DELTANET_PREFILL_CHUNK
                    * DELTANET_PREFILL_CHUNK,
            )?,
            mla_q_abs: alloc_f32(max_m * max_mla_q_abs)?,
            mla_q_rope: alloc_f32(max_m * max_mla_q_rope)?,
            mla_kv_a: alloc_f32(max_m * max_mla_kv_a)?,
            mla_out_v: alloc_f32(max_m * max_mla_out_v)?,
            ffn_gate: alloc_f32(max_m * max_ffn_inter)?,
            ffn_up: alloc_f32(max_m * max_ffn_inter)?,
            ffn_inter: alloc_f32(max_m * max_ffn_inter)?,
            ffn_out: alloc_f32(max_m * d_model)?,
            ffn_shared_out: alloc_f32(max_m * d_model)?,
            moe_ids: stream
                .alloc_zeros::<i32>((max_m * max_topk).max(1))
                .map_err(failure)?,
            moe_weights: alloc_f32(max_m * max_topk)?,
            batch_tokens_d: stream.alloc_zeros::<i32>(max_m).map_err(failure)?,
            decode_ctrl_d: stream.alloc_zeros::<i32>(2).map_err(failure)?,
            logits_d: alloc_f32(max_m * model.vocab_size)?,
            last_hidden_d: alloc_f32(d_model)?,
            dummy_f32: alloc_f32(1)?,
        };

        let token_embd_f16 = stream.clone_htod(&model.token_embd_f16).map_err(failure)?;
        let final_norm = stream.clone_htod(&model.final_norm).map_err(failure)?;
        let lm_head = nvfp4_rt.upload_lm_head_two_stage(&model.lm_head)?;

        let rope_neox = i32::from(!model.ir.arch_family.ends_with("-norm"));

        let n_layers = cuda_layers.len();
        let split_moe_layers: Vec<Option<SplitMoeLayerRuntime>> =
            (0..n_layers).map(|_| None).collect();
        let moe_caches: Vec<Option<MoeExpertCache>> = (0..n_layers).map(|_| None).collect();

        Ok(Self {
            ctx,
            stream,
            ir: model.ir,
            cfg,
            d_model,
            vocab_size: model.vocab_size,
            rms_eps: model.rms_eps,
            rope_theta: model.rope_theta,
            rope_neox,
            nvfp4_rt,
            kernels,
            token_embd_f16,
            layers: cuda_layers,
            final_norm,
            lm_head,
            paged_kv,
            checkpointer,
            engram,
            split_moe_layers,
            moe_caches,
            fast_mtp: None,
            suffix_drafter: SuffixDrafter::new(8),
            eb_mtp_controller: EbMtpController::with_default_budget(),
            capture_expert_masks: false,
            last_step_expert_masks: Vec::new(),
            work,
            seq_tokens: Vec::new(),
            last_chunk_tokens: 0,
            decode_graph: None,
        })
    }

    #[inline]
    pub fn ir(&self) -> &LayerGraphIr {
        &self.ir
    }

    #[inline]
    pub fn current_seq_len(&self) -> usize {
        self.seq_tokens.len()
    }

    #[inline]
    pub fn checkpointer(&self) -> &DeltaStateCheckpointer {
        &self.checkpointer
    }

    #[inline]
    pub fn has_decode_graph(&self) -> bool {
        self.decode_graph.is_some()
    }

    /// Returns a reference to the attached `CudaEngramMemory`, if any.
    #[inline]
    pub fn engram(&self) -> Option<&CudaEngramMemory> {
        self.engram.as_ref()
    }

    /// Attaches a tiered `EngramBackingStore` (bounded L1 cache + batched `io_uring` NVMe)
    /// to this runtime via `CudaEngramMemory::new_tiered`, invalidating any prior `CudaGraph`.
    pub fn attach_tiered_engram(
        &mut self,
        desc: EngramTableDesc,
        store: EngramBackingStore,
        inject_layers: Vec<EngramInjectWeightsHost>,
        kernel_cache_dir: Option<&Path>,
    ) -> Result<()> {
        let max_m = self.cfg.max_batch_tokens.max(1);
        let mem = CudaEngramMemory::new_tiered(
            &self.ctx,
            &self.stream,
            desc,
            self.d_model,
            store,
            inject_layers,
            max_m,
            kernel_cache_dir,
        )?;
        self.engram = Some(mem);
        self.decode_graph = None;
        Ok(())
    }

    /// Attaches an offloaded `SplitMoeLayerRuntime` (GPU hot experts + 24T AVX-VNNI DDR5 cold
    /// experts via `forward_batched`) and optional `MoeExpertCache` to `layer_idx`.
    pub fn attach_split_moe_layer(
        &mut self,
        layer_idx: usize,
        split_moe: SplitMoeLayerRuntime,
        cache: Option<MoeExpertCache>,
    ) -> Result<()> {
        if layer_idx >= self.layers.len() {
            return Err(Error::Invalid(format!(
                "attach_split_moe_layer: layer_idx {layer_idx} >= n_layers {}",
                self.layers.len()
            )));
        }
        match &self.layers[layer_idx].ffn {
            CudaFfnBlock::SparseMoe { .. } | CudaFfnBlock::SharedPlusSparseMoe { .. } => {}
            CudaFfnBlock::DenseSwiGlu { .. } => {
                return Err(Error::Invalid(format!(
                    "attach_split_moe_layer: layer {layer_idx} is DenseSwiGlu, not MoE"
                )));
            }
        }
        self.split_moe_layers[layer_idx] = Some(split_moe);
        self.moe_caches[layer_idx] = cache;
        self.decode_graph = None;
        Ok(())
    }

    /// Attaches a Shared-KV `FastMtpHeadRuntime` for hybrid `SuffixDrafter` + `FastMtpHeadRuntime`
    /// ($K = 4\text{–}5$) speculative decoding.
    pub fn attach_fast_mtp(&mut self, fast_mtp: FastMtpHeadRuntime) {
        self.fast_mtp = Some(fast_mtp);
    }

    /// Returns the 384-bit GPU-resident expert bitmask for `layer_idx` (`[u64::MAX; 6]` if all
    /// experts are VRAM-resident).
    ///
    /// When a static `SplitMoeLayerRuntime` is attached, derives residency directly from its
    /// active GPU placement table so `resident_mask` never drifts from actual VRAM slots.
    pub fn moe_resident_bitmask_384(&self, layer_idx: usize) -> [u64; 6] {
        if let Some(Some(split_moe)) = self.split_moe_layers.get(layer_idx) {
            let placement = split_moe.placement();
            let mut mask = [0u64; 6];
            for (e, &slot) in placement.gpu_slot_of_expert.iter().enumerate().take(384) {
                if slot >= 0 {
                    mask[e / 64] |= 1u64 << (e % 64);
                }
            }
            return mask;
        }
        if let Some(Some(cache)) = self.moe_caches.get(layer_idx) {
            return cache.resident_bitmask_384();
        }
        [u64::MAX; 6]
    }

    /// Returns the intersection of 384-bit GPU-resident expert masks across all offloaded MoE
    /// layers (`[u64::MAX; 6]` when no offloaded MoE layer is attached).
    pub fn combined_resident_bitmask_384(&self) -> [u64; 6] {
        let mut combined = [u64::MAX; 6];
        let mut any = false;
        for layer_idx in 0..self.layers.len() {
            if self.moe_caches[layer_idx].is_some() || self.split_moe_layers[layer_idx].is_some() {
                let m = self.moe_resident_bitmask_384(layer_idx);
                for w in 0..6 {
                    combined[w] &= m[w];
                }
                any = true;
            }
        }
        if any { combined } else { [u64::MAX; 6] }
    }

    #[inline]
    pub fn eb_mtp_controller(&self) -> &EbMtpController {
        &self.eb_mtp_controller
    }

    #[inline]
    pub fn eb_mtp_controller_mut(&mut self) -> &mut EbMtpController {
        &mut self.eb_mtp_controller
    }

    #[inline]
    pub fn suffix_drafter(&self) -> &SuffixDrafter {
        &self.suffix_drafter
    }

    #[inline]
    pub fn suffix_drafter_mut(&mut self) -> &mut SuffixDrafter {
        &mut self.suffix_drafter
    }

    fn has_recurrent_layers(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l.seq_mixer, CudaSeqMixer::GatedDeltaNet(_)))
    }

    /// Hybrid drafter combining CPU-only `SuffixDrafter` (preferred when match >= 3 tokens)
    /// and Shared-KV `FastMtpHeadRuntime` ($K = 4\text{–}5$), followed by 384-bit cache-aware
    /// Tier-1 `EbMtpController::prune_tree_cache_aware` gating on `e_cold_max`.
    pub fn draft_hybrid_tree(
        &mut self,
        root_token: u32,
        max_draft: usize,
        e_cold_max: usize,
    ) -> Result<SpecTree> {
        let k = max_draft.clamp(1, 5);
        let suffix_cont = self.suffix_drafter.draft(k);
        let mut tree = if suffix_cont.len() >= 3 {
            SpecTree::from_chain(root_token, &suffix_cont)
        } else if let (Some(fast_mtp), Some((arena, seq))) =
            (&self.fast_mtp, &mut self.paged_kv)
        {
            let (raw_tree, _scores) = fast_mtp.draft_tree(
                &self.nvfp4_rt,
                arena,
                seq,
                &self.work.last_hidden_d,
                root_token,
                &self.token_embd_f16,
                &self.lm_head,
                FastMtpDraftMode::Chain,
                Some(k),
            )?;
            raw_tree
        } else if !suffix_cont.is_empty() {
            SpecTree::from_chain(root_token, &suffix_cont)
        } else {
            SpecTree::from_chain(root_token, &[])
        };

        let resident_mask = self.combined_resident_bitmask_384();
        self.eb_mtp_controller
            .prune_tree_cache_aware(&mut tree, &resident_mask, e_cold_max);
        Ok(tree)
    }

    /// Offloaded cache-aware speculative decode step combining hybrid `SuffixDrafter` +
    /// `FastMtpHeadRuntime` ($K = 4\text{–}5$), 384-bit `EbMtpController` (`e_cold_max`),
    /// batched `SplitMoeLayerRuntime::forward_batched`, and tiered `Engram` prefetch.
    ///
    /// Guarantees 100% bit-exact greedy parity with eager single-token `step_decode`: root node 0
    /// is always verified and emitted, and any rejected draft KV positions are rewound cleanly.
    pub fn step_decode_speculative(
        &mut self,
        root_token: i32,
        pos: usize,
        max_draft: usize,
        e_cold_max: usize,
    ) -> Result<Vec<i32>> {
        if pos != self.seq_tokens.len() {
            return Err(Error::Invalid(format!(
                "step_decode_speculative pos ({pos}) != current_seq_len ({})",
                self.seq_tokens.len()
            )));
        }
        let max_avail = self.cfg.max_seq_len.saturating_sub(pos + 1);
        if max_avail == 0 {
            let logits = self.step_decode(root_token, pos)?;
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .map_or(0, |(i, _)| i as i32);
            return Ok(vec![next]);
        }

        // Feed root_token into SuffixDrafter so suffix lookup sees the exact sequence up to `pos`.
        self.suffix_drafter.push_tokens(&[root_token as u32]);
        let eff_draft = max_draft.clamp(1, 5).min(max_avail).min(self.cfg.max_batch_tokens.saturating_sub(1));
        let tree = if eff_draft > 0 {
            self.draft_hybrid_tree(root_token as u32, eff_draft, e_cold_max)?
        } else {
            SpecTree::from_chain(root_token as u32, &[])
        };

        // Single-node tree or recurrent DeltaNet models fall back to exact M=1 decode.
        if tree.len() <= 1 || !tree.is_chain() || self.has_recurrent_layers() {
            let logits = if self.decode_graph.is_some() {
                self.replay_decode_step_inner(root_token, pos, false)?
            } else {
                self.last_step_expert_masks.clear();
                self.last_step_expert_masks.resize(1, [0u64; 6]);
                self.capture_expert_masks = true;
                let res = self.step_decode_inner(root_token, pos, false);
                self.capture_expert_masks = false;
                let l = res?;
                self.eb_mtp_controller.observe_verified(
                    &SpecTree::from_chain(root_token as u32, &[]),
                    &[1u8],
                    &self.last_step_expert_masks,
                );
                l
            };
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .map_or(0, |(i, _)| i as i32);
            return Ok(vec![next]);
        }

        // Batched M = K verification across all layers (uses SplitMoeLayerRuntime::forward_batched
        // and batched Engram prefetch automatically via forward_chunk_internal!).
        let m = tree.len();
        let chunk_tokens: Vec<i32> = tree.tokens.iter().map(|&t| t as i32).collect();
        self.last_step_expert_masks.clear();
        self.last_step_expert_masks.resize(m, [0u64; 6]);
        self.capture_expert_masks = true;
        let fwd_res = self.forward_chunk_internal(&chunk_tokens, pos);
        self.capture_expert_masks = false;
        fwd_res?;

        // Record observed 384-bit routed expert masks into TokenExpertCache so future
        // `prune_tree_cache_aware` calls use real per-token routing masks.
        let all_alive = vec![1u8; m];
        self.eb_mtp_controller
            .observe_verified(&tree, &all_alive, &self.last_step_expert_masks);

        Self::launch_rmsnorm(
            &self.stream,
            &self.kernels.rmsnorm,
            &self.work.x,
            &self.final_norm,
            &mut self.work.norm,
            self.d_model,
            self.rms_eps,
            m,
        )?;
        self.nvfp4_rt.lm_head_two_stage(
            &self.lm_head,
            &self.work.norm,
            &mut self.work.logits_d,
            m,
            self.cfg.lm_head_shortlist_k,
        )?;

        let logits_view = self.work.logits_d.slice(0..m * self.vocab_size);
        let logits_all = self.stream.clone_dtoh(&logits_view).map_err(failure)?;
        let mut target_argmax = Vec::with_capacity(m);
        for row in 0..m {
            let slice = &logits_all[row * self.vocab_size..(row + 1) * self.vocab_size];
            let best = slice
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                .map_or(0, |(i, _)| i as u32);
            target_argmax.push(best);
        }

        let (accepted_u32, _path) = self
            .eb_mtp_controller
            .verify_greedy(&tree, &target_argmax, None);
        let last_accepted_row = accepted_u32.len() - 1;
        {
            let src = self
                .work
                .x
                .slice(last_accepted_row * self.d_model..(last_accepted_row + 1) * self.d_model);
            self.stream
                .memcpy_dtod(&src, &mut self.work.last_hidden_d)
                .map_err(failure)?;
        }
        let new_seq_len = pos + accepted_u32.len();

        // Rewind KV / MLA sequence state if any drafted tokens beyond `new_seq_len` were rejected.
        if new_seq_len < self.seq_tokens.len() {
            if let Some((arena, seq)) = &mut self.paged_kv {
                arena.rewind_to(seq, new_seq_len)?;
            }
            for layer in &mut self.layers {
                if let CudaSeqMixer::AbsorbedMla(mla) = &mut layer.seq_mixer {
                    self.stream
                        .memcpy_htod(&[new_seq_len as i32], &mut mla.mla_seq_len_d)
                        .map_err(failure)?;
                }
            }
            self.seq_tokens.truncate(new_seq_len);
        }

        // Push accepted drafted tokens (all except the final bonus token, which becomes next root).
        if accepted_u32.len() > 1 {
            self.suffix_drafter
                .push_tokens(&accepted_u32[..accepted_u32.len() - 1]);
        }

        Ok(accepted_u32.into_iter().map(|t| t as i32).collect())
    }

    /// Total GDDR7 bytes allocated across all `BF16` `GatedDeltaNet` recurrent matrix states
    /// (`36 MiB` for 36 layers of `[32, 128, 128]`, fitting 100% inside RTX 5090's 96 MiB L2).
    pub fn total_recurrent_bf16_state_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match &l.seq_mixer {
                CudaSeqMixer::GatedDeltaNet(dn) => {
                    dn.n_v_heads * dn.state_dim * dn.state_dim * std::mem::size_of::<u16>()
                }
                _ => 0,
            })
            .sum()
    }

    /// Resets the active sequence state (`BF16` recurrent states, `conv1d` histories, active
    /// `SequenceKvState`, and `AbsorbedMla` counters) to position `0`, while preserving cached
    /// multi-turn prefixes in `PagedKvArena::radix` and `DeltaStateCheckpointer`!
    pub fn reset_state(&mut self) -> Result<()> {
        self.ctx.bind_to_thread().map_err(failure)?;
        for layer in &mut self.layers {
            match &mut layer.seq_mixer {
                CudaSeqMixer::GatedDeltaNet(dn) => {
                    let st_bytes = dn.state_bf16.len() * std::mem::size_of::<u16>();
                    let st_ptr = dn.state_bf16.device_ptr(&self.stream).0;
                    unsafe {
                        cudarc::driver::result::memset_d8_async(st_ptr, 0, st_bytes, self.stream.cu_stream())
                    }
                    .map_err(failure)?;

                    let h_bytes = dn.conv_hist.len() * std::mem::size_of::<f32>();
                    let h_ptr = dn.conv_hist.device_ptr(&self.stream).0;
                    unsafe {
                        cudarc::driver::result::memset_d8_async(h_ptr, 0, h_bytes, self.stream.cu_stream())
                    }
                    .map_err(failure)?;
                }
                CudaSeqMixer::AbsorbedMla(mla) => {
                    let s_ptr = mla.mla_seq_len_d.device_ptr(&self.stream).0;
                    unsafe {
                        cudarc::driver::result::memset_d8_async(s_ptr, 0, 4, self.stream.cu_stream())
                    }
                    .map_err(failure)?;
                }
                CudaSeqMixer::Gqa(_) => {}
            }
        }
        if let Some((arena, seq)) = &mut self.paged_kv {
            arena.free_sequence(seq)?;
        }
        self.seq_tokens.clear();
        self.suffix_drafter = SuffixDrafter::new(8);
        Ok(())
    }

    /// Clears active state AND flushes all prefix caches (`RadixPrefixTable` + `DeltaStateCheckpointer`),
    /// guaranteeing a clean cold-start evaluation from scratch.
    pub fn reset_all_including_caches(&mut self) -> Result<()> {
        self.decode_graph = None;
        self.reset_state()?;
        self.checkpointer.clear()?;
        if let Some((arena, seq)) = &mut self.paged_kv {
            arena.free_sequence(seq)?;
            let max_pages = arena.config().max_pages;
            arena.radix = super::paged_kv::RadixPrefixTable::new();
            arena.allocator = super::paged_kv::PagePoolAllocator::new(max_pages);
            *seq = arena.new_sequence()?;
        }
        self.stream.synchronize().map_err(failure)?;
        Ok(())
    }

    /// Dual Prefix Restore (`Pool A PagedKvArena` + `Pool B DeltaStateCheckpointer`):
    /// Simultaneously restores the longest aligned shared token prefix across **BOTH**
    /// `PagedKvArena` (for `1-in-4` full softmax attention layers) **AND**
    /// `DeltaStateCheckpointer` (for `3-in-4` `GatedDeltaNet` recurrent `BF16` layers).
    pub fn restore_prefix(&mut self, prompt_tokens: &[i32]) -> Result<usize> {
        self.reset_state()?;
        if prompt_tokens.is_empty() {
            return Ok(0);
        }

        let has_recurrent = self.ir.count_recurrent_layers() > 0;
        let has_paged_kv = self.paged_kv.is_some();

        if has_recurrent {
            let stride = self.checkpointer.stride();
            // Like the KV-only path below, always leave at least one prompt token unrestored so
            // the caller still evaluates something and gets logits for it.
            let max_ckpt_len = (prompt_tokens.len().saturating_sub(1) / stride.max(1)) * stride;
            if stride == 0 || max_ckpt_len == 0 {
                return Ok(0);
            }

            // Find how many tokens PagedKvArena can also match so BOTH pools restore at the
            // exact same aligned boundary! The radix match clamps to `clamp_prefix_tokens(len)`,
            // so probe with one token past `max_ckpt_len` (it exists: `max_ckpt_len < len`);
            // probing with exactly `max_ckpt_len` tokens would cap the match one page short and
            // the stride rounding below would then drop a whole checkpoint.
            let kv_avail_len = if let Some((arena, _)) = &mut self.paged_kv {
                let (kv_matched, matched_blocks) =
                    arena.match_and_acquire_prefix(&prompt_tokens[..max_ckpt_len + 1]);
                for pid in matched_blocks {
                    arena.allocator.release(pid);
                }
                kv_matched
            } else {
                max_ckpt_len
            };

            let mut candidate_len = (kv_avail_len.min(max_ckpt_len) / stride) * stride;
            let mut chosen_slot = None;
            while candidate_len >= stride {
                let prefix = &prompt_tokens[..candidate_len];
                let h = DeltaStateCheckpointer::hash_token_prefix(prefix);
                if let Some(slot) = self.checkpointer.has_exact_prefix(prefix, h) {
                    chosen_slot = Some((candidate_len, slot));
                    break;
                }
                candidate_len -= stride;
            }

            let Some((restored_len, slot)) = chosen_slot else {
                return Ok(0);
            };

            // 1. Restore Pool B (all GatedDeltaNet BF16 states + conv1d histories) from DDR5!
            self.checkpointer
                .restore_slot_to_gpu(slot, &self.stream, &mut self.layers)?;

            // 2. Restore Pool A (all PagedKvArena pages) at the exact `restored_len` boundary!
            if has_paged_kv {
                let (arena, seq) = self.paged_kv.as_mut().unwrap();
                // Capture existing seq buffer addresses if a CudaGraph is bound, or copy into `seq`
                // in-place so `seq.seq_len_d` / `seq.block_table_d` device pointers stay invariant!
                //
                // `restore_sequence_from_prefix` clamps its match to
                // `clamp_prefix_tokens(len)` so at least one token is left to evaluate. Passing
                // exactly `restored_len` tokens would therefore restore one page (16 tokens) less
                // than the DeltaNet checkpoint, leaving the KV cache 16 positions behind the
                // recurrent state. Pass one extra token so the clamp lands on `restored_len`
                // (`restored_len <= max_ckpt_len < prompt_tokens.len()`).
                let (got_len, restored_seq) =
                    arena.restore_sequence_from_prefix(&prompt_tokens[..restored_len + 1])?;
                if got_len != restored_len {
                    for pid in &restored_seq.block_table {
                        arena.allocator.release(*pid);
                    }
                    self.reset_state()?;
                    return Err(Error::Invalid(format!(
                        "dual prefix restore: KV pool restored {got_len} tokens but the DeltaNet \
                         checkpoint covers {restored_len}"
                    )));
                }
                seq.seq_len = restored_seq.seq_len;
                seq.paged_len = restored_seq.paged_len;
                seq.block_table = restored_seq.block_table.clone();
                seq.tokens = restored_seq.tokens.clone();
                seq.page_hashes = restored_seq.page_hashes.clone();
                if !seq.block_table.is_empty() {
                    let mut bt_dst = seq.block_table_d.slice_mut(0..seq.block_table.len());
                    self.stream
                        .memcpy_htod(&seq.block_table, &mut bt_dst)
                        .map_err(failure)?;
                }
                self.stream
                    .memcpy_htod(&[seq.seq_len as i32], &mut seq.seq_len_d)
                    .map_err(failure)?;
                self.stream
                    .memcpy_htod(&[seq.paged_len as i32], &mut seq.paged_len_d)
                    .map_err(failure)?;
                // Drop temporary `restored_seq` without releasing the acquired page refcounts!
                let _ = restored_seq;
            }

            self.seq_tokens.extend_from_slice(&prompt_tokens[..restored_len]);
            return Ok(restored_len);
        }

        if let Some((arena, seq)) = &mut self.paged_kv {
            let (restored_len, restored_seq) = arena.restore_sequence_from_prefix(prompt_tokens)?;
            if restored_len > 0 {
                seq.seq_len = restored_seq.seq_len;
                seq.paged_len = restored_seq.paged_len;
                seq.block_table = restored_seq.block_table.clone();
                seq.tokens = restored_seq.tokens.clone();
                seq.page_hashes = restored_seq.page_hashes.clone();
                let mut bt_dst = seq.block_table_d.slice_mut(0..seq.block_table.len());
                self.stream
                    .memcpy_htod(&seq.block_table, &mut bt_dst)
                    .map_err(failure)?;
                self.stream
                    .memcpy_htod(&[seq.seq_len as i32], &mut seq.seq_len_d)
                    .map_err(failure)?;
                self.stream
                    .memcpy_htod(&[seq.paged_len as i32], &mut seq.paged_len_d)
                    .map_err(failure)?;
                self.seq_tokens
                    .extend_from_slice(&prompt_tokens[..restored_len]);
            }
            return Ok(restored_len);
        }

        Ok(0)
    }

    /// Runs chunkwise prefill (`C = 64`) on `tokens`, appending onto the current sequence position
    /// (supports both fresh `pos = 0` prefill and suffix prefill right after `restore_prefix`),
    /// triggering async DDR5 checkpoints at every `checkpoint_stride` boundary, and returning
    /// the final token's `[vocab_size]` `f32` logits.
    pub fn prefill(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(Error::Invalid("CudaPlt2Runtime::prefill requires >= 1 token".into()));
        }
        if self.seq_tokens.len() + tokens.len() > self.cfg.max_seq_len {
            return Err(Error::Invalid(format!(
                "prefill total len {} exceeds max_seq_len {}",
                self.seq_tokens.len() + tokens.len(),
                self.cfg.max_seq_len
            )));
        }

        let max_step = self.cfg.max_batch_tokens.min(DELTANET_PREFILL_CHUNK);
        let stride = self.checkpointer.stride();

        let mut offset = 0usize;
        while offset < tokens.len() {
            let cur_pos = self.seq_tokens.len();
            let mut step = (tokens.len() - offset).min(max_step);
            // Align chunk end to the next `checkpoint_stride` boundary so snapshots fire cleanly!
            if stride > 0 {
                let next_boundary = ((cur_pos / stride) + 1) * stride;
                let dist = next_boundary - cur_pos;
                if dist < step {
                    step = dist;
                }
            }

            let chunk = &tokens[offset..offset + step];
            self.forward_chunk_internal(chunk, cur_pos)?;
            let chunk_u32: Vec<u32> = chunk.iter().map(|&t| t as u32).collect();
            self.suffix_drafter.push_tokens(&chunk_u32);

            let new_len = self.seq_tokens.len();
            if stride > 0 && new_len.is_multiple_of(stride) {
                if let Some((arena, seq)) = &mut self.paged_kv {
                    arena.seal_all_full_pages(seq)?;
                }
                self.checkpointer
                    .snapshot_async(&self.stream, &self.layers, &self.seq_tokens)?;
            }

            offset += step;
        }

        // Extract only the final prompt token's hidden state -> last_hidden_d + final RMSNorm -> Two-Stage LM Head!
        let last_m = self.last_chunk_tokens;
        debug_assert!(last_m >= 1);
        {
            let src = self
                .work
                .x
                .slice((last_m - 1) * self.d_model..last_m * self.d_model);
            self.stream
                .memcpy_dtod(&src, &mut self.work.last_hidden_d)
                .map_err(failure)?;
        }
        Self::launch_rmsnorm(
            &self.stream,
            &self.kernels.rmsnorm,
            &self.work.last_hidden_d,
            &self.final_norm,
            &mut self.work.norm,
            self.d_model,
            self.rms_eps,
            1,
        )?;
        self.nvfp4_rt.lm_head_two_stage(
            &self.lm_head,
            &self.work.norm,
            &mut self.work.logits_d,
            1,
            self.cfg.lm_head_shortlist_k,
        )?;

        let logits_view = self.work.logits_d.slice(0..self.vocab_size);
        self.stream.clone_dtoh(&logits_view).map_err(failure)
    }

    /// Eager single-token decode step at sequence position `pos` (`M = 1`), returning `[vocab_size]` logits.
    pub fn step_decode(&mut self, token: i32, pos: usize) -> Result<Vec<f32>> {
        self.step_decode_inner(token, pos, true)
    }

    fn step_decode_inner(&mut self, token: i32, pos: usize, push_suffix: bool) -> Result<Vec<f32>> {
        self.prepare_single_decode_step(token, pos)?;
        if push_suffix {
            self.suffix_drafter.push_tokens(&[token as u32]);
        }
        self.record_decode_step_kernels(false)?;
        {
            let src = self.work.x.slice(0..self.d_model);
            self.stream
                .memcpy_dtod(&src, &mut self.work.last_hidden_d)
                .map_err(failure)?;
        }
        self.maybe_checkpoint_after_step()?;
        let logits_view = self.work.logits_d.slice(0..self.vocab_size);
        self.stream.clone_dtoh(&logits_view).map_err(failure)
    }

    /// Captures the entire heterogeneous `M = 1` decode step (`Embedding` + `3:1 GatedDeltaNet` +
    /// `PagedK4V4` / `AbsorbedMla` + `Engram` + `DenseSwiGlu` / `SparseMoe` / `SharedPlusSparseMoe` +
    /// `LmHeadTwoStage`) into a persistent `CudaGraph` bound to device-side `decode_ctrl_d` &
    /// `seq_len_d` pointers (zero host sync per layer, zero state mutation during capture!).
    pub fn capture_decode_graph(&mut self) -> Result<()> {
        self.ctx.bind_to_thread().map_err(failure)?;
        // Pre-warm CudaNvFp4Runtime internal scratch buffers outside stream capture so
        // zero device allocations occur inside `begin_capture .. end_capture`.
        self.prewarm_nvfp4_scratch()?;
        self.stream.synchronize().map_err(failure)?;

        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(failure)?;
        let record_res = self.record_decode_step_kernels(true);
        let end_res = self.stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        record_res?;
        let graph = end_res
            .map_err(failure)?
            .ok_or_else(|| failure("CudaPlt2Runtime decode graph capture was empty"))?;
        self.decode_graph = Some(graph);
        Ok(())
    }

    /// Replays the captured persistent `CudaGraph` for `(token, pos)`, producing bit-identical
    /// `[vocab_size]` logits to `step_decode` with a single graph launch on `compute_stream`.
    pub fn replay_decode_step(&mut self, token: i32, pos: usize) -> Result<Vec<f32>> {
        self.replay_decode_step_inner(token, pos, true)
    }

    fn replay_decode_step_inner(
        &mut self,
        token: i32,
        pos: usize,
        push_suffix: bool,
    ) -> Result<Vec<f32>> {
        if self.decode_graph.is_none() {
            return Err(Error::Invalid(
                "replay_decode_step called before capture_decode_graph".into(),
            ));
        }
        self.prepare_single_decode_step(token, pos)?;
        if push_suffix {
            self.suffix_drafter.push_tokens(&[token as u32]);
        }
        if let Some(engram) = &self.engram {
            engram.wait_dma_on_stream(&self.stream)?;
        }
        self.decode_graph
            .as_ref()
            .unwrap()
            .launch()
            .map_err(failure)?;
        {
            let src = self.work.x.slice(0..self.d_model);
            self.stream
                .memcpy_dtod(&src, &mut self.work.last_hidden_d)
                .map_err(failure)?;
        }
        if let Some(engram) = &self.engram {
            engram.record_consumed_on_stream(&self.stream)?;
        }
        self.maybe_checkpoint_after_step()?;
        let logits_view = self.work.logits_d.slice(0..self.vocab_size);
        self.stream.clone_dtoh(&logits_view).map_err(failure)
    }

    // =========================================================================
    // Internal Execution Helpers
    // =========================================================================

    fn prewarm_nvfp4_scratch(&mut self) -> Result<()> {
        for layer in &self.layers {
            match &layer.ffn {
                CudaFfnBlock::SparseMoe {
                    top_k,
                    gate_moe,
                    up_moe,
                    down_moe,
                    ..
                } => {
                    self.nvfp4_rt.nvfp4_moe_grouped_gemv(
                        gate_moe,
                        up_moe,
                        down_moe,
                        &self.work.norm,
                        &self.work.moe_ids,
                        &self.work.moe_weights,
                        &mut self.work.ffn_out,
                        1,
                        *top_k,
                        0.0,
                    )?;
                }
                CudaFfnBlock::SharedPlusSparseMoe {
                    top_k,
                    routed_gate,
                    routed_up,
                    routed_down,
                    ..
                } => {
                    self.nvfp4_rt.nvfp4_moe_grouped_gemv(
                        routed_gate,
                        routed_up,
                        routed_down,
                        &self.work.norm,
                        &self.work.moe_ids,
                        &self.work.moe_weights,
                        &mut self.work.ffn_out,
                        1,
                        *top_k,
                        0.0,
                    )?;
                }
                CudaFfnBlock::DenseSwiGlu { .. } => {}
            }
        }
        self.nvfp4_rt.lm_head_two_stage(
            &self.lm_head,
            &self.work.norm,
            &mut self.work.logits_d,
            1,
            self.cfg.lm_head_shortlist_k,
        )?;
        Ok(())
    }

    fn prepare_single_decode_step(&mut self, token: i32, pos: usize) -> Result<()> {
        if pos != self.seq_tokens.len() {
            return Err(Error::Invalid(format!(
                "decode pos ({pos}) != current_seq_len ({})",
                self.seq_tokens.len()
            )));
        }
        if pos + 1 > self.cfg.max_seq_len {
            return Err(Error::Invalid("decode step exceeds max_seq_len".into()));
        }

        if let Some((arena, seq)) = &mut self.paged_kv {
            if seq.seq_len - seq.paged_len >= HOT_TAIL_CAP {
                arena.seal_all_full_pages(seq)?;
            }
            seq.tokens.push(token);
            seq.seq_len = pos + 1;
        }

        self.seq_tokens.push(token);
        self.last_chunk_tokens = 1;

        // t = 0 Async DDR5 Engram Prefetch on dedicated non-blocking `dma_stream`!
        if let Some(engram) = &mut self.engram {
            let order = (engram.desc().ngram_order as usize).max(1);
            let start = self.seq_tokens.len().saturating_sub(order);
            let win_u32: Vec<u32> = self.seq_tokens[start..]
                .iter()
                .map(|&t| t as u32)
                .collect();
            let refs: [&[u32]; 1] = [win_u32.as_slice()];
            engram.prefetch_for_tokens(&refs)?;
        }

        self.stream
            .memcpy_htod(&[token, pos as i32], &mut self.work.decode_ctrl_d)
            .map_err(failure)?;
        Ok(())
    }

    fn maybe_checkpoint_after_step(&mut self) -> Result<()> {
        let stride = self.checkpointer.stride();
        let new_len = self.seq_tokens.len();
        if stride > 0 && new_len > 0 && new_len.is_multiple_of(stride) {
            if let Some((arena, seq)) = &mut self.paged_kv {
                arena.seal_all_full_pages(seq)?;
            }
            self.checkpointer
                .snapshot_async(&self.stream, &self.layers, &self.seq_tokens)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_rmsnorm(
        stream: &Arc<CudaStream>,
        func: &CudaFunction,
        x: &CudaSlice<f32>,
        gamma: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        d_model: usize,
        rms_eps: f32,
        m_tokens: usize,
    ) -> Result<()> {
        let d_i = d_model as i32;
        let mut b = stream.launch_builder(func);
        b.arg(x).arg(gamma).arg(y).arg(&d_i).arg(&rms_eps);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (m_tokens as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        Ok(())
    }

    fn launch_residual_add(
        stream: &Arc<CudaStream>,
        func: &CudaFunction,
        x: &mut CudaSlice<f32>,
        delta: &CudaSlice<f32>,
        n_elems: usize,
    ) -> Result<()> {
        let n_i = n_elems as i32;
        let mut b = stream.launch_builder(func);
        b.arg(x).arg(delta).arg(&n_i);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (n_elems.div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        Ok(())
    }

    fn launch_nvfp4_proj(
        nvfp4_rt: &CudaNvFp4Runtime,
        w: &CudaNvFp4Tensor,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        m: usize,
    ) -> Result<()> {
        if m <= 4 {
            nvfp4_rt.nvfp4_gemv_dense(w, x, y, m)
        } else {
            nvfp4_rt.nvfp4_gemm_batched(w, x, y, m)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dense_swiglu_into(
        stream: &Arc<CudaStream>,
        nvfp4_rt: &CudaNvFp4Runtime,
        swiglu_fn: &CudaFunction,
        w_gate: &CudaNvFp4Tensor,
        w_up: &CudaNvFp4Tensor,
        w_down: &CudaNvFp4Tensor,
        norm_x: &CudaSlice<f32>,
        buf_gate: &mut CudaSlice<f32>,
        buf_up: &mut CudaSlice<f32>,
        buf_inter: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        inter_dim: usize,
        m: usize,
        block_teal: bool,
        teal_threshold: f32,
    ) -> Result<()> {
        Self::launch_nvfp4_proj(nvfp4_rt, w_gate, norm_x, buf_gate, m)?;
        Self::launch_nvfp4_proj(nvfp4_rt, w_up, norm_x, buf_up, m)?;
        let n_inter = (m * inter_dim) as i32;
        {
            let mut b = stream.launch_builder(swiglu_fn);
            b.arg(&*buf_gate).arg(&*buf_up).arg(&mut *buf_inter).arg(&n_inter);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: ((m * inter_dim).div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }
        if m <= 4 && block_teal {
            nvfp4_rt.nvfp4_gemv_wdown_block_teal(w_down, buf_inter, out, m, teal_threshold)
        } else {
            Self::launch_nvfp4_proj(nvfp4_rt, w_down, buf_inter, out, m)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_router_into(
        stream: &Arc<CudaStream>,
        nvfp4_rt: &CudaNvFp4Runtime,
        router_general_fn: &CudaFunction,
        router: &CudaRouterFp16,
        norm_x: &CudaSlice<f32>,
        moe_ids: &mut CudaSlice<i32>,
        moe_weights: &mut CudaSlice<f32>,
        d_model: usize,
        n_experts: usize,
        top_k: usize,
        m: usize,
    ) -> Result<()> {
        if top_k == 8 && n_experts >= 8 {
            nvfp4_rt.router_fp16_topk8(router, norm_x, moe_ids, moe_weights, m)
        } else {
            let n_exp_i = n_experts as i32;
            let d_mod_i = d_model as i32;
            let topk_i = top_k as i32;
            let smem = ((d_model + n_experts) * std::mem::size_of::<f32>()) as u32;
            let mut b = stream.launch_builder(router_general_fn);
            b.arg(&router.weights_f16)
                .arg(norm_x)
                .arg(&mut *moe_ids)
                .arg(&mut *moe_weights)
                .arg(&n_exp_i)
                .arg(&d_mod_i)
                .arg(&topk_i);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (m as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: smem,
                })
            }
            .map_err(failure)?;
            Ok(())
        }
    }

    /// Records/executes the exact `M = 1` decode kernel graph (used identically by BOTH
    /// `step_decode` (`is_graph_capture = false`) and `capture_decode_graph` (`is_graph_capture = true`)!).
    fn record_decode_step_kernels(&mut self, is_graph_capture: bool) -> Result<()> {
        let m = 1usize;
        let d_model = self.d_model;
        let d_i = d_model as i32;
        let vocab_i = self.vocab_size as i32;
        let m_i = 1i32;

        // 1. Device-side `seq.seq_len_d[0] = decode_ctrl_d[1] + 1` for PagedKvArena.
        if let Some((_, seq)) = &mut self.paged_kv {
            let mut b = self.stream.launch_builder(&self.kernels.prepare_decode_seq);
            b.arg(&self.work.decode_ctrl_d).arg(&mut seq.seq_len_d);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }

        // 2. Token Embedding Lookup (`decode_ctrl_d[0]`).
        {
            let mut b = self.stream.launch_builder(&self.kernels.embed_batch_f16);
            b.arg(&self.token_embd_f16)
                .arg(&self.work.decode_ctrl_d)
                .arg(&mut self.work.x)
                .arg(&d_i)
                .arg(&vocab_i)
                .arg(&m_i);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (d_model.div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }

        // 3. Heterogeneous Layer Stack Execution.
        for layer_idx in 0..self.layers.len() {
            if let Some(engram) = &self.engram {
                engram.inject_at_layer_with_wait(
                    self.layers[layer_idx].desc.layer_idx,
                    &self.stream,
                    &mut self.work.x,
                    1,
                    !is_graph_capture,
                )?;
            }

            // Input RMSNorm
            {
                let mut b = self.stream.launch_builder(&self.kernels.rmsnorm);
                b.arg(&self.work.x)
                    .arg(&self.layers[layer_idx].input_norm)
                    .arg(&mut self.work.norm)
                    .arg(&d_i)
                    .arg(&self.rms_eps);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            // Sequence Mixer (M = 1)
            match &mut self.layers[layer_idx].seq_mixer {
                CudaSeqMixer::GatedDeltaNet(dn) => {
                    Self::launch_nvfp4_proj(
                        &self.nvfp4_rt,
                        &dn.w_qkv,
                        &self.work.norm,
                        &mut self.work.dn_qkv,
                        1,
                    )?;
                    Self::launch_nvfp4_proj(
                        &self.nvfp4_rt,
                        &dn.w_z,
                        &self.work.norm,
                        &mut self.work.dn_z,
                        1,
                    )?;

                    let fused_prep = i32::from(dn.n_v_heads == dn.n_qk_heads);
                    let n_vh_i = dn.n_v_heads as i32;
                    let n_qkh_i = dn.n_qk_heads as i32;
                    let s_dim_i = dn.state_dim as i32;
                    let c_kern_i = dn.conv_kernel as i32;

                    if fused_prep == 0 {
                        let qkv_ch = (2 * dn.n_qk_heads + dn.n_v_heads) * dn.state_dim;
                        let qkv_ch_i = qkv_ch as i32;
                        let mut bc = self.stream.launch_builder(&self.kernels.deltanet_conv_prep);
                        bc.arg(&mut self.work.dn_qkv)
                            .arg(&mut dn.conv_hist)
                            .arg(&dn.conv_weight)
                            .arg(&self.work.norm)
                            .arg(&dn.w_ab_f16)
                            .arg(&dn.dt_bias)
                            .arg(&dn.a_decay)
                            .arg(&mut self.work.dn_ab)
                            .arg(&m_i)
                            .arg(&qkv_ch_i)
                            .arg(&c_kern_i)
                            .arg(&d_i)
                            .arg(&n_vh_i);
                        unsafe {
                            bc.launch(LaunchConfig {
                                grid_dim: (qkv_ch.div_ceil(256) as u32, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .map_err(failure)?;

                        let items = (2 * dn.n_qk_heads + 2 * dn.n_v_heads) as u32;
                        let mut bl = self.stream.launch_builder(&self.kernels.deltanet_l2_and_gates);
                        bl.arg(&mut self.work.dn_qkv)
                            .arg(&self.work.norm)
                            .arg(&dn.w_ab_f16)
                            .arg(&dn.dt_bias)
                            .arg(&dn.a_decay)
                            .arg(&mut self.work.dn_ab)
                            .arg(&qkv_ch_i)
                            .arg(&n_qkh_i)
                            .arg(&n_vh_i)
                            .arg(&s_dim_i)
                            .arg(&d_i)
                            .arg(&self.rms_eps);
                        unsafe {
                            bl.launch(LaunchConfig {
                                grid_dim: (items, 1, 1),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .map_err(failure)?;
                    }

                    {
                        let mut bs = self.stream.launch_builder(&self.kernels.deltanet_step_bf16);
                        bs.arg(&mut self.work.dn_qkv)
                            .arg(&self.work.dn_z)
                            .arg(&self.work.norm)
                            .arg(&dn.w_ab_f16)
                            .arg(&dn.dt_bias)
                            .arg(&dn.a_decay)
                            .arg(&mut dn.conv_hist)
                            .arg(&dn.conv_weight)
                            .arg(&dn.ssm_norm)
                            .arg(&self.work.dn_ab)
                            .arg(&mut dn.state_bf16)
                            .arg(&mut self.work.attn_mid)
                            .arg(&m_i)
                            .arg(&n_vh_i)
                            .arg(&n_qkh_i)
                            .arg(&s_dim_i)
                            .arg(&c_kern_i)
                            .arg(&d_i)
                            .arg(&fused_prep)
                            .arg(&self.rms_eps);
                        unsafe {
                            bs.launch(LaunchConfig {
                                grid_dim: (dn.n_v_heads as u32, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .map_err(failure)?;
                    }

                    Self::launch_nvfp4_proj(
                        &self.nvfp4_rt,
                        &dn.w_out,
                        &self.work.attn_mid,
                        &mut self.work.attn_out,
                        1,
                    )?;
                }
                CudaSeqMixer::Gqa(gqa) => {
                    Self::launch_nvfp4_proj(&self.nvfp4_rt, &gqa.w_q, &self.work.norm, &mut self.work.q, 1)?;
                    Self::launch_nvfp4_proj(&self.nvfp4_rt, &gqa.w_k, &self.work.norm, &mut self.work.k, 1)?;
                    Self::launch_nvfp4_proj(&self.nvfp4_rt, &gqa.w_v, &self.work.norm, &mut self.work.v, 1)?;

                    let qn_ref = gqa.q_norm.as_ref().unwrap_or(&self.work.dummy_f32);
                    let kn_ref = gqa.k_norm.as_ref().unwrap_or(&self.work.dummy_f32);
                    let has_qkn = i32::from(gqa.q_norm.is_some());
                    let start_zero = 0i32;
                    let use_dev_pos = 1i32;
                    let n_qh_i = gqa.n_q_heads as i32;
                    let n_kvh_i = gqa.n_kv_heads as i32;
                    let h_dim_i = gqa.head_dim as i32;
                    let r_dim_i = gqa.rotary_dim as i32;

                    {
                        let mut br = self.stream.launch_builder(&self.kernels.qk_norm_rope);
                        br.arg(&mut self.work.q)
                            .arg(&mut self.work.k)
                            .arg(qn_ref)
                            .arg(kn_ref)
                            .arg(&self.work.decode_ctrl_d)
                            .arg(&start_zero)
                            .arg(&use_dev_pos)
                            .arg(&n_qh_i)
                            .arg(&n_kvh_i)
                            .arg(&h_dim_i)
                            .arg(&r_dim_i)
                            .arg(&has_qkn)
                            .arg(&self.rope_neox)
                            .arg(&self.rms_eps)
                            .arg(&self.rope_theta);
                        unsafe {
                            br.launch(LaunchConfig {
                                grid_dim: ((gqa.n_q_heads + gqa.n_kv_heads) as u32, 1, 1),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .map_err(failure)?;
                    }

                    let (arena, seq) = self.paged_kv.as_mut().unwrap();
                    {
                        let mut ba = self.stream.launch_builder(&self.kernels.append_hot_f16_dev);
                        ba.arg(&self.work.k)
                            .arg(&self.work.v)
                            .arg(&mut seq.hot_k_f16[gqa.kv_layer_idx])
                            .arg(&mut seq.hot_v_f16[gqa.kv_layer_idx])
                            .arg(&self.work.decode_ctrl_d)
                            .arg(&n_kvh_i)
                            .arg(&h_dim_i);
                        unsafe {
                            ba.launch(LaunchConfig {
                                grid_dim: (1, gqa.n_kv_heads as u32, 1),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .map_err(failure)?;
                    }

                    if let Some(win) = gqa.window_tokens
                        && win <= HOT_TAIL_CAP
                    {
                        let win_i = win as i32;
                        let mut bw = self.stream.launch_builder(&self.kernels.sliding_window_hot_attn);
                        bw.arg(&self.work.q)
                            .arg(&seq.hot_k_f16[gqa.kv_layer_idx])
                            .arg(&seq.hot_v_f16[gqa.kv_layer_idx])
                            .arg(&seq.seq_len_d)
                            .arg(&mut self.work.attn_mid)
                            .arg(&n_qh_i)
                            .arg(&n_kvh_i)
                            .arg(&h_dim_i)
                            .arg(&win_i)
                            .arg(&m_i);
                        unsafe {
                            bw.launch(LaunchConfig {
                                grid_dim: (gqa.n_q_heads as u32, 1, 1),
                                block_dim: (32, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .map_err(failure)?;
                    } else {
                        arena.flash_decode_layer(
                            gqa.kv_layer_idx,
                            seq,
                            &self.work.q,
                            &mut self.work.attn_mid,
                            1,
                            false,
                        )?;
                    }

                    Self::launch_nvfp4_proj(
                        &self.nvfp4_rt,
                        &gqa.w_o,
                        &self.work.attn_mid,
                        &mut self.work.attn_out,
                        1,
                    )?;
                }
                CudaSeqMixer::AbsorbedMla(mla) => {
                    Self::launch_nvfp4_proj(
                        &self.nvfp4_rt,
                        &mla.w_q_absorbed,
                        &self.work.norm,
                        &mut self.work.mla_q_abs,
                        1,
                    )?;
                    Self::launch_nvfp4_proj(
                        &self.nvfp4_rt,
                        &mla.w_q_rope,
                        &self.work.norm,
                        &mut self.work.mla_q_rope,
                        1,
                    )?;
                    Self::launch_nvfp4_proj(
                        &self.nvfp4_rt,
                        &mla.w_kv_a,
                        &self.work.norm,
                        &mut self.work.mla_kv_a,
                        1,
                    )?;

                    let start_zero = 0i32;
                    let use_dev_pos = 1i32;
                    let n_qh_i = mla.n_q_heads as i32;
                    let dc_i = mla.kv_lora_rank as i32;
                    let dr_i = mla.qk_rope_dim as i32;
                    let dnope_i = mla.qk_nope_dim as i32;
                    let dv_i = mla.v_head_dim as i32;

                    {
                        let mut bm = self.stream.launch_builder(&self.kernels.mla_norm_rope_append);
                        bm.arg(&self.work.mla_kv_a)
                            .arg(&mut self.work.mla_q_rope)
                            .arg(&mla.kv_a_norm)
                            .arg(&mut mla.latent_cache_f16)
                            .arg(&self.work.decode_ctrl_d)
                            .arg(&mut mla.mla_seq_len_d)
                            .arg(&start_zero)
                            .arg(&use_dev_pos)
                            .arg(&m_i)
                            .arg(&n_qh_i)
                            .arg(&dc_i)
                            .arg(&dr_i)
                            .arg(&self.rms_eps)
                            .arg(&self.rope_theta);
                        unsafe {
                            bm.launch(LaunchConfig {
                                grid_dim: (1, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .map_err(failure)?;
                    }

                    {
                        let smem = ((5 * mla.kv_lora_rank + 8) * std::mem::size_of::<f32>()) as u32;
                        let mut bd = self.stream.launch_builder(&self.kernels.mla_absorbed_decode);
                        bd.arg(&self.work.mla_q_abs)
                            .arg(&self.work.mla_q_rope)
                            .arg(&mla.latent_cache_f16)
                            .arg(&mla.w_uv_f16)
                            .arg(&mla.mla_seq_len_d)
                            .arg(&mut self.work.mla_out_v)
                            .arg(&n_qh_i)
                            .arg(&dc_i)
                            .arg(&dr_i)
                            .arg(&dnope_i)
                            .arg(&dv_i)
                            .arg(&m_i);
                        unsafe {
                            bd.launch(LaunchConfig {
                                grid_dim: (mla.n_q_heads as u32, 1, 1),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: smem,
                            })
                        }
                        .map_err(failure)?;
                    }

                    Self::launch_nvfp4_proj(
                        &self.nvfp4_rt,
                        &mla.w_o,
                        &self.work.mla_out_v,
                        &mut self.work.attn_out,
                        1,
                    )?;
                }
            }

            // Attention Residual Add
            {
                let n_i = d_model as i32;
                let mut b = self.stream.launch_builder(&self.kernels.residual_add);
                b.arg(&mut self.work.x).arg(&self.work.attn_out).arg(&n_i);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (d_model.div_ceil(256) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            // Post-Attention RMSNorm
            {
                let mut b = self.stream.launch_builder(&self.kernels.rmsnorm);
                b.arg(&self.work.x)
                    .arg(&self.layers[layer_idx].post_attn_norm)
                    .arg(&mut self.work.norm)
                    .arg(&d_i)
                    .arg(&self.rms_eps);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            // Feed-Forward Block (M = 1)
            self.execute_ffn_layer(layer_idx, m, !is_graph_capture)?;
        }

        // 4. Final RMSNorm + Two-Stage LM Head
        {
            let mut b = self.stream.launch_builder(&self.kernels.rmsnorm);
            b.arg(&self.work.x)
                .arg(&self.final_norm)
                .arg(&mut self.work.norm)
                .arg(&d_i)
                .arg(&self.rms_eps);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }
        self.nvfp4_rt.lm_head_two_stage(
            &self.lm_head,
            &self.work.norm,
            &mut self.work.logits_d,
            1,
            self.cfg.lm_head_shortlist_k,
        )
    }

    /// Runs router + either zero-allocation `SplitMoeLayerRuntime::forward_batched_with_topk`
    /// or VRAM-resident `nvfp4_moe_grouped_gemv`, and optionally captures 384-bit per-token
    /// routed expert masks for `EbMtpController::observe_verified`.
    #[allow(clippy::too_many_arguments)]
    fn execute_routed_moe_block(
        stream: &Arc<CudaStream>,
        nvfp4_rt: &CudaNvFp4Runtime,
        router_general_fn: &CudaFunction,
        split_moe: Option<&SplitMoeLayerRuntime>,
        router: &CudaRouterFp16,
        gate_moe: &CudaNvFp4MoeTensor,
        up_moe: &CudaNvFp4MoeTensor,
        down_moe: &CudaNvFp4MoeTensor,
        norm_x: &CudaSlice<f32>,
        moe_ids: &mut CudaSlice<i32>,
        moe_weights: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        d_model: usize,
        n_experts: usize,
        top_k: usize,
        m: usize,
        block_teal: bool,
        teal_threshold: f32,
        capture_masks: &mut Option<&mut [[u64; 6]]>,
    ) -> Result<()> {
        Self::launch_router_into(
            stream,
            nvfp4_rt,
            router_general_fn,
            router,
            norm_x,
            moe_ids,
            moe_weights,
            d_model,
            n_experts,
            top_k,
            m,
        )?;

        if let Some(masks) = capture_masks.as_deref_mut() {
            let assigns = m * top_k;
            let ids_view = moe_ids.slice(0..assigns);
            let host_ids = stream.clone_dtoh(&ids_view).map_err(failure)?;
            for (tok, slot_mask) in masks.iter_mut().enumerate().take(m) {
                for &eid in &host_ids[tok * top_k..(tok + 1) * top_k] {
                    if eid >= 0 && (eid as usize) < 384 {
                        let e = eid as usize;
                        slot_mask[e / 64] |= 1u64 << (e % 64);
                    }
                }
            }
        }

        if let Some(split_rt) = split_moe {
            split_rt.forward_batched_with_topk(m, top_k, norm_x, moe_ids, moe_weights, out)?;
            Ok(())
        } else {
            let eff_teal = if block_teal { teal_threshold } else { 0.0 };
            nvfp4_rt.nvfp4_moe_grouped_gemv(
                gate_moe,
                up_moe,
                down_moe,
                norm_x,
                moe_ids,
                moe_weights,
                out,
                m,
                top_k,
                eff_teal,
            )
        }
    }

    fn execute_ffn_layer(
        &mut self,
        layer_idx: usize,
        m: usize,
        allow_split_offload: bool,
    ) -> Result<()> {
        let d_model = self.d_model;
        let teal = self.cfg.teal_threshold;
        let split_moe = if allow_split_offload {
            self.split_moe_layers[layer_idx].as_ref()
        } else {
            None
        };
        let mut capture_masks = if self.capture_expert_masks {
            Some(self.last_step_expert_masks.as_mut_slice())
        } else {
            None
        };
        match &self.layers[layer_idx].ffn {
            CudaFfnBlock::DenseSwiGlu {
                inter_dim,
                block_teal,
                w_gate,
                w_up,
                w_down,
            } => {
                Self::launch_dense_swiglu_into(
                    &self.stream,
                    &self.nvfp4_rt,
                    &self.kernels.swiglu,
                    w_gate,
                    w_up,
                    w_down,
                    &self.work.norm,
                    &mut self.work.ffn_gate,
                    &mut self.work.ffn_up,
                    &mut self.work.ffn_inter,
                    &mut self.work.ffn_out,
                    *inter_dim,
                    m,
                    *block_teal,
                    teal,
                )?;
                let n_elems = (m * d_model) as i32;
                let mut b = self.stream.launch_builder(&self.kernels.residual_add);
                b.arg(&mut self.work.x)
                    .arg(&self.work.ffn_out)
                    .arg(&n_elems);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: ((m * d_model).div_ceil(256) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }
            CudaFfnBlock::SparseMoe {
                n_experts,
                top_k,
                block_teal,
                router,
                gate_moe,
                up_moe,
                down_moe,
            } => {
                Self::execute_routed_moe_block(
                    &self.stream,
                    &self.nvfp4_rt,
                    &self.kernels.router_fp16_general,
                    split_moe,
                    router,
                    gate_moe,
                    up_moe,
                    down_moe,
                    &self.work.norm,
                    &mut self.work.moe_ids,
                    &mut self.work.moe_weights,
                    &mut self.work.ffn_out,
                    d_model,
                    *n_experts,
                    *top_k,
                    m,
                    *block_teal,
                    teal,
                    &mut capture_masks,
                )?;
                let n_elems = (m * d_model) as i32;
                let mut b = self.stream.launch_builder(&self.kernels.residual_add);
                b.arg(&mut self.work.x)
                    .arg(&self.work.ffn_out)
                    .arg(&n_elems);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: ((m * d_model).div_ceil(256) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }
            CudaFfnBlock::SharedPlusSparseMoe {
                shared_inter_dim,
                n_routed_experts,
                top_k,
                block_teal,
                shared_gate,
                shared_up,
                shared_down,
                shared_expert_gate_f16,
                router,
                routed_gate,
                routed_up,
                routed_down,
            } => {
                // 1) Shared dense expert(s) -> work.ffn_shared_out
                Self::launch_dense_swiglu_into(
                    &self.stream,
                    &self.nvfp4_rt,
                    &self.kernels.swiglu,
                    shared_gate,
                    shared_up,
                    shared_down,
                    &self.work.norm,
                    &mut self.work.ffn_gate,
                    &mut self.work.ffn_up,
                    &mut self.work.ffn_inter,
                    &mut self.work.ffn_shared_out,
                    *shared_inter_dim,
                    m,
                    *block_teal,
                    teal,
                )?;
                if let Some(seg_f16) = shared_expert_gate_f16 {
                    let d_i = d_model as i32;
                    let mut bg = self.stream.launch_builder(&self.kernels.shared_expert_gate);
                    bg.arg(&self.work.norm)
                        .arg(seg_f16)
                        .arg(&mut self.work.ffn_shared_out)
                        .arg(&d_i);
                    unsafe {
                        bg.launch(LaunchConfig {
                            grid_dim: (m as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(failure)?;
                }

                // 2) Routed Top-K sparse experts -> work.ffn_out
                Self::execute_routed_moe_block(
                    &self.stream,
                    &self.nvfp4_rt,
                    &self.kernels.router_fp16_general,
                    split_moe,
                    router,
                    routed_gate,
                    routed_up,
                    routed_down,
                    &self.work.norm,
                    &mut self.work.moe_ids,
                    &mut self.work.moe_weights,
                    &mut self.work.ffn_out,
                    d_model,
                    *n_routed_experts,
                    *top_k,
                    m,
                    *block_teal,
                    teal,
                    &mut capture_masks,
                )?;

                // 3) Sum both shared and routed outputs into the residual stream!
                let n_elems = (m * d_model) as i32;
                let grid = ((m * d_model).div_ceil(256) as u32, 1, 1);
                {
                    let mut bs = self.stream.launch_builder(&self.kernels.residual_add);
                    bs.arg(&mut self.work.x)
                        .arg(&self.work.ffn_shared_out)
                        .arg(&n_elems);
                    unsafe {
                        bs.launch(LaunchConfig {
                            grid_dim: grid,
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(failure)?;
                }
                {
                    let mut br = self.stream.launch_builder(&self.kernels.residual_add);
                    br.arg(&mut self.work.x)
                        .arg(&self.work.ffn_out)
                        .arg(&n_elems);
                    unsafe {
                        br.launch(LaunchConfig {
                            grid_dim: grid,
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(failure)?;
                }
            }
        }
        Ok(())
    }

    fn forward_chunk_internal(&mut self, chunk_tokens: &[i32], start_pos: usize) -> Result<()> {
        let m = chunk_tokens.len();
        let d_model = self.d_model;
        let d_i = d_model as i32;
        let vocab_i = self.vocab_size as i32;
        let m_i = m as i32;

        self.seq_tokens.extend_from_slice(chunk_tokens);
        self.last_chunk_tokens = m;

        // 1. t = 0 Async DDR5 Engram Prefetch across all `m` tokens in this chunk!
        if let Some(engram) = &mut self.engram {
            let hist_u32: Vec<u32> = self.seq_tokens.iter().map(|&t| t as u32).collect();
            engram.prefetch_trailing_tokens(&hist_u32, m)?;
        }

        // 2. Prepare PagedKvArena multi-layer AppendBatch once per chunk!
        let kv_batch = if let Some((arena, seq)) = &mut self.paged_kv {
            Some(arena.begin_append(seq, chunk_tokens)?)
        } else {
            None
        };

        // 3. Upload chunk token IDs & launch FP16 Embedding Lookup.
        {
            let mut dst = self.work.batch_tokens_d.slice_mut(0..m);
            self.stream.memcpy_htod(chunk_tokens, &mut dst).map_err(failure)?;
        }
        {
            let mut b = self.stream.launch_builder(&self.kernels.embed_batch_f16);
            b.arg(&self.token_embd_f16)
                .arg(&self.work.batch_tokens_d)
                .arg(&mut self.work.x)
                .arg(&d_i)
                .arg(&vocab_i)
                .arg(&m_i);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (d_model.div_ceil(256) as u32, m as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }

        // 4. Execute Layer Stack for `m` tokens.
        for layer_idx in 0..self.layers.len() {
            if let Some(engram) = &self.engram {
                engram.inject_at_layer(
                    self.layers[layer_idx].desc.layer_idx,
                    &self.stream,
                    &mut self.work.x,
                    m,
                )?;
            }

            {
                let mut b = self.stream.launch_builder(&self.kernels.rmsnorm);
                b.arg(&self.work.x)
                    .arg(&self.layers[layer_idx].input_norm)
                    .arg(&mut self.work.norm)
                    .arg(&d_i)
                    .arg(&self.rms_eps);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (m as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            match &mut self.layers[layer_idx].seq_mixer {
                CudaSeqMixer::GatedDeltaNet(dn) => {
                    Self::launch_nvfp4_proj(
                        &self.nvfp4_rt,
                        &dn.w_qkv,
                        &self.work.norm,
                        &mut self.work.dn_qkv,
                        m,
                    )?;
                    Self::launch_nvfp4_proj(
                        &self.nvfp4_rt,
                        &dn.w_z,
                        &self.work.norm,
                        &mut self.work.dn_z,
                        m,
                    )?;

                    let n_vh_i = dn.n_v_heads as i32;
                    let n_qkh_i = dn.n_qk_heads as i32;
                    let s_dim_i = dn.state_dim as i32;
                    let c_kern_i = dn.conv_kernel as i32;
                    let qkv_ch = (2 * dn.n_qk_heads + dn.n_v_heads) * dn.state_dim;
                    let qkv_ch_i = qkv_ch as i32;

                    if m <= 8 {
                        let fused_prep = i32::from(dn.n_v_heads == dn.n_qk_heads);
                        if fused_prep == 0 {
                            let mut bc = self.stream.launch_builder(&self.kernels.deltanet_conv_prep);
                            bc.arg(&mut self.work.dn_qkv)
                                .arg(&mut dn.conv_hist)
                                .arg(&dn.conv_weight)
                                .arg(&self.work.norm)
                                .arg(&dn.w_ab_f16)
                                .arg(&dn.dt_bias)
                                .arg(&dn.a_decay)
                                .arg(&mut self.work.dn_ab)
                                .arg(&m_i)
                                .arg(&qkv_ch_i)
                                .arg(&c_kern_i)
                                .arg(&d_i)
                                .arg(&n_vh_i);
                            unsafe {
                                bc.launch(LaunchConfig {
                                    grid_dim: (qkv_ch.div_ceil(256) as u32, 1, 1),
                                    block_dim: (256, 1, 1),
                                    shared_mem_bytes: 0,
                                })
                            }
                            .map_err(failure)?;

                            let items = (2 * dn.n_qk_heads + 2 * dn.n_v_heads) as u32;
                            let mut bl = self.stream.launch_builder(&self.kernels.deltanet_l2_and_gates);
                            bl.arg(&mut self.work.dn_qkv)
                                .arg(&self.work.norm)
                                .arg(&dn.w_ab_f16)
                                .arg(&dn.dt_bias)
                                .arg(&dn.a_decay)
                                .arg(&mut self.work.dn_ab)
                                .arg(&qkv_ch_i)
                                .arg(&n_qkh_i)
                                .arg(&n_vh_i)
                                .arg(&s_dim_i)
                                .arg(&d_i)
                                .arg(&self.rms_eps);
                            unsafe {
                                bl.launch(LaunchConfig {
                                    grid_dim: (items, m as u32, 1),
                                    block_dim: (128, 1, 1),
                                    shared_mem_bytes: 0,
                                })
                            }
                            .map_err(failure)?;
                        }

                        let mut bs = self.stream.launch_builder(&self.kernels.deltanet_step_bf16);
                        bs.arg(&mut self.work.dn_qkv)
                            .arg(&self.work.dn_z)
                            .arg(&self.work.norm)
                            .arg(&dn.w_ab_f16)
                            .arg(&dn.dt_bias)
                            .arg(&dn.a_decay)
                            .arg(&mut dn.conv_hist)
                            .arg(&dn.conv_weight)
                            .arg(&dn.ssm_norm)
                            .arg(&self.work.dn_ab)
                            .arg(&mut dn.state_bf16)
                            .arg(&mut self.work.attn_mid)
                            .arg(&m_i)
                            .arg(&n_vh_i)
                            .arg(&n_qkh_i)
                            .arg(&s_dim_i)
                            .arg(&c_kern_i)
                            .arg(&d_i)
                            .arg(&fused_prep)
                            .arg(&self.rms_eps);
                        unsafe {
                            bs.launch(LaunchConfig {
                                grid_dim: (dn.n_v_heads as u32, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .map_err(failure)?;
                    } else {
                        // Linear-time O(S) Chunkwise WY Prefill (M > 8, C = 64)!
                        {
                            let mut bc = self.stream.launch_builder(&self.kernels.deltanet_conv_prep);
                            bc.arg(&mut self.work.dn_qkv)
                                .arg(&mut dn.conv_hist)
                                .arg(&dn.conv_weight)
                                .arg(&self.work.norm)
                                .arg(&dn.w_ab_f16)
                                .arg(&dn.dt_bias)
                                .arg(&dn.a_decay)
                                .arg(&mut self.work.dn_ab)
                                .arg(&m_i)
                                .arg(&qkv_ch_i)
                                .arg(&c_kern_i)
                                .arg(&d_i)
                                .arg(&n_vh_i);
                            unsafe {
                                bc.launch(LaunchConfig {
                                    grid_dim: (qkv_ch.div_ceil(256) as u32, 1, 1),
                                    block_dim: (256, 1, 1),
                                    shared_mem_bytes: 0,
                                })
                            }
                            .map_err(failure)?;
                        }
                        {
                            let items = (2 * dn.n_qk_heads + 2 * dn.n_v_heads) as u32;
                            let mut bl = self.stream.launch_builder(&self.kernels.deltanet_l2_and_gates);
                            bl.arg(&mut self.work.dn_qkv)
                                .arg(&self.work.norm)
                                .arg(&dn.w_ab_f16)
                                .arg(&dn.dt_bias)
                                .arg(&dn.a_decay)
                                .arg(&mut self.work.dn_ab)
                                .arg(&qkv_ch_i)
                                .arg(&n_qkh_i)
                                .arg(&n_vh_i)
                                .arg(&s_dim_i)
                                .arg(&d_i)
                                .arg(&self.rms_eps);
                            unsafe {
                                bl.launch(LaunchConfig {
                                    grid_dim: (items, m as u32, 1),
                                    block_dim: (128, 1, 1),
                                    shared_mem_bytes: 0,
                                })
                            }
                            .map_err(failure)?;
                        }
                        let num_chunks = m.div_ceil(DELTANET_PREFILL_CHUNK);
                        {
                            let mut bw = self.stream.launch_builder(&self.kernels.deltanet_wy_prep);
                            bw.arg(&self.work.dn_qkv)
                                .arg(&self.work.dn_ab)
                                .arg(&mut self.work.dn_wy_w)
                                .arg(&mut self.work.dn_wy_u)
                                .arg(&mut self.work.dn_wy_g)
                                .arg(&mut self.work.dn_wy_lqk)
                                .arg(&m_i)
                                .arg(&n_vh_i)
                                .arg(&n_qkh_i)
                                .arg(&s_dim_i);
                            unsafe {
                                bw.launch(LaunchConfig {
                                    grid_dim: (num_chunks as u32, dn.n_v_heads as u32, 1),
                                    block_dim: (128, 1, 1),
                                    shared_mem_bytes: 0,
                                })
                            }
                            .map_err(failure)?;
                        }
                        {
                            let mut bp = self
                                .stream
                                .launch_builder(&self.kernels.deltanet_chunk_prefill_bf16);
                            bp.arg(&self.work.dn_qkv)
                                .arg(&self.work.dn_z)
                                .arg(&self.work.dn_wy_w)
                                .arg(&self.work.dn_wy_u)
                                .arg(&self.work.dn_wy_g)
                                .arg(&self.work.dn_wy_lqk)
                                .arg(&dn.ssm_norm)
                                .arg(&mut dn.state_bf16)
                                .arg(&mut self.work.attn_mid)
                                .arg(&m_i)
                                .arg(&n_vh_i)
                                .arg(&n_qkh_i)
                                .arg(&s_dim_i)
                                .arg(&self.rms_eps);
                            unsafe {
                                bp.launch(LaunchConfig {
                                    grid_dim: (dn.n_v_heads as u32, 1, 1),
                                    block_dim: (256, 1, 1),
                                    shared_mem_bytes: 0,
                                })
                            }
                            .map_err(failure)?;
                        }
                    }

                    Self::launch_nvfp4_proj(
                        &self.nvfp4_rt,
                        &dn.w_out,
                        &self.work.attn_mid,
                        &mut self.work.attn_out,
                        m,
                    )?;
                }
                CudaSeqMixer::Gqa(gqa) => {
                    Self::launch_nvfp4_proj(&self.nvfp4_rt, &gqa.w_q, &self.work.norm, &mut self.work.q, m)?;
                    Self::launch_nvfp4_proj(&self.nvfp4_rt, &gqa.w_k, &self.work.norm, &mut self.work.k, m)?;
                    Self::launch_nvfp4_proj(&self.nvfp4_rt, &gqa.w_v, &self.work.norm, &mut self.work.v, m)?;

                    let qn_ref = gqa.q_norm.as_ref().unwrap_or(&self.work.dummy_f32);
                    let kn_ref = gqa.k_norm.as_ref().unwrap_or(&self.work.dummy_f32);
                    let has_qkn = i32::from(gqa.q_norm.is_some());
                    let start_pos_i = start_pos as i32;
                    let use_dev_pos = 0i32;
                    let n_qh_i = gqa.n_q_heads as i32;
                    let n_kvh_i = gqa.n_kv_heads as i32;
                    let h_dim_i = gqa.head_dim as i32;
                    let r_dim_i = gqa.rotary_dim as i32;

                    {
                        let mut br = self.stream.launch_builder(&self.kernels.qk_norm_rope);
                        br.arg(&mut self.work.q)
                            .arg(&mut self.work.k)
                            .arg(qn_ref)
                            .arg(kn_ref)
                            .arg(&self.work.decode_ctrl_d)
                            .arg(&start_pos_i)
                            .arg(&use_dev_pos)
                            .arg(&n_qh_i)
                            .arg(&n_kvh_i)
                            .arg(&h_dim_i)
                            .arg(&r_dim_i)
                            .arg(&has_qkn)
                            .arg(&self.rope_neox)
                            .arg(&self.rms_eps)
                            .arg(&self.rope_theta);
                        unsafe {
                            br.launch(LaunchConfig {
                                grid_dim: ((gqa.n_q_heads + gqa.n_kv_heads) as u32, m as u32, 1),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .map_err(failure)?;
                    }

                    let (arena, seq) = self.paged_kv.as_mut().unwrap();
                    let batch = kv_batch.as_ref().unwrap();
                    arena.append_layer_f32(
                        gqa.kv_layer_idx,
                        seq,
                        batch,
                        &self.work.k,
                        &self.work.v,
                    )?;

                    if let Some(win) = gqa.window_tokens
                        && win <= HOT_TAIL_CAP
                        && seq.seq_len > win
                    {
                        let win_i = win as i32;
                        let mut bw = self.stream.launch_builder(&self.kernels.sliding_window_hot_attn);
                        bw.arg(&self.work.q)
                            .arg(&seq.hot_k_f16[gqa.kv_layer_idx])
                            .arg(&seq.hot_v_f16[gqa.kv_layer_idx])
                            .arg(&seq.seq_len_d)
                            .arg(&mut self.work.attn_mid)
                            .arg(&n_qh_i)
                            .arg(&n_kvh_i)
                            .arg(&h_dim_i)
                            .arg(&win_i)
                            .arg(&m_i);
                        unsafe {
                            bw.launch(LaunchConfig {
                                grid_dim: (gqa.n_q_heads as u32, m as u32, 1),
                                block_dim: (32, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .map_err(failure)?;
                    } else {
                        arena.flash_decode_layer(
                            gqa.kv_layer_idx,
                            seq,
                            &self.work.q,
                            &mut self.work.attn_mid,
                            m,
                            false,
                        )?;
                    }

                    Self::launch_nvfp4_proj(
                        &self.nvfp4_rt,
                        &gqa.w_o,
                        &self.work.attn_mid,
                        &mut self.work.attn_out,
                        m,
                    )?;
                }
                CudaSeqMixer::AbsorbedMla(mla) => {
                    Self::launch_nvfp4_proj(
                        &self.nvfp4_rt,
                        &mla.w_q_absorbed,
                        &self.work.norm,
                        &mut self.work.mla_q_abs,
                        m,
                    )?;
                    Self::launch_nvfp4_proj(
                        &self.nvfp4_rt,
                        &mla.w_q_rope,
                        &self.work.norm,
                        &mut self.work.mla_q_rope,
                        m,
                    )?;
                    Self::launch_nvfp4_proj(
                        &self.nvfp4_rt,
                        &mla.w_kv_a,
                        &self.work.norm,
                        &mut self.work.mla_kv_a,
                        m,
                    )?;

                    let start_pos_i = start_pos as i32;
                    let use_dev_pos = 0i32;
                    let n_qh_i = mla.n_q_heads as i32;
                    let dc_i = mla.kv_lora_rank as i32;
                    let dr_i = mla.qk_rope_dim as i32;
                    let dnope_i = mla.qk_nope_dim as i32;
                    let dv_i = mla.v_head_dim as i32;

                    {
                        let mut bm = self.stream.launch_builder(&self.kernels.mla_norm_rope_append);
                        bm.arg(&self.work.mla_kv_a)
                            .arg(&mut self.work.mla_q_rope)
                            .arg(&mla.kv_a_norm)
                            .arg(&mut mla.latent_cache_f16)
                            .arg(&self.work.decode_ctrl_d)
                            .arg(&mut mla.mla_seq_len_d)
                            .arg(&start_pos_i)
                            .arg(&use_dev_pos)
                            .arg(&m_i)
                            .arg(&n_qh_i)
                            .arg(&dc_i)
                            .arg(&dr_i)
                            .arg(&self.rms_eps)
                            .arg(&self.rope_theta);
                        unsafe {
                            bm.launch(LaunchConfig {
                                grid_dim: (m as u32, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .map_err(failure)?;
                    }

                    {
                        let smem = ((5 * mla.kv_lora_rank + 8) * std::mem::size_of::<f32>()) as u32;
                        let mut bd = self.stream.launch_builder(&self.kernels.mla_absorbed_decode);
                        bd.arg(&self.work.mla_q_abs)
                            .arg(&self.work.mla_q_rope)
                            .arg(&mla.latent_cache_f16)
                            .arg(&mla.w_uv_f16)
                            .arg(&mla.mla_seq_len_d)
                            .arg(&mut self.work.mla_out_v)
                            .arg(&n_qh_i)
                            .arg(&dc_i)
                            .arg(&dr_i)
                            .arg(&dnope_i)
                            .arg(&dv_i)
                            .arg(&m_i);
                        unsafe {
                            bd.launch(LaunchConfig {
                                grid_dim: (mla.n_q_heads as u32, m as u32, 1),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: smem,
                            })
                        }
                        .map_err(failure)?;
                    }

                    Self::launch_nvfp4_proj(
                        &self.nvfp4_rt,
                        &mla.w_o,
                        &self.work.mla_out_v,
                        &mut self.work.attn_out,
                        m,
                    )?;
                }
            }

            Self::launch_residual_add(
                &self.stream,
                &self.kernels.residual_add,
                &mut self.work.x,
                &self.work.attn_out,
                m * d_model,
            )?;

            {
                let mut b = self.stream.launch_builder(&self.kernels.rmsnorm);
                b.arg(&self.work.x)
                    .arg(&self.layers[layer_idx].post_attn_norm)
                    .arg(&mut self.work.norm)
                    .arg(&d_i)
                    .arg(&self.rms_eps);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (m as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }

            self.execute_ffn_layer(layer_idx, m, true)?;
        }

        Ok(())
    }
}

// =============================================================================
// `.palito v2` (`PALITO2\0`) File Loader + `Backend` / `SlotBackend` Adapter
// =============================================================================

impl Plt2ModelHost {
    /// Loads a self-contained `.palito v2` (`PALITO2\0`) bundle produced by
    /// `palito convert --codec nvfp4` (embedding `BaseGguf` + `LayerGraphIr` +
    /// `NvFp4Blk16` / `RouterFp16` / `LmHeadTwoStage` slabs).
    ///
    /// The returned flag is true when the converter folded R_1 into the
    /// residual-input projections: the norm vectors then already carry the
    /// R_1 signs and the runtime must call `enable_residual_r1_rotation`.
    pub(crate) fn from_palito_file(path: &Path) -> Result<(Self, crate::gguf::Gguf, u64, bool)> {
        use crate::plt1::{Codec, Plt1Index, TensorDesc};
        use crate::plt2::Plt2Sections;
        use std::{
            collections::HashMap,
            fs::File,
            io::{Read, Seek, SeekFrom},
        };

        let file_bytes = std::fs::metadata(path)?.len();
        let mut f = File::open(path)?;
        let idx = Plt1Index::read_from(&mut f)?;
        let ir = Plt2Sections::read_layer_graph(&idx, &mut f)?.ok_or_else(|| {
            Error::Invalid(format!(
                "PLT2 bundle {} is missing SectionKind::LayerGraphIr",
                path.display()
            ))
        })?;

        let mut gguf = crate::gguf::Gguf::open(path, false)?;
        let arch = gguf.text("general.architecture").unwrap_or("llama").to_owned();
        let rms_eps = gguf
            .float(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);
        let rope_theta = gguf
            .float(&format!("{arch}.rope.freq_base"))
            .unwrap_or(10_000.0);

        let d_model = idx.header.d_model as usize;
        let vocab_size = idx.header.vocab_size as usize;

        let emb_t = gguf.tensor("token_embd.weight", &[d_model, vocab_size])?;
        let mut token_embd_f16 = Vec::with_capacity(vocab_size * d_model);
        let mut row_buf = vec![0.0f32; d_model];
        for tok in 0..vocab_size {
            emb_t.row(tok, &mut row_buf);
            for &v in &row_buf {
                token_embd_f16.push(half::f16::from_f32(v).to_bits());
            }
        }

        fn read_gguf_vec(gguf: &mut crate::gguf::Gguf, name: &str, len: usize) -> Result<Vec<f32>> {
            let t = gguf.tensor(name, &[len])?;
            let mut out = vec![0.0f32; len];
            t.row(0, &mut out);
            Ok(out)
        }
        let desc_map: HashMap<&str, &TensorDesc> =
            idx.tensors.iter().map(|d| (d.name.as_str(), d)).collect();
        let read_raw = |f_ref: &mut File, name: &str| -> Result<(&TensorDesc, Vec<u8>)> {
            let desc = desc_map
                .get(name)
                .copied()
                .ok_or_else(|| Error::Invalid(format!("missing PLT2 tensor {name}")))?;
            f_ref.seek(SeekFrom::Start(desc.data_offset))?;
            let mut buf = vec![0u8; desc.data_size as usize];
            f_ref.read_exact(&mut buf)?;
            Ok((desc, buf))
        };

        // R_1-folded files: every residual norm becomes `gamma * s` followed by
        // FWHT-256 (see `plt2_rmsnorm_r1_k`); gamma is 1 when FOLDED_RMSNORM.
        let folded_r1 = idx.header.flags & crate::plt1::flags::FOLDED_RESIDUAL_RHT != 0;
        let folded_gamma = idx.header.flags & crate::plt1::flags::FOLDED_RMSNORM != 0;
        if folded_gamma && !folded_r1 {
            return Err(Error::Invalid(
                "PLT2 file folds RMSNorm without R_1; this runtime does not support that layout".into(),
            ));
        }
        let r1_signs = if folded_r1 {
            if !d_model.is_multiple_of(256) {
                return Err(Error::Invalid(format!(
                    "R_1-folded PLT2 needs d_model % 256 == 0, got {d_model}"
                )));
            }
            let (_, raw) = read_raw(&mut f, "plt1.r1_signs")?;
            if raw.len() != d_model * 4 {
                return Err(Error::Invalid(format!(
                    "plt1.r1_signs has {} bytes, expected {} (f32 x d_model)",
                    raw.len(),
                    d_model * 4
                )));
            }
            let signs: Vec<f32> = raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            if signs.iter().any(|&v| v != 1.0 && v != -1.0) {
                return Err(Error::Invalid("plt1.r1_signs holds values other than +-1".into()));
            }
            Some(signs)
        } else {
            None
        };
        // Norm vector handed to the residual RMSNorm kernel: gamma (unfolded),
        // the R_1 signs (gamma folded), or gamma * signs (only R_1 folded).
        let norm_vec = |gguf: &mut crate::gguf::Gguf, name: &str| -> Result<Vec<f32>> {
            match &r1_signs {
                Some(signs) if folded_gamma => Ok(signs.clone()),
                Some(signs) => Ok(read_gguf_vec(gguf, name, d_model)?
                    .iter()
                    .zip(signs)
                    .map(|(g, s)| g * s)
                    .collect()),
                None => read_gguf_vec(gguf, name, d_model),
            }
        };
        let final_norm = norm_vec(&mut gguf, "output_norm.weight")?;

        let mut layers = Vec::with_capacity(ir.layers.len());
        for l_desc in &ir.layers {
            let l = l_desc.layer_idx;
            let input_norm = norm_vec(&mut gguf, &format!("blk.{l}.attn_norm.weight"))?;
            let post_attn_norm = norm_vec(&mut gguf, &format!("blk.{l}.ffn_norm.weight"))?;

            let seq_mixer = match &l_desc.seq_mixer {
                SeqMixerKind::GqaSoftmax {
                    head_dim, qk_norm, ..
                }
                | SeqMixerKind::SlidingWindowGqa {
                    head_dim, qk_norm, ..
                } => {
                    let load_2d = |f_ref: &mut File, suffix: &str| -> Result<NvFp4TensorHost> {
                        let (desc, raw) = read_raw(f_ref, &format!("blk.{l}.{suffix}"))?;
                        if desc.codec != Codec::NvFp4Blk16 {
                            return Err(Error::Invalid(format!(
                                "expected NvFp4Blk16 for blk.{l}.{suffix}, got {:?}",
                                desc.codec
                            )));
                        }
                        NvFp4TensorHost::from_bytes(&raw, desc.rows as usize, desc.cols as usize)
                    };
                    let w_q = load_2d(&mut f, "attn_q.weight")?;
                    let w_k = load_2d(&mut f, "attn_k.weight")?;
                    let w_v = load_2d(&mut f, "attn_v.weight")?;
                    let w_o = load_2d(&mut f, "attn_output.weight")?;
                    let (q_norm, k_norm) = if *qk_norm {
                        (
                            Some(read_gguf_vec(
                                &mut gguf,
                                &format!("blk.{l}.attn_q_norm.weight"),
                                *head_dim as usize,
                            )?),
                            Some(read_gguf_vec(
                                &mut gguf,
                                &format!("blk.{l}.attn_k_norm.weight"),
                                *head_dim as usize,
                            )?),
                        )
                    } else {
                        (None, None)
                    };
                    Plt2SeqMixerWeightsHost::Gqa(GqaWeightsHost {
                        w_q,
                        w_k,
                        w_v,
                        w_o,
                        q_norm,
                        k_norm,
                    })
                }
                other => {
                    return Err(Error::Invalid(format!(
                        "PLT2 file loader does not yet deserialize seq_mixer {other:?}"
                    )));
                }
            };

            let ffn = match &l_desc.ffn {
                FfnKind::DenseSwiGlu { .. } => {
                    let (dg, rg) = read_raw(&mut f, &format!("blk.{l}.ffn_gate.weight"))?;
                    let w_gate = NvFp4TensorHost::from_bytes(&rg, dg.rows as usize, dg.cols as usize)?;

                    let (du, ru) = read_raw(&mut f, &format!("blk.{l}.ffn_up.weight"))?;
                    let w_up = NvFp4TensorHost::from_bytes(&ru, du.rows as usize, du.cols as usize)?;

                    let (dd, rd) = read_raw(&mut f, &format!("blk.{l}.ffn_down.weight"))?;
                    let w_down = NvFp4TensorHost::from_bytes(&rd, dd.rows as usize, dd.cols as usize)?;

                    Plt2FfnWeightsHost::DenseSwiGlu {
                        w_gate,
                        w_up,
                        w_down,
                    }
                }
                FfnKind::SparseMoe {
                    n_experts,
                    expert_inter_dim,
                    ..
                } => {
                    let ne = *n_experts as usize;
                    let inter = *expert_inter_dim as usize;
                    let (dr, rr) = read_raw(&mut f, &format!("blk.{l}.ffn_gate_inp.weight"))?;
                    let router = RouterFp16Host::from_bytes(&rr, dr.rows as usize, dr.cols as usize)?;

                    let (dg, rg) = read_raw(&mut f, &format!("blk.{l}.ffn_gate_exps.weight"))?;
                    let gate_moe = NvFp4MoeTensorHost::from_bytes(&rg, ne, inter, dg.cols as usize)?;

                    let (du, ru) = read_raw(&mut f, &format!("blk.{l}.ffn_up_exps.weight"))?;
                    let up_moe = NvFp4MoeTensorHost::from_bytes(&ru, ne, inter, du.cols as usize)?;

                    let (dd, rd) = read_raw(&mut f, &format!("blk.{l}.ffn_down_exps.weight"))?;
                    let down_moe =
                        NvFp4MoeTensorHost::from_bytes(&rd, ne, d_model, dd.cols as usize)?;

                    Plt2FfnWeightsHost::SparseMoe {
                        router,
                        gate_moe,
                        up_moe,
                        down_moe,
                    }
                }
                other => {
                    return Err(Error::Invalid(format!(
                        "PLT2 file loader does not yet deserialize ffn {other:?}"
                    )));
                }
            };

            layers.push(Plt2LayerWeightsHost {
                input_norm,
                seq_mixer,
                post_attn_norm,
                ffn,
            });
        }

        let lm_head = if let Some(lm_desc) = desc_map.get("output.weight").copied() {
            f.seek(SeekFrom::Start(lm_desc.data_offset))?;
            let mut raw = vec![0u8; lm_desc.data_size as usize];
            f.read_exact(&mut raw)?;
            LmHeadTwoStageHost::from_bytes(&raw, lm_desc.rows as usize, lm_desc.cols as usize)?
        } else {
            let src_t = gguf
                .tensors
                .get("output.weight")
                .or_else(|| gguf.tensors.get("token_embd.weight"))
                .ok_or_else(|| Error::Invalid("missing output.weight and token_embd.weight".into()))?;
            let mut lw = vec![0.0f32; vocab_size * d_model];
            for v in 0..vocab_size {
                src_t.row(v, &mut lw[v * d_model..(v + 1) * d_model]);
            }
            LmHeadTwoStageHost::quantize(&lw, vocab_size, d_model)?
        };

        Ok((
            Self {
                ir,
                d_model,
                vocab_size,
                rms_eps,
                rope_theta,
                token_embd_f16,
                layers,
                final_norm,
                lm_head,
                engram: None,
            },
            gguf,
            file_bytes,
            folded_r1,
        ))
    }
}

struct CudaPlt2Backend {
    rt: CudaPlt2Runtime,
    info: crate::backend::ModelInfo,
    tokenizer: Result<crate::tokenizer::Tokenizer>,
    eog: Vec<i32>,
    use_graph: bool,
    logits: Vec<f32>,
    has_logits: bool,
    weight_bytes: u64,
    kv_capacity_bytes: u64,
}

impl crate::backend::Backend for CudaPlt2Backend {
    fn info(&self) -> &crate::backend::ModelInfo {
        &self.info
    }

    fn logits(&self) -> Result<&[f32]> {
        if !self.has_logits {
            return Err(Error::Invalid("evaluate must run before reading logits".into()));
        }
        Ok(&self.logits)
    }

    fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        self.tokenizer.as_ref().map_err(failure)?.tokenize(text)
    }

    fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        self.tokenizer.as_ref().map_err(failure)?.detokenize(tokens)
    }

    fn reset(&mut self) -> Result<()> {
        self.has_logits = false;
        self.rt.reset_state()
    }

    fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        if tokens.is_empty() {
            return Err(Error::Invalid("evaluate requires at least one token".into()));
        }
        let pos = position as usize;
        if pos == 0 && self.rt.current_seq_len() > 0 {
            self.rt.reset_state()?;
        }
        if pos != self.rt.current_seq_len() {
            return Err(Error::Invalid(format!(
                "PLT2 position {pos} does not match sequence length {}",
                self.rt.current_seq_len()
            )));
        }
        if tokens.len() == 1 && pos > 0 {
            if self.use_graph {
                if !self.rt.has_decode_graph() {
                    self.rt.capture_decode_graph()?;
                }
                self.logits = self.rt.replay_decode_step(tokens[0], pos)?;
            } else {
                self.logits = self.rt.step_decode(tokens[0], pos)?;
            }
        } else {
            self.logits = self.rt.prefill(tokens)?;
        }
        self.has_logits = true;
        Ok(())
    }

    fn sample_greedy(&mut self) -> Result<i32> {
        crate::reference::state::greedy(self.logits()?)
    }

    fn is_eog(&self, token: i32) -> bool {
        self.eog.contains(&token)
    }

    fn restore_prefix(&mut self, prompt: &[i32]) -> Result<usize> {
        self.rt.restore_prefix(prompt)
    }

    fn memory_usage(&self) -> Option<crate::backend::MemoryUsage> {
        let logits_bytes = (self.info.vocab_tokens as u64) * 4;
        Some(crate::backend::MemoryUsage {
            allocation_domain: "cuda-device",
            weights_allocated_bytes: self.weight_bytes,
            kv_allocated_bytes: self.kv_capacity_bytes,
            kv_live_bytes: (self.rt.current_seq_len() as u64) * 1024,
            workspace_allocated_bytes: 16 * 1024 * 1024,
            logits_allocated_bytes: logits_bytes,
            token_state_allocated_bytes: self.rt.total_recurrent_bf16_state_bytes() as u64,
            prefix_capacity_bytes: 0,
            prefix_allocated_bytes: 0,
            worker_scratch_bound_bytes: 0,
            numerical_reservation_bytes: self.weight_bytes + self.kv_capacity_bytes + logits_bytes,
        })
    }
}

impl crate::slots::SlotBackend for CudaPlt2Backend {
    fn slot_count(&self) -> usize {
        1
    }

    fn select_slot(&mut self, slot: usize) -> Result<()> {
        if slot != 0 {
            return Err(Error::Invalid("PLT2 currently uses 1 slot".into()));
        }
        Ok(())
    }

    fn restorable(&self, _slot: usize, _prompt: &[i32]) -> usize {
        0
    }

    fn abandon_slot(&mut self, slot: usize) -> Result<()> {
        if slot != 0 {
            return Err(Error::Invalid("PLT2 currently uses 1 slot".into()));
        }
        crate::backend::Backend::reset(self)
    }

    fn device_alive(&mut self) -> Result<()> {
        self.rt.stream.synchronize().map_err(failure)
    }
}

fn build_plt2_backend(
    path: &Path,
    config: &crate::Config,
    options: super::CudaOptions,
) -> Result<CudaPlt2Backend> {
    if options.slots > 1 {
        return Err(Error::Invalid(
            "--parallel above 1 is not yet supported for PLT2 models".into(),
        ));
    }
    let (model, gguf, file_bytes, folded_r1) = Plt2ModelHost::from_palito_file(path)?;
    let vocab = model.vocab_size;
    let eos = gguf.integer("tokenizer.ggml.eos_token_id").unwrap_or(0);
    let mut eog = vec![eos as i32];
    if let (Some(crate::gguf::Value::Strings(tokens)), Some(crate::gguf::Value::Integers(types))) = (
        gguf.metadata.get("tokenizer.ggml.tokens"),
        gguf.metadata.get("tokenizer.ggml.token_type"),
    ) {
        for (id, (text, kind)) in tokens.iter().zip(types).enumerate() {
            if id != eos
                && *kind == 3
                && matches!(
                    text.as_str(),
                    "<|endoftext|>"
                        | "<|im_end|>"
                        | "<|fim_pad|>"
                        | "<|repo_name|>"
                        | "<|file_sep|>"
                )
            {
                eog.push(id as i32);
            }
        }
    }
    let tokenizer = crate::tokenizer::Tokenizer::from_metadata(&gguf.metadata);
    let max_seq_len = (config.context_tokens as usize).max(64);
    let max_kv_pages = max_seq_len.div_ceil(PAGE_TOKENS) + 8;
    let kv_capacity_bytes = (max_kv_pages * PAGE_TOKENS * model.layers.len() * 1024) as u64;
    let arch = gguf
        .text("general.architecture")
        .unwrap_or("plt2")
        .to_string();

    let rt_cfg = Plt2RuntimeConfig {
        max_seq_len,
        max_batch_tokens: (config.batch_tokens as usize).clamp(1, DELTANET_PREFILL_CHUNK),
        max_kv_pages,
        kv_splits: 4,
        lm_head_shortlist_k: 256.min(vocab),
        teal_threshold: 0.0,
        max_delta_checkpoints: 8,
        checkpoint_stride_override: None,
    };
    let mut rt = CudaPlt2Runtime::open_on_device(
        options.device,
        model,
        rt_cfg,
        options.kernel_cache_dir.as_deref(),
    )?;
    if folded_r1 {
        rt.enable_residual_r1_rotation()?;
    }

    let info = crate::backend::ModelInfo {
        backend: "cuda-plt2".into(),
        revision: env!("CARGO_PKG_VERSION").into(),
        architecture: arch,
        tensor_types: vec!["NVFP4".into(), "K4V4".into()],
        weight_bytes: file_bytes,
        parameters: 0,
        context_tokens: max_seq_len as u32,
        batch_tokens: config.batch_tokens.min(max_seq_len as u32),
        vocab_tokens: vocab as u32,
        capabilities: crate::backend::Capabilities {
            token_step: true,
            chunked_prefill: true,
        },
    };

    Ok(CudaPlt2Backend {
        rt,
        info,
        tokenizer,
        eog,
        use_graph: options.decode_graph,
        logits: vec![0.0; vocab],
        has_logits: false,
        weight_bytes: file_bytes,
        kv_capacity_bytes,
    })
}

pub(in crate::cuda) fn open_backend(
    path: &Path,
    config: &crate::Config,
    options: super::CudaOptions,
) -> Result<Box<dyn crate::backend::Backend>> {
    Ok(Box::new(build_plt2_backend(path, config, options)?))
}

pub(in crate::cuda) fn open_slot_backend(
    path: &Path,
    config: &crate::Config,
    options: super::CudaOptions,
) -> Result<Box<dyn crate::slots::SlotBackend>> {
    Ok(Box::new(build_plt2_backend(path, config, options)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cuda::engram::EngramInjectWeightsHost,
        plt1::Codec,
        plt2::{EngramTableDesc, MemoryTier},
    };
    use half::f16;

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

        fn vec_f32(&mut self, len: usize, scale: f32) -> Vec<f32> {
            (0..len).map(|_| self.next_f32_sym(scale)).collect()
        }

        fn norm_vec(&mut self, len: usize) -> Vec<f32> {
            (0..len).map(|_| 0.9 + self.next_f32_sym(0.15)).collect()
        }
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    /// Builds a realistic 4-layer `3:1` Qwen3.5-style Hybrid `Plt2ModelHost`:
    /// - Layers `0, 1, 2`: `SeqMixerKind::GatedDeltaNet` (`BF16` state, `conv_kernel = 4`)
    /// - Layer `3`: `SeqMixerKind::GqaSoftmax` (`PagedK4V4TokHadamard`, `qk_norm = true`)
    /// - All layers: `FfnKind::SharedPlusSparseMoe` (`1` shared + `16` routed `Top-8`)
    /// - `Engram` (`ngram_order = 3`) injected at Layer `1`
    /// - `Codec::LmHeadTwoStage`
    fn build_hybrid_3_to_1_test_model(seed: u64, checkpoint_stride: u32) -> Plt2ModelHost {
        let mut rng = DetRng::new(seed);
        let d_model = 256usize;
        let vocab_size = 1024usize;
        let rms_eps = 1.0e-6f32;
        let rope_theta = 10_000.0f32;

        let n_q_heads = 8u32;
        let n_kv_heads = 2u32;
        let attn_head_dim = 128u32;
        let rotary_dim = 64u32;

        let n_v_heads = 4u32;
        let n_qk_heads = 4u32;
        let state_dim = 128u32;

        let n_shared_experts = 1u32;
        let shared_inter_dim = 256u32;
        let n_routed_experts = 16u32;
        let top_k = 8u32;
        let routed_inter_dim = 128u32;

        let ffn_kind = FfnKind::SharedPlusSparseMoe {
            n_shared_experts,
            shared_inter_dim,
            n_routed_experts,
            top_k,
            routed_inter_dim,
        };

        let mut ir = LayerGraphIr::hybrid_deltanet_moe(
            4,
            4,
            n_q_heads,
            n_kv_heads,
            attn_head_dim,
            rotary_dim,
            n_v_heads,
            n_qk_heads,
            state_dim,
            ffn_kind,
            Codec::NvFp4Blk16,
        );
        ir.state_checkpoint_stride = checkpoint_stride;
        assert_eq!(ir.count_recurrent_layers(), 3);
        assert_eq!(ir.count_softmax_layers(), 1);

        let token_embd_f16: Vec<u16> = rng
            .vec_f32(vocab_size * d_model, 0.4)
            .into_iter()
            .map(|v| f16::from_f32(v).to_bits())
            .collect();

        let mut layers = Vec::with_capacity(4);
        for desc in &ir.layers {
            let input_norm = rng.norm_vec(d_model);
            let post_attn_norm = rng.norm_vec(d_model);

            let seq_mixer = match desc.seq_mixer {
                SeqMixerKind::GatedDeltaNet {
                    n_v_heads,
                    n_qk_heads,
                    state_dim,
                    conv_kernel,
                } => {
                    let n_vh = n_v_heads as usize;
                    let n_qkh = n_qk_heads as usize;
                    let s_dim = state_dim as usize;
                    let c_kern = conv_kernel as usize;
                    let v_dim = n_vh * s_dim;
                    let qkv_ch = (2 * n_qkh + n_vh) * s_dim;

                    let w_qkv =
                        NvFp4TensorHost::quantize(&rng.vec_f32(qkv_ch * d_model, 0.12), qkv_ch, d_model)
                            .unwrap();
                    let w_z =
                        NvFp4TensorHost::quantize(&rng.vec_f32(v_dim * d_model, 0.12), v_dim, d_model)
                            .unwrap();
                    let w_ab_f16: Vec<u16> = rng
                        .vec_f32(2 * n_vh * d_model, 0.08)
                        .into_iter()
                        .map(|v| f16::from_f32(v).to_bits())
                        .collect();
                    let dt_bias: Vec<f32> = (0..n_vh)
                        .map(|h| -1.0 + 0.15 * (h as f32))
                        .collect();
                    // Qwen3.5-scale negative decay multipliers (-exp(A_log)) so BF16 state stays well-conditioned
                    let a_decay: Vec<f32> = (0..n_vh)
                        .map(|h| -0.85 - 0.25 * (h as f32))
                        .collect();
                    let conv_weight = rng.vec_f32(qkv_ch * c_kern, 0.35);
                    let ssm_norm = rng.norm_vec(s_dim);
                    let w_out =
                        NvFp4TensorHost::quantize(&rng.vec_f32(d_model * v_dim, 0.10), d_model, v_dim)
                            .unwrap();

                    Plt2SeqMixerWeightsHost::GatedDeltaNet(GatedDeltaNetWeightsHost {
                        w_qkv,
                        w_z,
                        w_ab_f16,
                        dt_bias,
                        a_decay,
                        conv_weight,
                        ssm_norm,
                        w_out,
                    })
                }
                SeqMixerKind::GqaSoftmax {
                    n_q_heads,
                    n_kv_heads,
                    head_dim,
                    ..
                } => {
                    let q_dim = (n_q_heads * head_dim) as usize;
                    let kv_dim = (n_kv_heads * head_dim) as usize;
                    let w_q =
                        NvFp4TensorHost::quantize(&rng.vec_f32(q_dim * d_model, 0.14), q_dim, d_model)
                            .unwrap();
                    let w_k =
                        NvFp4TensorHost::quantize(&rng.vec_f32(kv_dim * d_model, 0.14), kv_dim, d_model)
                            .unwrap();
                    let w_v =
                        NvFp4TensorHost::quantize(&rng.vec_f32(kv_dim * d_model, 0.14), kv_dim, d_model)
                            .unwrap();
                    let w_o =
                        NvFp4TensorHost::quantize(&rng.vec_f32(d_model * q_dim, 0.10), d_model, q_dim)
                            .unwrap();
                    Plt2SeqMixerWeightsHost::Gqa(GqaWeightsHost {
                        w_q,
                        w_k,
                        w_v,
                        w_o,
                        q_norm: Some(rng.norm_vec(head_dim as usize)),
                        k_norm: Some(rng.norm_vec(head_dim as usize)),
                    })
                }
                _ => unreachable!(),
            };

            let s_inter = (n_shared_experts * shared_inter_dim) as usize;
            let r_exp = n_routed_experts as usize;
            let r_inter = routed_inter_dim as usize;

            let shared_gate =
                NvFp4TensorHost::quantize(&rng.vec_f32(s_inter * d_model, 0.12), s_inter, d_model)
                    .unwrap();
            let shared_up =
                NvFp4TensorHost::quantize(&rng.vec_f32(s_inter * d_model, 0.12), s_inter, d_model)
                    .unwrap();
            let shared_down =
                NvFp4TensorHost::quantize(&rng.vec_f32(d_model * s_inter, 0.10), d_model, s_inter)
                    .unwrap();
            let seg_f16: Vec<u16> = rng
                .vec_f32(d_model, 0.15)
                .into_iter()
                .map(|v| f16::from_f32(v).to_bits())
                .collect();

            let router =
                RouterFp16Host::quantize(&rng.vec_f32(r_exp * d_model, 0.25), r_exp, d_model)
                    .unwrap();
            let routed_gate = NvFp4MoeTensorHost::quantize(
                &rng.vec_f32(r_exp * r_inter * d_model, 0.12),
                r_exp,
                r_inter,
                d_model,
            )
            .unwrap();
            let routed_up = NvFp4MoeTensorHost::quantize(
                &rng.vec_f32(r_exp * r_inter * d_model, 0.12),
                r_exp,
                r_inter,
                d_model,
            )
            .unwrap();
            let routed_down = NvFp4MoeTensorHost::quantize(
                &rng.vec_f32(r_exp * d_model * r_inter, 0.10),
                r_exp,
                d_model,
                r_inter,
            )
            .unwrap();

            layers.push(Plt2LayerWeightsHost {
                input_norm,
                seq_mixer,
                post_attn_norm,
                ffn: Plt2FfnWeightsHost::SharedPlusSparseMoe {
                    shared_gate,
                    shared_up,
                    shared_down,
                    shared_expert_gate_f16: Some(seg_f16),
                    router,
                    routed_gate,
                    routed_up,
                    routed_down,
                },
            });
        }

        // Deterministic DDR5 Engram injected at Layer 1!
        let engram_desc = EngramTableDesc {
            ngram_order: 3,
            n_heads: 4,
            num_buckets: 2_053,
            head_dim: 64,
            inject_layers: vec![1],
            gate_scale: 0.45,
            table_tensor_name: "engram.table.weight".into(),
        };
        let engram_dim = (engram_desc.n_heads * engram_desc.head_dim) as usize;
        let engram_table_f16: Vec<u16> = rng
            .vec_f32((engram_desc.num_buckets as usize) * engram_dim, 0.25)
            .into_iter()
            .map(|v| f16::from_f32(v).to_bits())
            .collect();
        let engram_l1 = EngramInjectWeightsHost::from_f32(
            1,
            d_model,
            engram_dim,
            d_model,
            rms_eps,
            rng.norm_vec(d_model),
            &rng.vec_f32(d_model * d_model, 0.12),
            &rng.vec_f32(d_model * engram_dim, 0.10),
        )
        .unwrap();
        let engram = Some(
            EngramHostBundle::new(engram_desc, d_model, engram_table_f16, vec![engram_l1]).unwrap(),
        );

        let final_norm = rng.norm_vec(d_model);
        let lm_head =
            LmHeadTwoStageHost::quantize(&rng.vec_f32(vocab_size * d_model, 0.18), vocab_size, d_model)
                .unwrap();

        Plt2ModelHost {
            ir,
            d_model,
            vocab_size,
            rms_eps,
            rope_theta,
            token_embd_f16,
            layers,
            final_norm,
            lm_head,
            engram,
        }
    }

    #[test]
    fn hybrid_3_to_1_deltanet_k4v4_shared_moe_prefill_decode_and_graph_parity() {
        // Verify L2 residency math: 36 layers of [32, 128, 128] BF16 = 36 MiB (< 96 MiB L2)!
        let full_36l_bf16_bytes = 36usize * 32 * 128 * 128 * std::mem::size_of::<u16>();
        assert_eq!(full_36l_bf16_bytes, 36 * 1024 * 1024);

        let model = build_hybrid_3_to_1_test_model(0x31_2026_5090, 4096);
        let cfg = Plt2RuntimeConfig {
            max_seq_len: 512,
            max_batch_tokens: 64,
            max_kv_pages: 64,
            kv_splits: 4,
            lm_head_shortlist_k: 128,
            teal_threshold: 0.0,
            max_delta_checkpoints: 8,
            checkpoint_stride_override: None,
        };

        let mut rt_chunk =
            CudaPlt2Runtime::open_on_device(0, model.clone(), cfg.clone(), None).expect("rt_chunk");
        let mut rt_seq =
            CudaPlt2Runtime::open_on_device(0, model, cfg, None).expect("rt_seq");

        assert_eq!(
            rt_chunk.total_recurrent_bf16_state_bytes(),
            3 * 4 * 128 * 128 * 2
        );

        let prompt_128: Vec<i32> = (0..128)
            .map(|i| ((i * 73 + 19) % 1024) as i32)
            .collect();

        // 1) Run 128-token Chunkwise Prefill (C = 64) vs 128-step Sequential Step-by-Step!
        let logits_chunk = rt_chunk.prefill(&prompt_128).expect("chunked prefill 128");
        let mut logits_step = Vec::new();
        for (pos, &tok) in prompt_128.iter().enumerate() {
            logits_step = rt_seq.step_decode(tok, pos).expect("sequential step_decode");
        }

        let prefill_cos = cosine_sim(&logits_chunk, &logits_step);
        println!(
            "[Test 2.1] 128-tok 3:1 Hybrid (DeltaNet C=64 + PagedK4V4 + SharedMoE + Engram@L1) prefill vs sequential cosine = {prefill_cos:.6}"
        );
        assert!(
            prefill_cos > 0.999,
            "chunkwise prefill cosine {prefill_cos} <= 0.999"
        );

        // 2) Verify Captured CudaGraph Decode Replay produces BIT-IDENTICAL logits to Eager `step_decode`!
        // Reset `rt_seq` and run the exact same `prefill(&prompt_128)` so BOTH runtimes start
        // at position 128 from 100% bit-identical BF16 recurrent states & PagedK4V4 caches!
        rt_seq
            .reset_all_including_caches()
            .expect("reset rt_seq before graph parity");
        let logits_seq_prefill = rt_seq.prefill(&prompt_128).expect("rt_seq prefill 128");
        for (a, b) in logits_chunk.iter().zip(&logits_seq_prefill) {
            assert_eq!(a.to_bits(), b.to_bits(), "baseline prefill determinism check");
        }

        // Capture decode CudaGraph on `rt_chunk` (must leave GPU/host state 100% unmutated!).
        rt_chunk
            .capture_decode_graph()
            .expect("capture_decode_graph");
        assert!(rt_chunk.has_decode_graph());
        assert_eq!(rt_chunk.current_seq_len(), 128);

        let decode_tokens = [317i32, 811, 42, 997, 509, 128];
        for (step_idx, &tok) in decode_tokens.iter().enumerate() {
            let pos = 128 + step_idx;
            let eager_logits = rt_seq.step_decode(tok, pos).expect("eager step_decode");
            let graph_logits = rt_chunk
                .replay_decode_step(tok, pos)
                .expect("replay_decode_step");

            assert_eq!(eager_logits.len(), graph_logits.len());
            assert_eq!(argmax(&eager_logits), argmax(&graph_logits));
            for (v_idx, (&e, &g)) in eager_logits.iter().zip(&graph_logits).enumerate() {
                assert_eq!(
                    e.to_bits(),
                    g.to_bits(),
                    "CudaGraph vs eager decode bit mismatch at pos={pos}, vocab={v_idx}: eager={e} vs graph={g}"
                );
            }
        }
        println!(
            "[Test 2.2] Captured CudaGraph decode replay verified 100% BIT-IDENTICAL (0 ULP diff across full vocab) over {} steps!",
            decode_tokens.len()
        );
    }

    #[test]
    fn deltanet_and_paged_kv_dual_prefix_checkpoint_restores_exact_state() {
        let checkpoint_stride = 64usize;
        let model = build_hybrid_3_to_1_test_model(0xCE_C4_64_192, checkpoint_stride as u32);
        let cfg = Plt2RuntimeConfig {
            max_seq_len: 512,
            max_batch_tokens: 64,
            max_kv_pages: 128,
            kv_splits: 4,
            lm_head_shortlist_k: 128,
            teal_threshold: 0.0,
            max_delta_checkpoints: 8,
            checkpoint_stride_override: Some(checkpoint_stride),
        };

        let mut rt = CudaPlt2Runtime::open_on_device(0, model, cfg, None).expect("open rt");

        // Turn 1: 192-token prompt (`3` checkpoints at 64, 128, 192)
        let prompt_turn1: Vec<i32> = (0..192)
            .map(|i| ((i * 37 + 11) % 1024) as i32)
            .collect();
        let _ = rt.prefill(&prompt_turn1).expect("Turn 1 prefill 192");
        assert_eq!(rt.checkpointer().cached_checkpoints(), 3);

        // Overwrite GPU recurrent BF16 states, conv1d histories, and active KV state with
        // completely divergent tokens!
        rt.reset_state().expect("reset active state");
        let divergent_tokens: Vec<i32> = (0..96)
            .map(|i| ((1000 - i * 7) % 1024) as i32)
            .collect();
        let _ = rt.prefill(&divergent_tokens).expect("divergent overwrite");

        // Turn 2: 192-token multi-turn prompt sharing the first 128 tokens (`2` checkpoints)
        // with `prompt_turn1` and diverging on `[128..192]`!
        let mut prompt_turn2 = prompt_turn1[..128].to_vec();
        for i in 128..192 {
            prompt_turn2.push(((i * 91 + 503) % 1024) as i32);
        }

        let restored_tokens = rt
            .restore_prefix(&prompt_turn2)
            .expect("restore_prefix dual state");
        assert_eq!(
            restored_tokens, 128,
            "expected dual prefix restore of 128 tokens (2 checkpoints)"
        );
        assert_eq!(rt.current_seq_len(), 128);
        // Both pools must land on the same boundary: the paged KV sequence has to cover the
        // same 128 tokens the DeltaNet checkpoint restored (it used to stop one page short).
        {
            let (_, kv_seq) = rt.paged_kv.as_ref().expect("hybrid model has paged KV");
            assert_eq!(kv_seq.seq_len, 128, "paged KV restored length");
            assert_eq!(kv_seq.paged_len, 128, "paged KV sealed length");
        }

        let logits_from_restored = rt
            .prefill(&prompt_turn2[restored_tokens..])
            .expect("prefill suffix [128..192]");
        assert_eq!(rt.current_seq_len(), 192);

        // Evaluate `prompt_turn2` completely from scratch (flushing all caches & zeroing state)
        // and verify 100% BIT-IDENTICAL final logits!
        rt.reset_all_including_caches()
            .expect("reset_all_including_caches");
        assert_eq!(rt.checkpointer().cached_checkpoints(), 0);
        let logits_from_scratch = rt
            .prefill(&prompt_turn2)
            .expect("fresh 192-token prefill from scratch");

        assert_eq!(logits_from_restored.len(), logits_from_scratch.len());
        assert_eq!(argmax(&logits_from_restored), argmax(&logits_from_scratch));
        for (idx, (&r, &s)) in logits_from_restored
            .iter()
            .zip(&logits_from_scratch)
            .enumerate()
        {
            assert_eq!(
                r.to_bits(),
                s.to_bits(),
                "Dual checkpoint restore mismatch at vocab idx={idx}: restored={r} vs scratch={s}"
            );
        }
        println!(
            "[Test 3] Dual Prefix Checkpoint (GatedDeltaNet BF16 + PagedK4V4) restored 128/192 tokens with 100% BIT-IDENTICAL final logits (top1={})!",
            argmax(&logits_from_restored)
        );
    }

    fn host_rmsnorm(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
        let ms: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
        let inv = (ms + eps).sqrt().recip();
        x.iter().zip(gamma).map(|(&v, &g)| v * inv * g).collect()
    }

    fn host_neox_rope_in_place(vec: &mut [f32], pos: usize, rope_theta: f32) {
        let half = vec.len() / 2;
        for i in 0..half {
            let freq = rope_theta.powf((-2.0 * (i as f32)) / (vec.len() as f32));
            let angle = (pos as f32) * freq;
            let (sn, cs) = angle.sin_cos();
            let x0 = vec[i];
            let x1 = vec[i + half];
            vec[i] = x0 * cs - x1 * sn;
            vec[i + half] = x0 * sn + x1 * cs;
        }
    }

    #[test]
    fn absorbed_mla_layer_executes_and_matches_latent_attention_reference() {
        let mut rng = DetRng::new(0xDEE9_5EE3_64);
        let d_model = 256usize;
        let vocab_size = 512usize;
        let n_q_heads = 64u32; // DeepSeek-V3-class H_q >= 64!
        let kv_lora_rank = 256u32;
        let qk_rope_dim = 64u32;
        let qk_nope_dim = 128u32;
        let v_head_dim = 64u32;
        let inter_dim = 512u32;
        let rms_eps = 1.0e-6f32;
        let rope_theta = 10_000.0f32;

        let n_qh = n_q_heads as usize;
        let d_c = kv_lora_rank as usize;
        let d_r = qk_rope_dim as usize;
        let d_nope = qk_nope_dim as usize;
        let d_v = v_head_dim as usize;
        let lat_stride = d_c + d_r;

        let layer_desc = LayerDescriptor {
            layer_idx: 0,
            seq_mixer: SeqMixerKind::AbsorbedMla {
                n_q_heads,
                kv_lora_rank,
                qk_rope_dim,
                qk_nope_dim,
                v_head_dim,
            },
            ffn: FfnKind::DenseSwiGlu {
                intermediate_dim: inter_dim,
            },
            kv_policy: KvQuantPolicy::ContiguousF16,
            memory_tier: MemoryTier::Gddr7Pinned,
            attn_codec: Codec::NvFp4Blk16,
            ffn_codec: Codec::NvFp4Blk16,
            block_teal_k16: true,
        };
        let ir = LayerGraphIr {
            arch_family: "deepseek-v3-mla-plt2".into(),
            state_checkpoint_stride: 0,
            layers: vec![layer_desc],
        };

        let token_embd_f16: Vec<u16> = rng
            .vec_f32(vocab_size * d_model, 0.45)
            .into_iter()
            .map(|v| f16::from_f32(v).to_bits())
            .collect();
        let input_norm = rng.norm_vec(d_model);
        let post_attn_norm = rng.norm_vec(d_model);
        let final_norm = rng.norm_vec(d_model);

        let w_q_absorbed =
            NvFp4TensorHost::quantize(&rng.vec_f32(n_qh * d_c * d_model, 0.12), n_qh * d_c, d_model)
                .unwrap();
        let w_q_rope =
            NvFp4TensorHost::quantize(&rng.vec_f32(n_qh * d_r * d_model, 0.12), n_qh * d_r, d_model)
                .unwrap();
        let w_kv_a =
            NvFp4TensorHost::quantize(&rng.vec_f32(lat_stride * d_model, 0.15), lat_stride, d_model)
                .unwrap();
        let kv_a_norm = rng.norm_vec(d_c);
        let w_uv_f16: Vec<u16> = rng
            .vec_f32(n_qh * d_v * d_c, 0.10)
            .into_iter()
            .map(|v| f16::from_f32(v).to_bits())
            .collect();
        let w_o =
            NvFp4TensorHost::quantize(&rng.vec_f32(d_model * n_qh * d_v, 0.08), d_model, n_qh * d_v)
                .unwrap();

        let inter = inter_dim as usize;
        let w_gate =
            NvFp4TensorHost::quantize(&rng.vec_f32(inter * d_model, 0.12), inter, d_model).unwrap();
        let w_up =
            NvFp4TensorHost::quantize(&rng.vec_f32(inter * d_model, 0.12), inter, d_model).unwrap();
        let w_down =
            NvFp4TensorHost::quantize(&rng.vec_f32(d_model * inter, 0.10), d_model, inter).unwrap();
        let lm_head =
            LmHeadTwoStageHost::quantize(&rng.vec_f32(vocab_size * d_model, 0.18), vocab_size, d_model)
                .unwrap();

        let model_host = Plt2ModelHost {
            ir,
            d_model,
            vocab_size,
            rms_eps,
            rope_theta,
            token_embd_f16: token_embd_f16.clone(),
            layers: vec![Plt2LayerWeightsHost {
                input_norm: input_norm.clone(),
                seq_mixer: Plt2SeqMixerWeightsHost::AbsorbedMla(AbsorbedMlaWeightsHost {
                    w_q_absorbed: w_q_absorbed.clone(),
                    w_q_rope: w_q_rope.clone(),
                    w_kv_a: w_kv_a.clone(),
                    kv_a_norm: kv_a_norm.clone(),
                    w_uv_f16: w_uv_f16.clone(),
                    w_o: w_o.clone(),
                }),
                post_attn_norm: post_attn_norm.clone(),
                ffn: Plt2FfnWeightsHost::DenseSwiGlu {
                    w_gate: w_gate.clone(),
                    w_up: w_up.clone(),
                    w_down: w_down.clone(),
                },
            }],
            final_norm: final_norm.clone(),
            lm_head: lm_head.clone(),
            engram: None,
        };

        let cfg = Plt2RuntimeConfig {
            max_seq_len: 256,
            max_batch_tokens: 64,
            max_kv_pages: 16,
            kv_splits: 4,
            lm_head_shortlist_k: 128,
            teal_threshold: 0.0,
            max_delta_checkpoints: 4,
            checkpoint_stride_override: None,
        };
        let mut rt = CudaPlt2Runtime::open_on_device(0, model_host, cfg, None).expect("open mla rt");

        // Run 48-token prefill + 2 decode steps (1 eager + 1 CudaGraph replay)
        let prompt_toks: Vec<i32> = (0..48).map(|i| ((i * 29 + 5) % vocab_size) as i32).collect();
        let decode_tok0 = 137i32;
        let decode_tok1 = 419i32;

        let gpu_prefill_logits = rt.prefill(&prompt_toks).expect("mla prefill");
        let gpu_dec0_logits = rt.step_decode(decode_tok0, 48).expect("mla step_decode 48");
        rt.capture_decode_graph().expect("mla capture_decode_graph");
        let gpu_dec1_logits = rt
            .replay_decode_step(decode_tok1, 49)
            .expect("mla replay_decode_step 49");

        // Exact Host Latent-Attention Reference across all 50 tokens!
        let mut all_toks = prompt_toks;
        all_toks.push(decode_tok0);
        all_toks.push(decode_tok1);

        let mut c_kv_cache: Vec<Vec<f32>> = Vec::with_capacity(all_toks.len());
        let mut k_rope_cache: Vec<Vec<f32>> = Vec::with_capacity(all_toks.len());
        let scale = 1.0f64 / ((d_nope + d_r) as f64).sqrt();

        let mut ref_logits_at_47 = Vec::new();
        let mut ref_logits_at_48 = Vec::new();
        let mut ref_logits_at_49 = Vec::new();

        for (pos, &tok) in all_toks.iter().enumerate() {
            let mut x: Vec<f32> = token_embd_f16[(tok as usize) * d_model..(tok as usize + 1) * d_model]
                .iter()
                .map(|&b| f16::from_bits(b).to_f32())
                .collect();

            let nx = host_rmsnorm(&x, &input_norm, rms_eps);
            let q_abs = w_q_absorbed.reference_matvec(&nx, 0.0);
            let mut q_rope = w_q_rope.reference_matvec(&nx, 0.0);
            for h in 0..n_qh {
                host_neox_rope_in_place(&mut q_rope[h * d_r..(h + 1) * d_r], pos, rope_theta);
            }

            let kv_a = w_kv_a.reference_matvec(&nx, 0.0);
            let c_kv: Vec<f32> = host_rmsnorm(&kv_a[..d_c], &kv_a_norm, rms_eps)
                .into_iter()
                .map(|v| f16::from_f32(v).to_f32())
                .collect();
            let mut k_rope = kv_a[d_c..lat_stride].to_vec();
            host_neox_rope_in_place(&mut k_rope, pos, rope_theta);
            let k_rope: Vec<f32> = k_rope.into_iter().map(|v| f16::from_f32(v).to_f32()).collect();

            c_kv_cache.push(c_kv);
            k_rope_cache.push(k_rope);

            // Absorbed latent attention: score = (q_abs · c_kv + q_rope · k_rope) * scale
            let mut out_v = vec![0.0f32; n_qh * d_v];
            for h in 0..n_qh {
                let qa_h = &q_abs[h * d_c..(h + 1) * d_c];
                let qr_h = &q_rope[h * d_r..(h + 1) * d_r];
                let mut scores = vec![0.0f64; pos + 1];
                let mut max_s = f64::NEG_INFINITY;
                for s in 0..=pos {
                    let dot_c: f64 = qa_h
                        .iter()
                        .zip(&c_kv_cache[s])
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    let dot_r: f64 = qr_h
                        .iter()
                        .zip(&k_rope_cache[s])
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    let sc = (dot_c + dot_r) * scale;
                    scores[s] = sc;
                    max_s = max_s.max(sc);
                }
                let mut sum_p = 0.0f64;
                let mut o_lat = vec![0.0f64; d_c];
                for s in 0..=pos {
                    let p = (scores[s] - max_s).exp();
                    sum_p += p;
                    for (acc, &ckv) in o_lat.iter_mut().zip(&c_kv_cache[s]) {
                        *acc += p * f64::from(ckv);
                    }
                }
                for acc in &mut o_lat {
                    *acc /= sum_p;
                }
                let uv_h = &w_uv_f16[h * d_v * d_c..(h + 1) * d_v * d_c];
                for j in 0..d_v {
                    let uv_row = &uv_h[j * d_c..(j + 1) * d_c];
                    let mut v_dot = 0.0f64;
                    for (&wb, &ol) in uv_row.iter().zip(&o_lat) {
                        v_dot += f64::from(f16::from_bits(wb).to_f32()) * ol;
                    }
                    out_v[h * d_v + j] = v_dot as f32;
                }
            }

            let attn_proj = w_o.reference_matvec(&out_v, 0.0);
            for (xv, &av) in x.iter_mut().zip(&attn_proj) {
                *xv += av;
            }

            let ffn_nx = host_rmsnorm(&x, &post_attn_norm, rms_eps);
            let gate = w_gate.reference_matvec(&ffn_nx, 0.0);
            let up = w_up.reference_matvec(&ffn_nx, 0.0);
            let inter_vec: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let down = w_down.reference_matvec(&inter_vec, 0.0);
            for (xv, &dv) in x.iter_mut().zip(&down) {
                *xv += dv;
            }

            if pos >= 47 {
                let out_nx = host_rmsnorm(&x, &final_norm, rms_eps);
                let logits = lm_head.forward_two_stage_ref(&out_nx, 128);
                match pos {
                    47 => ref_logits_at_47 = logits,
                    48 => ref_logits_at_48 = logits,
                    49 => ref_logits_at_49 = logits,
                    _ => {}
                }
            }
        }

        let cos_prefill = cosine_sim(&gpu_prefill_logits, &ref_logits_at_47);
        let cos_dec0 = cosine_sim(&gpu_dec0_logits, &ref_logits_at_48);
        let cos_dec1 = cosine_sim(&gpu_dec1_logits, &ref_logits_at_49);
        println!(
            "[Test 4] AbsorbedMla (H_q=64, d_c=256, d_r=64, d_nope=128, d_v=64) cosines: prefill={cos_prefill:.6}, eager_decode={cos_dec0:.6}, graph_decode={cos_dec1:.6}"
        );
        assert!(
            cos_prefill > 0.9995,
            "AbsorbedMla prefill cosine {cos_prefill} <= 0.9995"
        );
        assert!(
            cos_dec0 > 0.9995,
            "AbsorbedMla eager decode cosine {cos_dec0} <= 0.9995"
        );
        assert!(
            cos_dec1 > 0.9995,
            "AbsorbedMla CudaGraph decode cosine {cos_dec1} <= 0.9995"
        );
        assert_eq!(argmax(&gpu_dec1_logits), argmax(&ref_logits_at_49));
    }

    #[test]
    fn plt2_offloaded_speculative_decode_parity_with_split_moe_cache_and_engram() {
        use crate::cuda::{
            engram_store::EngramBackingStore,
            moe_cache::MoeExpertCache,
            split_memory::{SplitExpertPlacement, SplitMoeLayerRuntime},
        };
        use crate::plt1::Codec;
        use crate::plt2::MemoryTier;

        let mut rng = DetRng::new(0x2026_1215_D41A_0005);
        let d_model = 256usize;
        let vocab_size = 128usize;
        let n_experts = 16usize;
        let top_k = 4usize;
        let inter_dim = 128usize;
        let rms_eps = 1e-5f32;
        let rope_theta = 10_000.0f32;

        let n_qh = 4usize;
        let d_c = 64usize;
        let d_r = 32usize;
        let d_v = 32usize;
        let lat_stride = d_c + d_r;

        let layer_desc = LayerDescriptor {
            layer_idx: 0,
            seq_mixer: SeqMixerKind::AbsorbedMla {
                n_q_heads: n_qh as u32,
                kv_lora_rank: d_c as u32,
                qk_nope_dim: 32,
                qk_rope_dim: d_r as u32,
                v_head_dim: d_v as u32,
            },
            ffn: FfnKind::SparseMoe {
                n_experts: n_experts as u32,
                top_k: top_k as u32,
                expert_inter_dim: inter_dim as u32,
            },
            kv_policy: KvQuantPolicy::ContiguousF16,
            memory_tier: MemoryTier::Gddr7Pinned,
            attn_codec: Codec::NvFp4Blk16,
            ffn_codec: Codec::NvFp4Blk16,
            block_teal_k16: false,
        };
        let ir = LayerGraphIr {
            arch_family: "deepseek-v41-plt2-test".into(),
            state_checkpoint_stride: 0,
            layers: vec![layer_desc],
        };

        let token_embd_f16: Vec<u16> = rng
            .vec_f32(vocab_size * d_model, 0.35)
            .into_iter()
            .map(|v| f16::from_f32(v).to_bits())
            .collect();
        let input_norm = rng.norm_vec(d_model);
        let post_attn_norm = rng.norm_vec(d_model);
        let final_norm = rng.norm_vec(d_model);

        let w_q_absorbed =
            NvFp4TensorHost::quantize(&rng.vec_f32(n_qh * d_c * d_model, 0.12), n_qh * d_c, d_model)
                .unwrap();
        let w_q_rope =
            NvFp4TensorHost::quantize(&rng.vec_f32(n_qh * d_r * d_model, 0.12), n_qh * d_r, d_model)
                .unwrap();
        let w_kv_a =
            NvFp4TensorHost::quantize(&rng.vec_f32(lat_stride * d_model, 0.15), lat_stride, d_model)
                .unwrap();
        let kv_a_norm = rng.norm_vec(d_c);
        let w_uv_f16: Vec<u16> = rng
            .vec_f32(n_qh * d_v * d_c, 0.10)
            .into_iter()
            .map(|v| f16::from_f32(v).to_bits())
            .collect();
        let w_o =
            NvFp4TensorHost::quantize(&rng.vec_f32(d_model * n_qh * d_v, 0.08), d_model, n_qh * d_v)
                .unwrap();

        let router =
            RouterFp16Host::quantize(&rng.vec_f32(n_experts * d_model, 0.25), n_experts, d_model)
                .unwrap();
        let gate_f32 = rng.vec_f32(n_experts * inter_dim * d_model, 0.10);
        let up_f32 = rng.vec_f32(n_experts * inter_dim * d_model, 0.10);
        let down_f32 = rng.vec_f32(n_experts * d_model * inter_dim, 0.08);
        let gate_moe =
            NvFp4MoeTensorHost::quantize(&gate_f32, n_experts, inter_dim, d_model).unwrap();
        let up_moe = NvFp4MoeTensorHost::quantize(&up_f32, n_experts, inter_dim, d_model).unwrap();
        let down_moe =
            NvFp4MoeTensorHost::quantize(&down_f32, n_experts, d_model, inter_dim).unwrap();
        let lm_head =
            LmHeadTwoStageHost::quantize(&rng.vec_f32(vocab_size * d_model, 0.18), vocab_size, d_model)
                .unwrap();

        let model_host = Plt2ModelHost {
            ir,
            d_model,
            vocab_size,
            rms_eps,
            rope_theta,
            token_embd_f16,
            layers: vec![Plt2LayerWeightsHost {
                input_norm,
                seq_mixer: Plt2SeqMixerWeightsHost::AbsorbedMla(AbsorbedMlaWeightsHost {
                    w_q_absorbed,
                    w_q_rope,
                    w_kv_a,
                    kv_a_norm,
                    w_uv_f16,
                    w_o,
                }),
                post_attn_norm,
                ffn: Plt2FfnWeightsHost::SparseMoe {
                    router,
                    gate_moe,
                    up_moe,
                    down_moe,
                },
            }],
            final_norm,
            lm_head,
            engram: None,
        };

        let cfg = Plt2RuntimeConfig {
            max_seq_len: 128,
            max_batch_tokens: 32,
            max_kv_pages: 16,
            kv_splits: 4,
            lm_head_shortlist_k: 64,
            teal_threshold: 0.0,
            max_delta_checkpoints: 4,
            checkpoint_stride_override: None,
        };

        // Create a temporary NVMe-backed EngramBackingStore file in /tmp/opencode.
        let engram_desc = EngramTableDesc {
            ngram_order: 3,
            n_heads: 4,
            num_buckets: 257,
            head_dim: 32,
            inject_layers: vec![0],
            gate_scale: 0.35,
            table_tensor_name: "engram.test".into(),
        };
        let engram_dim = (engram_desc.n_heads * engram_desc.head_dim) as usize;
        let table_f16: Vec<u16> = rng
            .vec_f32((engram_desc.num_buckets as usize) * engram_dim, 0.2)
            .into_iter()
            .map(|v| f16::from_f32(v).to_bits())
            .collect();
        let tmp_path = std::env::temp_dir().join("palito_task5_engram_test.bin");
        let table_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                table_f16.as_ptr() as *const u8,
                table_f16.len() * std::mem::size_of::<u16>(),
            )
        };
        std::fs::write(&tmp_path, table_bytes).unwrap();
        let inject_l0 = EngramInjectWeightsHost::from_f32(
            0,
            d_model,
            engram_dim,
            16,
            rms_eps,
            rng.norm_vec(d_model),
            &rng.vec_f32(16 * d_model, 0.1),
            &rng.vec_f32(d_model * engram_dim, 0.1),
        )
        .unwrap();

        let make_rt = |host: Plt2ModelHost| {
            let mut rt = CudaPlt2Runtime::open_on_device(0, host, cfg.clone(), None).unwrap();
            let placement = SplitExpertPlacement::leading_hot(n_experts, 8).unwrap();
            let nvfp4_split = Arc::new(
                CudaNvFp4Runtime::for_context_on_stream(&rt.ctx, rt.stream.clone(), None).unwrap(),
            );
            let split_moe = SplitMoeLayerRuntime::from_f32_experts(
                &rt.ctx,
                nvfp4_split,
                placement,
                &gate_f32,
                &up_f32,
                &down_f32,
                d_model,
                inter_dim,
                None,
            )
            .unwrap();
            let cache = MoeExpertCache::new(n_experts, &[0, 1, 2, 3], 4);
            rt.attach_split_moe_layer(0, split_moe, Some(cache)).unwrap();
            let store = EngramBackingStore::open_with_heads(
                &tmp_path,
                (engram_desc.head_dim as usize) * 2,
                engram_desc.n_heads as u16,
                64 * 1024,
            )
            .unwrap();
            rt.attach_tiered_engram(engram_desc.clone(), store, vec![inject_l0.clone()], None)
                .unwrap();
            rt
        };

        let mut rt_spec = make_rt(model_host.clone());
        let mut rt_eager = make_rt(model_host);

        // Prompt with a repeated suffix so SuffixDrafter proposes a multi-token continuation.
        let prompt = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4];
        let logits_spec = rt_spec.prefill(&prompt).unwrap();
        let logits_eager = rt_eager.prefill(&prompt).unwrap();
        let first_tok = argmax(&logits_eager) as i32;
        assert_eq!(argmax(&logits_spec) as i32, first_tok);

        // Seed SuffixDrafter with a history pattern containing `first_tok` so `step_decode_speculative`
        // drafts a multi-token K=4 chain and exercises batched M=5 SplitMoeLayerRuntime::forward_batched
        // + TokenExpertCache observation + KV/MLA rewind!
        rt_spec
            .suffix_drafter_mut()
            .push_tokens(&[first_tok as u32, 5, 6, 7, 8, 9, 10]);

        // Verify static SplitMoeLayerRuntime residency matches actual GPU placement (experts 0..8)
        // and does not drift to MoeExpertCache's unapplied promotions.
        assert_eq!(rt_spec.moe_resident_bitmask_384(0), [0x00FF, 0, 0, 0, 0, 0]);

        // Speculative decode step (K=4, e_cold_max=4) vs eager single-token decode parity.
        let spec_emitted = rt_spec
            .step_decode_speculative(first_tok, prompt.len(), 4, 4)
            .unwrap();
        assert!(!spec_emitted.is_empty());

        // Verify TokenExpertCache recorded the real observed 384-bit routed expert mask.
        let observed = rt_spec
            .eb_mtp_controller()
            .cache
            .predict_mask(first_tok as u32);
        assert_eq!(crate::speculative::mask384_popcount(observed), top_k as u32);

        let mut eager_emitted = Vec::with_capacity(spec_emitted.len());
        let mut cur_tok = first_tok;
        let mut cur_pos = prompt.len();
        for _ in 0..spec_emitted.len() {
            let l = rt_eager.step_decode(cur_tok, cur_pos).unwrap();
            let next = argmax(&l) as i32;
            eager_emitted.push(next);
            cur_tok = next;
            cur_pos += 1;
        }
        assert_eq!(spec_emitted, eager_emitted);
        let _ = std::fs::remove_file(&tmp_path);
    }
}



