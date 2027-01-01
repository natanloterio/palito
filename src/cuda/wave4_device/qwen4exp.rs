//! Streaming CUDA + `SlotBackend` execution for `qwen4exp` (`ollama:qwen4`, `36.08 GB` GGUF ->
//! `~21.5 GiB` VRAM by keeping the `160M`-row `per_layer_token_embd.weight` on host as a zero-RAM
//! `Storage::DeferredPacked` `pread` row lookup!).

use super::expert_cache::GPU_CACHE_WORDS;
use super::{ARGMAX_BLOCKS, ATTN_MAX_SPLITS, compile_wave4_functions, tensor_gpu_bytes};
use crate::cuda::{
    Backend, CudaContext, CudaFunction, CudaMatmul, CudaOptions, CudaSlice, CudaStream,
    DeviceTensor, HashMap, KvCacheType, LaunchConfig, PushKernelArg, failure,
    kv::{KvBuffer, KvFormat},
    generic_matvec_kernel, matvec_grid, result as cuda_result, shared::MmqWork, sys,
};
use crate::reference::state::{State, greedy};
use crate::reference::wave4::qwen4exp::{
    Qwen4Exp, Qwen4ExpParams, Qwen4Ffn, Qwen4GdnBetaAlpha, Qwen4GdnQkvz, Qwen4HcDown, Qwen4Mixer,
    Qwen4MoeExperts,
};
use crate::{
    Config, Error, Result,
    backend::{MemoryUsage, ModelInfo, SpeculationStats, l2_normalize},
    GenerationMode,
    gguf::{Gguf, Storage, Tensor},
    slots::SlotBackend,
    tokenizer::Tokenizer,
    transformer::invalid,
};
use crate::cuda::split_memory::MappedHostBuffer;
use cudarc::driver::{CudaEvent, DevicePtr, PinnedHostSlice};
use std::{path::Path, sync::Arc};

const W4_PREFILL_FAST_CU: &str = r#"
typedef unsigned char u8;
typedef unsigned long long u64;

__device__ __forceinline__ float q4e_half_to_f32(unsigned short bits) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ __forceinline__ float q4e_warp_sum_down(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float q4e_warp_sum_xor(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float q4e_small_uint_float(unsigned int value) {
    return __int_as_float(0x4b000000 | value) - 8388608.0f;
}

__device__ __forceinline__ float q4e_fold_parts(float *parts) {
    parts[0] += parts[4];
    parts[1] += parts[5];
    parts[2] += parts[6];
    parts[3] += parts[7];
    parts[0] += parts[2];
    parts[1] += parts[3];
    return parts[0] + parts[1];
}

// Bit-exact pure-FP32 Q8_0 prefill matmul (kind=8, width % 32 == 0):
// Matches `prefill_matmul_8` (src/cuda/prefill.cu:15-45) thread-for-thread:
// 256 threads (8 warps = 8 Q8_0 blocks/iter, element `e = lane & 31`), accumulating
// `(d * q) * x` striding by 256, then reducing `128 -> 64 -> 32 -> shfl_down`.
// Reuses each decoded Q8_0 weight across 8 tokens and each `x` float across 4 rows.
// Grid: (ceil(rows / 4), ceil(tokens / 8), 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) q4e_q8_0_c8_4r(
    const u8 *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
    int width, int rows, int tokens) {
    __shared__ float partial[4][8][128];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int elem = tid & 31;
    const int r0 = (int)blockIdx.x * 4;
    const int first = (int)blockIdx.y * 8;
    if (r0 >= rows) return;
    const int n_rows = min(4, rows - r0);
    const int n_tile = min(8, tokens - first);
    const int nb = width >> 5;
    float a[4][8] = {};

    if (n_rows == 4 && n_tile == 8) {
        for (int b = warp; b < nb; b += 8) {
            float wt[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const u8 *p = w + ((u64)(r0 + r) * (u64)nb + b) * 34;
                float d = q4e_half_to_f32(__ldg((const unsigned short *)p));
                float q = (float)__ldg((const signed char *)(p + 2 + elem));
                wt[r] = d * q;
            }
            const int xb = (b << 5) + elem;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                float xv = __ldg(x + (u64)(first + t) * width + xb);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    a[r][t] += wt[r] * xv;
                }
            }
        }
        if (tid >= 128) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) partial[r][t][tid - 128] = a[r][t];
            }
        }
        __syncthreads();
        if (tid < 128) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) a[r][t] += partial[r][t][tid];
            }
        }
        __syncthreads();
        if (tid >= 64 && tid < 128) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) partial[r][t][tid - 64] = a[r][t];
            }
        }
        __syncthreads();
        if (tid < 64) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) a[r][t] += partial[r][t][tid];
            }
        }
        __syncthreads();
        if (tid >= 32 && tid < 64) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) partial[r][t][tid - 32] = a[r][t];
            }
        }
        __syncthreads();
        if (tid < 32) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    float s = q4e_warp_sum_down(a[r][t] + partial[r][t][tid]);
                    if (tid == 0) y[(u64)(first + t) * rows + r0 + r] = s;
                }
            }
        }
        return;
    }

    for (int b = warp; b < nb; b += 8) {
        float wt[4] = {};
        for (int r = 0; r < n_rows; ++r) {
            const u8 *p = w + ((u64)(r0 + r) * (u64)nb + b) * 34;
            float d = q4e_half_to_f32(__ldg((const unsigned short *)p));
            float q = (float)__ldg((const signed char *)(p + 2 + elem));
            wt[r] = d * q;
        }
        const int xb = (b << 5) + elem;
        for (int t = 0; t < n_tile; ++t) {
            float xv = __ldg(x + (u64)(first + t) * width + xb);
            for (int r = 0; r < n_rows; ++r) {
                a[r][t] += wt[r] * xv;
            }
        }
    }
    if (tid >= 128) {
        for (int r = 0; r < n_rows; ++r) {
            for (int t = 0; t < n_tile; ++t) partial[r][t][tid - 128] = a[r][t];
        }
    }
    __syncthreads();
    if (tid < 128) {
        for (int r = 0; r < n_rows; ++r) {
            for (int t = 0; t < n_tile; ++t) a[r][t] += partial[r][t][tid];
        }
    }
    __syncthreads();
    if (tid >= 64 && tid < 128) {
        for (int r = 0; r < n_rows; ++r) {
            for (int t = 0; t < n_tile; ++t) partial[r][t][tid - 64] = a[r][t];
        }
    }
    __syncthreads();
    if (tid < 64) {
        for (int r = 0; r < n_rows; ++r) {
            for (int t = 0; t < n_tile; ++t) a[r][t] += partial[r][t][tid];
        }
    }
    __syncthreads();
    if (tid >= 32 && tid < 64) {
        for (int r = 0; r < n_rows; ++r) {
            for (int t = 0; t < n_tile; ++t) partial[r][t][tid - 32] = a[r][t];
        }
    }
    __syncthreads();
    if (tid < 32) {
        for (int r = 0; r < n_rows; ++r) {
            for (int t = 0; t < n_tile; ++t) {
                float s = q4e_warp_sum_down(a[r][t] + partial[r][t][tid]);
                if (tid == 0) y[(u64)(first + t) * rows + r0 + r] = s;
            }
        }
    }
}

// Single-CTA CSR grouping of routed expert assignments (n_expert <= 1024). With `table`, only
// of the experts whose pointer is in `[lo, hi)` (`inside` = 1) or outside it (`inside` = 0).
__device__ __forceinline__ void q4e_group_moe_ids_impl(
    const int *__restrict__ ids, int *__restrict__ exp_off, int *__restrict__ exp_sel,
    int n_expert, int n_sel, const u64 *table, u64 lo, u64 hi, int inside) {
    __shared__ int s_cnt[1024];
    __shared__ int s_cur[1024];
    __shared__ int s_take[1024];
    const int tid = threadIdx.x;
    for (int e = tid; e < n_expert; e += 256) {
        s_cnt[e] = 0;
        s_take[e] = !table || (table[e] >= lo && table[e] < hi) == (inside != 0);
    }
    __syncthreads();
    for (int i = tid; i < n_sel; i += 256) {
        int e = ids[i];
        if (e >= 0 && e < n_expert && s_take[e]) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < n_expert; ++e) {
            exp_off[e] = acc;
            s_cur[e] = acc;
            acc += s_cnt[e];
        }
        exp_off[n_expert] = acc;
    }
    __syncthreads();
    for (int i = tid; i < n_sel; i += 256) {
        int e = ids[i];
        if (e >= 0 && e < n_expert && s_take[e]) {
            int pos = atomicAdd(&s_cur[e], 1);
            exp_sel[pos] = i;
        }
    }
}

extern "C" __global__ void q4e_group_moe_ids(
    const int *__restrict__ ids, int *__restrict__ exp_off, int *__restrict__ exp_sel,
    int n_expert, int n_sel) {
    q4e_group_moe_ids_impl(ids, exp_off, exp_sel, n_expert, n_sel, nullptr, 0, 0, 0);
}

extern "C" __global__ void q4e_group_moe_ids_where(
    const int *__restrict__ ids, int *__restrict__ exp_off, int *__restrict__ exp_sel,
    int n_expert, int n_sel, const u64 *__restrict__ table, u64 lo, u64 hi, int inside) {
    q4e_group_moe_ids_impl(ids, exp_off, exp_sel, n_expert, n_sel, table, lo, hi, inside);
}

__device__ __forceinline__ float q4e_iq4_xs_dot(unsigned int q, float4 xa, float4 xb) {
    constexpr unsigned int t0 = 0xbfad9881u, t1 = 0xf6eaddcfu, t2 = 0x26190d01u, t3 = 0x71594535u;
    unsigned int sel = 0x32103210u | ((q & 0x88888888u) >> 1);
    unsigned int lo0 = __byte_perm(t0, t1, q);
    unsigned int hi0 = __byte_perm(t2, t3, q);
    unsigned int tmp0 = __byte_perm(lo0, hi0, sel);
    unsigned int q16 = q >> 16;
    unsigned int lo1 = __byte_perm(t0, t1, q16);
    unsigned int hi1 = __byte_perm(t2, t3, q16);
    unsigned int tmp1 = __byte_perm(lo1, hi1, sel >> 16);
    unsigned int qa = __byte_perm(tmp0, tmp1, 0x6420);
    unsigned int qb = __byte_perm(tmp0, tmp1, 0x7531);
    return (float)(signed char)(qa & 0xffu) * xa.x
        + (float)(signed char)((qa >> 8) & 0xffu) * xa.y
        + (float)(signed char)((qa >> 16) & 0xffu) * xa.z
        + (float)(signed char)((qa >> 24) & 0xffu) * xa.w
        + (float)(signed char)(qb & 0xffu) * xb.x
        + (float)(signed char)((qb >> 8) & 0xffu) * xb.y
        + (float)(signed char)((qb >> 16) & 0xffu) * xb.z
        + (float)(signed char)((qb >> 24) & 0xffu) * xb.w;
}

// Grouped fused gate+up+SwiGLU for IQ4_XS (kind=23) offloaded experts via ptr tables.
// Reads each unique active expert's gate & up row ONCE (for all routed tokens in the chunk).
// Grid: (ceil(rows / 8), n_expert, 1), Block: (256, 1, 1) (8 warps = 8 rows/CTA).
extern "C" __global__ void q4e_grouped_iq4xs_gate_up_ptrs(
    const u8 *const *__restrict__ gate_ptrs, const u8 *const *__restrict__ up_ptrs,
    const float *__restrict__ x, float *__restrict__ y,
    int width, int rows, const int *__restrict__ exp_off, const int *__restrict__ exp_sel,
    int k_used) {
    const int expert = blockIdx.y;
    const int start = exp_off[expert];
    const int end = exp_off[expert + 1];
    if (start >= end) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + warp;
    if (row >= rows) return;

    const u8 *gate = gate_ptrs[expert];
    const u8 *up = up_ptrs[expert];
    const int nsb = width >> 8;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const u8 *rg = gate + (u64)row * nsb * 136;
    const u8 *ru = up + (u64)row * nsb * 136;

    if (nsb == 8) {
        unsigned int qg[8], qu[8];
        float dlg[8], dlu[8];
        #pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const u8 *pg = rg + (u64)sb * 136;
            const u8 *pu = ru + (u64)sb * 136;
            qg[sb] = __ldg((const unsigned int *)(pg + 8 + ib * 16 + l * 4));
            qu[sb] = __ldg((const unsigned int *)(pu + 8 + ib * 16 + l * 4));
            unsigned int sh_g = __ldg((const unsigned short *)(pg + 2));
            unsigned int sh_u = __ldg((const unsigned short *)(pu + 2));
            int lo_g = (__ldg(pg + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 15;
            int lo_u = (__ldg(pu + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 15;
            int hi_g = (sh_g >> (2 * ib)) & 3;
            int hi_u = (sh_u >> (2 * ib)) & 3;
            dlg[sb] = q4e_half_to_f32(__ldg((const unsigned short *)pg)) * (float)((lo_g | (hi_g << 4)) - 32);
            dlu[sb] = q4e_half_to_f32(__ldg((const unsigned short *)pu)) * (float)((lo_u | (hi_u << 4)) - 32);
        }
        for (int idx = start; idx < end; ++idx) {
            int sel = exp_sel[idx];
            int tok = sel / k_used;
            const float *inp = x + (u64)tok * width;
            float acc_g = 0.0f, acc_u = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                const float *xs = inp + ((u64)sb << 8) + ib * 32 + l * 4;
                float4 xa = __ldg((const float4 *)xs);
                float4 xb = __ldg((const float4 *)(xs + 16));
                acc_g += dlg[sb] * q4e_iq4_xs_dot(qg[sb], xa, xb);
                acc_u += dlu[sb] * q4e_iq4_xs_dot(qu[sb], xa, xb);
            }
            acc_g = q4e_warp_sum_xor(acc_g);
            acc_u = q4e_warp_sum_xor(acc_u);
            if (lane == 0) y[(u64)sel * rows + row] = acc_g / (1.0f + expf(-acc_g)) * acc_u;
        }
        return;
    }

    for (int t0 = start; t0 < end; t0 += 8) {
        int m = min(8, end - t0);
        float acc_g[8] = {}, acc_u[8] = {};
        int tok_idx[8];
        for (int k = 0; k < m; ++k) tok_idx[k] = exp_sel[t0 + k] / k_used;
        for (int sb = 0; sb < nsb; ++sb) {
            const u8 *pg = rg + (u64)sb * 136;
            const u8 *pu = ru + (u64)sb * 136;
            unsigned int q_g = __ldg((const unsigned int *)(pg + 8 + ib * 16 + l * 4));
            unsigned int q_u = __ldg((const unsigned int *)(pu + 8 + ib * 16 + l * 4));
            unsigned int sh_g = __ldg((const unsigned short *)(pg + 2));
            unsigned int sh_u = __ldg((const unsigned short *)(pu + 2));
            int lo_g = (__ldg(pg + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 15;
            int lo_u = (__ldg(pu + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 15;
            int hi_g = (sh_g >> (2 * ib)) & 3;
            int hi_u = (sh_u >> (2 * ib)) & 3;
            float dl_g = q4e_half_to_f32(__ldg((const unsigned short *)pg)) * (float)((lo_g | (hi_g << 4)) - 32);
            float dl_u = q4e_half_to_f32(__ldg((const unsigned short *)pu)) * (float)((lo_u | (hi_u << 4)) - 32);
            for (int k = 0; k < m; ++k) {
                const float *xs = x + (u64)tok_idx[k] * width + ((u64)sb << 8) + ib * 32 + l * 4;
                float4 xa = __ldg((const float4 *)xs);
                float4 xb = __ldg((const float4 *)(xs + 16));
                acc_g[k] += dl_g * q4e_iq4_xs_dot(q_g, xa, xb);
                acc_u[k] += dl_u * q4e_iq4_xs_dot(q_u, xa, xb);
            }
        }
        for (int k = 0; k < m; ++k) {
            float g = q4e_warp_sum_xor(acc_g[k]);
            float u = q4e_warp_sum_xor(acc_u[k]);
            if (lane == 0) y[(u64)exp_sel[t0 + k] * rows + row] = g / (1.0f + expf(-g)) * u;
        }
    }
}

// Grouped fused gate+up+SwiGLU for IQ3_S (kind=21) offloaded experts via ptr tables.
// Reads each unique active expert's gate & up row ONCE (for all routed tokens in the chunk).
// Grid: (ceil(rows / 8), n_expert, 1), Block: (256, 1, 1) (8 warps = 8 rows/CTA).
extern "C" __global__ void q4e_grouped_iq3s_gate_up_ptrs(
    const u8 *const *__restrict__ gate_ptrs, const u8 *const *__restrict__ up_ptrs,
    const float *__restrict__ x, float *__restrict__ y,
    int width, int rows, const int *__restrict__ exp_off, const int *__restrict__ exp_sel,
    int k_used) {
    const int expert = blockIdx.y;
    const int start = exp_off[expert];
    const int end = exp_off[expert + 1];
    if (start >= end) return;
    __shared__ unsigned int s_iq3s[512];
    s_iq3s[threadIdx.x] = iq3s_grid[threadIdx.x];
    s_iq3s[threadIdx.x + 256] = iq3s_grid[threadIdx.x + 256];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + warp;
    if (row >= rows) return;

    const u8 *gate = gate_ptrs[expert];
    const u8 *up = up_ptrs[expert];
    const int nsb = width >> 8;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const u8 *rg = gate + (u64)row * nsb * 110;
    const u8 *ru = up + (u64)row * nsb * 110;

    if (nsb == 8) {
        unsigned int gl_g[8], gh_g[8], gl_u[8], gh_u[8];
        unsigned char sg_g[8], sg_u[8];
        float db_g[8], db_u[8];
        #pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const u8 *pg = rg + (u64)sb * 110;
            const u8 *pu = ru + (u64)sb * 110;
            unsigned int qs_g = __ldg((const unsigned short *)(pg + 2 + 8 * ib + 2 * l));
            unsigned int qs_u = __ldg((const unsigned short *)(pu + 2 + 8 * ib + 2 * l));
            unsigned int qh_g = __ldg(pg + 66 + ib);
            unsigned int qh_u = __ldg(pu + 66 + ib);
            sg_g[sb] = __ldg(pg + 74 + 4 * ib + l);
            sg_u[sb] = __ldg(pu + 74 + 4 * ib + l);
            unsigned int sc_g = __ldg(pg + 106 + (ib >> 1));
            unsigned int sc_u = __ldg(pu + 106 + (ib >> 1));
            db_g[sb] = q4e_half_to_f32(__ldg((const unsigned short *)pg))
                     * (float)(1 + 2 * ((sc_g >> (4 * (ib & 1))) & 15));
            db_u[sb] = q4e_half_to_f32(__ldg((const unsigned short *)pu))
                     * (float)(1 + 2 * ((sc_u >> (4 * (ib & 1))) & 15));
            gl_g[sb] = s_iq3s[(qs_g & 255u) | ((qh_g << (8 - 2 * l)) & 256u)];
            gh_g[sb] = s_iq3s[(qs_g >> 8) | ((qh_g << (7 - 2 * l)) & 256u)];
            gl_u[sb] = s_iq3s[(qs_u & 255u) | ((qh_u << (8 - 2 * l)) & 256u)];
            gh_u[sb] = s_iq3s[(qs_u >> 8) | ((qh_u << (7 - 2 * l)) & 256u)];
        }
        for (int idx = start; idx < end; ++idx) {
            int sel = exp_sel[idx];
            int tok = sel / k_used;
            const float *inp = x + (u64)tok * width;
            float acc_g = 0.0f, acc_u = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                const float *xs = inp + ((u64)sb << 8) + ib * 32 + l * 8;
                float4 xa = __ldg((const float4 *)xs);
                float4 xb = __ldg((const float4 *)(xs + 4));
                float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float dot_g = 0.0f, dot_u = 0.0f;
                unsigned int sgn_g = sg_g[sb], sgn_u = sg_u[sb];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    unsigned int gg = ((j < 4 ? gl_g[sb] : gh_g[sb]) >> (8 * (j & 3))) & 255u;
                    float vg = (float)gg * xv[j];
                    dot_g += (sgn_g & (1u << j)) ? -vg : vg;
                    unsigned int gu = ((j < 4 ? gl_u[sb] : gh_u[sb]) >> (8 * (j & 3))) & 255u;
                    float vu = (float)gu * xv[j];
                    dot_u += (sgn_u & (1u << j)) ? -vu : vu;
                }
                acc_g += db_g[sb] * dot_g;
                acc_u += db_u[sb] * dot_u;
            }
            acc_g = q4e_warp_sum_xor(acc_g);
            acc_u = q4e_warp_sum_xor(acc_u);
            if (lane == 0) y[(u64)sel * rows + row] = acc_g / (1.0f + expf(-acc_g)) * acc_u;
        }
        return;
    }

    for (int t0 = start; t0 < end; t0 += 8) {
        int m = min(8, end - t0);
        float acc_g[8] = {}, acc_u[8] = {};
        int tok_idx[8];
        for (int k = 0; k < m; ++k) tok_idx[k] = exp_sel[t0 + k] / k_used;
        for (int sb = 0; sb < nsb; ++sb) {
            const u8 *pg = rg + (u64)sb * 110;
            const u8 *pu = ru + (u64)sb * 110;
            unsigned int qs_g = __ldg((const unsigned short *)(pg + 2 + 8 * ib + 2 * l));
            unsigned int qs_u = __ldg((const unsigned short *)(pu + 2 + 8 * ib + 2 * l));
            unsigned int qh_g = __ldg(pg + 66 + ib);
            unsigned int qh_u = __ldg(pu + 66 + ib);
            unsigned int sg = __ldg(pg + 74 + 4 * ib + l);
            unsigned int su = __ldg(pu + 74 + 4 * ib + l);
            unsigned int sc_g = __ldg(pg + 106 + (ib >> 1));
            unsigned int sc_u = __ldg(pu + 106 + (ib >> 1));
            float dg = q4e_half_to_f32(__ldg((const unsigned short *)pg))
                     * (float)(1 + 2 * ((sc_g >> (4 * (ib & 1))) & 15));
            float du = q4e_half_to_f32(__ldg((const unsigned short *)pu))
                     * (float)(1 + 2 * ((sc_u >> (4 * (ib & 1))) & 15));
            unsigned int glg = s_iq3s[(qs_g & 255u) | ((qh_g << (8 - 2 * l)) & 256u)];
            unsigned int ghg = s_iq3s[(qs_g >> 8) | ((qh_g << (7 - 2 * l)) & 256u)];
            unsigned int glu = s_iq3s[(qs_u & 255u) | ((qh_u << (8 - 2 * l)) & 256u)];
            unsigned int ghu = s_iq3s[(qs_u >> 8) | ((qh_u << (7 - 2 * l)) & 256u)];
            for (int k = 0; k < m; ++k) {
                const float *xs = x + (u64)tok_idx[k] * width + ((u64)sb << 8) + ib * 32 + l * 8;
                float4 xa = __ldg((const float4 *)xs);
                float4 xb = __ldg((const float4 *)(xs + 4));
                float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float dot_g = 0.0f, dot_u = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    unsigned int gg = ((j < 4 ? glg : ghg) >> (8 * (j & 3))) & 255u;
                    float vg = (float)gg * xv[j];
                    dot_g += (sg & (1u << j)) ? -vg : vg;
                    unsigned int gu = ((j < 4 ? glu : ghu) >> (8 * (j & 3))) & 255u;
                    float vu = (float)gu * xv[j];
                    dot_u += (su & (1u << j)) ? -vu : vu;
                }
                acc_g[k] += dg * dot_g;
                acc_u[k] += du * dot_u;
            }
        }
        for (int k = 0; k < m; ++k) {
            float g = q4e_warp_sum_xor(acc_g[k]);
            float u = q4e_warp_sum_xor(acc_u[k]);
            if (lane == 0) y[(u64)exp_sel[t0 + k] * rows + row] = g / (1.0f + expf(-g)) * u;
        }
    }
}

// Grouped down projection for IQ4_XS (kind=23) offloaded experts via ptr tables.
// Reads each unique active expert's down row ONCE (for all routed tokens in the chunk).
// Grid: (ceil(rows / 8), n_expert, 1), Block: (256, 1, 1) (8 warps = 8 rows/CTA).
extern "C" __global__ void q4e_grouped_iq4xs_down_ptrs(
    const u8 *const *__restrict__ down_ptrs,
    const float *__restrict__ x, float *__restrict__ y,
    int width, int rows, const int *__restrict__ exp_off, const int *__restrict__ exp_sel) {
    const int expert = blockIdx.y;
    const int start = exp_off[expert];
    const int end = exp_off[expert + 1];
    if (start >= end) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + warp;
    if (row >= rows) return;

    const u8 *down = down_ptrs[expert];
    const int nsb = width >> 8;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const u8 *rd = down + (u64)row * nsb * 136;

    if (nsb == 2) {
        unsigned int q[2];
        float dl[2];
        #pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            const u8 *p = rd + (u64)sb * 136;
            q[sb] = __ldg((const unsigned int *)(p + 8 + ib * 16 + l * 4));
            unsigned int sh = __ldg((const unsigned short *)(p + 2));
            int lo = (__ldg(p + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 15;
            int hi = (sh >> (2 * ib)) & 3;
            dl[sb] = q4e_half_to_f32(__ldg((const unsigned short *)p)) * (float)((lo | (hi << 4)) - 32);
        }
        for (int idx = start; idx < end; ++idx) {
            int sel = exp_sel[idx];
            const float *xt = x + (u64)sel * width;
            float sum = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                const float *xs = xt + ((u64)sb << 8) + ib * 32 + l * 4;
                float4 xa = __ldg((const float4 *)xs);
                float4 xb = __ldg((const float4 *)(xs + 16));
                sum += dl[sb] * q4e_iq4_xs_dot(q[sb], xa, xb);
            }
            sum = q4e_warp_sum_xor(sum);
            if (lane == 0) y[(u64)sel * rows + row] = sum;
        }
        return;
    }

    for (int t0 = start; t0 < end; t0 += 8) {
        int m_cnt = min(8, end - t0);
        float acc[8] = {};
        int sel_idx[8];
        for (int k = 0; k < m_cnt; ++k) sel_idx[k] = exp_sel[t0 + k];
        for (int sb = 0; sb < nsb; ++sb) {
            const u8 *p = rd + (u64)sb * 136;
            unsigned int q = __ldg((const unsigned int *)(p + 8 + ib * 16 + l * 4));
            unsigned int sh = __ldg((const unsigned short *)(p + 2));
            int lo = (__ldg(p + 4 + (ib >> 1)) >> (4 * (ib & 1))) & 15;
            int hi = (sh >> (2 * ib)) & 3;
            float dl = q4e_half_to_f32(__ldg((const unsigned short *)p)) * (float)((lo | (hi << 4)) - 32);
            for (int k = 0; k < m_cnt; ++k) {
                const float *xs = x + (u64)sel_idx[k] * width + ((u64)sb << 8) + ib * 32 + l * 4;
                float4 xa = __ldg((const float4 *)xs);
                float4 xb = __ldg((const float4 *)(xs + 16));
                acc[k] += dl * q4e_iq4_xs_dot(q, xa, xb);
            }
        }
        for (int k = 0; k < m_cnt; ++k) {
            float sum = q4e_warp_sum_xor(acc[k]);
            if (lane == 0) y[(u64)sel_idx[k] * rows + row] = sum;
        }
    }
}

// Grouped down projection for Q4_K (kind=12) offloaded experts via ptr tables.
// Bit-exact with `w4_matvec_fast_ptrs` (`warps = 1`): `q4k_half_row_512` (nsb == 2),
// `packed_lane_span<12>` (nsb == 1), and `q4k_wide_block` (nsb >= 3).
// Grid: (ceil(rows / 8), n_expert, 1), Block: (256, 1, 1) (8 warps = 8 rows/CTA).
extern "C" __global__ void q4e_grouped_q4k_down_ptrs(
    const u8 *const *__restrict__ down_ptrs,
    const float *__restrict__ x, float *__restrict__ y,
    int width, int rows, const int *__restrict__ exp_off, const int *__restrict__ exp_sel) {
    const int expert = blockIdx.y;
    const int start = exp_off[expert];
    const int end = exp_off[expert + 1];
    if (start >= end) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + warp;
    if (row >= rows) return;

    const u8 *down = down_ptrs[expert];
    const int nsb = width >> 8;
    const u8 *rd = down + (u64)row * nsb * 144;

    if (nsb == 2) {
        const int blk = lane >> 4;
        const int sub = lane & 15;
        const int pair = sub >> 2;
        const int col8 = (sub & 3) << 3;
        const int first = blk << 8;
        const u8 *p = rd + blk * 144;
        unsigned int dd = __ldg((const unsigned int *)p);
        float d = q4e_half_to_f32((unsigned short)(dd & 0xffffu));
        float dm = q4e_half_to_f32((unsigned short)(dd >> 16));
        const unsigned int *sw = (const unsigned int *)(p + 4);
        unsigned int s0 = __ldg(sw), s1 = __ldg(sw + 1), s2 = __ldg(sw + 2);
        uint2 qv = __ldg((const uint2 *)(p + 16 + (pair << 5) + col8));
        float ds[2], ms[2];
        int xbase[2];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int group = 2 * pair + half, shift = 8 * (group & 3);
            unsigned int lo = (s0 >> shift) & 255u, mid = (s1 >> shift) & 255u,
                         hi = (s2 >> shift) & 255u;
            int scale = group < 4 ? (int)(lo & 63u) : (int)((hi & 15u) | ((lo >> 6) << 4));
            int minimum = group < 4 ? (int)(mid & 63u) : (int)((hi >> 4) | ((mid >> 6) << 4));
            ds[half] = d * (float)scale;
            ms[half] = dm * (float)minimum;
            xbase[half] = first + 32 * group + col8;
        }
        for (int idx = start; idx < end; ++idx) {
            int sel = exp_sel[idx];
            const float *xt = x + (u64)sel * width;
            float acc = 0.0f;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                int nsh = half << 2;
                const float *xb = xt + xbase[half];
                float4 xa = __ldg((const float4 *)xb);
                float4 xc = __ldg((const float4 *)(xb + 4));
                acc += (ds[half] * q4e_small_uint_float((qv.x >> (0 + nsh)) & 15u) - ms[half]) * xa.x;
                acc += (ds[half] * q4e_small_uint_float((qv.x >> (8 + nsh)) & 15u) - ms[half]) * xa.y;
                acc += (ds[half] * q4e_small_uint_float((qv.x >> (16 + nsh)) & 15u) - ms[half]) * xa.z;
                acc += (ds[half] * q4e_small_uint_float((qv.x >> (24 + nsh)) & 15u) - ms[half]) * xa.w;
                acc += (ds[half] * q4e_small_uint_float((qv.y >> (0 + nsh)) & 15u) - ms[half]) * xc.x;
                acc += (ds[half] * q4e_small_uint_float((qv.y >> (8 + nsh)) & 15u) - ms[half]) * xc.y;
                acc += (ds[half] * q4e_small_uint_float((qv.y >> (16 + nsh)) & 15u) - ms[half]) * xc.z;
                acc += (ds[half] * q4e_small_uint_float((qv.y >> (24 + nsh)) & 15u) - ms[half]) * xc.w;
            }
            float sum = q4e_warp_sum_xor(acc);
            if (lane == 0) y[(u64)sel * rows + row] = sum;
        }
        return;
    }

    if (nsb == 1) {
        const int g = (lane / 8) * 2;
        const int col = (lane & 7) * 4;
        unsigned int q = __ldg((const unsigned int *)(rd + 16 + (g / 2) * 32 + col));
        unsigned int dd = __ldg((const unsigned int *)rd);
        float d = q4e_half_to_f32((unsigned short)(dd & 0xffffu));
        float dm = q4e_half_to_f32((unsigned short)(dd >> 16));
        const unsigned int *sw = (const unsigned int *)(rd + 4);
        unsigned int s0 = __ldg(sw), s1 = __ldg(sw + 1), s2 = __ldg(sw + 2);
        float ds[2], ms[2];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int group = g + half, shift = 8 * (group & 3);
            unsigned int lo = (s0 >> shift) & 255u, mid = (s1 >> shift) & 255u,
                         hi = (s2 >> shift) & 255u;
            int scale = group < 4 ? (int)(lo & 63u) : (int)((hi & 15u) | ((lo >> 6) << 4));
            int minimum = group < 4 ? (int)(mid & 63u) : (int)((hi >> 4) | ((mid >> 6) << 4));
            ds[half] = d * (float)scale;
            ms[half] = dm * (float)minimum;
        }
        for (int idx = start; idx < end; ++idx) {
            int sel = exp_sel[idx];
            const float *xt = x + (u64)sel * width;
            float parts[8] = {};
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                float4 xv = __ldg((const float4 *)(xt + (g + half) * 32 + col));
                float xs[4] = {xv.x, xv.y, xv.z, xv.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float decoded = ds[half] * q4e_small_uint_float((q >> (j * 8 + half * 4)) & 15u) - ms[half];
                    parts[half * 4 + j] += decoded * xs[j];
                }
            }
            float sum = q4e_warp_sum_xor(q4e_fold_parts(parts));
            if (lane == 0) y[(u64)sel * rows + row] = sum;
        }
        return;
    }

    const int sub = lane & 7;
    const int pair = sub >> 1;
    for (int t0 = start; t0 < end; t0 += 8) {
        int m_cnt = min(8, end - t0);
        float parts[8][8] = {};
        int sel_idx[8];
        for (int k = 0; k < m_cnt; ++k) sel_idx[k] = exp_sel[t0 + k];
        for (int sb = (lane >> 3); sb < nsb; sb += 4) {
            const u8 *p = rd + (u64)sb * 144;
            uint4 qv = __ldg((const uint4 *)(p + 16 + sub * 16));
            unsigned int dd = __ldg((const unsigned int *)p);
            float d = q4e_half_to_f32((unsigned short)(dd & 0xffffu));
            float dm = q4e_half_to_f32((unsigned short)(dd >> 16));
            const unsigned int *sw = (const unsigned int *)(p + 4);
            unsigned int s0 = __ldg(sw), s1 = __ldg(sw + 1), s2 = __ldg(sw + 2);
            unsigned int qw[4] = {qv.x, qv.y, qv.z, qv.w};
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                int group = 2 * pair + half, shift = 8 * (group & 3);
                unsigned int lo = (s0 >> shift) & 255u, mid = (s1 >> shift) & 255u,
                             hi = (s2 >> shift) & 255u;
                int scale = group < 4 ? (int)(lo & 63u) : (int)((hi & 15u) | ((lo >> 6) << 4));
                int minimum = group < 4 ? (int)(mid & 63u) : (int)((hi >> 4) | ((mid >> 6) << 4));
                float ds = d * (float)scale, ms = dm * (float)minimum;
                int xb_off = (sb << 8) + 32 * group + (sub & 1) * 16;
                #pragma unroll
                for (int word = 0; word < 4; ++word) {
                    float dec[4];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        dec[b] = ds * q4e_small_uint_float((qw[word] >> (8 * b + 4 * half)) & 15u) - ms;
                    }
                    for (int k = 0; k < m_cnt; ++k) {
                        float4 xv = __ldg((const float4 *)(x + (u64)sel_idx[k] * width + xb_off + 4 * word));
                        parts[k][half * 4 + 0] += dec[0] * xv.x;
                        parts[k][half * 4 + 1] += dec[1] * xv.y;
                        parts[k][half * 4 + 2] += dec[2] * xv.z;
                        parts[k][half * 4 + 3] += dec[3] * xv.w;
                    }
                }
            }
        }
        for (int k = 0; k < m_cnt; ++k) {
            float sum = q4e_warp_sum_xor(q4e_fold_parts(parts[k]));
            if (lane == 0) y[(u64)sel_idx[k] * rows + row] = sum;
        }
    }
}
"#;

fn compile_prefill_fast_functions(
    cuda: &Arc<CudaContext>,
    major: i32,
    minor: i32,
    cache_dir: Option<&Path>,
    functions: &mut HashMap<&'static str, CudaFunction>,
) -> Result<()> {
    let pf_src = prefill_fast_source(
        include_str!("qwen4exp_few.cu"),
        include_str!("qwen4exp_few_moe.cu"),
    );
    let ptx = crate::cuda::cache::compile(
        cache_dir,
        &pf_src,
        crate::cuda::CompileOptions {
            fmad: Some(false),
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            ..Default::default()
        },
    )?;
    let mod_pf = cuda.load_module(ptx).map_err(failure)?;
    for &name in &[
        "q4e_q8_0_c8_4r",
        "q4e_q8_0_tiled",
        "q4e_gdn_conv",
        "q4e_gdn_update",
        "q4e_merge_pools",
        "q4e_group_moe_ids",
        "q4e_group_moe_ids_where",
        "q4e_grouped_iq4xs_gate_up_ptrs",
        "q4e_grouped_iq3s_gate_up_ptrs",
        "q4e_grouped_iq4xs_down_ptrs",
        "q4e_grouped_q4k_down_ptrs",
        "q4e_grouped_q8_0_gate_up_ptrs",
        "q4e_grouped_q8_0_down_ptrs",
        "q4e_grouped_ud_gate_up",
        "q4e_grouped_ud_down",
        "q4e_grouped_ud_gate_up_ptrs",
        "q4e_grouped_ud_down_ptrs",
        "q4e_int8_moe_gate_up",
        "q4e_int8_moe_down",
        "q4e_q4k_c16",
        "q4e_q5k_c16",
    ] {
        functions.insert(name, mod_pf.load_function(name).map_err(failure)?);
    }
    if major >= 8 {
        for name in ["q4e_attend_dense", "q4e_attend_pooled"] {
            let function = mod_pf.load_function(name).map_err(failure)?;
            function
                .set_attribute(
                    cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    PREFILL_ATTN_SHARED as i32,
                )
                .map_err(failure)?;
            functions.insert(name, function);
        }
    }
    if major >= 8 {
        for name in [
            "q4e_few_pack",
            "q4e_few_norm_pack",
            "q4e_few_split_pack",
            "q4e_few_f32",
            "q4e_few_q8_0",
            "q4e_few_q4k",
            "q4e_few_q5k",
            "q4e_few_moe_group",
            "q4e_few_moe_gate_up_8",
            "q4e_few_moe_down_8",
            "q4e_few_moe_gate_up_12",
            "q4e_few_moe_down_12",
            "q4e_few_moe_gate_up_16",
            "q4e_few_moe_down_16",
            "q4e_few_moe_gate_up_17",
            "q4e_few_moe_down_17",
            "q4e_few_moe_gate_up_19",
            "q4e_few_moe_down_19",
            "q4e_few_moe_gate_up_21",
            "q4e_few_moe_down_21",
            "q4e_few_moe_gate_up_23",
            "q4e_few_moe_down_23",
            "q4e_few_moe_gate_up_29",
            "q4e_few_moe_down_29",
        ] {
            functions.insert(name, mod_pf.load_function(name).map_err(failure)?);
        }
    }
    Ok(())
}

/// Source of the kernels `compile_prefill_fast_functions` loads.
fn prefill_fast_source(few: &str, few_moe: &str) -> String {
    let k_src = include_str!("../kernels.cu");
    let mma = include_str!("../residual_mma.cu");
    let mma_start = mma.find("template<int Kind>\n").expect("residual_mma_group start");
    let mma_end = mma.find("template<int K, int P,").expect("residual_mma_group end");
    // The ggml IQ codebooks (`kmask_iq2xs` .. `iq1s_grid`, which includes `iq3s_grid`).
    let g_start = k_src
        .find("static __device__ const unsigned char kmask_iq2xs[8]")
        .expect("iq codebooks start");
    let g1_start = k_src[g_start..]
        .find("static __device__ const unsigned long long iq1s_grid[2048]")
        .expect("iq1s_grid start")
        + g_start;
    let g_end = k_src[g1_start..].find("};").expect("iq1s_grid end") + g1_start + 2;
    format!(
        "{}\n{}\n#define CUDA_KV_F16 1\ntypedef unsigned short kv_f16;\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n#if __CUDA_ARCH__ >= 800\n{}\n{}\n{}\n#endif\n",
        &k_src[g_start..g_end],
        W4_PREFILL_FAST_CU,
        include_str!("../attention_gqa_mma_core.cu"),
        include_str!("qwen4exp_prefill_attn.cu"),
        include_str!("qwen4exp_prefill_gdn.cu"),
        include_str!("qwen4exp_ud_prefill.cu"),
        include_str!("qwen4exp_iq1_codes.cu"),
        include_str!("qwen4exp_int8_moe.cu"),
        include_str!("qwen4exp_q8_prefill.cu"),
        include_str!("qwen4exp_q8_tile.cu"),
        &mma[mma_start..mma_end],
        few,
        few_moe
    )
}

/// Loads the int8 tensor-core prompt projections (mmq.cu) other architectures use under
/// `int8-fast`. Activations take two s8 planes (about 15 bits): as fast here as one plane, and
/// 250 times closer to the f32 kernels.
fn load_int8_prefill(
    cuda: &Arc<CudaContext>,
    major: i32,
    minor: i32,
    cache_dir: Option<&Path>,
    stream: &Arc<CudaStream>,
    functions: &mut HashMap<&'static str, CudaFunction>,
    max_inputs: usize,
) -> Result<MmqWork> {
    let source = format!(
        "#define CUDA_PACKED_DECODE 1\n#define CUDA_NATIVE_HALF 1\n{}\n{}",
        include_str!("../kernels.cu"),
        crate::cuda::shared::mmq_projection_source()
    );
    let ptx = crate::cuda::cache::compile(
        cache_dir,
        &source,
        crate::cuda::CompileOptions {
            fmad: Some(false),
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            ..Default::default()
        },
    )?;
    let module = cuda.load_module(ptx).map_err(failure)?;
    MmqWork::new_pair(cuda, &module, stream, functions, max_inputs)
}

/// Whether the int8 tensor-core projection beats the f32 kernels (measured on an RTX 5090):
/// it needs enough work to pay for quantizing the activations. Decode and MTP batches have too
/// few tokens, so they never take it.
fn int8_prefill_is_faster(kind: i32, rows: i32, width: i32, tokens: i32) -> bool {
    const MIN_TOKENS: i32 = 16;
    let min_products: i64 = match kind {
        12 | 13 => 1 << 24,
        8 => 1 << 26,
        _ => return false,
    };
    tokens >= MIN_TOKENS
        && width % 256 == 0
        && i64::from(rows) * i64::from(width) * i64::from(tokens) >= min_products
}

/// The offloaded layers with separate gate, up and down experts.
fn split_caches(layers: &[DevLayer]) -> Vec<super::expert_prefetch::Layer<'_>> {
    layers
        .iter()
        .enumerate()
        .filter_map(|(il, layer)| match &layer.ffn {
            DevFfn::Moe { store: DevExpertStore::Offloaded { cache, fused: false }, .. }
                if cache.tensors.len() == 3 =>
            {
                Some((il, cache))
            }
            _ => None,
        })
        .collect()
}

/// Which experts of a prompt chunk one round of grouped kernels computes, and how.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MoePass {
    F32All,
    Int8All,
    /// Experts in the VRAM cache, or copied ahead (`expert_prefetch`).
    Int8Resident,
    /// Experts read over PCIe, where the f32 kernels win by reading each weight once.
    F32Host,
}

/// Fewest prompt tokens for which the int8 expert kernels beat the f32 ones in every format
/// (measured on an RTX 5090): with fewer, too few tokens share an expert to pay for unpacking
/// its weights.
const INT8_MOE_MIN_TOKENS: usize = 128;
/// Tokens in a chunk from which copying experts ahead (`expert_prefetch`) pays off: with fewer,
/// many of the copied experts would not be used.
const PREFETCH_MIN_TOKENS: usize = 512;
/// Most expert bytes copied ahead per layer. More does not fit in the time the GPU spends on
/// the rest of a 2,048-token chunk, and delays the layers after it (measured on an RTX 5090
/// that reads host memory at 33-35 GB/s).
const PREFETCH_MAX_BYTES: u64 = 384 << 20;

/// Whether `q4e_int8_moe_*` read experts of this format.
fn int8_moe_kind(kind: i32) -> bool {
    matches!(kind, 8 | 12 | 16 | 17 | 19 | 21 | 23 | 29)
}

/// Dynamic shared memory of `q4e_attend_dense` and `q4e_attend_pooled`, in bytes.
const PREFILL_ATTN_SHARED: u32 = 48 * 1024;

/// Tokens of one block of the tensor-core prompt attention.
const PREFILL_ATTN_TOKENS: u32 = 8;

/// Fewest tokens for which the prompt versions of the attention and recurrent kernels
/// run. Drafted tokens are verified in smaller batches, which keep the decode kernels.
const PREFILL_KERNEL_MIN_TOKENS: usize = 32;

/// Rows and tokens of one block of `q4e_q8_0_tiled` (`TILE` in the kernel).
const Q8_TILE: u32 = 64;

/// Whether `q4e_q8_0_tiled` beats `q4e_q8_0_c8_4r`. Its blocks are large, so it needs about 128
/// of them to keep the GPU busy; with fewer it is up to 30 times slower (measured on an RTX 5090).
fn q8_tiled_is_faster(rows: i32, tokens: i32) -> bool {
    const MIN_TILES: i64 = 128;
    let tile = i64::from(Q8_TILE);
    i64::from(tokens) >= tile && i64::from(rows) * i64::from(tokens) >= MIN_TILES * tile * tile
}

/// Most tokens the `q4e_few_*` kernels take, and the `i32`s `q4e_few_pack` writes per 256
/// values (`FEW_TOKENS` and `4 * FEW_UNIT_INT4` in qwen4exp_few.cu).
const FEW_TOKENS: i32 = 4;
const FEW_UNIT_INTS: usize = 560;

/// Whether a projection of `tokens` inputs runs on the `q4e_few_*` tensor-core kernels. Every
/// token count up to `FEW_TOKENS` gets the same answer, so that a token decoded alone and the
/// same token verified with drafts go through the same arithmetic. On matrices below 2 million
/// weights, packing the activations costs more than the kernels save (measured on an RTX 5090).
fn few_takes(kind: i32, rows: i32, width: i32, tokens: i32) -> bool {
    const MIN_WEIGHTS: i64 = 1 << 21;
    tokens <= FEW_TOKENS
        && matches!(kind, 8 | 12 | 13)
        && width % 256 == 0
        && i64::from(rows) * i64::from(width) >= MIN_WEIGHTS
}

/// `gpu_share` of `q4e_few_moe_group` beside the CPU doorbell: half of the experts outside VRAM,
/// rounded up, as the GPU keeps what it reads and the odd one is better off there.
const BELL_GPU_SHARE: i32 = 128 | 255 << 16;

/// Input widths of the gate and up, and of the down experts `q4e_few_moe_*` take.
const FEW_MOE_WIDTH: i32 = 2048;
const FEW_MOE_DOWN_WIDTH: i32 = 512;

/// Buffers of the expert kernels for 1 to 4 tokens (qwen4exp_few_moe.cu), for up to
/// `FEW_TOKENS * n_expert_used` distinct experts.
struct FewMoe {
    /// `GROUP_INTS` per expert, then one flag per selection.
    groups: CudaSlice<i32>,
    /// `[expert][token][FEW_MOE_DOWN_WIDTH]`
    acts: CudaSlice<f32>,
    packed_acts: CudaSlice<i32>,
    /// `FewCache`, scores and hit counts of every layer, for layers the kernels manage.
    cache: CudaSlice<u64>,
    scores: CudaSlice<f32>,
    stats: CudaSlice<u32>,
}

impl FewMoe {
    const GROUP_INTS: usize = 8;

    fn new(
        stream: &Arc<CudaStream>,
        n_expert_used: usize,
        layers: usize,
        n_expert: usize,
    ) -> Result<Self> {
        let experts = FEW_TOKENS as usize * n_expert_used;
        let width = FEW_MOE_DOWN_WIDTH as usize;
        Ok(Self {
            groups: stream.alloc_zeros(experts * (Self::GROUP_INTS + 1)).map_err(failure)?,
            acts: stream
                .alloc_zeros(experts * FEW_TOKENS as usize * width)
                .map_err(failure)?,
            packed_acts: stream
                .alloc_zeros(experts * width / 256 * FEW_UNIT_INTS)
                .map_err(failure)?,
            cache: stream.alloc_zeros(layers * GPU_CACHE_WORDS).map_err(failure)?,
            scores: stream.alloc_zeros(layers * n_expert).map_err(failure)?,
            stats: stream.alloc_zeros(layers * 2).map_err(failure)?,
        })
    }
}

/// Whether `q4e_few_moe_*` take experts of these (kind, width, rows) of gate, up and down.
fn few_moe_takes([gate, up, down]: [(i32, i32, i32); 3]) -> bool {
    int8_moe_kind(gate.0)
        && int8_moe_kind(down.0)
        && gate == up
        && (gate.1, down.1) == (FEW_MOE_WIDTH, FEW_MOE_DOWN_WIDTH)
        && (gate.2, down.2) == (down.1, gate.1)
}

/// `pairs` of `q4e_few_pack` for experts of this format: IQ4_XS keeps values 16 apart together,
/// the other formats 8 neighbours.
fn few_moe_pairs(kind: i32) -> i32 {
    i32::from(kind != 23)
}

fn few_moe_kernel(kind: i32, gate_up: bool) -> &'static str {
    match (kind, gate_up) {
        (8, true) => "q4e_few_moe_gate_up_8",
        (8, false) => "q4e_few_moe_down_8",
        (12, true) => "q4e_few_moe_gate_up_12",
        (12, false) => "q4e_few_moe_down_12",
        (16, true) => "q4e_few_moe_gate_up_16",
        (16, false) => "q4e_few_moe_down_16",
        (17, true) => "q4e_few_moe_gate_up_17",
        (17, false) => "q4e_few_moe_down_17",
        (19, true) => "q4e_few_moe_gate_up_19",
        (19, false) => "q4e_few_moe_down_19",
        (21, true) => "q4e_few_moe_gate_up_21",
        (21, false) => "q4e_few_moe_down_21",
        (23, true) => "q4e_few_moe_gate_up_23",
        (23, false) => "q4e_few_moe_down_23",
        (_, true) => "q4e_few_moe_gate_up_29",
        (_, false) => "q4e_few_moe_down_29",
    }
}

/// Writes `n` inputs of `width` values the way `few_project!` reads them.
macro_rules! few_pack {
    ($self:ident, $x:expr, $width:expr, $n:expr) => {
        few_pack!($self, $x, $width, $n, 0i32)
    };
    // `$pairs`: the order the experts are read in (`few_moe_pairs`).
    ($self:ident, $x:expr, $width:expr, $n:expr, $pairs:expr) => {{
        let (width, n, pairs): (i32, i32, i32) = ($width, $n, $pairs);
        let packed = $self.few_packed.as_mut().expect("few_packed");
        w4_launch!($self, "q4e_few_pack", (width as u32 / 256, 1, 1); 128, $x, packed, &width, &n, &pairs, &0u64);
    }};
}

/// `y[n][rows]` of the inputs last written by `few_pack!`, for the first `rows` rows of `t`.
macro_rules! few_project {
    ($self:ident, $t:expr, $y:expr, $n:expr, $rows:expr) => {{
        let t: &DeviceTensor = $t;
        let (n, rows): (i32, i32) = ($n, $rows);
        // Narrow matrices have too few units of 256 values to share among 4 warps.
        let rows_split = i32::from(t.width < 8 * 256);
        let block_rows = if rows_split == 1 { 64 } else { 16 };
        let kernel = match t.kind {
            8 => "q4e_few_q8_0",
            12 => "q4e_few_q4k",
            _ => "q4e_few_q5k",
        };
        w4_launch!(
            $self,
            kernel,
            ((rows as u32).div_ceil(block_rows), 1, 1); 128,
            &t.bytes,
            $self.few_packed.as_ref().expect("few_packed"),
            $y,
            &t.width,
            &rows,
            &n,
            &rows_split
        );
    }};
}

macro_rules! q4e_project {
    ($self:ident, $t:expr, $x:expr, $y:expr, $n:expr) => {{
        let t: &DeviceTensor = $t;
        let n_i32: i32 = $n;
        if few_takes(t.kind, t.rows, t.width, n_i32) && $self.few_packed.is_some() {
            few_pack!($self, $x, t.width, n_i32);
            few_project!($self, t, $y, n_i32, t.rows);
        } else {
            q4e_project_many!($self, t, $x, $y, n_i32);
        }
    }};
}

/// [`w4_project!`], or the `q4e_few_*` kernels where `few_takes` says so.
macro_rules! q4e_project_few {
    ($self:ident, $t:expr, $x:expr, $y:expr, $n:expr) => {{
        let t: &DeviceTensor = $t;
        let n_i32: i32 = $n;
        if few_takes(t.kind, t.rows, t.width, n_i32) && $self.few_packed.is_some() {
            few_pack!($self, $x, t.width, n_i32);
            few_project!($self, t, $y, n_i32, t.rows);
        } else {
            w4_project!($self, t, $x, $y, n_i32);
        }
    }};
}

/// [`q4e_project!`] for the matrices and token counts `few_takes` leaves out.
macro_rules! q4e_project_many {
    ($self:ident, $t:expr, $x:expr, $y:expr, $n:expr) => {{
        let t: &DeviceTensor = $t;
        let n_i32: i32 = $n;
        let q8_0 = n_i32 >= 8 && t.kind == 8 && t.width % 32 == 0 && t.rows >= 64;
        let int8 = $self.int8_prefill.as_mut().filter(|work| {
            int8_prefill_is_faster(t.kind, t.rows, t.width, n_i32)
                && work.holds(t.width, n_i32 as usize)
        });
        if let Some(work) = int8 {
            work.project(
                &$self.stream,
                &$self.functions,
                &t.bytes,
                t.kind,
                t.width,
                t.rows,
                $x,
                $y,
                n_i32,
            )?;
        } else if q8_0 && q8_tiled_is_faster(t.rows, n_i32) {
            w4_launch!(
                $self,
                "q4e_q8_0_tiled",
                ((n_i32 as u32).div_ceil(Q8_TILE), (t.rows as u32).div_ceil(Q8_TILE), 1); 256,
                &t.bytes,
                $x,
                $y,
                &t.width,
                &t.rows,
                &n_i32
            );
        } else if q8_0 {
            w4_launch!(
                $self,
                "q4e_q8_0_c8_4r",
                ((t.rows as u32).div_ceil(4), (n_i32 as u32).div_ceil(8), 1); 256,
                &t.bytes,
                $x,
                $y,
                &t.width,
                &t.rows,
                &n_i32
            );
        } else if n_i32 >= 8
            && matches!(t.kind, 12 | 13)
            && t.width % 256 == 0
            && t.rows >= 128
            && $self.q4e_qk_prefill
        {
            // Bit-exact with the `prefill_matmul_8` launch in `w4_project!`.
            let kernel = if t.kind == 12 { "q4e_q4k_c16" } else { "q4e_q5k_c16" };
            w4_launch!(
                $self,
                kernel,
                ((t.rows as u32).div_ceil(4), (n_i32 as u32).div_ceil(16), 1); 256,
                &t.bytes,
                $x,
                $y,
                &t.width,
                &t.rows,
                &n_i32
            );
        } else {
            w4_project!($self, t, $x, $y, n_i32);
        }
    }};
}

enum DevHcDown {
    Merged(DeviceTensor),
    Split {
        down: DeviceTensor,
        inject: DeviceTensor,
    },
}

struct DevHcMixer {
    norm: CudaSlice<f32>,
    down: DevHcDown,
    up: DeviceTensor,
}

struct DevHcHead {
    norm: CudaSlice<f32>,
    down: DeviceTensor,
    up: DeviceTensor,
}

struct DevPleLayer {
    key: DeviceTensor,
    value: DeviceTensor,
    norm_key: CudaSlice<f32>,
    norm_query: CudaSlice<f32>,
    norm_conv: CudaSlice<f32>,
    conv1d: CudaSlice<f32>,
}

struct DevQsaAttn {
    wq_full: DeviceTensor,
    wk: DeviceTensor,
    wv: DeviceTensor,
    wo: DeviceTensor,
    q_norm: DeviceTensor,
    k_norm: DeviceTensor,
    idx_q_proj: DeviceTensor,
    idx_k_proj: DeviceTensor,
    idx_q_norm: DeviceTensor,
    idx_k_norm: DeviceTensor,
    qsa_idx: usize,
}

enum DevGdnQkvz {
    Merged(DeviceTensor),
    Split { qkv: DeviceTensor, z: DeviceTensor },
}

enum DevGdnBetaAlpha {
    Merged(DeviceTensor),
    Split {
        beta: DeviceTensor,
        alpha: DeviceTensor,
    },
}

struct DevGdn {
    qkvz: DevGdnQkvz,
    beta_alpha: DevGdnBetaAlpha,
    conv1d: CudaSlice<f32>,
    dt_bias: CudaSlice<f32>,
    ssm_a: CudaSlice<f32>,
    ssm_norm: DeviceTensor,
    ssm_out: DeviceTensor,
    gdn_idx: usize,
}

enum DevMixer {
    Qsa(DevQsaAttn),
    Gdn(DevGdn),
}

enum DevMoeExperts {
    FusedGateUp(DeviceTensor),
    Split {
        gate: DeviceTensor,
        up: DeviceTensor,
    },
}

struct DevSharedExpert {
    gate_inp: DeviceTensor,
    gate: DeviceTensor,
    up: DeviceTensor,
    down: DeviceTensor,
}

enum DevFfn {
    Dense {
        gate: DeviceTensor,
        up: DeviceTensor,
        down: DeviceTensor,
    },
    Moe {
        router: DeviceTensor,
        store: DevExpertStore,
        shared: Option<DevSharedExpert>,
    },
}

/// Where a MoE layer's routed experts live.
enum DevExpertStore {
    /// All experts resident in VRAM.
    Device {
        experts: DevMoeExperts,
        down_exps: DeviceTensor,
    },
    /// Experts in mapped host memory with a VRAM cache of the hottest ones
    /// (`tensors` = `[gate_up, down]` when `fused`, else `[gate, up, down]`).
    Offloaded {
        cache: super::expert_cache::ExpertLayerCache,
        fused: bool,
    },
}

struct DevLayer {
    ple: Option<DevPleLayer>,
    hc_attn: DevHcMixer,
    mixer: DevMixer,
    hc_ffn: DevHcMixer,
    ffn: DevFfn,
}

/// `nextn` MTP weights (`DevLayer` lives at `layers[params.layers]`).
struct DevMtp {
    eh_proj: DeviceTensor,
    enorm: CudaSlice<f32>,
    hnorm: CudaSlice<f32>,
    head: DevHcHead,
}

enum DevEmbedding {
    Gpu(DeviceTensor),
    HostMapped {
        _host: MappedHostBuffer<u8>,
        dptr: u64,
        kind: i32,
    },
}

impl DevEmbedding {
    fn load_host_mapped(tensor: Tensor, ctx: &Arc<CudaContext>) -> Result<Self> {
        match tensor.storage {
            Storage::DeferredPacked {
                file,
                offset,
                length,
                kind,
                name,
                ..
            } => {
                use std::os::unix::fs::FileExt;
                let mut host = MappedHostBuffer::<u8>::alloc_uninit(ctx, length)?;
                let f = file
                    .lock()
                    .map_err(|_| failure("poisoned GGUF stream file lock"))?;
                f.read_exact_at(&mut host.as_mut_slice()[..length], offset)
                    .map_err(|e| invalid(format!("reading {name}: {e}")))?;
                let dptr = host.device_ptr();
                Ok(Self::HostMapped {
                    _host: host,
                    dptr,
                    kind: kind as i32,
                })
            }
            Storage::Packed { kind, bytes } => {
                let mut host = MappedHostBuffer::<u8>::alloc_uninit(ctx, bytes.len())?;
                host.as_mut_slice().copy_from_slice(&bytes);
                let dptr = host.device_ptr();
                Ok(Self::HostMapped {
                    _host: host,
                    dptr,
                    kind: kind as i32,
                })
            }
            Storage::F32(values) => {
                let byte_len = values.len() * 4;
                let mut host = MappedHostBuffer::<u8>::alloc_uninit(ctx, byte_len.max(4))?;
                let raw = unsafe {
                    std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), byte_len)
                };
                host.as_mut_slice()[..byte_len].copy_from_slice(raw);
                let dptr = host.device_ptr();
                Ok(Self::HostMapped {
                    _host: host,
                    dptr,
                    kind: 0,
                })
            }
        }
    }

    fn as_gpu(&self) -> Option<&DeviceTensor> {
        match self {
            Self::Gpu(t) => Some(t),
            Self::HostMapped { .. } => None,
        }
    }
}

/// MTP scratch: draft inputs, the swap residual, verify ids, conv-history
/// snapshots, and the GDN read-only verify stash (`ro_qkv`, `ro_decay`, `ro_beta`).
struct MtpWork {
    h_in: CudaSlice<f32>,
    e_norm: CudaSlice<f32>,
    h_norm: CudaSlice<f32>,
    eh_in: CudaSlice<f32>,
    res_alt: CudaSlice<f32>,
    verify_ids: CudaSlice<i32>,
    verify_logits: CudaSlice<f32>,
    snap_recurrent: CudaSlice<f32>,
    ro_qkv: CudaSlice<f32>,
    ro_decay: CudaSlice<f32>,
    ro_beta: CudaSlice<f32>,
    proposed: u64,
    accepted: u64,
    batches: u64,
    /// The part of `proposed` / `accepted` that came from lookup.
    lookup_proposed: u64,
    lookup_accepted: u64,
    /// `PALITO_MTP_PROFILE=1`: synced wall time (ns) of draft, verify, re-eval.
    profile: Option<[u64; 3]>,
}

/// Tokens whose routed experts go through one launch per expert matrix (MTP verify,
/// short chunks); each selection is computed exactly as alone.
const MOE_GROUP: usize = 4;
/// Row widths the grouped Q8_0 prefill kernels (`q4e_grouped_q8_0_*`) are built for.
const Q8_GROUPED_WIDTHS: [i32; 3] = [512, 1024, 2048];
/// Most prompt tokens per chunk with offloaded experts. Each chunk reads the experts it
/// needs over PCIe once, so larger chunks read less.
const OFFLOAD_CHUNK_MAX: usize = 2048;
/// The same when some experts stay on the SSD. Larger chunks touch almost every expert of a
/// layer, and the rare ones push those the answer needs out of RAM.
const TIERED_CHUNK_MAX: usize = 1024;
/// The same with every expert in VRAM: the int8 kernels gain nothing from larger chunks.
const RESIDENT_CHUNK_MAX: usize = 512;
/// Chunk that every offload budget starts from, before `offload_chunk` grows it.
const OFFLOAD_CHUNK_MIN: usize = 32;
/// The buffers of a larger chunk take VRAM from the expert cache: at most 1 / this of it.
const OFFLOAD_CHUNK_CACHE_SHARE: u64 = 10;

/// Most tokens the attention half of a layer takes at a time within a chunk. Only the experts
/// gain from larger chunks, and the attention buffers are the larger part of the VRAM per token.
const ATTN_WINDOW: usize = 256;

/// Tokens the n-gram layer and the MTP block take at a time within a chunk. Both run once per
/// chunk and read no experts, so a small step costs little time, and their buffers, half of
/// all per-token VRAM, stay small.
const SIDE_CHUNK: usize = 64;

/// Largest chunk (`base` doubled, up to `max`) whose buffers take at most
/// 1/`OFFLOAD_CHUNK_CACHE_SHARE` of the `cache_bytes` left for experts with `base`.
/// `work_bytes` gives the buffer size of a chunk.
fn offload_chunk(
    base: usize,
    max: usize,
    cache_bytes: u64,
    work_bytes: impl Fn(usize) -> u64,
) -> usize {
    let allowed = work_bytes(base) + cache_bytes / OFFLOAD_CHUNK_CACHE_SHARE;
    std::iter::successors(Some(base), |&c| (c < max).then(|| (c * 2).min(max)))
        .take_while(|&c| c == base || work_bytes(c) <= allowed)
        .last()
        .unwrap_or(base)
}

/// Rows per CTA of `q4e_grouped_ud_gate_up*` / `q4e_grouped_ud_down*` (8 warps times
/// `Q4E_UD_GU_ROWS` / `Q4E_UD_DN_ROWS` in qwen4exp_ud_prefill.cu).
const UD_GU_ROWS_PER_CTA: u32 = 16;
const UD_DN_ROWS_PER_CTA: u32 = 32;
/// Rows per CTA of `q4e_int8_moe_gate_up` / `q4e_int8_moe_down` (`Q4E_I8_ROWS`, which gate and
/// up share).
const INT8_MOE_GU_ROWS_PER_CTA: u32 = 64;
const INT8_MOE_DN_ROWS_PER_CTA: u32 = 128;

/// Power-of-two ring capacity (in token positions) for unpooled QSA raw indexer keys
/// (`>= capacity + kpool (64)` so an in-progress pool is never overwritten before pooling).
const IDX_RAW_RING: usize = 256;
/// The same for `ATTN_WINDOW`. Only chunks that need it get it: it costs 0.5% of decode speed.
const IDX_RAW_RING_LARGE: usize = 1024;
const _: () = assert!(
    IDX_RAW_RING_LARGE >= ATTN_WINDOW + 64 && IDX_RAW_RING_LARGE.is_power_of_two()
);

/// MTP draft tokens per verification batch without `--draft-tokens`
/// (Atomic `MtpWindow` selects per-step width `T` in `1..=4`, i.e. up to 3 drafts).
const MTP_DRAFT_MAX: usize = 3;

/// Truncated MTP draft LM-head vocabulary size (`engine/src/poly/qwen4.hpp:189` `guess_vocab`).
const MTP_DRAFT_VOCAB: usize = 131_072;

/// A drafting strategy the policy measures against plain decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DraftArm {
    /// The MTP block.
    Mtp,
    /// Lookup in the sequence; plain decoding when nothing matches.
    Lookup,
    /// Lookup when the sequence has a match, else the MTP block.
    MtpLookup,
}

impl DraftArm {
    fn uses_mtp(self) -> bool {
        matches!(self, Self::Mtp | Self::MtpLookup)
    }

    fn uses_lookup(self) -> bool {
        matches!(self, Self::Lookup | Self::MtpLookup)
    }

    fn name(self) -> &'static str {
        match self {
            Self::Mtp => "mtp",
            Self::Lookup => "lookup",
            Self::MtpLookup => "mtp+lookup",
        }
    }
}

/// UD-IQ1_S expert kinds handled by `q4e_grouped_ud_*`: IQ2_XXS 16, IQ2_XS 17, IQ1_S 19,
/// IQ1_M 29.
fn is_ud_expert_kind(t: &Tensor) -> bool {
    matches!(packed_kind(t), Some(16 | 17 | 19 | 29))
}

/// GGUF format of a quantized tensor.
fn packed_kind(t: &Tensor) -> Option<i32> {
    match &t.storage {
        Storage::Packed { kind, .. } | Storage::DeferredPacked { kind, .. } => Some(*kind as i32),
        Storage::F32(_) => None,
    }
}

/// The arms `mode` asks for, given whether the model has an MTP block and whether
/// experts are offloaded (when offloaded, 3-token lookup batches cost extra VRAM
/// snapshot rows and unjoined `mtp_absorb` passes, so `Auto` uses pure `Mtp`).
fn draft_arms(mode: crate::cuda::DraftMode, has_mtp: bool, offload_experts: bool) -> Vec<DraftArm> {
    use crate::cuda::DraftMode;
    match (mode, has_mtp) {
        (DraftMode::None, _) | (DraftMode::Mtp, false) => vec![],
        (DraftMode::Mtp, true) => vec![DraftArm::Mtp],
        (DraftMode::Lookup, _) | (DraftMode::MtpLookup | DraftMode::Auto, false) => {
            vec![DraftArm::Lookup]
        }
        (DraftMode::Auto, true) if offload_experts => vec![DraftArm::Mtp],
        // Lookup only drafts on a 3-token repeat, so with the MTP block in VRAM it never
        // measured slower than the block alone; measuring both arms only cost probes.
        (DraftMode::MtpLookup | DraftMode::Auto, true) => vec![DraftArm::MtpLookup],
    }
}

struct SlotCache {
    allocated: bool,
    keys: Vec<KvBuffer>,
    values: Vec<KvBuffer>,
    idx_k_raw: Vec<CudaSlice<f32>>,
    idx_k_pooled: Vec<CudaSlice<f32>>,
    recurrent_state: CudaSlice<f32>,
    tok_history: Vec<i32>,
    logits: Vec<f32>,
    sampled_token: Option<i32>,
    state: State,
    /// Trunk residuals (`(mtp_unabsorbed.len() + 1) * hc_dim`) waiting to feed the MTP block.
    mtp_pending_h: Option<CudaSlice<f32>>,
    mtp_pending_pos: Option<usize>,
    /// Next position in the MTP block's KV cache that has not yet been written or zeroed.
    mtp_kv_pos: usize,
    /// Verified tokens before `mtp_pending_pos` whose trunk residuals are in `mtp_pending_h`
    /// but have not yet been absorbed into the MTP KV cache.
    mtp_unabsorbed: Vec<i32>,
    /// Single token deferred from `evaluate_for_sampling(&[tok], pos)` to be folded as
    /// `batch[0]` of the next speculative verification batch.
    deferred_token: Option<i32>,
    /// Drafting on or off, from measured tokens per second (`PALITO_MTP_ADAPTIVE=0`: always on).
    draft_policy: super::draft_policy::DraftPolicy,
    /// Per-step confidence-adaptive MTP width controller (`1..=4`).
    mtp_window: super::draft_policy::MtpWindow,
    mtp_last_end: Option<std::time::Instant>,
    /// True once at least one token has been sampled since the last `reset()`,
    /// distinguishing 1-token prefill tails from 1-token decode steps in traces.
    in_decode: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TraceBatchKind {
    Prefill,
    Decode,
    Verify,
    MtpDraft,
}

impl TraceBatchKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Verify => "verify",
            Self::MtpDraft => "mtp_draft",
        }
    }
}

/// Optional per-batch MoE routing trace enabled by `PALITO_EXPERT_TRACE=<file>`.
/// Not allocated when the env var is unset, so disabled runs pay zero overhead.
struct ExpertTrace {
    writer: std::io::BufWriter<std::fs::File>,
    /// Maps decoder layer index `il` (`0..layers.len()`) to its index among MoE layers.
    moe_layer_idx: Vec<Option<usize>>,
    n_trunk_moe: usize,
    n_moe_layers: usize,
    k_used: usize,
    dev_buf: CudaSlice<i32>,
    host_buf: Vec<i32>,
}

impl ExpertTrace {
    fn open(
        path: &Path,
        layers: &[DevLayer],
        n_trunk_layers: usize,
        capacity: usize,
        k_used: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<Option<Self>> {
        let mut moe_layer_idx = Vec::with_capacity(layers.len());
        let mut n_moe_layers = 0usize;
        let mut n_trunk_moe = 0usize;
        for (il, layer) in layers.iter().enumerate() {
            if matches!(layer.ffn, DevFfn::Moe { .. }) {
                moe_layer_idx.push(Some(n_moe_layers));
                n_moe_layers += 1;
                if il < n_trunk_layers {
                    n_trunk_moe += 1;
                }
            } else {
                moe_layer_idx.push(None);
            }
        }
        if n_moe_layers == 0 || k_used == 0 {
            return Ok(None);
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
            .map_err(|e| Error::Invalid(format!("opening PALITO_EXPERT_TRACE {}: {e}", path.display())))?;
        let max_elems = (n_trunk_moe.max(1) * capacity * k_used).max(k_used);
        let dev_buf = stream.alloc_zeros::<i32>(max_elems).map_err(failure)?;
        Ok(Some(Self {
            writer: std::io::BufWriter::new(file),
            moe_layer_idx,
            n_trunk_moe,
            n_moe_layers,
            k_used,
            dev_buf,
            host_buf: vec![0i32; max_elems],
        }))
    }

    fn flush_trunk_batch(
        &mut self,
        stream: &Arc<CudaStream>,
        pos: u32,
        kind: TraceBatchKind,
        tokens: usize,
        committed: usize,
        verify_meta: Option<(usize, usize)>,
    ) -> Result<()> {
        use std::io::Write as _;
        let stride = tokens * self.k_used;
        let total = self.n_trunk_moe * stride;
        if total > 0 {
            stream
                .memcpy_dtoh(&self.dev_buf.slice(0..total), &mut self.host_buf[..total])
                .map_err(failure)?;
        }
        let speculative = kind == TraceBatchKind::Verify;
        let w = &mut self.writer;
        if let Some((accepted, drafts)) = verify_meta {
            write!(
                w,
                "{{\"pos\":{pos},\"kind\":\"{}\",\"tokens\":{tokens},\"committed\":{committed},\"accepted\":{accepted},\"drafts\":{drafts},\"speculative\":{speculative},\"layers\":[",
                kind.as_str(),
            )
            .map_err(|e| failure(format!("writing expert trace: {e}")))?;
        } else {
            write!(
                w,
                "{{\"pos\":{pos},\"kind\":\"{}\",\"tokens\":{tokens},\"committed\":{committed},\"speculative\":{speculative},\"layers\":[",
                kind.as_str(),
            )
            .map_err(|e| failure(format!("writing expert trace: {e}")))?;
        }
        for m in 0..self.n_moe_layers {
            if m > 0 {
                w.write_all(b",").map_err(|e| failure(format!("writing expert trace: {e}")))?;
            }
            w.write_all(b"[").map_err(|e| failure(format!("writing expert trace: {e}")))?;
            if m < self.n_trunk_moe {
                let row = &self.host_buf[m * stride..(m + 1) * stride];
                for (i, &id) in row.iter().enumerate() {
                    if i > 0 {
                        w.write_all(b",").map_err(|e| failure(format!("writing expert trace: {e}")))?;
                    }
                    write!(w, "{id}").map_err(|e| failure(format!("writing expert trace: {e}")))?;
                }
            }
            w.write_all(b"]").map_err(|e| failure(format!("writing expert trace: {e}")))?;
        }
        w.write_all(b"]}\n").map_err(|e| failure(format!("writing expert trace: {e}")))?;
        Ok(())
    }

    fn flush_mtp_draft(&mut self, stream: &Arc<CudaStream>, pos: u32, mtp_moe_idx: usize) -> Result<()> {
        use std::io::Write as _;
        let k = self.k_used;
        stream
            .memcpy_dtoh(&self.dev_buf.slice(0..k), &mut self.host_buf[..k])
            .map_err(failure)?;
        let w = &mut self.writer;
        write!(
            w,
            "{{\"pos\":{pos},\"kind\":\"{}\",\"tokens\":1,\"committed\":0,\"speculative\":true,\"layers\":[",
            TraceBatchKind::MtpDraft.as_str(),
        )
        .map_err(|e| failure(format!("writing expert trace: {e}")))?;
        for m in 0..self.n_moe_layers {
            if m > 0 {
                w.write_all(b",").map_err(|e| failure(format!("writing expert trace: {e}")))?;
            }
            w.write_all(b"[").map_err(|e| failure(format!("writing expert trace: {e}")))?;
            if m == mtp_moe_idx {
                for (i, &id) in self.host_buf[..k].iter().enumerate() {
                    if i > 0 {
                        w.write_all(b",").map_err(|e| failure(format!("writing expert trace: {e}")))?;
                    }
                    write!(w, "{id}").map_err(|e| failure(format!("writing expert trace: {e}")))?;
                }
            }
            w.write_all(b"]").map_err(|e| failure(format!("writing expert trace: {e}")))?;
        }
        w.write_all(b"]}\n").map_err(|e| failure(format!("writing expert trace: {e}")))?;
        Ok(())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        use std::io::Write as _;
        self.writer.flush()
    }
}

struct Work {
    tokens: CudaSlice<i32>,
    zero_ids: CudaSlice<i32>,
    emb: CudaSlice<f32>,
    res_hc: CudaSlice<f32>,
    hc_xn: CudaSlice<f32>,
    hc_lo_inj: CudaSlice<f32>,
    hc_lo: CudaSlice<f32>,
    hc_inject: CudaSlice<f32>,
    hc_gate: CudaSlice<f32>,
    mixed: CudaSlice<f32>,
    block_out: CudaSlice<f32>,
    ple_emb: CudaSlice<f32>,
    ple_key: CudaSlice<f32>,
    ple_val: CudaSlice<f32>,
    ple_key_n: CudaSlice<f32>,
    ple_query_n: CudaSlice<f32>,
    ple_gated: CudaSlice<f32>,
    ple_norm_c: CudaSlice<f32>,
    gdn_qkvz: CudaSlice<f32>,
    gdn_qkv: CudaSlice<f32>,
    gdn_z: CudaSlice<f32>,
    gdn_ba: CudaSlice<f32>,
    gdn_alpha: CudaSlice<f32>,
    gdn_decay: CudaSlice<f32>,
    gdn_beta: CudaSlice<f32>,
    gdn_out: CudaSlice<f32>,
    qg_full: CudaSlice<f32>,
    q: CudaSlice<f32>,
    q_gate: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    attn_partials: CudaSlice<f32>,
    idx_k_batch: CudaSlice<f32>,
    idx_q_batch: CudaSlice<f32>,
    pool_scores: CudaSlice<f32>,
    sel_indices: CudaSlice<i32>,
    sel_counts: CudaSlice<i32>,
    ffn_gate: CudaSlice<f32>,
    ffn_up: CudaSlice<f32>,
    router_logits: CudaSlice<f32>,
    selected_ids: CudaSlice<i32>,
    selected_weights: CudaSlice<f32>,
    exp_off: CudaSlice<i32>,
    exp_sel: CudaSlice<i32>,
    moe_gate_up: CudaSlice<f32>,
    moe_acts: CudaSlice<f32>,
    moe_downs: CudaSlice<f32>,
    shexp_gate: CudaSlice<f32>,
    shexp_out: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    argmax_scores: CudaSlice<f32>,
    argmax_ids: CudaSlice<i32>,
    argmax_out: CudaSlice<i32>,
    dummy_f32: CudaSlice<f32>,
}

pub(in crate::cuda) struct Qwen4ExpCuda {
    stream: Arc<CudaStream>,
    functions: HashMap<&'static str, CudaFunction>,
    info: ModelInfo,
    memory: MemoryUsage,
    tokenizer: Result<Tokenizer>,
    eog: Vec<i32>,
    params: Qwen4ExpParams,
    num_qsa_layers: usize,
    num_gdn_layers: usize,
    gdn_hist_elems: usize,
    gdn_state_elems: usize,
    ple_hist_elems: usize,
    hist_rec_elems: usize,
    rec_elems: usize,
    snap_elems: usize,
    use_gdn_ro: bool,
    verify_max: usize,
    kv_format: KvFormat,
    slot_kv_bytes: u64,
    n_pool_max: usize,
    sel_stride: usize,
    matmul: CudaMatmul,
    embedding: DevEmbedding,
    /// Host-resident `Storage::DeferredPacked` 160M-row N-gram PLE table (never uploaded to GPU!).
    ple_table: Option<Arc<Tensor>>,
    /// Rows of `ple_table` for batches of a few tokens, and the buffer that uploads them.
    ngram_reads: Option<super::ngram_reads::NgramReads>,
    ngram_staged: MappedHostBuffer<f32>,
    /// Tokens whose rows layer 1 still has to wait for.
    ngram_pending: usize,
    hc_head: DevHcHead,
    output: Option<DeviceTensor>,
    layers: Vec<DevLayer>,
    slots: Vec<SlotCache>,
    active_slot: usize,
    work: Work,
    ple_host_rows: Vec<usize>,
    ple_host_emb: Vec<f32>,
    pinned_tok: PinnedHostSlice<i32>,
    /// Most tokens per chunk.
    capacity: usize,
    /// Most of them that attention takes at a time: `capacity`, up to `ATTN_WINDOW`.
    attn_window: usize,
    /// `IDX_RAW_RING` or `IDX_RAW_RING_LARGE`.
    idx_raw_ring: usize,
    /// `[layers * n_expert]` routing counts since the last expert-cache rebalance
    /// (when experts are offloaded or `PALITO_DUMP_EXPERT_PROFILE` is set).
    expert_counts: Option<CudaSlice<u32>>,
    pinned_counts: Option<MappedHostBuffer<u32>>,
    pinned_ptrs: Option<MappedHostBuffer<u64>>,
    pinned_zptrs: Option<MappedHostBuffer<u64>>,
    #[allow(dead_code)]
    zero_slot: Option<CudaSlice<u8>>,
    zero_dptr: u64,
    bell_seq: Option<CudaSlice<u32>>,
    bell_force_warps1: bool,
    cpu_bell: Option<super::cpu_bell::CpuBell>,
    expert_tier: Option<super::expert_tier::ExpertTier>,
    tier_seq: Option<CudaSlice<u32>>,
    tier_eff_ptrs: Option<[CudaSlice<u64>; 3]>,
    swap_lease: Option<crate::expert_ram::Lease>,
    /// Copies experts of the next layer to VRAM during large prompt chunks.
    expert_prefetch: Option<super::expert_prefetch::ExpertPrefetch>,
    swap_stream: Arc<CudaStream>,
    /// Runs the shared expert beside the routed ones, between `side_ready` and `side_done`.
    side_stream: Arc<CudaStream>,
    side_ready: CudaEvent,
    side_done: CudaEvent,
    use_side_stream: bool,
    compute_event: CudaEvent,
    counts_event: CudaEvent,
    swap_event: CudaEvent,
    swap_in_flight: bool,
    counts_staged: bool,
    prompt_rebalance_pending: bool,
    dump_profile: Option<std::path::PathBuf>,
    expert_trace: Option<ExpertTrace>,
    /// Int8 tensor-core prompt projections (`int8-fast`, Ampere or newer);
    /// `PALITO_Q4E_INT8_PREFILL=0` keeps the f32 kernels.
    int8_prefill: Option<MmqWork>,
    /// Activations packed for the `q4e_few_*` kernels (`few_pack!`); None without `int8-fast`.
    few_packed: Option<CudaSlice<i32>>,
    few_moe: Option<FewMoe>,
    /// The kernels for a few tokens may decide which experts VRAM holds (`FewCache`).
    gpu_cache: bool,
    /// They do now: the host's view of the cache is out of date until `reclaim_expert_cache`.
    gpu_owns_cache: bool,
    /// Bit-exact Q4_K/Q5_K prefill matmuls (`q4e_q{4,5}k_c16`); `PALITO_Q4E_QK_PREFILL=0`
    /// falls back to `prefill_matmul_8`.
    q4e_qk_prefill: bool,
    /// Grouped UD-IQ1_S MoE prefill (`q4e_grouped_ud_*`, resident and offloaded);
    /// `PALITO_Q4E_UD_GROUPED=0` falls back to the per-chunk path everywhere.
    q4e_ud_grouped: bool,
    profile_counts: Vec<u64>,
    experts_moved: usize,
    rebalances_done: usize,
    rebalanced_this_step: bool,
    routed_tokens_pending: usize,
    /// Tokens behind the counts in `pinned_counts`.
    staged_tokens: usize,
    mtp: Option<DevMtp>,
    /// Verification buffers and statistics, present whenever any arm is.
    mtp_work: Option<MtpWork>,
    /// Drafting strategies in the policy's order; empty: plain decoding only.
    draft_arms: Vec<DraftArm>,
    /// Measure the arms against plain decoding (else always the first arm).
    draft_adaptive: bool,
    mtp_draft_max: usize,
    lookup_draft_max: usize,
}

fn bell_dead_error() -> Error {
    Error::Backend("CPU expert thread exited unexpectedly".into())
}

impl Drop for Qwen4ExpCuda {
    fn drop(&mut self) {
        if let Some(bell) = self.cpu_bell.as_mut() {
            // Abort any pending GPU bell wait before synchronizing streams.
            bell.shutdown();
        }
        if let Some(tier) = self.expert_tier.as_mut() {
            // Abort any spinning `w4_tier_wait` and join the server thread while mapped
            // host buffers and `fallback_buf` are still alive, then drain both streams.
            tier.abort_and_stop();
        }
        if let Some(path) = self.dump_profile.take() {
            if let Some(counts_dev) = self.expert_counts.as_ref()
                && let Ok(counts) = self.stream.clone_dtoh(counts_dev)
            {
                for (acc, c) in self.profile_counts.iter_mut().zip(counts) {
                    *acc += u64::from(c);
                }
            }
            if let Err(e) = super::expert_cache::write_router_profile(
                &path,
                &self.profile_counts,
                self.params.n_expert,
            ) {
                eprintln!("palito: failed writing router profile {}: {e}", path.display());
            }
        }
        if let Some(trace) = self.expert_trace.as_mut()
            && let Err(e) = trace.flush()
        {
            eprintln!("palito: failed flushing expert trace: {e}");
        }
        self.stream.context().record_err(self.swap_stream.synchronize());
        // Its copies read the host experts of `layers`: dropping it waits for them.
        self.expert_prefetch = None;
        self.stream.context().record_err(self.stream.synchronize());
        self.swap_lease = None;
        if let Some(tier) = self.expert_tier.as_mut() {
            tier.release_lease();
        }
    }
}

impl Qwen4ExpCuda {
    pub fn open(path: &Path, config: &Config, options: CudaOptions) -> Result<Self> {
        let want_mtp = options.draft.mode.uses_mtp();
        Self::open_with(path, config, options, want_mtp)
    }

    fn open_with(
        path: &Path,
        config: &Config,
        options: CudaOptions,
        want_mtp: bool,
    ) -> Result<Self> {
        config.validate()?;
        if options.sparse_kv_tokens.is_some() {
            return Err(invalid("--sparse-kv is not supported for qwen4exp"));
        }
        if options.slots == 0 || options.slots > crate::slots::MAX_SLOTS {
            return Err(invalid(format!(
                "slots must be between 1 and {}",
                crate::slots::MAX_SLOTS
            )));
        }
        if !cfg!(target_os = "linux") || config.context_tokens > 65535 {
            return Err(invalid("Wave-4 CUDA requires Linux and context <= 65535"));
        }

        let gguf = Gguf::open_deferred(path)?;
        let mut model = Qwen4Exp::load_with_mtp(gguf, config, false, want_mtp)?;
        let mtp_model = model.mtp.take();

        // Compute GPU weight footprint (explicitly EXCLUDING host `ple_table`!)
        let embedding_bytes = tensor_gpu_bytes(&model.embedding);
        let has_separate_output = model.output.is_some();
        let mut weight_bytes_gpu = embedding_bytes
            + (model.hc_head.norm.len() * 4) as u64
            + tensor_gpu_bytes(&model.hc_head.down)
            + tensor_gpu_bytes(&model.hc_head.up)
            + model.output.as_ref().map_or(0, tensor_gpu_bytes);

        let mut num_qsa_layers = 0usize;
        let mut num_gdn_layers = 0usize;
        let mut expert_bytes_gpu = 0u64;
        let mut moe_layers = 0u64;
        let mut max_tier_slot_bytes = 0usize;
        let n_expert_cfg = model.params.n_expert.max(1);
        // Split MoE layers whose gate/up/down are all UD-IQ1_S i-quant kinds, i.e. the
        // only layers the grouped UD prefill (`q4e_grouped_ud_*`) can run on.
        let mut has_ud_experts = false;
        // Split MoE layers the int8 expert kernels (`q4e_int8_moe_*`) can run on.
        let mut has_int8_experts = false;
        let q4e_ud_grouped = std::env::var("PALITO_Q4E_UD_GROUPED").map_or(true, |v| v != "0");
        if let Some(m) = &mtp_model {
            weight_bytes_gpu += tensor_gpu_bytes(&m.eh_proj)
                + tensor_gpu_bytes(&m.head.down)
                + tensor_gpu_bytes(&m.head.up)
                + ((m.enorm.len() + m.hnorm.len() + m.head.norm.len()) * 4) as u64;
        }
        for l in model.layers.iter().chain(mtp_model.as_ref().map(|m| &m.layer)) {
            for hc_m in [&l.hc_attn, &l.hc_ffn] {
                weight_bytes_gpu += (hc_m.norm.len() * 4) as u64 + tensor_gpu_bytes(&hc_m.up);
                match &hc_m.down {
                    Qwen4HcDown::Merged(t) => weight_bytes_gpu += tensor_gpu_bytes(t),
                    Qwen4HcDown::Split { down, inject } => {
                        weight_bytes_gpu += tensor_gpu_bytes(down) + tensor_gpu_bytes(inject);
                    }
                }
            }
            if let Some(ple) = &l.ple {
                weight_bytes_gpu += tensor_gpu_bytes(&ple.key)
                    + tensor_gpu_bytes(&ple.value)
                    + ((ple.norm_key.len()
                        + ple.norm_query.len()
                        + ple.norm_conv.len()
                        + ple.conv1d.len())
                        * 4) as u64;
            }
            match &l.mixer {
                Qwen4Mixer::Qsa(q) => {
                    num_qsa_layers += 1;
                    weight_bytes_gpu += tensor_gpu_bytes(&q.wq_full)
                        + tensor_gpu_bytes(&q.wk)
                        + tensor_gpu_bytes(&q.wv)
                        + tensor_gpu_bytes(&q.wo)
                        + tensor_gpu_bytes(&q.q_norm)
                        + tensor_gpu_bytes(&q.k_norm)
                        + tensor_gpu_bytes(&q.idx_q_proj)
                        + tensor_gpu_bytes(&q.idx_k_proj)
                        + tensor_gpu_bytes(&q.idx_q_norm)
                        + tensor_gpu_bytes(&q.idx_k_norm);
                }
                Qwen4Mixer::Gdn(g) => {
                    num_gdn_layers += 1;
                    match &g.qkvz {
                        Qwen4GdnQkvz::Merged(t) => weight_bytes_gpu += tensor_gpu_bytes(t),
                        Qwen4GdnQkvz::Split { qkv, z } => {
                            weight_bytes_gpu += tensor_gpu_bytes(qkv) + tensor_gpu_bytes(z);
                        }
                    }
                    match &g.beta_alpha {
                        Qwen4GdnBetaAlpha::Merged(t) => weight_bytes_gpu += tensor_gpu_bytes(t),
                        Qwen4GdnBetaAlpha::Split { beta, alpha } => {
                            weight_bytes_gpu += tensor_gpu_bytes(beta) + tensor_gpu_bytes(alpha);
                        }
                    }
                    weight_bytes_gpu += ((g.conv1d.len() + g.dt_bias.len() + g.ssm_a.len()) * 4)
                        as u64
                        + tensor_gpu_bytes(&g.ssm_norm)
                        + tensor_gpu_bytes(&g.ssm_out);
                }
            }
            match &l.ffn {
                Qwen4Ffn::Dense { gate, up, down } => {
                    weight_bytes_gpu +=
                        tensor_gpu_bytes(gate) + tensor_gpu_bytes(up) + tensor_gpu_bytes(down);
                }
                Qwen4Ffn::Moe {
                    router,
                    experts,
                    down_exps,
                    shared,
                } => {
                    weight_bytes_gpu += tensor_gpu_bytes(router) + tensor_gpu_bytes(down_exps);
                    expert_bytes_gpu += tensor_gpu_bytes(down_exps);
                    moe_layers += 1;
                    let down_eb = (tensor_gpu_bytes(down_exps) as usize) / n_expert_cfg;
                    match experts {
                        Qwen4MoeExperts::FusedGateUp(gu) => {
                            weight_bytes_gpu += tensor_gpu_bytes(gu);
                            expert_bytes_gpu += tensor_gpu_bytes(gu);
                            let gu_eb = (tensor_gpu_bytes(gu) as usize) / n_expert_cfg;
                            let layer_slot = super::expert_tier::align_up_256(gu_eb)
                                + super::expert_tier::align_up_256(down_eb);
                            max_tier_slot_bytes = max_tier_slot_bytes.max(layer_slot);
                        }
                        Qwen4MoeExperts::Split { gate, up } => {
                            weight_bytes_gpu += tensor_gpu_bytes(gate) + tensor_gpu_bytes(up);
                            expert_bytes_gpu += tensor_gpu_bytes(gate) + tensor_gpu_bytes(up);
                            let gate_eb = (tensor_gpu_bytes(gate) as usize) / n_expert_cfg;
                            let up_eb = (tensor_gpu_bytes(up) as usize) / n_expert_cfg;
                            let layer_slot = super::expert_tier::align_up_256(gate_eb)
                                + super::expert_tier::align_up_256(up_eb)
                                + super::expert_tier::align_up_256(down_eb);
                            max_tier_slot_bytes = max_tier_slot_bytes.max(layer_slot);
                            has_ud_experts |=
                                [gate, up, down_exps].iter().all(|t| is_ud_expert_kind(t));
                            has_int8_experts |= [gate, up, down_exps]
                                .iter()
                                .all(|t| packed_kind(t).is_some_and(int8_moe_kind));
                        }
                    }
                    if let Some(sh) = shared {
                        weight_bytes_gpu += tensor_gpu_bytes(&sh.gate_inp)
                            + tensor_gpu_bytes(&sh.gate)
                            + tensor_gpu_bytes(&sh.up)
                            + tensor_gpu_bytes(&sh.down);
                    }
                }
            }
        }

        crate::cuda::nvrtc::ensure_libraries().map_err(failure)?;
        let cuda = CudaContext::new(options.device).map_err(failure)?;
        // Stream ordering between `stream` and `swap_stream` is managed explicitly
        // via `compute_event`, `counts_event`, and `swap_event`; disable cudarc's
        // per-argument `cuStreamWaitEvent`/`cuEventRecord` tracking across all 650+ launches/tok.
        unsafe { cuda.disable_event_tracking() };
        let major = cuda
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(failure)?;
        let minor = cuda
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(failure)?;

        let free_budget = match cuda_result::mem_get_info() {
            Ok((free, _total)) => (free as u64).saturating_sub(256 << 20),
            Err(_) => u64::MAX,
        };
        let budget = options.memory_limit_bytes.min(free_budget);

        let p = &model.params;
        let w = p.width;
        let hc_dim = p.hc_dim();
        let q_w = p.q_width();
        let kv_w = p.kv_width();
        let conv_ch = p.gdn_conv_channels();
        let gdn_hist_elems = conv_ch * (p.ssm_conv_kernel - 1);
        let gdn_state_elems = p.v_heads * p.state_dim * p.state_dim;
        let ple_hist_elems = p.ple.as_ref().map_or(0, |ps| hc_dim * ps.conv_hist_cols());
        let ple_emb_dim = p.ple.as_ref().map_or(1, |ps| ps.emb_dim());
        let max_dense_ff = p.n_ff_dense.max(p.n_ff_shexp).max(1);

        let mut context = config.context_tokens as usize;
        let mut capacity = (config.prefill_chunk.min(128) as usize).max(1);
        let mut idx_raw_ring = IDX_RAW_RING;

        let can_block_kv = num_qsa_layers > 0 && p.head_dim > 0 && p.head_dim.is_multiple_of(32);
        let block_kv_dim = if can_block_kv { p.head_dim } else { 16 };
        let mut kv_format = if num_qsa_layers == 0 {
            KvFormat::F32
        } else {
            options.kv_cache.resolve(options.matmul, block_kv_dim)
        };

        let calc_slot_bytes = |ctx: usize, fmt: KvFormat, idx_raw_ring: usize| -> u64 {
            let n_pool = if p.kpool > 0 {
                (ctx / p.kpool).max(1)
            } else {
                1
            };
            let qsa_kv_bytes = (num_qsa_layers as u64)
                * 2
                * fmt
                    .bytes_for_elements((ctx * kv_w) as u64)
                    .expect("aligned Qwen4Exp KV elements");
            let idx_per_layer = if p.kpool > 0 {
                (idx_raw_ring + n_pool) * p.idx_head_dim
            } else {
                0
            };
            let gdn_per_layer = gdn_hist_elems + gdn_state_elems;
            qsa_kv_bytes
                + ((num_qsa_layers * idx_per_layer
                    + num_gdn_layers * gdn_per_layer
                    + ple_hist_elems)
                    * 4) as u64
        };

        let force_offload = std::env::var("PALITO_EXPERT_OFFLOAD").is_ok_and(|v| v == "1");
        let prelim_arms = draft_arms(options.draft.mode, mtp_model.is_some(), false);
        let mtp_draft_max = options.draft.tokens.map_or(MTP_DRAFT_MAX, |t| t as usize);
        let lookup_draft_max =
            options.draft.tokens.map_or(super::lookup::DEFAULT_TOKENS, |t| t as usize);
        let hist_rec_elems = num_gdn_layers * gdn_hist_elems + ple_hist_elems;
        let rec_elems = hist_rec_elems + num_gdn_layers * gdn_state_elems;
        let use_gdn_ro = num_gdn_layers > 0
            && p.state_dim > 0
            && p.state_dim.is_multiple_of(32)
            && p.state_dim <= 128;
        let snap_elems = if use_gdn_ro { hist_rec_elems } else { rec_elems };
        let calc_verify_floats = |arms: &[DraftArm]| -> usize {
            if arms.is_empty() {
                return 0;
            }
            let vmax = 1 + arms
                .iter()
                .map(|a| {
                    if a.uses_lookup() {
                        lookup_draft_max.max(mtp_draft_max)
                    } else {
                        mtp_draft_max
                    }
                })
                .max()
                .unwrap_or(0);
            let srows = vmax.saturating_sub(1).max(1);
            let ro_floats = if use_gdn_ro {
                num_gdn_layers * vmax * (conv_ch + 2 * p.v_heads)
            } else {
                0
            };
            srows * snap_elems + vmax * (p.vocab + 1) + ro_floats
        };
        let mut verify_floats = calc_verify_floats(&prelim_arms);
        if options.draft.mode == crate::cuda::DraftMode::Mtp && mtp_model.is_none() {
            eprintln!("palito: qwen4exp --draft mtp: the model has no MTP block; decoding plainly");
        }
        let use_int8_prefill = options.matmul == CudaMatmul::Int8Fast
            && major >= 8
            && std::env::var("PALITO_Q4E_INT8_PREFILL").map_or(true, |v| v != "0");
        let max_projection_in = hc_dim.max(q_w).max(p.inner).max(max_dense_ff).max(w);
        // Attention projections take a window of tokens, the experts a whole chunk.
        let max_ffn_in = w.max(max_dense_ff).max(p.n_expert_used * p.n_ff_exp);
        let int8_inputs = |cap: usize| {
            (cap.min(ATTN_WINDOW) * max_projection_in).max(cap * max_ffn_in)
        };
        let calc_work_bytes = |cap: usize, ctx: usize, v_floats: usize, offload: bool| -> u64 {
            let n_pool = if p.kpool > 0 {
                (ctx / p.kpool).max(1)
            } else {
                1
            };
            let sel_str = if p.kpool > 0 {
                p.idx_top_k + p.kpool
            } else {
                1
            };
            let win = cap.min(ATTN_WINDOW);
            let mut floats = cap * (3 * w + hc_dim + p.hc + 2 * max_dense_ff)
                + win * (2 * hc_dim + 2 * p.hc_lr + p.hc)
                + p.vocab
                + MOE_GROUP * ARGMAX_BLOCKS
                + v_floats;
            if mtp_model.is_some() {
                // MTP block inputs: `h_in`, `h_norm`, `res_alt`, `eh_in` and `e_norm`.
                floats += cap.min(SIDE_CHUNK) * (5 * hc_dim + w);
            }
            if p.ple.is_some() {
                floats += cap * ple_emb_dim + cap.min(SIDE_CHUNK) * (w + 5 * hc_dim);
            }
            if num_gdn_layers > 0 {
                floats += win * (2 * conv_ch + 3 * p.inner + 5 * p.v_heads);
            }
            if num_qsa_layers > 0 {
                floats += win
                    * (5 * q_w
                        + 2 * kv_w
                        + (1 + p.idx_heads) * p.idx_head_dim
                        + n_pool
                        + sel_str
                        + 1)
                    + MOE_GROUP * p.heads * ATTN_MAX_SPLITS * (p.head_dim + 2);
            }
            if p.n_expert > 0 {
                floats += cap * (p.n_expert + 2 * p.n_expert_used + w + 1)
                    + MOE_GROUP * p.n_expert_used * 2 * p.n_ff_exp;
                if offload {
                    floats += cap * p.n_expert_used * (p.n_ff_exp + w)
                        + (p.n_expert + 1)
                        + cap * p.n_expert_used;
                } else {
                    floats += MOE_GROUP * p.n_expert_used * (p.n_ff_exp + w);
                }
            }
            let int8 = if use_int8_prefill {
                MmqWork::pair_bytes(int8_inputs(cap))
            } else {
                0
            };
            (floats * 4 + cap * 16 + 8192) as u64 + int8
        };

        let mut slot_kv_bytes = calc_slot_bytes(context, kv_format, idx_raw_ring);
        let mut work_bytes_gpu = calc_work_bytes(capacity, context, verify_floats, false);

        // Experts that do not fit go to mapped host memory with a VRAM cache of the
        // hottest ones (see `expert_cache`). `PALITO_EXPERT_OFFLOAD=1` forces it.
        // Only `slots[0]` is allocated eagerly; `slots[1..]` are allocated lazily in
        // `select_slot`, reclaiming expert-cache VRAM on demand so peak VRAM never
        // exceeds the cap even under concurrent requests. Enable offloading whenever
        // all requested slots would not fit without a shrinkable expert cache.
        let offload_experts = p.n_expert > 0
            && (force_offload
                || weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes
                    > budget);
        let tier_ram_limit = if offload_experts {
            options
                .ram_limit_bytes
                .filter(|&limit| expert_bytes_gpu > limit)
        } else {
            None
        };
        let use_expert_tier = tier_ram_limit.is_some();
        if let Some(ram_limit) = tier_ram_limit {
            super::expert_tier::validate_ram_limit(ram_limit, max_tier_slot_bytes, p.n_expert)?;
        }
        let draft_arms = draft_arms(options.draft.mode, mtp_model.is_some(), offload_experts);
        let verify_max = 1 + draft_arms
            .iter()
            .map(|a| if a.uses_lookup() { lookup_draft_max.max(mtp_draft_max) } else { mtp_draft_max })
            .max()
            .unwrap_or(0);
        let snap_rows = verify_max.saturating_sub(1).max(1);
        verify_floats = calc_verify_floats(&draft_arms);
        if offload_experts {
            capacity = capacity.min(OFFLOAD_CHUNK_MIN);
            weight_bytes_gpu -= expert_bytes_gpu;
            if has_separate_output {
                weight_bytes_gpu -= embedding_bytes;
            }
            // Per-tensor pointer tables: at most 3 expert tensors per MoE layer.
            weight_bytes_gpu += moe_layers * 3 * p.n_expert as u64 * 8;
        }
        work_bytes_gpu = calc_work_bytes(capacity, context, verify_floats, offload_experts);

        if num_qsa_layers > 0
            && options.kv_cache == KvCacheType::Auto
            && kv_format == KvFormat::F16
            && can_block_kv
            && weight_bytes_gpu + work_bytes_gpu + slot_kv_bytes > budget
        {
            let q8_bytes = calc_slot_bytes(context, KvFormat::Q8, idx_raw_ring);
            if weight_bytes_gpu + work_bytes_gpu + q8_bytes <= budget {
                kv_format = KvFormat::Q8;
                slot_kv_bytes = q8_bytes;
            } else {
                kv_format = KvFormat::Q4;
                slot_kv_bytes = calc_slot_bytes(context, KvFormat::Q4, idx_raw_ring);
            }
        }

        if weight_bytes_gpu + work_bytes_gpu + slot_kv_bytes > budget {
            while capacity > 16
                && weight_bytes_gpu + work_bytes_gpu + slot_kv_bytes > budget
            {
                capacity = (capacity / 2).max(16);
                work_bytes_gpu = calc_work_bytes(capacity, context, verify_floats, offload_experts);
            }
            if options.fit_context {
                while context > 256
                    && weight_bytes_gpu + work_bytes_gpu + slot_kv_bytes > budget
                {
                    context = (context / 2).max(256);
                    slot_kv_bytes = calc_slot_bytes(context, kv_format, idx_raw_ring);
                    work_bytes_gpu = calc_work_bytes(capacity, context, verify_floats, offload_experts);
                }
            }
            if weight_bytes_gpu + work_bytes_gpu + slot_kv_bytes > budget {
                return Err(invalid(format!(
                    "qwen4exp CUDA requires {} bytes (budget {} bytes)",
                    weight_bytes_gpu + work_bytes_gpu + slot_kv_bytes,
                    budget
                )));
            }
        }

        // Only now, so that a larger chunk never changes the KV format or the context.
        if offload_experts {
            let cache = budget.saturating_sub(weight_bytes_gpu + work_bytes_gpu + slot_kv_bytes);
            let limit = if use_expert_tier { TIERED_CHUNK_MAX } else { OFFLOAD_CHUNK_MAX };
            let max = (config.prefill_chunk as usize).clamp(capacity, limit);
            capacity = offload_chunk(capacity, max, cache, |chunk| {
                calc_work_bytes(chunk, context, verify_floats, true)
            });
            work_bytes_gpu = calc_work_bytes(capacity, context, verify_floats, true);
            if capacity.min(ATTN_WINDOW) + 64 > IDX_RAW_RING {
                idx_raw_ring = IDX_RAW_RING_LARGE;
                slot_kv_bytes = calc_slot_bytes(context, kv_format, idx_raw_ring);
            }
        }

        // Resident experts can take the grouped MoE prefill paths (`q4e_grouped_ud_*` for the
        // UD-IQ1_S kinds, `q4e_int8_moe_*` for the others too), which need the
        // `capacity`-sized routing and activation buffers the offloaded layout already has.
        // Add them only when they still fit, after the offload decision, so the extra VRAM
        // never pushes a cell into offloading.
        let use_int8_experts = use_int8_prefill && has_int8_experts;
        let grouped_resident = if !offload_experts
            && p.n_expert > 0
            && (q4e_ud_grouped && has_ud_experts || use_int8_experts)
        {
            let extra = calc_work_bytes(capacity, context, verify_floats, true)
                .saturating_sub(work_bytes_gpu);
            let fits = weight_bytes_gpu + work_bytes_gpu + extra + slot_kv_bytes <= budget;
            if fits {
                work_bytes_gpu += extra;
            }
            fits
        } else {
            false
        };
        // The int8 kernels only pay off with many tokens per expert: take the larger chunk
        // when its buffers fit next to the KV cache of every slot.
        if grouped_resident && use_int8_experts {
            let larger = (config.prefill_chunk as usize).min(RESIDENT_CHUNK_MAX);
            let work = calc_work_bytes(larger, context, verify_floats, true);
            let slot = calc_slot_bytes(context, kv_format, IDX_RAW_RING_LARGE);
            if larger > capacity
                && weight_bytes_gpu + work + options.slots as u64 * slot <= budget
            {
                capacity = larger;
                work_bytes_gpu = work;
                if capacity.min(ATTN_WINDOW) + 64 > IDX_RAW_RING {
                    idx_raw_ring = IDX_RAW_RING_LARGE;
                    slot_kv_bytes = slot;
                }
            }
        }
        let grouped_buffers = offload_experts || grouped_resident;

        const OFFLOAD_MARGIN: u64 = 64 << 20;
        let expert_slot_budget = if offload_experts {
            budget.saturating_sub(
                weight_bytes_gpu + work_bytes_gpu + slot_kv_bytes + OFFLOAD_MARGIN,
            )
        } else {
            0
        };

        model.info.context_tokens = context as u32;
        model.info.batch_tokens = model.info.batch_tokens.min(context as u32);
        model.info.backend = format!(
            "rust-cuda-wave4:device{}:{}",
            options.device,
            cuda.name().map_err(failure)?
        );

        let mut functions = compile_wave4_functions(
            &cuda,
            major,
            minor,
            options.kernel_cache_dir.as_deref(),
            kv_format,
        )?;
        compile_prefill_fast_functions(
            &cuda,
            major,
            minor,
            options.kernel_cache_dir.as_deref(),
            &mut functions,
        )?;
        let stream = cuda.default_stream();
        let int8_prefill = if use_int8_prefill {
            Some(load_int8_prefill(
                &cuda,
                major,
                minor,
                options.kernel_cache_dir.as_deref(),
                &stream,
                &mut functions,
                int8_inputs(capacity),
            )?)
        } else {
            None
        };
        let use_few = options.matmul == CudaMatmul::Int8Fast
            && major >= 8
            && std::env::var("PALITO_Q4E_FEW").map_or(true, |v| v != "0");
        let few_packed = if use_few {
            let units = max_projection_in.div_ceil(256);
            Some(stream.alloc_zeros::<i32>(units * FEW_UNIT_INTS).map_err(failure)?)
        } else {
            None
        };
        let few_moe = use_few
            .then(|| FewMoe::new(&stream, p.n_expert_used, p.layers + 1, p.n_expert))
            .transpose()?;
        let mut staging = Vec::new();
        let mut upload = |t: Tensor| DeviceTensor::upload_with_staging(t, &stream, &mut staging);

        let embedding = if offload_experts && has_separate_output {
            DevEmbedding::load_host_mapped(model.embedding, &cuda)?
        } else {
            DevEmbedding::Gpu(upload(model.embedding)?)
        };
        let hc_head = DevHcHead {
            norm: stream.clone_htod(&model.hc_head.norm).map_err(failure)?,
            down: upload(model.hc_head.down)?,
            up: upload(model.hc_head.up)?,
        };
        let output = model.output.map(&mut upload).transpose()?;

        let mut layers = Vec::with_capacity(model.layers.len());
        let mut tier_file_paths: Vec<std::path::PathBuf> = Vec::new();
        let mut tier_layouts: Vec<super::expert_tier::TierLayerLayout> = Vec::new();
        let mut qsa_cursor = 0usize;
        let mut gdn_cursor = 0usize;

        let (mtp_layer, mtp_rest) = match mtp_model {
            Some(m) => (Some(m.layer), Some((m.eh_proj, m.enorm, m.hnorm, m.head))),
            None => (None, None),
        };
        let has_mtp = mtp_rest.is_some();
        for l in model.layers.into_iter().chain(mtp_layer) {
            let mut up_hc = |m: crate::reference::wave4::qwen4exp::Qwen4HcMixer| -> Result<DevHcMixer> {
                let norm = stream.clone_htod(&m.norm).map_err(failure)?;
                let down = match m.down {
                    Qwen4HcDown::Merged(t) => DevHcDown::Merged(upload(t)?),
                    Qwen4HcDown::Split { down, inject } => DevHcDown::Split {
                        down: upload(down)?,
                        inject: upload(inject)?,
                    },
                };
                let up = upload(m.up)?;
                Ok(DevHcMixer { norm, down, up })
            };
            let hc_attn = up_hc(l.hc_attn)?;
            let hc_ffn = up_hc(l.hc_ffn)?;

            let ple = if let Some(pl) = l.ple {
                Some(DevPleLayer {
                    key: upload(pl.key)?,
                    value: upload(pl.value)?,
                    norm_key: stream.clone_htod(&pl.norm_key).map_err(failure)?,
                    norm_query: stream.clone_htod(&pl.norm_query).map_err(failure)?,
                    norm_conv: stream.clone_htod(&pl.norm_conv).map_err(failure)?,
                    conv1d: stream.clone_htod(&pl.conv1d).map_err(failure)?,
                })
            } else {
                None
            };

            let mixer = match l.mixer {
                Qwen4Mixer::Qsa(q) => {
                    let idx = qsa_cursor;
                    qsa_cursor += 1;
                    DevMixer::Qsa(DevQsaAttn {
                        wq_full: upload(q.wq_full)?,
                        wk: upload(q.wk)?,
                        wv: upload(q.wv)?,
                        wo: upload(q.wo)?,
                        q_norm: upload(q.q_norm)?,
                        k_norm: upload(q.k_norm)?,
                        idx_q_proj: upload(q.idx_q_proj)?,
                        idx_k_proj: upload(q.idx_k_proj)?,
                        idx_q_norm: upload(q.idx_q_norm)?,
                        idx_k_norm: upload(q.idx_k_norm)?,
                        qsa_idx: idx,
                    })
                }
                Qwen4Mixer::Gdn(g) => {
                    let idx = gdn_cursor;
                    gdn_cursor += 1;
                    let qkvz = match g.qkvz {
                        Qwen4GdnQkvz::Merged(t) => DevGdnQkvz::Merged(upload(t)?),
                        Qwen4GdnQkvz::Split { qkv, z } => DevGdnQkvz::Split {
                            qkv: upload(qkv)?,
                            z: upload(z)?,
                        },
                    };
                    let beta_alpha = match g.beta_alpha {
                        Qwen4GdnBetaAlpha::Merged(t) => DevGdnBetaAlpha::Merged(upload(t)?),
                        Qwen4GdnBetaAlpha::Split { beta, alpha } => DevGdnBetaAlpha::Split {
                            beta: upload(beta)?,
                            alpha: upload(alpha)?,
                        },
                    };
                    DevMixer::Gdn(DevGdn {
                        qkvz,
                        beta_alpha,
                        conv1d: stream.clone_htod(&g.conv1d).map_err(failure)?,
                        dt_bias: stream.clone_htod(&g.dt_bias).map_err(failure)?,
                        ssm_a: stream.clone_htod(&g.ssm_a).map_err(failure)?,
                        ssm_norm: upload(g.ssm_norm)?,
                        ssm_out: upload(g.ssm_out)?,
                        gdn_idx: idx,
                    })
                }
            };

            let ffn = match l.ffn {
                Qwen4Ffn::Dense { gate, up, down } => {
                    if use_expert_tier {
                        tier_layouts.push(super::expert_tier::TierLayerLayout::default());
                    }
                    DevFfn::Dense {
                        gate: upload(gate)?,
                        up: upload(up)?,
                        down: upload(down)?,
                    }
                }
                Qwen4Ffn::Moe {
                    router,
                    experts,
                    down_exps,
                    shared,
                } => {
                    let store = if offload_experts {
                        let (tensors, fused) = match experts {
                            Qwen4MoeExperts::FusedGateUp(gu) => (vec![gu, down_exps], true),
                            Qwen4MoeExperts::Split { gate, up } => {
                                (vec![gate, up, down_exps], false)
                            }
                        };
                        if use_expert_tier {
                            let (cache, layout) = super::expert_cache::ExpertLayerCache::new_tiered(
                                tensors,
                                &mut tier_file_paths,
                                &stream,
                            )?;
                            tier_layouts.push(layout);
                            DevExpertStore::Offloaded { cache, fused }
                        } else {
                            DevExpertStore::Offloaded {
                                cache: super::expert_cache::ExpertLayerCache::new(
                                    tensors, &cuda, &stream,
                                )?,
                                fused,
                            }
                        }
                    } else {
                        let experts = match experts {
                            Qwen4MoeExperts::FusedGateUp(gu) => {
                                DevMoeExperts::FusedGateUp(upload(gu)?)
                            }
                            Qwen4MoeExperts::Split { gate, up } => DevMoeExperts::Split {
                                gate: upload(gate)?,
                                up: upload(up)?,
                            },
                        };
                        DevExpertStore::Device {
                            experts,
                            down_exps: upload(down_exps)?,
                        }
                    };
                    let shared = if let Some(sh) = shared {
                        Some(DevSharedExpert {
                            gate_inp: upload(sh.gate_inp)?,
                            gate: upload(sh.gate)?,
                            up: upload(sh.up)?,
                            down: upload(sh.down)?,
                        })
                    } else {
                        None
                    };
                    DevFfn::Moe {
                        router: upload(router)?,
                        store,
                        shared,
                    }
                }
            };

            layers.push(DevLayer {
                ple,
                hc_attn,
                mixer,
                hc_ffn,
                ffn,
            });
        }
        let mtp = match mtp_rest {
            Some((eh_proj, enorm, hnorm, head)) => Some(DevMtp {
                eh_proj: upload(eh_proj)?,
                enorm: stream.clone_htod(&enorm).map_err(failure)?,
                hnorm: stream.clone_htod(&hnorm).map_err(failure)?,
                head: DevHcHead {
                    norm: stream.clone_htod(&head.norm).map_err(failure)?,
                    down: upload(head.down)?,
                    up: upload(head.up)?,
                },
            }),
            None => None,
        };
        drop(staging);

        let (mut expert_tier, tier_seq, tier_eff_ptrs) = if let Some(ram_limit) = tier_ram_limit {
            let tier = super::expert_tier::ExpertTier::new(
                &cuda,
                &tier_file_paths,
                tier_layouts,
                p.n_expert,
                max_tier_slot_bytes,
                ram_limit,
                options.expert_loader,
            )?;
            let seq = stream.alloc_zeros::<u32>(2).map_err(failure)?;
            let eff = [
                stream.alloc_zeros::<u64>(p.n_expert).map_err(failure)?,
                stream.alloc_zeros::<u64>(p.n_expert).map_err(failure)?,
                stream.alloc_zeros::<u64>(p.n_expert).map_err(failure)?,
            ];
            (Some(tier), Some(seq), Some(eff))
        } else {
            (None, None, None)
        };

        let mut expert_host_bytes = 0u64;
        let mut expert_vram_bytes = 0u64;
        let mut max_expert_tensor_bytes = 0usize;
        let mut any_fused_offload = false;
        let mut trunk_bell_avx2 = true;
        let mut cached_total = 0usize;
        let mut expert_total = 0usize;
        if offload_experts {
            let n_trunk_layers = layers.len() - usize::from(has_mtp);
            let caches: Vec<(usize, &mut super::expert_cache::ExpertLayerCache, bool)> = layers
                .iter_mut()
                .enumerate()
                .filter_map(|(layer_idx, l)| match &mut l.ffn {
                    DevFfn::Moe {
                        store: DevExpertStore::Offloaded { cache, fused },
                        ..
                    } => Some((layer_idx, cache, *fused)),
                    _ => None,
                })
                .collect();
            let per_slot: Vec<u64> = caches.iter().map(|(_, c, _)| c.bytes_per_slot()).collect();
            let prior = &super::expert_cache::QWEN4_ROUTER_PRIOR;
            let plan = super::expert_cache::plan_slots_seeded(
                &per_slot,
                p.n_expert,
                expert_slot_budget,
                prior,
                &super::expert_cache::QWEN4_LAYER_WEIGHT,
            );
            let mut cached = 0usize;
            let mut warm_candidates = Vec::new();
            for (il, ((layer_idx, cache, fused), initial)) in caches.into_iter().zip(plan).enumerate()
            {
                let is_trunk = layer_idx < n_trunk_layers;
                if fused {
                    any_fused_offload = true;
                }
                for t in &cache.tensors {
                    max_expert_tensor_bytes = max_expert_tensor_bytes.max(t.expert_bytes);
                    if is_trunk && !super::cpu_bell::has_avx2_kernel(t.kind, t.width as usize) {
                        trunk_bell_avx2 = false;
                    }
                }
                let layer_prior = prior.get(il).map_or(&[][..], |r| &r[..]);
                if let Some(tier) = expert_tier.as_ref() {
                    cache.allocate_slots_tiered(&initial, layer_prior, tier.loader(), &stream)?;
                    warm_candidates.extend((0..p.n_expert).filter(|e| !initial.contains(e)).map(|e| {
                        let key = crate::expert_ram::ExpertKey {
                            layer: layer_idx as u16,
                            expert: e as u16,
                        };
                        (layer_prior.get(e).copied().unwrap_or(0), key)
                    }));
                } else {
                    cache.allocate_slots(&initial, layer_prior, &stream)?;
                }
                cached += cache.n_slots();
                expert_host_bytes += cache.host_bytes();
                let vram_bytes = cache.bytes_per_slot() * cache.n_slots() as u64;
                expert_vram_bytes += vram_bytes;
                weight_bytes_gpu += vram_bytes;
            }
            cached_total = cached;
            expert_total = p.n_expert * per_slot.len();
            if let Some(tier) = expert_tier.as_mut() {
                tier.warm(warm_candidates)?;
                let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
                let ram = (tier.slots() as u64 * tier.slot_bytes() as u64)
                    .min(expert_host_bytes.saturating_sub(expert_vram_bytes));
                eprintln!(
                    "palito: experts: {:.2} GiB in VRAM, {:.2} GiB in RAM, {:.2} GiB on SSD",
                    gib(expert_vram_bytes),
                    gib(ram),
                    gib(expert_host_bytes.saturating_sub(expert_vram_bytes + ram))
                );
            } else {
                eprintln!(
                    "palito: qwen4exp expert offload: {cached} of {expert_total} experts cached in VRAM \
                     ({:.2} GiB slots), {:.2} GiB in mapped host memory",
                    expert_slot_budget as f64 / (1u64 << 30) as f64,
                    expert_host_bytes as f64 / (1u64 << 30) as f64
                );
            }
        }

        // With many experts outside VRAM, the CPU computes its share of them from RAM
        // (`cpu_bell`) while the GPU reads the rest through PCIe. With few, the GPU alone is
        // faster: it skips the hand-over in every layer. Measured on AD-IQ3_S with the
        // `q4e_few_moe_*` kernels: 29% cached +10%, 55% cached -7%. The f32 kernels read each
        // expert through PCIe more often, and with the SSD tier only the CPU knows where the
        // experts are, so both keep a higher limit.
        let bell_below_percent = if use_few && expert_tier.is_none() { 45 } else { 70 };
        let bell_env = std::env::var("PALITO_BELL").ok();
        let bell_auto = expert_total > 0
            && cached_total * 100 < bell_below_percent * expert_total
            && trunk_bell_avx2
            && super::cpu_bell::is_avx2();
        let want_bell = offload_experts
            && !any_fused_offload
            && max_expert_tensor_bytes > 0
            && match bell_env.as_deref() {
                Some("0") => false,
                Some("1") => true,
                _ => bell_auto,
            };
        let bell_force_warps1 =
            want_bell && std::env::var("PALITO_BELL_WARPS").as_deref() != Ok("0");
        let (zero_slot, zero_dptr, bell_seq, cpu_bell) = if want_bell {
            let zslot = stream.alloc_zeros::<u8>(256).map_err(failure)?;
            let zdptr = zslot.device_ptr(&stream).0;
            let bseq = stream.alloc_zeros::<u32>(2).map_err(failure)?;
            let mut layer_metas = Vec::with_capacity(layers.len());
            for layer in &mut layers {
                if let DevFfn::Moe {
                    store: DevExpertStore::Offloaded { cache, fused },
                    ..
                } = &mut layer.ffn
                {
                    cache.set_zero_slot(zdptr, &stream)?;
                    layer_metas.push(cache.host_meta(*fused));
                } else {
                    layer_metas.push(super::cpu_bell::LayerHostMeta {
                        tensors: [super::cpu_bell::TensorHostMeta::EMPTY; 3],
                        n_tensors: 0,
                        fused: false,
                        n_expert: 0,
                        width: w,
                        n_ff: p.n_ff_exp,
                    });
                }
            }
            let bell = super::cpu_bell::CpuBell::new(
                &cuda,
                layer_metas,
                w,
                MOE_GROUP,
                bell_force_warps1,
                use_few,
                expert_tier.as_ref().map(super::expert_tier::ExpertTier::bell_source),
            )?;
            (Some(zslot), zdptr, Some(bseq), Some(bell))
        } else {
            (None, 0, None, None)
        };

        let side_cap = capacity.min(SIDE_CHUNK);
        let alloc_f32 = |n: usize| stream.alloc_zeros::<f32>(n.max(1)).map_err(failure);
        let alloc_i32 = |n: usize| stream.alloc_zeros::<i32>(n.max(1)).map_err(failure);

        let n_pool_max = if p.kpool > 0 {
            (context / p.kpool).max(1)
        } else {
            1
        };
        let sel_stride = if p.kpool > 0 {
            p.idx_top_k + p.kpool
        } else {
            1
        };

        let mut slots = Vec::with_capacity(options.slots as usize);
        for slot_i in 0..options.slots {
            let eager = slot_i == 0;
            let mut keys = Vec::new();
            let mut values = Vec::new();
            let mut idx_k_raw = Vec::new();
            let mut idx_k_pooled = Vec::new();
            if eager {
                keys.reserve(num_qsa_layers);
                values.reserve(num_qsa_layers);
                idx_k_raw.reserve(num_qsa_layers);
                idx_k_pooled.reserve(num_qsa_layers);
                for _ in 0..num_qsa_layers {
                    keys.push(KvBuffer::zeros(&stream, context * kv_w, kv_format)?);
                    values.push(KvBuffer::zeros(&stream, context * kv_w, kv_format)?);
                    idx_k_raw.push(alloc_f32(if p.kpool > 0 {
                        idx_raw_ring * p.idx_head_dim
                    } else {
                        1
                    })?);
                    idx_k_pooled.push(alloc_f32(if p.kpool > 0 {
                        n_pool_max * p.idx_head_dim
                    } else {
                        1
                    })?);
                }
            }
            slots.push(SlotCache {
                allocated: eager,
                keys,
                values,
                idx_k_raw,
                idx_k_pooled,
                recurrent_state: alloc_f32(if eager { rec_elems } else { 1 })?,
                tok_history: Vec::with_capacity(if eager { context.min(4096) } else { 0 }),
                mtp_pending_h: if eager && has_mtp {
                    Some(alloc_f32(verify_max.max(1) * hc_dim)?)
                } else {
                    None
                },
                mtp_pending_pos: None,
                mtp_kv_pos: 0,
                mtp_unabsorbed: Vec::with_capacity(if eager { verify_max } else { 0 }),
                deferred_token: None,
                draft_policy: super::draft_policy::DraftPolicy::new(draft_arms.len()),
                mtp_window: super::draft_policy::MtpWindow::new(),
                mtp_last_end: None,
                in_decode: false,
                logits: if eager { vec![0.0; p.vocab] } else { Vec::new() },
                sampled_token: None,
                state: State::default(),
            });
        }

        let has_moe = p.n_expert > 0;
        let has_ple = p.ple.is_some();
        let attn_window = capacity.min(ATTN_WINDOW);
        let work = Work {
            tokens: alloc_i32(capacity)?,
            zero_ids: alloc_i32(capacity.max(p.n_expert_used).max(4))?,
            emb: alloc_f32(capacity * w)?,
            res_hc: alloc_f32(capacity * hc_dim)?,
            hc_xn: alloc_f32(attn_window * hc_dim)?,
            hc_lo_inj: alloc_f32(attn_window * (p.hc_lr + p.hc))?,
            hc_lo: alloc_f32(attn_window * p.hc_lr)?,
            hc_inject: alloc_f32(capacity * p.hc)?,
            hc_gate: alloc_f32(attn_window * hc_dim)?,
            mixed: alloc_f32(capacity * w)?,
            block_out: alloc_f32(capacity * w)?,
            ple_emb: alloc_f32(if has_ple { capacity * ple_emb_dim } else { 1 })?,
            ple_key: alloc_f32(if has_ple { side_cap * hc_dim } else { 1 })?,
            ple_val: alloc_f32(if has_ple { side_cap * w } else { 1 })?,
            ple_key_n: alloc_f32(if has_ple { side_cap * hc_dim } else { 1 })?,
            ple_query_n: alloc_f32(if has_ple { side_cap * hc_dim } else { 1 })?,
            ple_gated: alloc_f32(if has_ple { side_cap * hc_dim } else { 1 })?,
            ple_norm_c: alloc_f32(if has_ple { side_cap * hc_dim } else { 1 })?,
            gdn_qkvz: alloc_f32(if num_gdn_layers > 0 {
                attn_window * (conv_ch + p.inner)
            } else {
                1
            })?,
            gdn_qkv: alloc_f32(if num_gdn_layers > 0 {
                attn_window * conv_ch
            } else {
                1
            })?,
            gdn_z: alloc_f32(if num_gdn_layers > 0 {
                attn_window * p.inner
            } else {
                1
            })?,
            gdn_ba: alloc_f32(if num_gdn_layers > 0 {
                attn_window * 2 * p.v_heads
            } else {
                1
            })?,
            gdn_alpha: alloc_f32(if num_gdn_layers > 0 {
                attn_window * p.v_heads
            } else {
                1
            })?,
            gdn_decay: alloc_f32(if num_gdn_layers > 0 {
                attn_window * p.v_heads
            } else {
                1
            })?,
            gdn_beta: alloc_f32(if num_gdn_layers > 0 {
                attn_window * p.v_heads
            } else {
                1
            })?,
            gdn_out: alloc_f32(if num_gdn_layers > 0 {
                attn_window * p.inner
            } else {
                1
            })?,
            qg_full: alloc_f32(if num_qsa_layers > 0 {
                attn_window * 2 * q_w
            } else {
                1
            })?,
            q: alloc_f32(if num_qsa_layers > 0 {
                attn_window * q_w
            } else {
                1
            })?,
            q_gate: alloc_f32(if num_qsa_layers > 0 {
                attn_window * q_w
            } else {
                1
            })?,
            k: alloc_f32(if num_qsa_layers > 0 {
                attn_window * kv_w
            } else {
                1
            })?,
            v: alloc_f32(if num_qsa_layers > 0 {
                attn_window * kv_w
            } else {
                1
            })?,
            attended: alloc_f32(if num_qsa_layers > 0 {
                attn_window * q_w
            } else {
                1
            })?,
            attn_partials: alloc_f32(if num_qsa_layers > 0 {
                MOE_GROUP * p.heads * ATTN_MAX_SPLITS * (p.head_dim + 2)
            } else {
                1
            })?,
            idx_k_batch: alloc_f32(if num_qsa_layers > 0 && p.kpool > 0 {
                attn_window * p.idx_head_dim
            } else {
                1
            })?,
            idx_q_batch: alloc_f32(if num_qsa_layers > 0 && p.kpool > 0 {
                attn_window * p.idx_heads * p.idx_head_dim
            } else {
                1
            })?,
            pool_scores: alloc_f32(if num_qsa_layers > 0 && p.kpool > 0 {
                // `q4e_merge_pools` also counts the newest, unfinished pool.
                attn_window * n_pool_max + 1
            } else {
                1
            })?,
            sel_indices: alloc_i32(if num_qsa_layers > 0 && p.kpool > 0 {
                attn_window * sel_stride
            } else {
                1
            })?,
            sel_counts: alloc_i32(if num_qsa_layers > 0 && p.kpool > 0 {
                attn_window
            } else {
                1
            })?,
            ffn_gate: alloc_f32(capacity * max_dense_ff)?,
            ffn_up: alloc_f32(capacity * max_dense_ff)?,
            router_logits: alloc_f32(if has_moe { capacity * p.n_expert } else { 1 })?,
            selected_ids: alloc_i32(if has_moe {
                capacity * p.n_expert_used
            } else {
                1
            })?,
            selected_weights: alloc_f32(if has_moe {
                capacity * p.n_expert_used
            } else {
                1
            })?,
            exp_off: alloc_i32(if has_moe && grouped_buffers {
                p.n_expert + 1
            } else {
                1
            })?,
            exp_sel: alloc_i32(if has_moe && grouped_buffers {
                capacity * p.n_expert_used
            } else {
                1
            })?,
            moe_gate_up: alloc_f32(if has_moe {
                MOE_GROUP * p.n_expert_used * 2 * p.n_ff_exp
            } else {
                1
            })?,
            moe_acts: alloc_f32(if has_moe {
                (if grouped_buffers { capacity } else { MOE_GROUP }) * p.n_expert_used * p.n_ff_exp
            } else {
                1
            })?,
            moe_downs: alloc_f32(if has_moe {
                (if grouped_buffers { capacity } else { MOE_GROUP }) * p.n_expert_used * w
            } else {
                1
            })?,
            shexp_gate: alloc_f32(if has_moe { capacity } else { 1 })?,
            shexp_out: alloc_f32(if has_moe { capacity * w } else { 1 })?,
            logits: alloc_f32(p.vocab)?,
            argmax_scores: alloc_f32(MOE_GROUP * ARGMAX_BLOCKS)?,
            argmax_ids: alloc_i32(MOE_GROUP * ARGMAX_BLOCKS)?,
            argmax_out: alloc_i32(2)?,
            dummy_f32: alloc_f32(1)?,
        };

        let ple_n_heads = p.ple.as_ref().map_or(0, |ps| ps.n_heads);
        let pinned_tok = unsafe { cuda.alloc_pinned::<i32>(2) }.map_err(failure)?;
        let gdn_ple_live =
            ((num_gdn_layers * (gdn_hist_elems + gdn_state_elems) + ple_hist_elems) * 4) as u64;
        let kv_allocated_bytes = slot_kv_bytes;
        let logits_allocated_bytes = (p.vocab * 4) as u64;
        let memory = MemoryUsage {
            allocation_domain: "cuda",
            weights_allocated_bytes: weight_bytes_gpu,
            kv_allocated_bytes,
            kv_live_bytes: gdn_ple_live,
            workspace_allocated_bytes: work_bytes_gpu,
            logits_allocated_bytes,
            token_state_allocated_bytes: (ARGMAX_BLOCKS * 8 + 16) as u64,
            prefix_capacity_bytes: 0,
            prefix_allocated_bytes: 0,
            worker_scratch_bound_bytes: 0,
            numerical_reservation_bytes: weight_bytes_gpu + kv_allocated_bytes + work_bytes_gpu,
        };

        let dump_profile =
            std::env::var_os("PALITO_DUMP_EXPERT_PROFILE").map(std::path::PathBuf::from);
        let expert_trace = match std::env::var_os("PALITO_EXPERT_TRACE").filter(|v| !v.is_empty()) {
            Some(path) => ExpertTrace::open(
                Path::new(&path),
                &layers,
                p.layers,
                capacity,
                p.n_expert_used,
                &stream,
            )?,
            None => None,
        };
        let n_counted = (p.layers + usize::from(has_mtp)) * p.n_expert;
        let (expert_counts, pinned_counts, pinned_ptrs, pinned_zptrs) =
            if (offload_experts || dump_profile.is_some()) && n_counted > 0 {
                (
                    Some(stream.alloc_zeros::<u32>(n_counted).map_err(failure)?),
                    Some(MappedHostBuffer::<u32>::alloc_zeroed(&cuda, n_counted)?),
                    Some(MappedHostBuffer::<u64>::alloc_zeroed(&cuda, 3 * n_counted)?),
                    want_bell
                        .then(|| MappedHostBuffer::<u64>::alloc_zeroed(&cuda, 3 * n_counted))
                        .transpose()?,
                )
            } else {
                (None, None, None, None)
            };
        // With experts on SSD, only the router knows which ones to read.
        let expert_prefetch = (offload_experts && !use_expert_tier && use_int8_experts)
            .then(|| {
                super::expert_prefetch::ExpertPrefetch::new(
                    &cuda,
                    &stream,
                    PREFETCH_MAX_BYTES,
                    p.layers,
                    p.n_expert,
                )
            })
            .transpose()?;
        // Needs every expert in RAM, at a fixed address, and every offloaded layer on the
        // `q4e_few_moe_*` kernels.
        let gpu_cache = use_few
            && offload_experts
            && !use_expert_tier
            && p.n_expert <= 256
            && layers.iter().all(|layer| match &layer.ffn {
                DevFfn::Moe { store: DevExpertStore::Offloaded { cache, fused }, .. } => {
                    !fused
                        && cache.tensors.len() == 3
                        && few_moe_takes(std::array::from_fn(|i| {
                            let t = &cache.tensors[i];
                            (t.kind, t.width, t.rows)
                        }))
                }
                _ => true,
            });
        let ple_table = model.ple_table.map(Arc::new);
        let ngram_staged =
            MappedHostBuffer::alloc_zeroed(&cuda, FEW_TOKENS as usize * ple_emb_dim)?;
        let swap_stream = cuda.new_stream().map_err(failure)?;
        let ev_flags = Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING);
        let compute_event = cuda.new_event(ev_flags).map_err(failure)?;
        let counts_event = cuda.new_event(ev_flags).map_err(failure)?;
        let swap_event = cuda.new_event(ev_flags).map_err(failure)?;
        let profile_counts = if dump_profile.is_some() {
            vec![0u64; n_counted]
        } else {
            Vec::new()
        };
        // The MTP block's inputs are only used with it; lookup drafting needs only
        // the verification buffers.
        let mtp_cap = if has_mtp { side_cap } else { 1 };
        let mtp_work = if !draft_arms.is_empty() {
            Some(MtpWork {
                h_in: alloc_f32(mtp_cap * hc_dim)?,
                e_norm: alloc_f32(mtp_cap * w)?,
                h_norm: alloc_f32(mtp_cap * hc_dim)?,
                eh_in: alloc_f32(mtp_cap * hc_dim * 2)?,
                res_alt: alloc_f32(mtp_cap * hc_dim)?,
                verify_ids: alloc_i32(verify_max)?,
                verify_logits: alloc_f32(verify_max * p.vocab)?,
                snap_recurrent: alloc_f32(snap_rows * snap_elems)?,
                ro_qkv: alloc_f32(if use_gdn_ro {
                    num_gdn_layers * verify_max * conv_ch
                } else {
                    1
                })?,
                ro_decay: alloc_f32(if use_gdn_ro {
                    num_gdn_layers * verify_max * p.v_heads
                } else {
                    1
                })?,
                ro_beta: alloc_f32(if use_gdn_ro {
                    num_gdn_layers * verify_max * p.v_heads
                } else {
                    1
                })?,
                proposed: 0,
                accepted: 0,
                batches: 0,
                lookup_proposed: 0,
                lookup_accepted: 0,
                profile: std::env::var("PALITO_MTP_PROFILE")
                    .is_ok_and(|v| v == "1")
                    .then_some([0; 3]),
            })
        } else {
            None
        };
        if !draft_arms.is_empty() {
            let names: Vec<&str> = draft_arms.iter().map(|a| a.name()).collect();
            eprintln!(
                "palito: qwen4exp drafting: {} ({}; up to {mtp_draft_max} MTP / {lookup_draft_max} lookup tokens)",
                names.join(", "),
                if options.draft.adaptive { "adaptive" } else { "always on" },
            );
        }
        stream.synchronize().map_err(failure)?;
        Ok(Self {
            stream,
            functions,
            info: model.info,
            memory,
            tokenizer: model.tokenizer,
            eog: model.eog,
            params: model.params,
            num_qsa_layers,
            num_gdn_layers,
            gdn_hist_elems,
            gdn_state_elems,
            ple_hist_elems,
            hist_rec_elems,
            rec_elems,
            snap_elems,
            use_gdn_ro,
            verify_max,
            kv_format,
            slot_kv_bytes,
            n_pool_max,
            sel_stride,
            matmul: options.matmul,
            embedding,
            ngram_reads: ple_table.clone().map(super::ngram_reads::NgramReads::new),
            ngram_staged,
            ngram_pending: 0,
            ple_table,
            hc_head,
            output,
            layers,
            slots,
            active_slot: 0,
            work,
            ple_host_rows: vec![0; capacity * ple_n_heads],
            ple_host_emb: vec![0.0; capacity * ple_emb_dim],
            pinned_tok,
            capacity,
            attn_window,
            idx_raw_ring,
            expert_counts,
            pinned_counts,
            pinned_ptrs,
            pinned_zptrs,
            zero_slot,
            zero_dptr,
            bell_seq,
            bell_force_warps1,
            cpu_bell,
            expert_tier,
            tier_seq,
            tier_eff_ptrs,
            swap_lease: None,
            expert_prefetch,
            side_stream: cuda.new_stream().map_err(failure)?,
            side_ready: cuda.new_event(ev_flags).map_err(failure)?,
            side_done: cuda.new_event(ev_flags).map_err(failure)?,
            use_side_stream: use_few,
            swap_stream,
            compute_event,
            counts_event,
            swap_event,
            swap_in_flight: false,
            counts_staged: false,
            prompt_rebalance_pending: true,
            dump_profile,
            expert_trace,
            int8_prefill,
            few_packed,
            few_moe,
            gpu_cache,
            gpu_owns_cache: false,
            q4e_qk_prefill: std::env::var("PALITO_Q4E_QK_PREFILL").map_or(true, |v| v != "0"),
            q4e_ud_grouped,
            profile_counts,
            experts_moved: 0,
            rebalances_done: 0,
            rebalanced_this_step: false,
            routed_tokens_pending: 0,
            staged_tokens: 0,
            mtp,
            mtp_work,
            draft_arms,
            draft_adaptive: options.draft.adaptive,
            mtp_draft_max,
            lookup_draft_max,
        })
    }

    /// Lets the kernels manage the expert cache, starting from what the host put there.
    fn hand_over_expert_cache(&mut self) -> Result<()> {
        let Some(few) = self.few_moe.as_mut() else {
            return Ok(());
        };
        let n = self.params.n_expert;
        let (scores, stats) =
            (few.scores.device_ptr(&self.stream).0, few.stats.device_ptr(&self.stream).0);
        let mut words = vec![0u64; few.cache.len()];
        let mut score = vec![0f32; few.scores.len()];
        for (il, cache) in split_caches(&self.layers) {
            words[il * GPU_CACHE_WORDS..][..GPU_CACHE_WORDS].copy_from_slice(&cache.gpu_words(
                scores + (il * n * size_of::<f32>()) as u64,
                stats + (il * 2 * size_of::<u32>()) as u64,
            ));
            score[il * n..][..n].copy_from_slice(&cache.gpu_score());
        }
        self.stream.memcpy_htod(&words, &mut few.cache).map_err(failure)?;
        self.stream.memcpy_htod(&score, &mut few.scores).map_err(failure)?;
        self.stream.memset_zeros(&mut few.stats).map_err(failure)?;
        self.gpu_owns_cache = true;
        Ok(())
    }

    /// Ends what `hand_over_expert_cache` began. Must come before the host moves experts.
    fn reclaim_expert_cache(&mut self) -> Result<()> {
        if !std::mem::take(&mut self.gpu_owns_cache) {
            return Ok(());
        }
        let few = self.few_moe.as_ref().expect("the kernels own the cache");
        let n = self.params.n_expert;
        self.stream.synchronize().map_err(failure)?;
        self.swap_stream.synchronize().map_err(failure)?;
        let score = self.stream.clone_dtoh(&few.scores).map_err(failure)?;
        let stats = self.stream.clone_dtoh(&few.stats).map_err(failure)?;
        for (il, layer) in self.layers.iter_mut().enumerate() {
            if let DevFfn::Moe { store: DevExpertStore::Offloaded { cache, .. }, .. } = &mut layer.ffn {
                let ptrs = self.stream.clone_dtoh(&cache.tensors[0].ptrs).map_err(failure)?;
                cache.adopt_gpu(&ptrs, &score[il * n..][..n], stats[2 * il], stats[2 * il + 1])?;
            }
        }
        Ok(())
    }

    /// Enqueues an async D2H copy of `expert_counts` into `pinned_counts` and zeroes
    /// `expert_counts` on `self.stream` without synchronizing the host thread, so the
    /// copy completes alongside the subsequent LM-head / argmax readback.
    fn stage_expert_counts(&mut self) -> Result<()> {
        let (Some(counts_dev), Some(pinned_counts)) =
            (self.expert_counts.as_mut(), self.pinned_counts.as_mut())
        else {
            return Ok(());
        };
        let counts_dptr = counts_dev.device_ptr(&self.stream).0;
        let counts_len = pinned_counts.len();
        let cu_stream = self.stream.cu_stream();
        unsafe {
            cuda_result::memcpy_dtoh_async(
                pinned_counts.as_mut_slice(),
                counts_dptr,
                cu_stream,
            )
            .map_err(failure)?;
            sys::cuMemsetD32Async(counts_dptr, 0, counts_len, cu_stream)
                .result()
                .map_err(failure)?;
        }
        self.counts_event.record(&self.stream).map_err(failure)?;
        self.counts_staged = true;
        self.staged_tokens = std::mem::take(&mut self.routed_tokens_pending);
        Ok(())
    }

    /// Promotes the most-routed experts of every offloaded layer into VRAM on
    /// `self.swap_stream` using hysteresis and a global per-window swap cap.
    fn rebalance_experts(&mut self) -> Result<()> {
        if !self.counts_staged {
            return Ok(());
        }
        self.ensure_tier_alive()?;
        self.counts_staged = false;
        self.rebalances_done += 1;
        self.rebalanced_this_step = true;
        if self.pinned_counts.is_none() {
            return Ok(());
        }
        if self.swap_in_flight || self.swap_lease.is_some() {
            self.swap_event.synchronize().map_err(failure)?;
            self.swap_in_flight = false;
            // Drop the previous promotion's RAM lease BEFORE acquiring a new one so
            // this thread never violates `RamTier`'s non-reentrancy contract.
            self.swap_lease = None;
            for layer in &mut self.layers {
                if let DevFfn::Moe {
                    store: DevExpertStore::Offloaded { cache, .. },
                    ..
                } = &mut layer.ffn
                {
                    cache.clear_swaps();
                }
            }
        }
        self.counts_event.synchronize().map_err(failure)?;
        self.check_tier_error()?;
        self.compute_event.record(&self.stream).map_err(failure)?;
        self.swap_stream
            .wait(&self.compute_event)
            .map_err(failure)?;

        let counts = self.pinned_counts.as_ref().expect("pinned_counts").as_slice();
        for (acc, &c) in self.profile_counts.iter_mut().zip(counts) {
            *acc += u64::from(c);
        }
        let n_expert = self.params.n_expert;
        let mut any_offloaded = false;
        let mut proposals = Vec::new();
        for (il, layer) in self.layers.iter_mut().enumerate() {
            if let DevFfn::Moe {
                store: DevExpertStore::Offloaded { cache, .. },
                ..
            } = &mut layer.ffn
            {
                any_offloaded = true;
                cache.update_and_propose(
                    il,
                    &counts[il * n_expert..(il + 1) * n_expert],
                    &mut proposals,
                );
            }
        }
        let mut max_swaps = if self.prompt_rebalance_pending {
            self.prompt_rebalance_pending = false;
            super::expert_cache::MAX_SWAPS_PER_WINDOW * 8
        } else {
            0
        }
        .max(super::expert_cache::window_swap_limit(self.staged_tokens));
        if let Some(tier) = self.expert_tier.as_ref() {
            // In Tiered mode:
            // 1. Only promote experts already resident in RAM (`tier.contains`).
            // 2. Leave `n_expert` RAM slots out of every promotion batch, so the lease
            //    held while `swap_stream` uploads can never block the server thread's
            //    `<= n_expert` layer acquire (and vice versa).
            proposals.retain(|p| {
                tier.contains(crate::expert_ram::ExpertKey {
                    layer: p.layer as u16,
                    expert: p.incoming as u16,
                })
            });
            max_swaps = max_swaps.min(tier.slots().saturating_sub(n_expert));
        }
        if !proposals.is_empty() {
            super::expert_cache::cap_window_swaps(&mut proposals, max_swaps);
            proposals.sort_by_key(|p| p.layer);
            let promo_lease = if let Some(tier) = self.expert_tier.as_ref() {
                let keys: Vec<crate::expert_ram::ExpertKey> = proposals
                    .iter()
                    .map(|p| crate::expert_ram::ExpertKey {
                        layer: p.layer as u16,
                        expert: p.incoming as u16,
                    })
                    .collect();
                Some(tier.acquire_resident(&keys)?)
            } else {
                None
            };
            // Guard declared AFTER `promo_lease` so Rust drops it FIRST: on any error
            // or unwind after queuing async HtoD copies on `swap_stream`, `swap_stream`
            // is synchronized BEFORE `promo_lease` is dropped and unpins its RAM slots.
            struct SwapDrainGuard<'a> {
                stream: &'a CudaStream,
                armed: bool,
            }
            impl Drop for SwapDrainGuard<'_> {
                fn drop(&mut self) {
                    if self.armed {
                        let _ = self.stream.synchronize();
                    }
                }
            }
            let mut drain_guard = SwapDrainGuard {
                stream: &self.swap_stream,
                armed: true,
            };
            let pinned_ptrs = self.pinned_ptrs.as_mut().expect("pinned_ptrs").as_mut_slice();
            let mut pinned_zptrs = self.pinned_zptrs.as_mut().map(|b| b.as_mut_slice());
            let mut idx = 0;
            let mut layer_swaps = Vec::with_capacity(proposals.len().min(n_expert));
            let swap_res: Result<()> = (|| {
                while idx < proposals.len() {
                    let il = proposals[idx].layer;
                    layer_swaps.clear();
                    while idx < proposals.len() && proposals[idx].layer == il {
                        layer_swaps.push((proposals[idx].incoming, proposals[idx].victim));
                        idx += 1;
                    }
                    if let DevFfn::Moe {
                        store: DevExpertStore::Offloaded { cache, .. },
                        ..
                    } = &mut self.layers[il].ffn
                    {
                        let ptr_slice =
                            &mut pinned_ptrs[il * 3 * n_expert..(il + 1) * 3 * n_expert];
                        if let Some(lease) = promo_lease.as_ref() {
                            self.experts_moved += cache.apply_swaps_tiered(
                                il,
                                &layer_swaps,
                                lease,
                                ptr_slice,
                                &self.swap_stream,
                            )?;
                        } else {
                            let zptr_slice = pinned_zptrs
                                .as_deref_mut()
                                .map(|z| &mut z[il * 3 * n_expert..(il + 1) * 3 * n_expert]);
                            self.experts_moved += cache.apply_swaps(
                                &layer_swaps,
                                ptr_slice,
                                zptr_slice,
                                &self.swap_stream,
                            )?;
                        }
                    }
                }
                self.swap_event
                    .record(&self.swap_stream)
                    .map_err(failure)?;
                Ok(())
            })();
            if let Err(err) = swap_res {
                // `drain_guard` synchronizes `swap_stream` before `promo_lease` drops.
                drop(drain_guard);
                for layer in &mut self.layers {
                    if let DevFfn::Moe {
                        store: DevExpertStore::Offloaded { cache, .. },
                        ..
                    } = &mut layer.ffn
                    {
                        cache.clear_swaps();
                    }
                }
                drop(promo_lease);
                return Err(err);
            }
            drain_guard.armed = false;
            self.swap_lease = promo_lease;
            self.swap_in_flight = true;
        }
        if any_offloaded && std::env::var("PALITO_EXPERT_STATS").is_ok_and(|v| v == "1") {
            let (mut hits, mut routed, mut moe_layers) = (0u64, 0u64, 0u64);
            for layer in &self.layers {
                if let DevFfn::Moe {
                    store: DevExpertStore::Offloaded { cache, .. },
                    ..
                } = &layer.ffn
                {
                    hits += cache.hits;
                    routed += cache.routed;
                    moe_layers += 1;
                }
            }
            let bell_suffix = if let Some(bell) = self.cpu_bell.as_ref() {
                let st = bell.stats();
                format!(
                    ", bell rings={} jobs={} unique={} ({:.1}x dedup)",
                    st.rings,
                    st.jobs,
                    st.unique_experts,
                    st.jobs as f64 / st.unique_experts.max(1) as f64
                )
            } else {
                String::new()
            };
            let tier_suffix = self.expert_tier.as_ref().map_or_else(String::new, |tier| {
                let st = tier.stats();
                let tokens = routed / (moe_layers * self.params.n_expert_used as u64).max(1);
                format!(
                    ", RAM hit rate {:.1}%, {:.2} MB read from SSD per token",
                    100.0 * st.hits as f64 / (st.hits + st.misses).max(1) as f64,
                    st.bytes_read as f64 / 1e6 / tokens.max(1) as f64
                )
            });
            eprintln!(
                "palito: expert cache hit rate {:.1}% ({hits} of {routed} expert reads), {} experts moved{bell_suffix}{tier_suffix}",
                100.0 * hits as f64 / routed.max(1) as f64,
                self.experts_moved
            );
        }
        Ok(())
    }

    fn ensure_slot_allocated(&mut self, slot: usize) -> Result<()> {
        if self.slots[slot].allocated {
            return Ok(());
        }
        self.ensure_tier_alive()?;
        // Drain in-flight work on `self.stream` before shrinking expert-cache slabs
        // or allocating KV buffers for the newly activated slot.
        self.stream.synchronize().map_err(failure)?;
        self.reclaim_expert_cache()?;
        let context = self.info.context_tokens as usize;
        let kv_w = self.params.kv_width();
        let hc_dim = self.params.hc_dim();
        let mtp_pending_bytes = if self.mtp.is_some() {
            (self.verify_max.max(1) * hc_dim * 4) as u64
        } else {
            0
        };
        // Absorb CUDA driver 32 MiB segment rounding and slab fragmentation across
        // repeated drop/realloc cycles of the per-layer expert caches so C2..C8
        // stay >= 128 MiB under the VRAM cap without costing C1 any cache slots.
        let alloc_pad_bytes = if self.slots.iter().filter(|s| s.allocated).count() <= 1 {
            128 << 20
        } else {
            64 << 20
        };
        let need_bytes = (self.slot_kv_bytes + mtp_pending_bytes + alloc_pad_bytes)
            .next_multiple_of(32 << 20);

        // Drain any async expert-cache swap before resizing slabs or allocating KV.
        if self.swap_in_flight || self.swap_lease.is_some() {
            self.swap_event.synchronize().map_err(failure)?;
            self.swap_in_flight = false;
            self.swap_lease = None;
            for layer in &mut self.layers {
                if let DevFfn::Moe {
                    store: DevExpertStore::Offloaded { cache, .. },
                    ..
                } = &mut layer.ffn
                {
                    cache.clear_swaps();
                }
            }
        }
        // `self.stream` is synchronized above, so release any held tier server lease.
        if let Some(tier) = self.expert_tier.as_ref() {
            tier.release_lease();
        }

        // Drop affected expert-cache slabs before allocating the new slot so peak
        // VRAM strictly decreases during the transition (no double-buffered spike).
        let mut current_slots = Vec::new();
        let mut per_slot_bytes = Vec::new();
        let mut offloaded_layers = Vec::new();
        for (il, layer) in self.layers.iter().enumerate() {
            if let DevFfn::Moe {
                store: DevExpertStore::Offloaded { cache, .. },
                ..
            } = &layer.ffn
            {
                offloaded_layers.push(il);
                current_slots.push(cache.n_slots());
                per_slot_bytes.push(cache.bytes_per_slot());
            }
        }
        let mut dropped: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut dropped_bytes = 0u64;
        if !offloaded_layers.is_empty() {
            let target_slots =
                super::expert_cache::plan_shrink(&current_slots, &per_slot_bytes, need_bytes);
            for (idx, &il) in offloaded_layers.iter().enumerate() {
                let keep_n = target_slots[idx];
                if keep_n < current_slots[idx]
                    && let DevFfn::Moe {
                        store: DevExpertStore::Offloaded { cache, .. },
                        ..
                    } = &mut self.layers[il].ffn
                {
                    let keep = cache.top_resident_experts(keep_n);
                    // `drop_vram_slots` overwrites device `ptrs` with `0` (Tiered) or
                    // mapped host pointers (Full) and synchronizes BEFORE freeing VRAM.
                    dropped_bytes += cache.drop_vram_slots(&self.stream)?;
                    dropped.push((il, keep));
                }
            }
        }

        let alloc_f32 = |n: usize| self.stream.alloc_zeros::<f32>(n.max(1)).map_err(failure);
        let mut keys = Vec::with_capacity(self.num_qsa_layers);
        let mut values = Vec::with_capacity(self.num_qsa_layers);
        let mut idx_k_raw = Vec::with_capacity(self.num_qsa_layers);
        let mut idx_k_pooled = Vec::with_capacity(self.num_qsa_layers);
        let alloc_result = (|| -> Result<_> {
            for _ in 0..self.num_qsa_layers {
                keys.push(KvBuffer::zeros(&self.stream, context * kv_w, self.kv_format)?);
                values.push(KvBuffer::zeros(&self.stream, context * kv_w, self.kv_format)?);
                idx_k_raw.push(alloc_f32(if self.params.kpool > 0 {
                    self.idx_raw_ring * self.params.idx_head_dim
                } else {
                    1
                })?);
                idx_k_pooled.push(alloc_f32(if self.params.kpool > 0 {
                    self.n_pool_max * self.params.idx_head_dim
                } else {
                    1
                })?);
            }
            let recurrent_state = alloc_f32(self.rec_elems)?;
            let mtp_pending_h = if self.mtp.is_some() {
                Some(alloc_f32(self.verify_max.max(1) * hc_dim)?)
            } else {
                None
            };
            Ok((recurrent_state, mtp_pending_h))
        })();

        let mut kept_bytes = 0u64;
        let mut realloc_err: Option<Error> = None;
        for (il, keep) in &dropped {
            if let DevFfn::Moe {
                store: DevExpertStore::Offloaded { cache, .. },
                ..
            } = &mut self.layers[*il].ffn
            {
                let res = if let Some(tier) = self.expert_tier.as_ref() {
                    cache.realloc_vram_slots_tiered(keep, tier.loader(), &self.stream)
                } else {
                    cache.realloc_vram_slots(keep, &self.stream)
                };
                match res {
                    Ok(()) => {
                        kept_bytes += cache.bytes_per_slot() * cache.n_slots() as u64;
                    }
                    Err(err) => {
                        // The failing layer was already rolled back to 0 VRAM slots with
                        // cold `ptrs` (`0` in Tiered mode), and all remaining layers in
                        // `dropped` already had cold `ptrs` uploaded by `drop_vram_slots`.
                        // Stop reallocating so no freed VRAM pointer exists anywhere and
                        // slot 0 remains valid through the RAM tier.
                        realloc_err = Some(err);
                        break;
                    }
                }
            }
        }
        let freed_bytes = dropped_bytes.saturating_sub(kept_bytes);
        if freed_bytes > 0 {
            let remaining: usize = self
                .layers
                .iter()
                .filter_map(|l| match &l.ffn {
                    DevFfn::Moe {
                        store: DevExpertStore::Offloaded { cache, .. },
                        ..
                    } => Some(cache.n_slots()),
                    _ => None,
                })
                .sum();
            self.memory.weights_allocated_bytes =
                self.memory.weights_allocated_bytes.saturating_sub(freed_bytes);
            self.memory.numerical_reservation_bytes = self
                .memory
                .numerical_reservation_bytes
                .saturating_sub(freed_bytes);
            eprintln!(
                "palito: qwen4exp lazy slot {slot}: reclaimed {:.1} MiB from expert cache ({remaining} experts left)",
                freed_bytes as f64 / (1u64 << 20) as f64
            );
        }

        if let Some(err) = realloc_err {
            return Err(err);
        }
        let (recurrent_state, mtp_pending_h) = alloc_result?;
        let s = &mut self.slots[slot];
        s.keys = keys;
        s.values = values;
        s.idx_k_raw = idx_k_raw;
        s.idx_k_pooled = idx_k_pooled;
        s.recurrent_state = recurrent_state;
        s.mtp_pending_h = mtp_pending_h;
        s.logits = vec![0.0; self.params.vocab];
        s.tok_history.reserve(context.min(4096));
        s.mtp_unabsorbed.reserve(self.verify_max);
        s.allocated = true;
        self.memory.kv_allocated_bytes += self.slot_kv_bytes;
        self.memory.numerical_reservation_bytes += self.slot_kv_bytes;
        Ok(())
    }

    fn launch_prefill_embedding(&mut self, count: usize) -> Result<()> {
        let w = self.params.width;
        let w_i32 = w as i32;
        let grid = ((w as u32).div_ceil(256), count as u32, 1);
        match &self.embedding {
            DevEmbedding::Gpu(t) => {
                w4_launch!(
                    self,
                    "prefill_embedding",
                    grid,
                    &t.bytes,
                    &t.kind,
                    &self.work.tokens,
                    &mut self.work.emb,
                    &w_i32
                );
            }
            DevEmbedding::HostMapped { dptr, kind, .. } => {
                w4_launch!(
                    self,
                    "prefill_embedding",
                    grid,
                    dptr,
                    kind,
                    &self.work.tokens,
                    &mut self.work.emb,
                    &w_i32
                );
            }
        }
        Ok(())
    }

    fn reset_slot_state(&mut self, slot: usize) -> Result<()> {
        if self.expert_tier.is_some() {
            // Synchronize GPU streams before releasing the server's last lease and any
            // in-flight promotion lease.
            self.stream.synchronize().map_err(failure)?;
            if self.swap_in_flight || self.swap_lease.is_some() {
                self.swap_event.synchronize().map_err(failure)?;
                self.swap_in_flight = false;
                self.swap_lease = None;
                for layer in &mut self.layers {
                    if let DevFfn::Moe {
                        store: DevExpertStore::Offloaded { cache, .. },
                        ..
                    } = &mut layer.ffn
                    {
                        cache.clear_swaps();
                    }
                }
            }
            if let Some(tier) = self.expert_tier.as_ref() {
                tier.release_lease();
                if !tier.is_dead() {
                    let _ = tier.take_error();
                }
            }
        }
        if self.slots[slot].allocated {
            self.stream
                .memset_zeros(&mut self.slots[slot].recurrent_state)
                .map_err(failure)?;
        }
        self.slots[slot].tok_history.clear();
        self.slots[slot].state = State::default();
        self.slots[slot].sampled_token = None;
        self.slots[slot].mtp_pending_pos = None;
        self.slots[slot].mtp_kv_pos = 0;
        self.slots[slot].mtp_unabsorbed.clear();
        self.slots[slot].deferred_token = None;
        self.slots[slot].mtp_last_end = None;
        self.slots[slot].in_decode = false;
        self.slots[slot].mtp_window.reset_acceptance();
        self.prompt_rebalance_pending = true;
        self.rebalanced_this_step = false;
        Ok(())
    }

    /// Returns `Err` immediately if the SSD tier or CPU expert thread exited unexpectedly
    /// so no subsequent request can hang or compute from the zeroed fallback buffer.
    #[inline]
    fn ensure_tier_alive(&self) -> Result<()> {
        if let Some(tier) = self.expert_tier.as_ref()
            && tier.is_dead()
        {
            return Err(tier.dead_error());
        }
        if self.bell_is_dead() {
            return Err(bell_dead_error());
        }
        Ok(())
    }

    fn bell_is_dead(&self) -> bool {
        self.cpu_bell
            .as_ref()
            .is_some_and(super::cpu_bell::CpuBell::is_dead)
    }

    /// Checks whether the SSD tier server recorded a read error during the current step.
    /// On error: drains both CUDA streams, releases all leases, resets the tier's sticky
    /// error flag so the next request starts clean, poisons the active slot, and returns `Err`.
    fn check_tier_error(&mut self) -> Result<()> {
        let has_err = self
            .expert_tier
            .as_ref()
            .is_some_and(super::expert_tier::ExpertTier::has_error)
            || self.bell_is_dead();
        if !has_err {
            return Ok(());
        }
        let _ = self.stream.synchronize();
        if self.swap_in_flight || self.swap_lease.is_some() {
            let _ = self.swap_event.synchronize();
            self.swap_in_flight = false;
            self.swap_lease = None;
            for layer in &mut self.layers {
                if let DevFfn::Moe {
                    store: DevExpertStore::Offloaded { cache, .. },
                    ..
                } = &mut layer.ffn
                {
                    cache.clear_swaps();
                }
            }
        }
        self.counts_staged = false;
        self.routed_tokens_pending = 0;
        let slot = &mut self.slots[self.active_slot];
        slot.state.failed = true;
        slot.deferred_token = None;
        slot.sampled_token = None;
        let err = self
            .expert_tier
            .as_ref()
            .and_then(|t| {
                t.release_lease();
                t.take_error()
            })
            .unwrap_or_else(|| {
                if self.bell_is_dead() {
                    bell_dead_error()
                } else {
                    Error::Backend("tiered expert read failed".into())
                }
            });
        Err(err)
    }

    /// Mixes the hyper-connection streams of rows `row0..` of `work.res_hc` into rows `out0..`
    /// of `work.mixed`, and their inject weights into `work.hc_inject`. `count` is at most
    /// `attn_window`.
    fn run_hc_mix_gpu(
        &mut self,
        il: usize,
        is_ffn: bool,
        row0: usize,
        out0: usize,
        count: usize,
    ) -> Result<()> {
        let count_i32 = count as i32;
        let w = self.params.width;
        let w_i32 = w as i32;
        let hc = self.params.hc;
        let hc_i32 = hc as i32;
        let hc_lr = self.params.hc_lr;
        let hc_lr_i32 = hc_lr as i32;
        let eps = self.params.epsilon;
        let inv_hc = 1.0f32 / hc as f32;

        let hc_dim = self.params.hc_dim();
        let inject_range = out0 * hc..(out0 + count) * hc;

        let mixer = if is_ffn { &self.layers[il].hc_ffn } else { &self.layers[il].hc_attn };
        if let DevHcDown::Merged(down) = &mixer.down
            && w == 2048
            && hc_lr == 256
            && hc <= 32
            && self.few_packed.is_some()
            && few_takes(down.kind, down.rows, down.width, count_i32)
            && few_takes(mixer.up.kind, mixer.up.rows, mixer.up.width, count_i32)
        {
            {
                let res_hc = self.work.res_hc.slice(row0 * hc_dim..(row0 + count) * hc_dim);
                w4_launch!(
                    self,
                    "q4e_few_norm_pack",
                    (hc as u32, count as u32, 1),
                    &res_hc,
                    &mixer.norm,
                    &mut self.work.hc_xn,
                    self.few_packed.as_mut().expect("few_packed"),
                    &hc_i32,
                    &eps
                );
            }
            few_project!(self, down, &mut self.work.hc_lo_inj, count_i32, down.rows);
            {
                let mut inject = self.work.hc_inject.slice_mut(inject_range);
                w4_launch!(
                    self,
                    "q4e_few_split_pack",
                    (1, 1, 1); 128,
                    &self.work.hc_lo_inj,
                    &mut inject,
                    self.few_packed.as_mut().expect("few_packed"),
                    &hc_i32,
                    &count_i32
                );
            }
            few_project!(self, &mixer.up, &mut self.work.hc_gate, count_i32, mixer.up.rows);
            let mut mixed = self.work.mixed.slice_mut(out0 * w..(out0 + count) * w);
            w4_launch!(
                self,
                "w4_hc_pre_mix",
                ((w as u32).div_ceil(256), count as u32, 1),
                &self.work.hc_xn,
                &self.work.hc_gate,
                &mut mixed,
                &w_i32,
                &hc_i32
            );
            return Ok(());
        }

        {
            let res_hc = self.work.res_hc.slice(row0 * hc_dim..(row0 + count) * hc_dim);
            let norm_buf = if is_ffn {
                &self.layers[il].hc_ffn.norm
            } else {
                &self.layers[il].hc_attn.norm
            };
            w4_launch!(
                self,
                "w4_hc_grouped_rms_norm",
                (hc as u32, count as u32, 1),
                &res_hc,
                norm_buf,
                &mut self.work.hc_xn,
                &w_i32,
                &hc_i32,
                &eps
            );
        }

        let down_ref = if is_ffn {
            &self.layers[il].hc_ffn.down
        } else {
            &self.layers[il].hc_attn.down
        };
        match down_ref {
            DevHcDown::Merged(w_di) => {
                q4e_project!(
                    self,
                    w_di,
                    &self.work.hc_xn,
                    &mut self.work.hc_lo_inj,
                    count_i32
                );
                let stride_u = (hc_lr + hc) as u32;
                let mut inject_out = self.work.hc_inject.slice_mut(inject_range);
                w4_launch!(
                    self,
                    "w4_hc_split_lo_inject",
                    (stride_u.div_ceil(256), count as u32, 1),
                    &self.work.hc_lo_inj,
                    &mut self.work.hc_lo,
                    &mut inject_out,
                    &hc_lr_i32,
                    &hc_i32
                );
            }
            DevHcDown::Split { down, inject } => {
                q4e_project!(
                    self,
                    down,
                    &self.work.hc_xn,
                    &mut self.work.hc_lo,
                    count_i32
                );
                // Projections write from the start of a buffer: later windows go through
                // `hc_lo_inj`, which this layout does not use otherwise.
                let inject_out = if out0 == 0 {
                    &mut self.work.hc_inject
                } else {
                    &mut self.work.hc_lo_inj
                };
                q4e_project!(
                    self,
                    inject,
                    &self.work.hc_xn,
                    &mut *inject_out,
                    count_i32
                );
                let tot_lo = (count * hc_lr) as i32;
                let tot_inj = (count * hc) as i32;
                w4_launch!(
                    self,
                    "w4_hc_scale_silu",
                    ((tot_lo as u32).div_ceil(256), 1, 1),
                    &mut self.work.hc_lo,
                    &tot_lo,
                    &inv_hc
                );
                w4_launch!(
                    self,
                    "w4_hc_scale_only",
                    ((tot_inj as u32).div_ceil(256), 1, 1),
                    inject_out,
                    &tot_inj,
                    &inv_hc
                );
                if out0 > 0 {
                    self.stream
                        .memcpy_dtod(
                            &self.work.hc_lo_inj.slice(0..count * hc),
                            &mut self.work.hc_inject.slice_mut(inject_range),
                        )
                        .map_err(failure)?;
                }
            }
        }

        let up_ref = if is_ffn {
            &self.layers[il].hc_ffn.up
        } else {
            &self.layers[il].hc_attn.up
        };
        q4e_project!(
            self,
            up_ref,
            &self.work.hc_lo,
            &mut self.work.hc_gate,
            count_i32
        );
        let mut mixed = self.work.mixed.slice_mut(out0 * w..(out0 + count) * w);
        w4_launch!(
            self,
            "w4_hc_pre_mix",
            ((w as u32).div_ceil(256), count as u32, 1),
            &self.work.hc_xn,
            &self.work.hc_gate,
            &mut mixed,
            &w_i32,
            &hc_i32
        );
        Ok(())
    }

    fn forward_chunk(
        &mut self,
        tokens: &[i32],
        start_pos: usize,
        trace_kind: TraceBatchKind,
    ) -> Result<()> {
        let count = tokens.len();
        self.forward_chunk_inner(tokens, start_pos, false)?;
        self.check_tier_error()?;
        if let Some(trace) = self.expert_trace.as_mut() {
            trace.flush_trunk_batch(&self.stream, start_pos as u32, trace_kind, count, count, None)?;
        }
        if self.mtp.is_some() {
            // Prompt chunks feed the MTP block; a 1-token plain evaluation only
            // keeps the pending `h` (`mtp_zero_kv_gap` zeroes skipped KV rows when
            // drafting resumes).
            if count > 1 {
                self.mtp_absorb(tokens, start_pos)?;
            } else {
                self.mtp_keep_pending(count, start_pos)?;
            }
        }
        self.check_tier_error()?;
        if count > 1 && self.counts_staged {
            self.rebalance_experts()?;
        }
        Ok(())
    }

    fn forward_chunk_inner(
        &mut self,
        tokens: &[i32],
        start_pos: usize,
        save_snaps: bool,
    ) -> Result<()> {
        self.ensure_tier_alive()?;
        if self.counts_staged {
            self.rebalance_experts()?;
        }
        let count = tokens.len();
        let slot_idx = self.active_slot;

        self.slots[slot_idx].tok_history.truncate(start_pos);
        self.slots[slot_idx].tok_history.extend_from_slice(tokens);

        // Host O(1) `pread` gather of active 3-gram PLE rows (~8 KB per token!)
        if let Some(ps) = self.params.ple.as_ref().filter(|_| self.ple_table.is_some()) {
            let n_rows = count * ps.n_heads;
            ps.hash_rows(
                &self.slots[slot_idx].tok_history,
                start_pos,
                count,
                &mut self.ple_host_rows[..n_rows],
            );
            if count <= FEW_TOKENS as usize
                && let Some(reads) = self.ngram_reads.as_mut()
            {
                self.ple_host_rows[..n_rows].chunks(ps.n_heads).for_each(|rows| reads.start(rows));
                self.ngram_pending = count;
            }
        }
        if self.ngram_pending == 0
            && let (Some(ps), Some(tbl)) = (&self.params.ple, &self.ple_table)
        {
            let n_rows = count * ps.n_heads;
            let emb_elems = count * ps.emb_dim();
            tbl.rows(&self.ple_host_rows[..n_rows], &mut self.ple_host_emb[..emb_elems]);
            if self.ple_host_emb[..emb_elems].iter().any(|v| !v.is_finite()) {
                self.slots[slot_idx].state.failed = true;
                return Err(Error::Backend(
                    "non-finite weights in per_layer_token_embd.weight".into(),
                ));
            }
            if ps.scale != 1.0 {
                for v in &mut self.ple_host_emb[..emb_elems] {
                    *v *= ps.scale;
                }
            }
            self.stream
                .memcpy_htod(
                    &self.ple_host_emb[..emb_elems],
                    &mut self.work.ple_emb.slice_mut(0..emb_elems),
                )
                .map_err(failure)?;
        }

        self.stream
            .memcpy_htod(tokens, &mut self.work.tokens.slice_mut(0..count))
            .map_err(failure)?;

        self.launch_prefill_embedding(count)?;

        self.forward_chunk_from_emb(count, start_pos, save_snaps)
    }

    /// Starts reading the n-gram rows of the last of `tokens`, which follow the history.
    fn read_ngrams_ahead(&mut self, tokens: &[i32], position: usize) {
        let (Some(ps), Some(reads)) = (&self.params.ple, self.ngram_reads.as_mut()) else {
            return;
        };
        let history = &self.slots[self.active_slot].tok_history;
        let Some(before) = history.get(..position) else {
            return;
        };
        let recent = [&before[position.saturating_sub(ps.ngram_size)..], tokens].concat();
        let mut rows = vec![0; ps.n_heads];
        ps.hash_rows(&recent, recent.len() - 1, 1, &mut rows);
        reads.start(&rows);
    }

    /// Uploads the rows `forward_chunk_inner` is still reading, before the layer that needs them.
    fn finish_ngram_reads(&mut self) -> Result<()> {
        let count = std::mem::take(&mut self.ngram_pending);
        let (Some(ps), Some(reads)) = (&self.params.ple, self.ngram_reads.as_mut()) else {
            return Ok(());
        };
        if count == 0 {
            return Ok(());
        }
        // The batch before has been read back, so the GPU is done with this buffer.
        let staged = &mut self.ngram_staged.as_mut_slice()[..count * ps.emb_dim()];
        let read = reads.take(&self.ple_host_rows[..count * ps.n_heads], ps.n_heads, staged);
        if read.is_err() || staged.iter().any(|v| !v.is_finite()) {
            self.slots[self.active_slot].state.failed = true;
            read?;
            return Err(Error::Backend(
                "non-finite weights in per_layer_token_embd.weight".into(),
            ));
        }
        if ps.scale != 1.0 {
            staged.iter_mut().for_each(|v| *v *= ps.scale);
        }
        let at = self.work.ple_emb.device_ptr(&self.stream).0;
        // SAFETY: `ngram_staged` lives as long as the engine, whose `drop` waits for the stream.
        unsafe { cuda_result::memcpy_htod_async(at, staged, self.stream.cu_stream()) }
            .map_err(failure)
    }

    fn forward_chunk_embeddings(
        &mut self,
        embeddings: &[f32],
        start_pos: usize,
        trace_kind: TraceBatchKind,
    ) -> Result<()> {
        self.ensure_tier_alive()?;
        let w = self.params.width;
        let count = embeddings.len() / w;
        let slot_idx = self.active_slot;
        self.slots[slot_idx].tok_history.truncate(start_pos);
        self.slots[slot_idx]
            .tok_history
            .resize(start_pos + count, 0);
        self.slots[slot_idx].mtp_pending_pos = None;
        self.slots[slot_idx].mtp_unabsorbed.clear();
        self.slots[slot_idx].deferred_token = None;
        if let Some(ps) = &self.params.ple {
            let emb_elems = count * ps.emb_dim();
            self.stream
                .memset_zeros(&mut self.work.ple_emb.slice_mut(0..emb_elems))
                .map_err(failure)?;
        }
        self.stream
            .memcpy_htod(embeddings, &mut self.work.emb.slice_mut(0..count * w))
            .map_err(failure)?;
        self.forward_chunk_from_emb(count, start_pos, false)?;
        if let Some(trace) = self.expert_trace.as_mut() {
            trace.flush_trunk_batch(&self.stream, start_pos as u32, trace_kind, count, count, None)?;
        }
        Ok(())
    }

    fn forward_chunk_from_emb(
        &mut self,
        count: usize,
        start_pos: usize,
        save_snaps: bool,
    ) -> Result<()> {
        let w = self.params.width;
        let w_i32 = w as i32;
        let hc = self.params.hc;
        let hc_i32 = hc as i32;
        if count > FEW_TOKENS as usize {
            self.reclaim_expert_cache()?;
        } else if self.gpu_cache && !self.gpu_owns_cache && !self.prompt_rebalance_pending {
            self.hand_over_expert_cache()?;
        }

        w4_launch!(
            self,
            "w4_hc_init_repeat",
            ((w as u32).div_ceil(256), hc as u32, count as u32),
            &self.work.emb,
            &mut self.work.res_hc,
            &w_i32,
            &hc_i32
        );

        if let Some(tier) = self.expert_tier.as_ref() {
            tier.wake();
        }
        if count <= MOE_GROUP
            && let Some(bell) = self.cpu_bell.as_ref()
        {
            bell.wake();
        }
        let prefetch = count >= PREFETCH_MIN_TOKENS;
        let run = (|| {
            if let Some(experts) = self.expert_prefetch.as_mut().filter(|_| prefetch) {
                experts.begin(self.swap_in_flight.then_some(&self.swap_event))?;
                experts.start(0, &split_caches(&self.layers), &self.stream)?;
            }
            (0..self.params.layers).try_for_each(|il| {
                if self.layers[il].ple.is_some() {
                    self.finish_ngram_reads()?;
                }
                self.run_layer(il, count, start_pos, save_snaps)
            })
        })();
        // Also after an error, or the lent slots would keep the experts of other layers.
        if let Some(experts) = self.expert_prefetch.as_mut().filter(|_| prefetch) {
            experts.finish(&split_caches(&self.layers), &self.stream)?;
        }
        run?;
        const REBALANCE_EVERY_TOKENS: usize = 16;
        self.routed_tokens_pending += count;
        let probing = self.draft_adaptive
            && !self.draft_arms.is_empty()
            && !self.draft_arms[0].uses_mtp()
            && self.rebalances_done >= 4
            && self.slots[self.active_slot].draft_policy.is_probing();
        if self.gpu_owns_cache {
            self.routed_tokens_pending = 0;
        } else if self.expert_counts.is_some()
            && !probing
            && (self.prompt_rebalance_pending
                || self.routed_tokens_pending >= REBALANCE_EVERY_TOKENS)
        {
            self.stage_expert_counts()?;
        }
        Ok(())
    }


    /// One decoder layer (`self.layers[il]`) over the `count` rows of `work.res_hc`
    /// at positions `start_pos..`. Also runs the MTP block (`il == params.layers`).
    fn run_layer(
        &mut self,
        il: usize,
        count: usize,
        start_pos: usize,
        save_snaps: bool,
    ) -> Result<()> {
        for first in (0..count).step_by(self.attn_window) {
            let n = self.attn_window.min(count - first);
            self.run_layer_attn(il, first, n, start_pos + first, save_snaps)?;
        }
        self.run_layer_ffn(il, count)
    }

    /// The attention half of layer `il` for the `count` rows of `work.res_hc` from `row0` on,
    /// at positions `start_pos..`. `count` is at most `attn_window`: only `work.res_hc` and
    /// `work.ple_emb` are indexed by `row0`, every other buffer from 0.
    fn run_layer_attn(
        &mut self,
        il: usize,
        row0: usize,
        count: usize,
        start_pos: usize,
        save_snaps: bool,
    ) -> Result<()> {
        let count_i32 = count as i32;
        let w = self.params.width;
        let w_i32 = w as i32;
        let hc = self.params.hc;
        let hc_i32 = hc as i32;
        let hc_dim = self.params.hc_dim();
        let hc_dim_i32 = hc_dim as i32;
        let eps = self.params.epsilon;
        let slot_idx = self.active_slot;
        let fast = self.matmul.f32_tiled();

        // Optional PLE block on `ple.layers` (`il == 1`)
        if let (Some(ple_l), Some(ps)) = (&self.layers[il].ple, &self.params.ple) {
            // Steps of `SIDE_CHUNK`; the convolution history carries over between them.
            // Verification batches (`save_snaps`) always fit in one step.
            debug_assert!(!save_snaps || count <= SIDE_CHUNK);
            for first in (0..count).step_by(SIDE_CHUNK) {
                let count = (count - first).min(SIDE_CHUNK);
                let count_i32 = count as i32;
                let emb_dim = ps.emb_dim();
                let row = row0 + first;
                let ple_emb = self.work.ple_emb.slice(row * emb_dim..(row + count) * emb_dim);
                let mut res_hc =
                    self.work.res_hc.slice_mut(row * hc_dim..(row + count) * hc_dim);
                q4e_project_few!(
                    self,
                    &ple_l.key,
                    &ple_emb,
                    &mut self.work.ple_key,
                    count_i32
                );
                q4e_project_few!(
                    self,
                    &ple_l.value,
                    &ple_emb,
                    &mut self.work.ple_val,
                    count_i32
                );
                w4_launch!(
                    self,
                    "w4_hc_grouped_rms_norm",
                    (hc as u32, count as u32, 1),
                    &self.work.ple_key,
                    &ple_l.norm_key,
                    &mut self.work.ple_key_n,
                    &w_i32,
                    &hc_i32,
                    &eps
                );
                w4_launch!(
                    self,
                    "w4_hc_grouped_rms_norm",
                    (hc as u32, count as u32, 1),
                    &mut res_hc,
                    &ple_l.norm_query,
                    &mut self.work.ple_query_n,
                    &w_i32,
                    &hc_i32,
                    &eps
                );
                w4_launch!(
                    self,
                    "w4_ple_gate_value",
                    (hc as u32, count as u32, 1),
                    &self.work.ple_key_n,
                    &self.work.ple_query_n,
                    &self.work.ple_val,
                    &mut self.work.ple_gated,
                    &w_i32,
                    &hc_i32
                );
                w4_launch!(
                    self,
                    "w4_hc_grouped_rms_norm",
                    (hc as u32, count as u32, 1),
                    &self.work.ple_gated,
                    &ple_l.norm_conv,
                    &mut self.work.ple_norm_c,
                    &w_i32,
                    &hc_i32,
                    &eps
                );

                let kern_i32 = ps.conv_kernel as i32;
                let dil_i32 = ps.ngram_size as i32;
                let conv_w_ref = &self.layers[il].ple.as_ref().unwrap().conv1d;
                let ple_off = self.num_gdn_layers * self.gdn_hist_elems;
                let mut ple_hist = self.slots[slot_idx]
                    .recurrent_state
                    .slice_mut(ple_off..ple_off + self.ple_hist_elems);
                let snap_stride = if save_snaps && count > 1 {
                    self.snap_elems as u64
                } else {
                    0u64
                };
                let mut snap_view = if snap_stride > 0 {
                    self.mtp_work
                        .as_mut()
                        .expect("mtp work")
                        .snap_recurrent
                        .slice_mut(ple_off..)
                } else {
                    self.work.dummy_f32.slice_mut(..)
                };
                let cfg_p = LaunchConfig {
                    grid_dim: ((hc_dim as u32).div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut args_p = self
                    .stream
                    .launch_builder(&self.functions["w4_ple_dilated_conv_add"]);
                args_p.arg(&mut res_hc);
                args_p.arg(&self.work.ple_gated);
                args_p.arg(&self.work.ple_norm_c);
                args_p.arg(conv_w_ref);
                args_p.arg(&mut ple_hist);
                args_p.arg(&hc_dim_i32);
                args_p.arg(&kern_i32);
                args_p.arg(&dil_i32);
                args_p.arg(&count_i32);
                args_p.arg(&mut snap_view);
                args_p.arg(&snap_stride);
                unsafe { args_p.launch(cfg_p) }.map_err(failure)?;
            }
        }

        // 1. Token mixer HC pre-mix -> `self.work.mixed` + `self.work.hc_inject`
        self.run_hc_mix_gpu(il, false, row0, 0, count)?;

        match &self.layers[il].mixer {
            DevMixer::Gdn(g) => {
                let conv_ch = self.params.gdn_conv_channels();
                let conv_ch_i32 = conv_ch as i32;
                let inner_i32 = self.params.inner as i32;
                let k_heads_i32 = self.params.k_heads as i32;
                let v_heads_i32 = self.params.v_heads as i32;
                let state_dim_i32 = self.params.state_dim as i32;
                let kern_i32 = self.params.ssm_conv_kernel as i32;
                let g_idx = g.gdn_idx;
                let prompt_kernels = count >= PREFILL_KERNEL_MIN_TOKENS
                    && !save_snaps
                    && self.params.state_dim == 128
                    && self.params.ssm_conv_kernel == 4;

                // A verified batch keeps these three for `commit`: written in place, not copied.
                let keep = save_snaps
                    && count > 1
                    && self.use_gdn_ro
                    && matches!(&g.qkvz, DevGdnQkvz::Merged(_));
                let [qkv_at, decay_at, beta_at] = if keep {
                    let mw = self.mtp_work.as_ref().expect("mtp work");
                    let gates = (g_idx * self.verify_max * self.params.v_heads * 4) as u64;
                    [
                        mw.ro_qkv.device_ptr(&self.stream).0
                            + (g_idx * self.verify_max * conv_ch * 4) as u64,
                        mw.ro_decay.device_ptr(&self.stream).0 + gates,
                        mw.ro_beta.device_ptr(&self.stream).0 + gates,
                    ]
                } else {
                    [&self.work.gdn_qkv, &self.work.gdn_decay, &self.work.gdn_beta]
                        .map(|b| b.device_ptr(&self.stream).0)
                };

                match &g.qkvz {
                    DevGdnQkvz::Merged(wqkvz) => {
                        q4e_project!(
                            self,
                            wqkvz,
                            &self.work.mixed,
                            &mut self.work.gdn_qkvz,
                            count_i32
                        );
                        let stride_u = (conv_ch + self.params.inner) as u32;
                        w4_launch!(
                            self,
                            "w4_gdn_unpack_qkvz",
                            (stride_u.div_ceil(256), count as u32, 1),
                            &self.work.gdn_qkvz,
                            &qkv_at,
                            &mut self.work.gdn_z,
                            &conv_ch_i32,
                            &inner_i32,
                            &count_i32
                        );
                    }
                    DevGdnQkvz::Split { qkv, z } => {
                        q4e_project!(
                            self,
                            qkv,
                            &self.work.mixed,
                            &mut self.work.gdn_qkv,
                            count_i32
                        );
                        q4e_project!(
                            self,
                            z,
                            &self.work.mixed,
                            &mut self.work.gdn_z,
                            count_i32
                        );
                    }
                }

                match &g.beta_alpha {
                    DevGdnBetaAlpha::Merged(wba) => {
                        q4e_project!(
                            self,
                            wba,
                            &self.work.mixed,
                            &mut self.work.gdn_ba,
                            count_i32
                        );
                        w4_launch!(
                            self,
                            "w4_gdn_gates",
                            (count as u32, 1, 1); 64,
                            &self.work.gdn_ba,
                            &self.work.dummy_f32,
                            &1i32,
                            &g.dt_bias,
                            &g.ssm_a,
                            &decay_at,
                            &beta_at,
                            &v_heads_i32
                        );
                    }
                    DevGdnBetaAlpha::Split { beta, alpha } => {
                        q4e_project!(
                            self,
                            beta,
                            &self.work.mixed,
                            &mut self.work.gdn_ba,
                            count_i32
                        );
                        q4e_project!(
                            self,
                            alpha,
                            &self.work.mixed,
                            &mut self.work.gdn_alpha,
                            count_i32
                        );
                        w4_launch!(
                            self,
                            "w4_gdn_gates",
                            (count as u32, 1, 1); 64,
                            &self.work.gdn_ba,
                            &self.work.gdn_alpha,
                            &0i32,
                            &g.dt_bias,
                            &g.ssm_a,
                            &decay_at,
                            &beta_at,
                            &v_heads_i32
                        );
                    }
                }

                let hist_off = g_idx * self.gdn_hist_elems;
                let state_off = self.hist_rec_elems + g_idx * self.gdn_state_elems;
                let snap_stride = if save_snaps && count > 1 {
                    self.snap_elems as u64
                } else {
                    0u64
                };
                {
                    let mut conv_hist = self.slots[slot_idx]
                        .recurrent_state
                        .slice_mut(hist_off..hist_off + self.gdn_hist_elems);
                    let mut snap_view = if snap_stride > 0 {
                        self.mtp_work
                            .as_mut()
                            .expect("mtp work")
                            .snap_recurrent
                            .slice_mut(hist_off..)
                    } else {
                        self.work.dummy_f32.slice_mut(..)
                    };
                    let total_heads = (2 * self.params.k_heads + self.params.v_heads) as u32;
                    let cfg_c = LaunchConfig {
                        grid_dim: (total_heads, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    if prompt_kernels {
                        let mut args_c =
                            self.stream.launch_builder(&self.functions["q4e_gdn_conv"]);
                        args_c.arg(&qkv_at);
                        args_c.arg(&mut conv_hist);
                        args_c.arg(&g.conv1d);
                        args_c.arg(&k_heads_i32);
                        args_c.arg(&v_heads_i32);
                        args_c.arg(&count_i32);
                        args_c.arg(&eps);
                        let cfg_c = LaunchConfig { block_dim: (128, 1, 1), ..cfg_c };
                        unsafe { args_c.launch(cfg_c) }.map_err(failure)?;
                    } else {
                        let mut args_c =
                            self.stream.launch_builder(&self.functions["w4_gdn_conv_l2"]);
                        args_c.arg(&qkv_at);
                        args_c.arg(&mut conv_hist);
                        args_c.arg(&g.conv1d);
                        args_c.arg(&k_heads_i32);
                        args_c.arg(&v_heads_i32);
                        args_c.arg(&state_dim_i32);
                        args_c.arg(&kern_i32);
                        args_c.arg(&count_i32);
                        args_c.arg(&eps);
                        args_c.arg(&mut snap_view);
                        args_c.arg(&snap_stride);
                        unsafe { args_c.launch(cfg_c) }.map_err(failure)?;
                    }
                }

                if save_snaps && count > 1 && self.use_gdn_ro && !keep {
                    let vmax = self.verify_max;
                    let v_heads = self.params.v_heads;
                    let qkv_off = g_idx * vmax * conv_ch;
                    let gate_off = g_idx * vmax * v_heads;
                    let mw = self.mtp_work.as_mut().expect("mtp work");
                    self.stream
                        .memcpy_dtod(
                            &self.work.gdn_qkv.slice(0..count * conv_ch),
                            &mut mw.ro_qkv.slice_mut(qkv_off..qkv_off + count * conv_ch),
                        )
                        .map_err(failure)?;
                    self.stream
                        .memcpy_dtod(
                            &self.work.gdn_decay.slice(0..count * v_heads),
                            &mut mw.ro_decay.slice_mut(gate_off..gate_off + count * v_heads),
                        )
                        .map_err(failure)?;
                    self.stream
                        .memcpy_dtod(
                            &self.work.gdn_beta.slice(0..count * v_heads),
                            &mut mw.ro_beta.slice_mut(gate_off..gate_off + count * v_heads),
                        )
                        .map_err(failure)?;
                }

                {
                    let mut gdn_state = self.slots[slot_idx]
                        .recurrent_state
                        .slice_mut(state_off..state_off + self.gdn_state_elems);
                    let state_snap_stride = if save_snaps && count > 1 {
                        if self.use_gdn_ro {
                            u64::MAX
                        } else {
                            self.snap_elems as u64
                        }
                    } else {
                        0u64
                    };
                    let mut snap_view = if state_snap_stride > 0 && state_snap_stride != u64::MAX {
                        self.mtp_work
                            .as_mut()
                            .expect("mtp work")
                            .snap_recurrent
                            .slice_mut(state_off..)
                    } else {
                        self.work.dummy_f32.slice_mut(..)
                    };
                    let cfg_u = LaunchConfig {
                        grid_dim: (
                            self.params.v_heads as u32,
                            (self.params.state_dim as u32).div_ceil(16),
                            1,
                        ),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let sd = self.params.state_dim;
                    let update_fn = if sd % 32 == 0 && sd <= 128 {
                        "w4_gdn_update_regs"
                    } else {
                        "w4_gdn_update"
                    };
                    if prompt_kernels {
                        let mut args_u =
                            self.stream.launch_builder(&self.functions["q4e_gdn_update"]);
                        args_u.arg(&qkv_at);
                        args_u.arg(&decay_at);
                        args_u.arg(&beta_at);
                        args_u.arg(&mut gdn_state);
                        args_u.arg(&mut self.work.gdn_out);
                        args_u.arg(&k_heads_i32);
                        args_u.arg(&v_heads_i32);
                        args_u.arg(&count_i32);
                        unsafe { args_u.launch(cfg_u) }.map_err(failure)?;
                    } else {
                        let mut args_u = self.stream.launch_builder(&self.functions[update_fn]);
                        args_u.arg(&qkv_at);
                        args_u.arg(&decay_at);
                        args_u.arg(&beta_at);
                        args_u.arg(&mut gdn_state);
                        args_u.arg(&mut self.work.gdn_out);
                        args_u.arg(&k_heads_i32);
                        args_u.arg(&v_heads_i32);
                        args_u.arg(&state_dim_i32);
                        args_u.arg(&count_i32);
                        args_u.arg(&mut snap_view);
                        args_u.arg(&state_snap_stride);
                        unsafe { args_u.launch(cfg_u) }.map_err(failure)?;
                    }
                }

                w4_launch!(
                    self,
                    "w4_gdn_norm_sigmoid_gate",
                    ((self.params.v_heads * count) as u32, 1, 1),
                    &mut self.work.gdn_out,
                    &g.ssm_norm.bytes,
                    &self.work.gdn_z,
                    &state_dim_i32,
                    &eps
                );

                q4e_project!(
                    self,
                    &g.ssm_out,
                    &self.work.gdn_out,
                    &mut self.work.block_out,
                    count_i32
                );
            }
            DevMixer::Qsa(qsa) => {
                let q_w = self.params.q_width();
                let heads = self.params.heads;
                let heads_i32 = heads as i32;
                let kv_heads = self.params.kv_heads;
                let kv_heads_i32 = kv_heads as i32;
                let hd = self.params.head_dim;
                let hd_i32 = hd as i32;
                let rot_i32 = self.params.rotary_dim as i32;
                let rope_base = self.params.rope_base;
                let start_pos_i32 = start_pos as i32;
                let q_idx = qsa.qsa_idx;
                let kpool = self.params.kpool;
                let use_qsa = kpool > 0 && self.params.compress_ratios[il] == kpool;

                // Update QSA indexer raw keys & newly completed pools
                let mut need_sparse = false;
                if use_qsa {
                    let idx_dim = self.params.idx_head_dim;
                    let idx_dim_i32 = idx_dim as i32;
                    let kpool_i32 = kpool as i32;

                    q4e_project_few!(
                        self,
                        &qsa.idx_k_proj,
                        &self.work.mixed,
                        &mut self.work.idx_k_batch,
                        count_i32
                    );

                    let raw_ring_i32 = self.idx_raw_ring as i32;
                    {
                        let raw_cache = &mut self.slots[slot_idx].idx_k_raw[q_idx];
                        let cfg_r = LaunchConfig {
                            grid_dim: (count as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args_r = self
                            .stream
                            .launch_builder(&self.functions["w4_qsa_store_raw_k"]);
                        args_r.arg(&self.work.idx_k_batch);
                        args_r.arg(raw_cache);
                        args_r.arg(&idx_dim_i32);
                        args_r.arg(&start_pos_i32);
                        args_r.arg(&raw_ring_i32);
                        unsafe { args_r.launch(cfg_r) }.map_err(failure)?;
                    }

                    // Completed pools before `start_pos`: `start_pos / kpool`;
                    // completed pools after `start_pos + count`: `(start_pos + count) / kpool`!
                    let prev_pools = start_pos / kpool;
                    let cur_pools = (start_pos + count) / kpool;
                    if cur_pools > prev_pools {
                        let new_pools = cur_pools - prev_pools;
                        let first_pool_i32 = prev_pools as i32;
                        let slot = &mut self.slots[slot_idx];
                        let raw_cache = &slot.idx_k_raw[q_idx];
                        let pooled_cache = &mut slot.idx_k_pooled[q_idx];
                        let cfg_b = LaunchConfig {
                            grid_dim: (new_pools as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args_b = self
                            .stream
                            .launch_builder(&self.functions["w4_qsa_build_pools"]);
                        args_b.arg(raw_cache);
                        args_b.arg(&qsa.idx_k_norm.bytes);
                        args_b.arg(pooled_cache);
                        args_b.arg(&first_pool_i32);
                        args_b.arg(&kpool_i32);
                        args_b.arg(&idx_dim_i32);
                        args_b.arg(&rot_i32);
                        args_b.arg(&eps);
                        args_b.arg(&rope_base);
                        args_b.arg(&raw_ring_i32);
                        unsafe { args_b.launch(cfg_b) }.map_err(failure)?;
                    }

                    let max_pools = self.params.idx_top_k / kpool;
                    if cur_pools > max_pools {
                        need_sparse = true;
                        let idx_heads_i32 = self.params.idx_heads as i32;
                        let n_pool_max_i32 = self.n_pool_max as i32;
                        let max_pools_i32 = max_pools as i32;
                        let sel_stride_i32 = self.sel_stride as i32;

                        q4e_project_few!(
                            self,
                            &qsa.idx_q_proj,
                            &self.work.mixed,
                            &mut self.work.idx_q_batch,
                            count_i32
                        );
                        w4_launch!(
                            self,
                            "w4_qsa_prep_q",
                            (self.params.idx_heads as u32, count as u32, 1),
                            &mut self.work.idx_q_batch,
                            &qsa.idx_q_norm.bytes,
                            &start_pos_i32,
                            &idx_heads_i32,
                            &idx_dim_i32,
                            &rot_i32,
                            &eps,
                            &rope_base
                        );

                        {
                            let pooled_cache = &self.slots[slot_idx].idx_k_pooled[q_idx];
                            let cfg_sc = LaunchConfig {
                                grid_dim: (
                                    (cur_pools as u32).div_ceil(8),
                                    count as u32,
                                    1,
                                ),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            };
                            let mut args_sc = self
                                .stream
                                .launch_builder(&self.functions["w4_qsa_score_pools"]);
                            args_sc.arg(&self.work.idx_q_batch);
                            args_sc.arg(pooled_cache);
                            args_sc.arg(&mut self.work.pool_scores);
                            args_sc.arg(&start_pos_i32);
                            args_sc.arg(&kpool_i32);
                            args_sc.arg(&idx_heads_i32);
                            args_sc.arg(&idx_dim_i32);
                            args_sc.arg(&n_pool_max_i32);
                            unsafe { args_sc.launch(cfg_sc) }.map_err(failure)?;
                        }

                        w4_launch!(
                            self,
                            "w4_qsa_select_tokens",
                            (count as u32, 1, 1),
                            &mut self.work.pool_scores,
                            &mut self.work.sel_indices,
                            &mut self.work.sel_counts,
                            &start_pos_i32,
                            &kpool_i32,
                            &max_pools_i32,
                            &n_pool_max_i32,
                            &sel_stride_i32
                        );
                    }
                }

                // Main QG / K / V projections + prep
                if self.few_packed.is_some()
                    && few_takes(qsa.wq_full.kind, qsa.wq_full.rows, qsa.wq_full.width, count_i32)
                    && matches!(qsa.wk.kind, 8 | 12 | 13)
                    && matches!(qsa.wv.kind, 8 | 12 | 13)
                {
                    few_pack!(self, &self.work.mixed, qsa.wq_full.width, count_i32);
                    few_project!(
                        self,
                        &qsa.wq_full,
                        &mut self.work.qg_full,
                        count_i32,
                        qsa.wq_full.rows
                    );
                    few_project!(self, &qsa.wk, &mut self.work.k, count_i32, qsa.wk.rows);
                    few_project!(self, &qsa.wv, &mut self.work.v, count_i32, qsa.wv.rows);
                } else if count >= 2
                    && count <= 4
                    && fast
                    && qsa.wq_full.width % 256 == 0
                    && qsa.wq_full.kind == 8
                    && qsa.wk.kind == 8
                    && qsa.wv.kind == 8
                {
                    let (gx, _, gz) = matvec_grid(
                        self.matmul,
                        8,
                        qsa.wq_full.rows + qsa.wk.rows + qsa.wv.rows,
                        1,
                        qsa.wq_full.width,
                    );
                    let kernel = match count {
                        2 => "w4_packed_qkv_q8_0_c2",
                        3 => "w4_packed_qkv_q8_0_c3",
                        _ => "w4_packed_qkv_q8_0_c4",
                    };
                    w4_launch!(
                        self,
                        kernel,
                        (gx, 1, gz),
                        &qsa.wq_full.bytes,
                        &qsa.wq_full.rows,
                        &mut self.work.qg_full,
                        &qsa.wk.bytes,
                        &qsa.wk.rows,
                        &mut self.work.k,
                        &qsa.wv.bytes,
                        &qsa.wv.rows,
                        &mut self.work.v,
                        &self.work.mixed,
                        &qsa.wq_full.width
                    );
                } else if count <= 4
                    && fast
                    && qsa.wq_full.width % 256 == 0
                    && matches!(qsa.wq_full.kind, 8 | 12 | 13 | 14 | 42)
                    && matches!(qsa.wk.kind, 8 | 12 | 13 | 14 | 42)
                    && matches!(qsa.wv.kind, 8 | 12 | 13 | 14 | 42)
                {
                    let (gx, _, gz) = matvec_grid(
                        self.matmul,
                        qsa.wq_full.kind,
                        qsa.wq_full.rows + qsa.wk.rows + qsa.wv.rows,
                        1,
                        qsa.wq_full.width,
                    );
                    w4_launch!(
                        self,
                        "w4_packed_qkv_rows",
                        (gx, count as u32, gz),
                        &qsa.wq_full.bytes,
                        &qsa.wq_full.kind,
                        &qsa.wq_full.rows,
                        &mut self.work.qg_full,
                        &qsa.wk.bytes,
                        &qsa.wk.kind,
                        &qsa.wk.rows,
                        &mut self.work.k,
                        &qsa.wv.bytes,
                        &qsa.wv.kind,
                        &qsa.wv.rows,
                        &mut self.work.v,
                        &self.work.mixed,
                        &qsa.wq_full.width
                    );
                } else {
                    q4e_project!(
                        self,
                        &qsa.wq_full,
                        &self.work.mixed,
                        &mut self.work.qg_full,
                        count_i32
                    );
                    q4e_project!(self, &qsa.wk, &self.work.mixed, &mut self.work.k, count_i32);
                    q4e_project!(self, &qsa.wv, &self.work.mixed, &mut self.work.v, count_i32);
                }

                {
                    let slot = &mut self.slots[slot_idx];
                    let k_cache = &mut slot.keys[q_idx];
                    let v_cache = &mut slot.values[q_idx];
                    let cfg_d = LaunchConfig {
                        grid_dim: ((heads + kv_heads) as u32, count as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut args_d = self
                        .stream
                        .launch_builder(&self.functions["w4_qwen4_dense_prep"]);
                    args_d.arg(&self.work.qg_full);
                    args_d.arg(&self.work.k);
                    args_d.arg(&self.work.v);
                    args_d.arg(&qsa.q_norm.bytes);
                    args_d.arg(&qsa.k_norm.bytes);
                    args_d.arg(&mut self.work.q);
                    args_d.arg(&mut self.work.q_gate);
                    args_d.arg(k_cache);
                    args_d.arg(v_cache);
                    args_d.arg(&start_pos_i32);
                    args_d.arg(&heads_i32);
                    args_d.arg(&kv_heads_i32);
                    args_d.arg(&hd_i32);
                    args_d.arg(&rot_i32);
                    args_d.arg(&eps);
                    args_d.arg(&rope_base);
                    unsafe { args_d.launch(cfg_d) }.map_err(failure)?;
                }

                {
                    let k_cache = &self.slots[slot_idx].keys[q_idx];
                    let v_cache = &self.slots[slot_idx].values[q_idx];
                    let split_rows = count <= MOE_GROUP && start_pos + 1 > 16;
                    let tensor_cores = count >= PREFILL_KERNEL_MIN_TOKENS
                        && self.int8_prefill.is_some()
                        && self.kv_format == KvFormat::F16
                        && hd == 256
                        && heads == 8 * kv_heads
                        && (!need_sparse || kpool == 4)
                        && self.functions.contains_key("q4e_attend_dense");
                    if tensor_cores {
                        let blocks = (count as u32).div_ceil(PREFILL_ATTN_TOKENS);
                        let sel_stride_i32 = self.sel_stride as i32;
                        if need_sparse {
                            let n_pool_max_i32 = self.n_pool_max as i32;
                            w4_launch!(
                                self,
                                "q4e_merge_pools",
                                (blocks, 1, 1),
                                &mut self.work.pool_scores,
                                &mut self.work.sel_indices,
                                &mut self.work.sel_counts,
                                &start_pos_i32,
                                &count_i32,
                                &n_pool_max_i32,
                                &sel_stride_i32
                            );
                        }
                        let scale = 1.0 / (hd as f32).sqrt();
                        let mut args_t = self.stream.launch_builder(
                            &self.functions
                                [if need_sparse { "q4e_attend_pooled" } else { "q4e_attend_dense" }],
                        );
                        args_t.arg(&self.work.q);
                        args_t.arg(k_cache);
                        args_t.arg(v_cache);
                        args_t.arg(&mut self.work.attended);
                        args_t.arg(&heads_i32);
                        args_t.arg(&kv_heads_i32);
                        args_t.arg(&start_pos_i32);
                        args_t.arg(&count_i32);
                        args_t.arg(&scale);
                        if need_sparse {
                            args_t.arg(&self.work.sel_indices);
                            args_t.arg(&self.work.sel_counts);
                            args_t.arg(&sel_stride_i32);
                        }
                        let cfg_t = LaunchConfig {
                            grid_dim: (blocks, kv_heads as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: PREFILL_ATTN_SHARED,
                        };
                        unsafe { args_t.launch(cfg_t) }.map_err(failure)?;
                    } else if need_sparse && !split_rows {
                        let sel_stride_i32 = self.sel_stride as i32;
                        let cfg_i = LaunchConfig {
                            grid_dim: (heads as u32, count as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args_i = self
                            .stream
                            .launch_builder(&self.functions["w4_qsa_attend_indexed"]);
                        args_i.arg(&self.work.q);
                        args_i.arg(k_cache);
                        args_i.arg(v_cache);
                        args_i.arg(&self.work.sel_indices);
                        args_i.arg(&self.work.sel_counts);
                        args_i.arg(&sel_stride_i32);
                        args_i.arg(&mut self.work.attended);
                        args_i.arg(&heads_i32);
                        args_i.arg(&kv_heads_i32);
                        args_i.arg(&hd_i32);
                        unsafe { args_i.launch(cfg_i) }.map_err(failure)?;
                    } else if split_rows {
                        // Decode attention per row (MTP verify, short chunks): row r is
                        // the query at position start_pos + r, launched in one grid.
                        let pos_i32 = start_pos as i32;
                        let max_splits =
                            (start_pos + count).div_ceil(16).clamp(1, ATTN_MAX_SPLITS);
                        let max_splits_i32 = max_splits as i32;
                        let cfg_s = LaunchConfig {
                            grid_dim: (heads as u32, max_splits as u32, count as u32),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args_s = self
                            .stream
                            .launch_builder(&self.functions[if need_sparse {
                                "w4_qsa_attend_split"
                            } else {
                                "w4_attend_split_decode"
                            }]);
                        args_s.arg(&self.work.q);
                        args_s.arg(k_cache);
                        args_s.arg(v_cache);
                        args_s.arg(&mut self.work.attn_partials);
                        args_s.arg(&heads_i32);
                        args_s.arg(&kv_heads_i32);
                        args_s.arg(&hd_i32);
                        args_s.arg(&pos_i32);
                        args_s.arg(&max_splits_i32);
                        let sel_stride_i32 = self.sel_stride as i32;
                        if need_sparse {
                            args_s.arg(&self.work.sel_indices);
                            args_s.arg(&self.work.sel_counts);
                            args_s.arg(&sel_stride_i32);
                        }
                        unsafe { args_s.launch(cfg_s) }.map_err(failure)?;

                        let combine_splits = if count == 1 {
                            max_splits_i32
                        } else {
                            -(pos_i32 + 1)
                        };
                        w4_launch!(
                            self,
                            "w4_attend_combine_decode",
                            (heads as u32, count as u32, 1),
                            &self.work.attn_partials,
                            &mut self.work.attended,
                            &hd_i32,
                            &combine_splits,
                            &0i32
                        );
                    } else {
                        let cfg_b = LaunchConfig {
                            grid_dim: (heads as u32, count as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args_b = self
                            .stream
                            .launch_builder(&self.functions["w4_nope_attend_batch"]);
                        args_b.arg(&self.work.q);
                        args_b.arg(k_cache);
                        args_b.arg(v_cache);
                        args_b.arg(&mut self.work.attended);
                        args_b.arg(&heads_i32);
                        args_b.arg(&kv_heads_i32);
                        args_b.arg(&hd_i32);
                        args_b.arg(&start_pos_i32);
                        unsafe { args_b.launch(cfg_b) }.map_err(failure)?;
                    }
                }

                let tot_q = (count * q_w) as i32;
                w4_launch!(
                    self,
                    "w4_sigmoid_mul",
                    ((tot_q as u32).div_ceil(256), 1, 1),
                    &mut self.work.attended,
                    &self.work.q_gate,
                    &tot_q
                );
                q4e_project!(
                    self,
                    &qsa.wo,
                    &self.work.attended,
                    &mut self.work.block_out,
                    count_i32
                );
            }
        }

        let mut res_hc = self.work.res_hc.slice_mut(row0 * hc_dim..(row0 + count) * hc_dim);
        w4_launch!(
            self,
            "w4_hc_post_combine",
            ((w as u32).div_ceil(256), hc as u32, count as u32),
            &mut res_hc,
            &self.work.block_out,
            &self.work.hc_inject,
            &w_i32,
            &hc_i32
        );
        Ok(())
    }

    fn run_layer_ffn(&mut self, il: usize, count: usize) -> Result<()> {
        let count_i32 = count as i32;
        let w = self.params.width;
        let w_i32 = w as i32;
        let hc = self.params.hc;
        let hc_i32 = hc as i32;
        let fast = self.matmul.f32_tiled();

        // 2. FFN HC pre-mix -> `self.work.mixed` + `self.work.hc_inject`
        for first in (0..count).step_by(self.attn_window) {
            let n = self.attn_window.min(count - first);
            self.run_hc_mix_gpu(il, true, first, first, n)?;
        }

        match &self.layers[il].ffn {
            DevFfn::Dense { gate, up, down } => {
                let ff_elems = count_i32 * gate.rows;
                q4e_project_few!(
                    self,
                    gate,
                    &self.work.mixed,
                    &mut self.work.ffn_gate,
                    count_i32
                );
                q4e_project_few!(self, up, &self.work.mixed, &mut self.work.ffn_up, count_i32);
                w4_launch!(
                    self,
                    "w4_swiglu",
                    ((ff_elems as u32).div_ceil(256), 1, 1),
                    &mut self.work.ffn_gate,
                    &self.work.ffn_up,
                    &ff_elems
                );
                q4e_project_few!(
                    self,
                    down,
                    &self.work.ffn_gate,
                    &mut self.work.block_out,
                    count_i32
                );
            }
            DevFfn::Moe {
                router,
                store,
                shared,
            } => {
                let n_exp_i32 = self.params.n_expert as i32;
                let k_used = self.params.n_expert_used;
                let k_used_i32 = k_used as i32;
                let n_ff_exp = self.params.n_ff_exp;
                let n_ff_exp_i32 = n_ff_exp as i32;
                let w_scale = self.params.expert_weights_scale;
                let zero_eps = 0.0f32;
                let moe_kernel = if fast { "w4_matvec_fast" } else { "matvec" };

                if shared.is_some() && self.use_side_stream {
                    self.side_ready.record(&self.stream).map_err(failure)?;
                }
                if count <= FEW_TOKENS as usize
                    && self.few_packed.is_some()
                    && (router.kind, router.width) == (0, FEW_MOE_WIDTH)
                {
                    w4_launch!(
                        self,
                        "q4e_few_f32",
                        (router.rows as u32, 1, 1),
                        &router.bytes,
                        &self.work.mixed,
                        &mut self.work.router_logits,
                        &router.rows
                    );
                } else {
                    q4e_project_few!(
                        self,
                        router,
                        &self.work.mixed,
                        &mut self.work.router_logits,
                        count_i32
                    );
                }
                w4_launch!(
                    self,
                    "w4_moe_router_topk",
                    (count as u32, 1, 1); 32,
                    &self.work.router_logits,
                    &self.work.dummy_f32,
                    &0i32,
                    &mut self.work.selected_ids,
                    &mut self.work.selected_weights,
                    &n_exp_i32,
                    &k_used_i32,
                    &1i32,
                    &1i32,
                    &w_scale,
                    &zero_eps
                );
                if let Some(trace) = self.expert_trace.as_mut()
                    && let Some(moe_idx) = trace.moe_layer_idx[il]
                {
                    let n_sel = count * k_used;
                    let dst_off = if moe_idx < trace.n_trunk_moe {
                        moe_idx * n_sel
                    } else {
                        0
                    };
                    self.stream
                        .memcpy_dtod(
                            &self.work.selected_ids.slice(0..n_sel),
                            &mut trace.dev_buf.slice_mut(dst_off..dst_off + n_sel),
                        )
                        .map_err(failure)?;
                }
                if ((matches!(store, DevExpertStore::Offloaded { .. }) && !self.gpu_owns_cache)
                    || self.dump_profile.is_some())
                    && let Some(counts) = self.expert_counts.as_mut()
                {
                    let n_sel = count_i32 * k_used_i32;
                    let ne = self.params.n_expert;
                    let mut counts_l = counts.slice_mut(il * ne..(il + 1) * ne);
                    let cfg = LaunchConfig {
                        grid_dim: ((n_sel as u32).div_ceil(256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut args = self.stream.launch_builder(&self.functions["w4_expert_count"]);
                    args.arg(&self.work.selected_ids).arg(&n_sel).arg(&mut counts_l);
                    unsafe { args.launch(cfg) }.map_err(failure)?;
                }

                // (kind, width, rows) of gate, up and down, for either expert layout.
                let split_shapes = match store {
                    DevExpertStore::Device {
                        experts: DevMoeExperts::Split { gate, up },
                        down_exps,
                    } => Some([gate, up, down_exps].map(|t| (t.kind, t.width, t.rows))),
                    DevExpertStore::Offloaded { cache, fused: false }
                        if cache.tensors.len() == 3 =>
                    {
                        let t = &cache.tensors;
                        Some([0, 1, 2].map(|i| (t[i].kind, t[i].width, t[i].rows)))
                    }
                    _ => None,
                };
                let use_few_moe = fast
                    && count <= FEW_TOKENS as usize
                    && self.few_moe.is_some()
                    && split_shapes.is_some_and(few_moe_takes);
                let use_bell = count <= MOE_GROUP
                    && matches!(store, DevExpertStore::Offloaded { .. })
                    && self.cpu_bell.is_some()
                    && self.bell_seq.is_some();
                let use_tier = !use_bell
                    && matches!(store, DevExpertStore::Offloaded { .. })
                    && self.expert_tier.is_some();
                if use_tier
                    && let DevExpertStore::Offloaded { cache, .. } = store
                {
                    if cache.wait_swaps(&self.stream)? {
                        self.rebalanced_this_step = true;
                    }
                    let tier = self.expert_tier.as_ref().expect("expert_tier");
                    let hdr_dptr = tier.header_dptr();
                    let miss_list_dptr = tier.miss_list_dptr();
                    let tier_seq = self.tier_seq.as_mut().expect("tier_seq");
                    let n_sel_i32 = (count * k_used) as i32;
                    let il_i32 = il as i32;
                    let base0 = &cache.tensors[0].ptrs;
                    let cfg = LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut args = self.stream.launch_builder(&self.functions["w4_tier_ring"]);
                    args.arg(base0)
                        .arg(&self.work.selected_ids)
                        .arg(&n_sel_i32)
                        .arg(&n_exp_i32)
                        .arg(&il_i32)
                        .arg(&hdr_dptr)
                        .arg(&miss_list_dptr)
                        .arg(tier_seq);
                    unsafe { args.launch(cfg) }.map_err(failure)?;
                }

                let few_cache = match self.few_moe.as_ref() {
                    Some(few) if self.gpu_owns_cache => {
                        few.cache.device_ptr(&self.stream).0
                            + (il * GPU_CACHE_WORDS * size_of::<u64>()) as u64
                    }
                    _ => 0u64,
                };
                if use_few_moe {
                    if let DevExpertStore::Offloaded { cache, .. } = store
                        && cache.wait_swaps(&self.stream)?
                    {
                        self.rebalanced_this_step = true;
                    }
                    let few = self.few_moe.as_mut().expect("checked few_moe");
                    let n_sel_i32 = (count * k_used) as i32;
                    let (cold_ptrs, gpu_share) = match store {
                        DevExpertStore::Offloaded { cache, .. } if use_bell => {
                            let gate = &cache.tensors[0];
                            // Experts on the SSD have no address of their own for the GPU.
                            let share = if gate.is_tiered() { 0 } else { BELL_GPU_SHARE };
                            (gate.bell_ptrs().device_ptr(&self.stream).0, share)
                        }
                        _ => (0u64, 256i32),
                    };
                    w4_launch!(
                        self,
                        "q4e_few_moe_group",
                        (1, 1, 1); 256,
                        &self.work.selected_ids,
                        &mut few.groups,
                        &n_sel_i32,
                        &k_used_i32,
                        &cold_ptrs,
                        &self.zero_dptr,
                        &gpu_share,
                        &few_cache
                    );
                }

                if use_bell
                    && let DevExpertStore::Offloaded { cache, .. } = store
                {
                    if cache.wait_swaps(&self.stream)? {
                        self.rebalanced_this_step = true;
                    }
                    let bell = self.cpu_bell.as_ref().expect("cpu_bell");
                    let bell_dptr = bell.header_dptr();
                    let hx_dptr = bell.h_x_dptr();
                    let zero_dptr = self.zero_dptr;
                    let il_i32 = il as i32;
                    let on_cpu = match self.few_moe.as_ref().filter(|_| use_few_moe) {
                        Some(few) => few.groups.device_ptr(&self.stream).0
                            + (count * k_used * FewMoe::GROUP_INTS * size_of::<i32>()) as u64,
                        None => 0,
                    };
                    let gate_zptrs = cache.tensors[0].bell_ptrs();
                    let bell_seq = self.bell_seq.as_mut().expect("bell_seq");
                    let cfg = LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut args = self.stream.launch_builder(&self.functions["w4_bell_ring"]);
                    args.arg(gate_zptrs)
                        .arg(&zero_dptr)
                        .arg(&self.work.selected_ids)
                        .arg(&self.work.selected_weights)
                        .arg(&n_exp_i32)
                        .arg(&k_used_i32)
                        .arg(&il_i32)
                        .arg(&self.work.mixed)
                        .arg(&hx_dptr)
                        .arg(&w_i32)
                        .arg(&count_i32)
                        .arg(&bell_dptr)
                        .arg(bell_seq)
                        .arg(&on_cpu);
                    unsafe { args.launch(cfg) }.map_err(failure)?;
                }

                let has_shexp = shared.is_some();
                // On a queue of its own while the routed experts run: both leave parts of the GPU
                // idle. It shares no buffer with `q4e_few_moe_*`.
                let beside = use_few_moe && has_shexp && self.use_side_stream;
                if beside {
                    self.side_stream.wait(&self.side_ready).map_err(failure)?;
                    std::mem::swap(&mut self.stream, &mut self.side_stream);
                }
                let launched = (|| -> Result<()> {
                    if let Some(sh) = shared {
                        if count >= 2
                            && count <= 4
                            && fast
                            && sh.gate.kind == 8
                            && sh.up.kind == 8
                            && sh.gate.width == sh.up.width
                            && sh.gate.rows == sh.up.rows
                            && sh.gate.width % 256 == 0
                        {
                            let (gx, _, gz) = matvec_grid(
                                self.matmul,
                                8,
                                sh.gate.rows,
                                1,
                                sh.gate.width,
                            );
                            let kernel = match count {
                                2 => "w4_packed_gate_up_q8_0_c2",
                                3 => "w4_packed_gate_up_q8_0_c3",
                                _ => "w4_packed_gate_up_q8_0_c4",
                            };
                            w4_launch!(
                                self,
                                kernel,
                                (gx, 1, gz),
                                &sh.gate.bytes,
                                &sh.up.bytes,
                                &self.work.mixed,
                                &mut self.work.ffn_gate,
                                &sh.gate.width,
                                &sh.gate.rows
                            );
                        } else if count <= 4
                            && fast
                            && sh.gate.kind == sh.up.kind
                            && sh.gate.width == sh.up.width
                            && sh.gate.rows == sh.up.rows
                            && sh.gate.width % 256 == 0
                            && matches!(sh.gate.kind, 8 | 12 | 13 | 14 | 42)
                        {
                            let (gx, _, gz) = matvec_grid(
                                self.matmul,
                                sh.gate.kind,
                                sh.gate.rows,
                                1,
                                sh.gate.width,
                            );
                            let sh_batched = if count > 1 { 1i32 } else { 0i32 };
                            w4_launch!(
                                self,
                                "w4_packed_gate_up_rows",
                                (gx, count as u32, gz),
                                &sh.gate.bytes,
                                &sh.gate.kind,
                                &sh.up.bytes,
                                &sh.up.kind,
                                &self.work.mixed,
                                &mut self.work.ffn_gate,
                                &sh.gate.width,
                                &sh.gate.rows,
                                &self.work.zero_ids,
                                &0i32,
                                &sh_batched
                            );
                        } else {
                            let sh_elems = count_i32 * sh.gate.rows;
                            q4e_project!(
                                self,
                                &sh.gate,
                                &self.work.mixed,
                                &mut self.work.ffn_gate,
                                count_i32
                            );
                            q4e_project!(
                                self,
                                &sh.up,
                                &self.work.mixed,
                                &mut self.work.ffn_up,
                                count_i32
                            );
                            w4_launch!(
                                self,
                                "w4_swiglu",
                                ((sh_elems as u32).div_ceil(256), 1, 1),
                                &mut self.work.ffn_gate,
                                &self.work.ffn_up,
                                &sh_elems
                            );
                        }
                        q4e_project!(
                            self,
                            &sh.down,
                            &self.work.ffn_gate,
                            &mut self.work.shexp_out,
                            count_i32
                        );
                        q4e_project!(
                            self,
                            &sh.gate_inp,
                            &self.work.mixed,
                            &mut self.work.shexp_gate,
                            count_i32
                        );
                    }
                    Ok(())
                })();
                if beside {
                    std::mem::swap(&mut self.stream, &mut self.side_stream);
                    self.side_done.record(&self.side_stream).map_err(failure)?;
                }
                launched?;

                let count_grouped = count;
                let grouped_ok = fast
                    && !use_bell
                    && count_grouped >= 8
                    && self.params.n_expert <= 1024
                    && count_grouped * k_used <= self.work.exp_sel.len();
                // UD-IQ1_S expert kinds (IQ2_XXS 16, IQ2_XS 17, IQ1_S 19, IQ1_M 29). The
                // grouped kernels reproduce the per-chunk kernels' `warps == 1` reduction,
                // so require `matvec_warps_per_row == 1` at the smallest chunk (`k_used`
                // selections); warps never grow with more selections.
                let ud_warps1 = |kind: i32, rows: i32, width: i32| {
                    matches!(kind, 16 | 17 | 19 | 29)
                        && width % 256 == 0
                        && crate::cuda::matvec_warps_per_row(
                            kind,
                            rows as u32,
                            k_used as u32,
                            width as u32,
                        ) == 1
                };
                let ud_gate_up_ok = |gk: i32, uk: i32, gw: i32, uw: i32, gr: i32, ur: i32| {
                    gk == uk && gw == uw && gr == ur && ud_warps1(gk, gr, gw)
                };
                let use_grouped_ud = grouped_ok
                    && self.q4e_ud_grouped
                    && match store {
                        DevExpertStore::Device {
                            experts: DevMoeExperts::Split { gate, up },
                            down_exps,
                        } => {
                            ud_gate_up_ok(
                                gate.kind, up.kind, gate.width, up.width, gate.rows, up.rows,
                            ) && ud_warps1(down_exps.kind, down_exps.rows, down_exps.width)
                                && gate.rows as usize == n_ff_exp
                                && down_exps.width as usize == n_ff_exp
                                && down_exps.rows as usize == w
                        }
                        DevExpertStore::Offloaded { cache, fused: false }
                            if cache.tensors.len() == 3 =>
                        {
                            let (g, u, d) = (&cache.tensors[0], &cache.tensors[1], &cache.tensors[2]);
                            ud_gate_up_ok(g.kind, u.kind, g.width, u.width, g.rows, u.rows)
                                && ud_warps1(d.kind, d.rows, d.width)
                                && g.rows as usize == n_ff_exp
                                && d.width as usize == n_ff_exp
                                && d.rows as usize == w
                        }
                        _ => false,
                    };
                // Q8_0: the per-group path below gives a row more than one warp when few
                // selections run together, which adds in another order. Only full groups of
                // `MOE_GROUP` tokens are grouped here; the 1-3 tokens left take that path.
                let q8_warps1 = |t: &super::expert_cache::OffloadTensor| {
                    t.kind == 8
                        && Q8_GROUPED_WIDTHS.contains(&t.width)
                        && crate::cuda::matvec_warps_per_row(
                            t.kind,
                            t.rows as u32,
                            (MOE_GROUP * k_used) as u32,
                            t.width as u32,
                        ) == 1
                };
                let use_grouped_q8 = grouped_ok
                    && matches!(
                        store,
                        DevExpertStore::Offloaded { cache, fused: false }
                        if cache.tensors.len() == 3
                            && cache.tensors.iter().all(q8_warps1)
                            && cache.tensors[0].width == cache.tensors[1].width
                            && cache.tensors[0].rows == cache.tensors[1].rows
                    );
                let use_grouped_prefill = use_grouped_q8 || grouped_ok
                    && matches!(
                        store,
                        DevExpertStore::Offloaded { cache, fused: false }
                        if cache.tensors.len() == 3
                            && matches!(cache.tensors[0].kind, 21 | 23)
                            && cache.tensors[0].kind == cache.tensors[1].kind
                            && matches!(cache.tensors[2].kind, 12 | 23)
                            && cache.tensors[0].width == cache.tensors[1].width
                            && cache.tensors[0].rows == cache.tensors[1].rows
                            && cache.tensors[0].width % 256 == 0
                            && cache.tensors[2].width % 256 == 0
                    );
                let use_int8_moe = grouped_ok
                    && count >= INT8_MOE_MIN_TOKENS
                    && count * k_used * w <= self.work.moe_downs.len()
                    && self.int8_prefill.as_ref().is_some_and(|work| {
                        work.holds(w_i32, count) && work.holds(n_ff_exp as i32, count * k_used)
                    })
                    // Experts still in host memory then stay on the f32 kernels, which read
                    // each once.
                    && (matches!(store, DevExpertStore::Device { .. })
                        || use_grouped_ud
                        || use_grouped_prefill)
                    && split_shapes.is_some_and(|[gate, up, down]| {
                        int8_moe_kind(gate.0)
                            && int8_moe_kind(down.0)
                            && gate == up
                            && gate.1 % 256 == 0
                            && down.1 % 256 == 0
                            && (gate.1 as usize, gate.2 as usize) == (w, n_ff_exp)
                            && (down.1 as usize, down.2 as usize) == (n_ff_exp, w)
                    });
                let count_grouped = if use_int8_moe {
                    count
                } else if use_grouped_q8 {
                    count - count % MOE_GROUP
                } else {
                    count_grouped
                };

                if use_tier
                    && let DevExpertStore::Offloaded { cache, .. } = store
                {
                    let tier = self.expert_tier.as_ref().expect("expert_tier");
                    let hdr_dptr = tier.header_dptr();
                    let miss_list_dptr = tier.miss_list_dptr();
                    let miss_dptrs_dptr = tier.miss_dptrs_dptr();
                    let fallback_dptr = tier.fallback_dptr();
                    let tier_seq = self.tier_seq.as_ref().expect("tier_seq");
                    let n_tensors = cache.tensors.len();
                    let n_tensors_i32 = n_tensors as i32;
                    let base0 = &cache.tensors[0].ptrs;
                    let base1 = &cache.tensors[1].ptrs;
                    let base2 = if n_tensors >= 3 {
                        &cache.tensors[2].ptrs
                    } else {
                        &cache.tensors[1].ptrs
                    };
                    let off0 = cache.tensors[0].slot_offset() as u64;
                    let off1 = cache.tensors[1].slot_offset() as u64;
                    let off2 = if n_tensors >= 3 {
                        cache.tensors[2].slot_offset() as u64
                    } else {
                        0u64
                    };
                    let eff = self.tier_eff_ptrs.as_mut().expect("tier_eff_ptrs");
                    let (e0, rest) = eff.split_at_mut(1);
                    let (e1, e2) = rest.split_at_mut(1);
                    let cfg = LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut args = self.stream.launch_builder(&self.functions["w4_tier_wait"]);
                    args.arg(&hdr_dptr)
                        .arg(&miss_list_dptr)
                        .arg(&miss_dptrs_dptr)
                        .arg(tier_seq)
                        .arg(&fallback_dptr)
                        .arg(base0)
                        .arg(base1)
                        .arg(base2)
                        .arg(&mut e0[0])
                        .arg(&mut e1[0])
                        .arg(&mut e2[0])
                        .arg(&off0)
                        .arg(&off1)
                        .arg(&off2)
                        .arg(&n_tensors_i32)
                        .arg(&n_exp_i32);
                    unsafe { args.launch(cfg) }.map_err(failure)?;
                }

                // Also for the other kernels: this layer's slots may be lent.
                let prefetched = match self.expert_prefetch.as_mut() {
                    Some(experts) if count >= PREFETCH_MIN_TOKENS => experts
                        .take(il, &split_caches(&self.layers), &self.stream)?
                        .filter(|_| use_int8_moe),
                    _ => None,
                };

                let group = if fast { MOE_GROUP } else { 1 };
                let start_t0 = if use_int8_moe || use_grouped_ud || use_grouped_prefill {
                    if let DevExpertStore::Offloaded { cache, .. } = store
                        && cache.wait_swaps(&self.stream)?
{
                        self.rebalanced_this_step = true;
                    }
                    let n_sel_i32 = (count_grouped * k_used) as i32;
                    let offloaded = matches!(store, DevExpertStore::Offloaded { .. });
                    let passes: &[MoePass] = match (use_int8_moe, offloaded) {
                        (true, true) => &[MoePass::Int8Resident, MoePass::F32Host],
                        (true, false) => &[MoePass::Int8All],
                        (false, _) => &[MoePass::F32All],
                    };
                    for &pass in passes {
                        if let Some(tables) = &prefetched {
                            let place = if pass == MoePass::Int8Resident {
                                super::expert_prefetch::IN_VRAM
                            } else {
                                super::expert_prefetch::IN_HOST
                            };
                            let place_end = place + 1;
                            w4_launch!(
                                self,
                                "q4e_group_moe_ids_where",
                                (1, 1, 1); 256,
                                &self.work.selected_ids,
                                &mut self.work.exp_off,
                                &mut self.work.exp_sel,
                                &n_exp_i32,
                                &n_sel_i32,
                                &tables.place,
                                &place,
                                &place_end,
                                &1i32
                            );
                        } else if let DevExpertStore::Offloaded { cache, .. } = store
                            && matches!(pass, MoePass::Int8Resident | MoePass::F32Host)
                        {
                            let slots = cache.tensors[0].slot_range();
                            let inside = i32::from(pass == MoePass::Int8Resident);
                            let table = match self.tier_eff_ptrs.as_ref().filter(|_| use_tier) {
                                Some(eff) => &eff[0],
                                None => &cache.tensors[0].ptrs,
                            };
                            w4_launch!(
                                self,
                                "q4e_group_moe_ids_where",
                                (1, 1, 1); 256,
                                &self.work.selected_ids,
                                &mut self.work.exp_off,
                                &mut self.work.exp_sel,
                                &n_exp_i32,
                                &n_sel_i32,
                                table,
                                &slots.start,
                                &slots.end,
                                &inside
                            );
                        } else {
                            w4_launch!(
                                self,
                                "q4e_group_moe_ids",
                                (1, 1, 1); 256,
                                &self.work.selected_ids,
                                &mut self.work.exp_off,
                                &mut self.work.exp_sel,
                                &n_exp_i32,
                                &n_sel_i32
                            );
                        }
                        if matches!(pass, MoePass::Int8All | MoePass::Int8Resident) {
                            let shapes = split_shapes.expect("use_int8_moe checked the shapes");
                            let [gate, _, down] = shapes;
                            // Whole tensors in VRAM, or one pointer per expert; 0 for the other.
                            let (data, tables) = match store {
                                DevExpertStore::Device {
                                    experts: DevMoeExperts::Split { gate, up },
                                    down_exps,
                                } => (
                                    [gate, up, down_exps].map(|t| t.bytes.device_ptr(&self.stream).0),
                                    [0u64; 3],
                                ),
                                DevExpertStore::Offloaded { .. } if prefetched.is_some() => {
                                    ([0u64; 3], prefetched.as_ref().map_or([0; 3], |t| t.ptrs))
                                }
                                DevExpertStore::Offloaded { cache, .. } => {
                                    let eff = self.tier_eff_ptrs.as_ref().filter(|_| use_tier);
                                    let table = |i: usize| match eff {
                                        Some(eff) => eff[i].device_ptr(&self.stream).0,
                                        None => cache.tensors[i].ptrs.device_ptr(&self.stream).0,
                                    };
                                    ([0u64; 3], [table(0), table(1), table(2)])
                                }
                                DevExpertStore::Device { .. } => unreachable!("checked Split"),
                            };
                            let int8 = self.int8_prefill.as_mut().expect("checked int8_prefill");
                            let n_expert = self.params.n_expert as u32;
                            let plane = count_grouped as i32 * gate.1;
                            int8.quantize_pair(&self.stream, &self.functions, &self.work.mixed, plane)?;
                            w4_launch!(
                                self,
                                "q4e_int8_moe_gate_up",
                                ((gate.2 as u32).div_ceil(INT8_MOE_GU_ROWS_PER_CTA), n_expert, 1); 256,
                                &data[0],
                                &data[1],
                                &tables[0],
                                &tables[1],
                                &gate.0,
                                &int8.values,
                                &int8.scales,
                                &int8.sums,
                                &plane,
                                &mut self.work.moe_acts,
                                &gate.1,
                                &gate.2,
                                &self.work.exp_off,
                                &self.work.exp_sel,
                                &k_used_i32
                            );
                            let plane = n_sel_i32 * down.1;
                            int8.quantize_pair(&self.stream, &self.functions, &self.work.moe_acts, plane)?;
                            w4_launch!(
                                self,
                                "q4e_int8_moe_down",
                                ((down.2 as u32).div_ceil(INT8_MOE_DN_ROWS_PER_CTA), n_expert, 1); 256,
                                &data[2],
                                &tables[2],
                                &down.0,
                                &int8.values,
                                &int8.scales,
                                &int8.sums,
                                &plane,
                                &mut self.work.moe_downs,
                                &down.1,
                                &down.2,
                                &self.work.exp_off,
                                &self.work.exp_sel
                            );
                            if let Some(experts) = self.expert_prefetch.as_mut()
                                && count >= PREFETCH_MIN_TOKENS
                                && il + 1 < self.params.layers
                            {
                                experts.start(il + 1, &split_caches(&self.layers), &self.stream)?;
                            }
                        } else if use_grouped_ud {
                            let n_ff_rows = n_ff_exp as i32;
                            let gu_grid = (
                                (n_ff_rows as u32).div_ceil(UD_GU_ROWS_PER_CTA),
                                self.params.n_expert as u32,
                                1,
                            );
                            let dn_grid = (
                                (w as u32).div_ceil(UD_DN_ROWS_PER_CTA),
                                self.params.n_expert as u32,
                                1,
                            );
                            match store {
                                DevExpertStore::Device {
                                    experts: DevMoeExperts::Split { gate, up },
                                    down_exps,
                                } => {
                                    w4_launch!(
                                        self,
                                        "q4e_grouped_ud_gate_up",
                                        gu_grid,
                                        &gate.bytes,
                                        &up.bytes,
                                        &gate.kind,
                                        &self.work.mixed,
                                        &mut self.work.moe_acts,
                                        &gate.width,
                                        &gate.rows,
                                        &self.work.exp_off,
                                        &self.work.exp_sel,
                                        &k_used_i32
                                    );
                                    w4_launch!(
                                        self,
                                        "q4e_grouped_ud_down",
                                        dn_grid,
                                        &down_exps.bytes,
                                        &down_exps.kind,
                                        &self.work.moe_acts,
                                        &mut self.work.moe_downs,
                                        &down_exps.width,
                                        &down_exps.rows,
                                        &self.work.exp_off,
                                        &self.work.exp_sel
                                    );
                                }
                                DevExpertStore::Offloaded { cache, .. } => {
                                    let (gate, up, down) =
                                        (&cache.tensors[0], &cache.tensors[1], &cache.tensors[2]);
                                    let (gate_ptrs, up_ptrs, down_ptrs) = if use_tier {
                                        let eff = self.tier_eff_ptrs.as_ref().expect("tier_eff_ptrs");
                                        (&eff[0], &eff[1], &eff[2])
                                    } else {
                                        (&gate.ptrs, &up.ptrs, &down.ptrs)
                                    };
                                    w4_launch!(
                                        self,
                                        "q4e_grouped_ud_gate_up_ptrs",
                                        gu_grid,
                                        gate_ptrs,
                                        up_ptrs,
                                        &gate.kind,
                                        &self.work.mixed,
                                        &mut self.work.moe_acts,
                                        &gate.width,
                                        &gate.rows,
                                        &self.work.exp_off,
                                        &self.work.exp_sel,
                                        &k_used_i32
                                    );
                                    w4_launch!(
                                        self,
                                        "q4e_grouped_ud_down_ptrs",
                                        dn_grid,
                                        down_ptrs,
                                        &down.kind,
                                        &self.work.moe_acts,
                                        &mut self.work.moe_downs,
                                        &down.width,
                                        &down.rows,
                                        &self.work.exp_off,
                                        &self.work.exp_sel
                                    );
                                }
                                DevExpertStore::Device { .. } => unreachable!("use_grouped_ud checked Split"),
                            }
                        } else if let DevExpertStore::Offloaded { cache, .. } = store {
                            let gate = &cache.tensors[0];
                            let up = &cache.tensors[1];
                            let down = &cache.tensors[2];
                            let (gate_ptrs, up_ptrs, down_ptrs) = if use_tier {
                                let eff = self.tier_eff_ptrs.as_ref().expect("tier_eff_ptrs");
                                (&eff[0], &eff[1], &eff[2])
                            } else {
                                (&gate.ptrs, &up.ptrs, &down.ptrs)
                            };
                            let gu_kernel = match gate.kind {
                                8 => "q4e_grouped_q8_0_gate_up_ptrs",
                                21 => "q4e_grouped_iq3s_gate_up_ptrs",
                                _ => "q4e_grouped_iq4xs_gate_up_ptrs",
                            };
                            w4_launch!(
                                self,
                                gu_kernel,
                                ((gate.rows as u32).div_ceil(8), self.params.n_expert as u32, 1); 256,
                                gate_ptrs,
                                up_ptrs,
                                &self.work.mixed,
                                &mut self.work.moe_acts,
                                &gate.width,
                                &gate.rows,
                                &self.work.exp_off,
                                &self.work.exp_sel,
                                &k_used_i32
                            );
                            let down_kernel = match down.kind {
                                8 => "q4e_grouped_q8_0_down_ptrs",
                                23 => "q4e_grouped_iq4xs_down_ptrs",
                                _ => "q4e_grouped_q4k_down_ptrs",
                            };
                            w4_launch!(
                                self,
                                down_kernel,
                                ((down.rows as u32).div_ceil(8), self.params.n_expert as u32, 1); 256,
                                down_ptrs,
                                &self.work.moe_acts,
                                &mut self.work.moe_downs,
                                &down.width,
                                &down.rows,
                                &self.work.exp_off,
                                &self.work.exp_sel
                            );
                        }
                    }
                    let w_t = self.work.selected_weights.slice(0..count_grouped * k_used);
                    let downs_t = self.work.moe_downs.slice(0..count_grouped * k_used * w);
                    let sh_t = if has_shexp {
                        self.work.shexp_out.slice(0..count_grouped * w)
                    } else {
                        self.work.dummy_f32.slice(0..1)
                    };
                    let sh_g = if has_shexp {
                        self.work.shexp_gate.slice(0..count_grouped)
                    } else {
                        self.work.dummy_f32.slice(0..1)
                    };
                    let has_sh_i32 = i32::from(has_shexp);
                    let mut out_t = self.work.block_out.slice_mut(0..count_grouped * w);
                    w4_launch!(
                        self,
                        "w4_moe_combine",
                        ((w as u32).div_ceil(256), count_grouped as u32, 1),
                        &downs_t,
                        &w_t,
                        &sh_t,
                        &sh_g,
                        &has_sh_i32,
                        &has_sh_i32,
                        &mut out_t,
                        &w_i32,
                        &k_used_i32
                    );
                    count_grouped
                } else {
                    0
                };
                for t0 in (start_t0..count).step_by(group) {
                    let g = group.min(count - t0);
                    let sel = g * k_used;
                    let sel_u32 = sel as u32;
                    let sel_i32 = sel as i32;
                    let k_used_i32_g = k_used_i32;
                    // gate/up: `k_used` consecutive selections share a token's input.
                    let in_batched = if g > 1 { k_used_i32_g } else { 0 };
                    let in_t = self.work.mixed.slice(t0 * w..(t0 + g) * w);
                    let ids_t = self.work.selected_ids.slice(t0 * k_used..(t0 + g) * k_used);

                    match store {
                        _ if use_few_moe => {
                            if let DevExpertStore::Offloaded { cache, .. } = store
                                && !use_bell
                                && cache.wait_swaps(&self.stream)?
{
                        self.rebalanced_this_step = true;
                            }
                            // Whole tensors in VRAM, or a table with one pointer per expert.
                            let (data, ptrs) = match store {
                                DevExpertStore::Device {
                                    experts: DevMoeExperts::Split { gate, up },
                                    down_exps,
                                } => (
                                    [gate, up, down_exps]
                                        .map(|t| t.bytes.device_ptr(&self.stream).0),
                                    0i32,
                                ),
                                DevExpertStore::Offloaded { cache, .. } => {
                                    let eff = self.tier_eff_ptrs.as_ref().filter(|_| use_tier);
                                    let table = |i: usize| match eff {
                                        Some(eff) => eff[i].device_ptr(&self.stream).0,
                                        None => cache.tensors[i].ptrs.device_ptr(&self.stream).0,
                                    };
                                    ([table(0), table(1), table(2)], 1i32)
                                }
                                DevExpertStore::Device { .. } => unreachable!("checked Split"),
                            };
                            let [gate, _, down] = split_shapes.expect("checked shapes");
                            let few = self.few_moe.as_mut().expect("checked few_moe");
                            let down_pairs = few_moe_pairs(down.0);
                            let g_i32 = g as i32;
                            few_pack!(self, &in_t, w_i32, g_i32, few_moe_pairs(gate.0));
                            w4_launch!(
                                self,
                                few_moe_kernel(gate.0, true),
                                (gate.2 as u32 / 16, sel_u32, 1); 256,
                                &data[0],
                                &data[1],
                                &ptrs,
                                self.few_packed.as_ref().expect("few_packed"),
                                &mut few.acts,
                                &gate.2,
                                &few.groups,
                                &few_cache
                            );
                            w4_launch!(
                                self,
                                "q4e_few_pack",
                                (down.1 as u32 / 256, sel_u32, 1); 128,
                                &few.acts,
                                &mut few.packed_acts,
                                &down.1,
                                &FEW_TOKENS,
                                &down_pairs,
                                &few.groups
                            );
                            w4_launch!(
                                self,
                                few_moe_kernel(down.0, false),
                                (down.2 as u32 / 128, sel_u32, 1); 256,
                                &data[2],
                                &ptrs,
                                &few.packed_acts,
                                &mut self.work.moe_downs,
                                &down.2,
                                &few.groups,
                                &few_cache
                            );
                        }
                        DevExpertStore::Device { experts, down_exps } => {
                            match experts {
                                DevMoeExperts::FusedGateUp(gu) => {
                                    let grid = matvec_grid(
                                        self.matmul,
                                        gu.kind,
                                        gu.rows,
                                        sel_u32,
                                        gu.width,
                                    );
                                    w4_launch!(
                                        self,
                                        generic_matvec_kernel(moe_kernel, gu.kind),
                                        grid,
                                        &gu.bytes,
                                        &gu.kind,
                                        &in_t,
                                        &mut self.work.moe_gate_up,
                                        &gu.width,
                                        &gu.rows,
                                        &ids_t,
                                        &1i32,
                                        &in_batched
                                    );
                                    w4_launch!(
                                        self,
                                        "w4_fused_swiglu",
                                        ((n_ff_exp as u32).div_ceil(256), sel_u32, 1),
                                        &self.work.moe_gate_up,
                                        &mut self.work.moe_acts,
                                        &n_ff_exp_i32,
                                        &sel_i32
                                    );
                                }
                                DevMoeExperts::Split { gate, up } => {
                                    if fast
                                        && gate.kind == up.kind
                                        && gate.width == up.width
                                        && gate.rows == up.rows
                                        && gate.width % 256 == 0
                                        && matches!(gate.kind, 8 | 12 | 13 | 14 | 42)
                                    {
                                        let grid = matvec_grid(
                                            self.matmul,
                                            gate.kind,
                                            gate.rows,
                                            sel_u32,
                                            gate.width,
                                        );
                                        w4_launch!(
                                            self,
                                            "w4_packed_gate_up_rows",
                                            grid,
                                            &gate.bytes,
                                            &gate.kind,
                                            &up.bytes,
                                            &up.kind,
                                            &in_t,
                                            &mut self.work.moe_acts,
                                            &gate.width,
                                            &gate.rows,
                                            &ids_t,
                                            &1i32,
                                            &in_batched
                                        );
                                    } else if g > 1
                                        && fast
                                        && gate.kind == up.kind
                                        && gate.width == up.width
                                        && gate.rows == up.rows
                                        && gate.width % 256 == 0
                                        && matches!(gate.kind, 16 | 17 | 19 | 21 | 23 | 29)
                                    {
                                        let grid = matvec_grid(
                                            self.matmul,
                                            gate.kind,
                                            gate.rows,
                                            sel_u32,
                                            gate.width,
                                        );
                                        w4_launch!(
                                            self,
                                            "w4_iq_gate_up_rows",
                                            grid,
                                            &gate.bytes,
                                            &up.bytes,
                                            &gate.kind,
                                            &in_t,
                                            &mut self.work.moe_acts,
                                            &gate.width,
                                            &gate.rows,
                                            &ids_t,
                                            &1i32,
                                            &in_batched
                                        );
                                    } else {
                                        let grid_g = matvec_grid(
                                            self.matmul,
                                            gate.kind,
                                            gate.rows,
                                            sel_u32,
                                            gate.width,
                                        );
                                        w4_launch!(
                                            self,
                                            generic_matvec_kernel(moe_kernel, gate.kind),
                                            grid_g,
                                            &gate.bytes,
                                            &gate.kind,
                                            &in_t,
                                            &mut self.work.moe_acts,
                                            &gate.width,
                                            &gate.rows,
                                            &ids_t,
                                            &1i32,
                                            &in_batched
                                        );
                                        let grid_u = matvec_grid(
                                            self.matmul,
                                            up.kind,
                                            up.rows,
                                            sel_u32,
                                            up.width,
                                        );
                                        w4_launch!(
                                            self,
                                            generic_matvec_kernel(moe_kernel, up.kind),
                                            grid_u,
                                            &up.bytes,
                                            &up.kind,
                                            &in_t,
                                            &mut self.work.moe_gate_up,
                                            &up.width,
                                            &up.rows,
                                            &ids_t,
                                            &1i32,
                                            &in_batched
                                        );
                                        let tot_exp = (sel * n_ff_exp) as i32;
                                        w4_launch!(
                                            self,
                                            "w4_swiglu",
                                            ((tot_exp as u32).div_ceil(256), 1, 1),
                                            &mut self.work.moe_acts,
                                            &self.work.moe_gate_up,
                                            &tot_exp
                                        );
                                    }
                                }
                            }

                            let grid_d = matvec_grid(
                                self.matmul,
                                down_exps.kind,
                                down_exps.rows,
                                sel_u32,
                                down_exps.width,
                            );
                            w4_launch!(
                                self,
                                generic_matvec_kernel(moe_kernel, down_exps.kind),
                                grid_d,
                                &down_exps.bytes,
                                &down_exps.kind,
                                &self.work.moe_acts,
                                &mut self.work.moe_downs,
                                &down_exps.width,
                                &down_exps.rows,
                                &ids_t,
                                &1i32,
                                &1i32
                            );
                        }
                        DevExpertStore::Offloaded { cache, fused } => {
                            if !use_bell && cache.wait_swaps(&self.stream)?
{
                        self.rebalanced_this_step = true;
                            }
                            let zero_dptr = self.zero_dptr;
                            // Use `matvec_warps_per_row` on offloaded MoE pointer launches even
                            // when `cpu_bell` is off so `warps` does not shift with `count`
                            // (4 -> 2 -> 2 -> 1 on IQ3_S/IQ4_XS 512x2048), keeping multi-row
                            // verify bit-identical to single-row decode.
                            let force_warps1 = if use_bell {
                                self.bell_force_warps1
                            } else {
                                true
                            };
                            let fw1 = i32::from(force_warps1);
                            let use_ptrs_z = use_bell || force_warps1;
                            let ptr_fn = if use_ptrs_z {
                                &self.functions["w4_matvec_fast_ptrs_z"]
                            } else {
                                &self.functions["w4_matvec_fast_ptrs"]
                            };
                            let stream = &self.stream;
                            let warps_for = |t: &super::expert_cache::OffloadTensor| -> u32 {
                                if force_warps1 {
                                    crate::cuda::matvec_warps_per_row(
                                        t.kind,
                                        t.rows as u32,
                                        sel_u32,
                                        t.width as u32,
                                    )
                                } else {
                                    super::expert_cache::offload_warps_per_row(
                                        t.kind,
                                        t.rows as u32,
                                        sel_u32,
                                        t.width as u32,
                                    )
                                }
                            };
                            let eff_ptrs = self.tier_eff_ptrs.as_ref();
                            let launch_ptrs = |ti: usize,
                                               t: &super::expert_cache::OffloadTensor,
                                               x: &cudarc::driver::CudaView<f32>,
                                               y: &mut CudaSlice<f32>,
                                               batched: i32|
                             -> Result<()> {
                                let warps = warps_for(t);
                                let cfg = LaunchConfig {
                                    grid_dim: ((t.rows as u32 * warps).div_ceil(8), sel_u32, 1),
                                    block_dim: (256, 1, 1),
                                    shared_mem_bytes: 0,
                                };
                                let pslice = if use_tier {
                                    &eff_ptrs.expect("tier_eff_ptrs")[ti]
                                } else if use_bell {
                                    t.bell_ptrs()
                                } else {
                                    &t.ptrs
                                };
                                let mut args = stream.launch_builder(ptr_fn);
                                args.arg(pslice)
                                    .arg(&t.kind)
                                    .arg(x)
                                    .arg(y)
                                    .arg(&t.width)
                                    .arg(&t.rows)
                                    .arg(&ids_t)
                                    .arg(&1i32)
                                    .arg(&batched);
                                if use_ptrs_z {
                                    args.arg(&zero_dptr).arg(&fw1);
                                }
                                unsafe { args.launch(cfg) }.map_err(failure)?;
                                Ok(())
                            };
                            if *fused {
                                launch_ptrs(0, &cache.tensors[0], &in_t, &mut self.work.moe_gate_up, in_batched)?;
                                w4_launch!(
                                    self,
                                    "w4_fused_swiglu",
                                    ((n_ff_exp as u32).div_ceil(256), sel_u32, 1),
                                    &self.work.moe_gate_up,
                                    &mut self.work.moe_acts,
                                    &n_ff_exp_i32,
                                    &sel_i32
                                );
                            } else {
                                let gate = &cache.tensors[0];
                                let up = &cache.tensors[1];
                                let g_ptrs_eff = if use_tier {
                                    &eff_ptrs.expect("tier_eff_ptrs")[0]
                                } else if use_bell {
                                    gate.bell_ptrs()
                                } else {
                                    &gate.ptrs
                                };
                                let u_ptrs_eff = if use_tier {
                                    &eff_ptrs.expect("tier_eff_ptrs")[1]
                                } else if use_bell {
                                    up.bell_ptrs()
                                } else {
                                    &up.ptrs
                                };
                                if fast
                                    && gate.kind == up.kind
                                    && gate.width == up.width
                                    && gate.rows == up.rows
                                    && gate.width % 256 == 0
                                    && matches!(gate.kind, 8 | 12 | 13 | 14 | 42)
                                {
                                    let warps = warps_for(gate);
                                    if use_ptrs_z {
                                        w4_launch!(
                                            self,
                                            "w4_packed_gate_up_rows_ptrs_z",
                                            ((gate.rows as u32 * warps).div_ceil(8), sel_u32, 1),
                                            g_ptrs_eff,
                                            &gate.kind,
                                            u_ptrs_eff,
                                            &up.kind,
                                            &in_t,
                                            &mut self.work.moe_acts,
                                            &gate.width,
                                            &gate.rows,
                                            &ids_t,
                                            &in_batched,
                                            &zero_dptr,
                                            &fw1
                                        );
                                    } else {
                                        w4_launch!(
                                            self,
                                            "w4_packed_gate_up_rows_ptrs",
                                            ((gate.rows as u32 * warps).div_ceil(8), sel_u32, 1),
                                            g_ptrs_eff,
                                            &gate.kind,
                                            u_ptrs_eff,
                                            &up.kind,
                                            &in_t,
                                            &mut self.work.moe_acts,
                                            &gate.width,
                                            &gate.rows,
                                            &ids_t,
                                            &in_batched
                                        );
                                    }
                                } else if (g > 1 || matches!(gate.kind, 21 | 23))
                                    && fast
                                    && gate.kind == up.kind
                                    && gate.width == up.width
                                    && gate.rows == up.rows
                                    && gate.width % 256 == 0
                                    && matches!(gate.kind, 16 | 17 | 19 | 21 | 23 | 29)
                                {
                                    let warps = warps_for(gate);
                                    if use_ptrs_z {
                                        w4_launch!(
                                            self,
                                            "w4_iq_gate_up_rows_ptrs_z",
                                            ((gate.rows as u32 * warps).div_ceil(8), sel_u32, 1),
                                            g_ptrs_eff,
                                            u_ptrs_eff,
                                            &gate.kind,
                                            &in_t,
                                            &mut self.work.moe_acts,
                                            &gate.width,
                                            &gate.rows,
                                            &ids_t,
                                            &in_batched,
                                            &zero_dptr,
                                            &fw1
                                        );
                                    } else {
                                        w4_launch!(
                                            self,
                                            "w4_iq_gate_up_rows_ptrs",
                                            ((gate.rows as u32 * warps).div_ceil(8), sel_u32, 1),
                                            g_ptrs_eff,
                                            u_ptrs_eff,
                                            &gate.kind,
                                            &in_t,
                                            &mut self.work.moe_acts,
                                            &gate.width,
                                            &gate.rows,
                                            &ids_t,
                                            &in_batched
                                        );
                                    }
                                } else {
                                    launch_ptrs(0, gate, &in_t, &mut self.work.moe_acts, in_batched)?;
                                    launch_ptrs(1, up, &in_t, &mut self.work.moe_gate_up, in_batched)?;
                                    let tot_exp = (sel * n_ff_exp) as i32;
                                    w4_launch!(
                                        self,
                                        "w4_swiglu",
                                        ((tot_exp as u32).div_ceil(256), 1, 1),
                                        &mut self.work.moe_acts,
                                        &self.work.moe_gate_up,
                                        &tot_exp
                                    );
                                }
                            }
                            let down_idx = cache.tensors.len() - 1;
                            let down = &cache.tensors[down_idx];
                            let acts = self.work.moe_acts.slice(..);
                            launch_ptrs(down_idx, down, &acts, &mut self.work.moe_downs, 1)?;
                        }
                    }

                    let w_t = self
                        .work
                        .selected_weights
                        .slice(t0 * k_used..(t0 + g) * k_used);
                    let downs_t = self.work.moe_downs.slice(0..g * k_used * w);
                    let sh_t = if has_shexp {
                        self.work.shexp_out.slice(t0 * w..(t0 + g) * w)
                    } else {
                        self.work.dummy_f32.slice(0..1)
                    };
                    let sh_g = if has_shexp {
                        self.work.shexp_gate.slice(t0..t0 + g)
                    } else {
                        self.work.dummy_f32.slice(0..1)
                    };
                    if beside {
                        self.stream.wait(&self.side_done).map_err(failure)?;
                    }
                    let has_sh_i32 = i32::from(has_shexp);
                    let mut out_t = self.work.block_out.slice_mut(t0 * w..(t0 + g) * w);
                    w4_launch!(
                        self,
                        "w4_moe_combine",
                        ((w as u32).div_ceil(256), g as u32, 1),
                        &downs_t,
                        &w_t,
                        &sh_t,
                        &sh_g,
                        &has_sh_i32,
                        &has_sh_i32,
                        &mut out_t,
                        &w_i32,
                        &k_used_i32
                    );
                }
                if use_bell {
                    // `w4_bell_ring` runs once for all `count` rows, so add `h_y[0..count * w]`
                    // once after the `t0` loop (when `!fast`, `group == 1` iterates per row).
                    let bell = self.cpu_bell.as_ref().expect("cpu_bell");
                    let bell_dptr = bell.header_dptr();
                    let hy_dptr = bell.h_y_dptr();
                    let bell_seq = self.bell_seq.as_ref().expect("bell_seq");
                    let tot_i32 = (count * w) as i32;
                    let mut out_all = self.work.block_out.slice_mut(0..count * w);
                    w4_launch!(
                        self,
                        "w4_bell_add",
                        (1, 1, 1); 512,
                        &bell_dptr,
                        bell_seq,
                        &hy_dptr,
                        &mut out_all,
                        &tot_i32
                    );
                }
            }
        }

        w4_launch!(
            self,
            "w4_hc_post_combine",
            ((w as u32).div_ceil(256), hc as u32, count as u32),
            &mut self.work.res_hc,
            &self.work.block_out,
            &self.work.hc_inject,
            &w_i32,
            &hc_i32
        );
    
        Ok(())
    }

    fn eval_final_hc_head(&mut self, last_count: usize) -> Result<()> {
        let w = self.params.width;
        let w_i32 = w as i32;
        let hc = self.params.hc;
        let hc_i32 = hc as i32;
        let hc_dim = self.params.hc_dim();
        let hc_lr_i32 = self.params.hc_lr as i32;
        let eps = self.params.epsilon;
        let inv_hc = 1.0f32 / hc as f32;

        let last_hc = self
            .work
            .res_hc
            .slice((last_count - 1) * hc_dim..last_count * hc_dim);
        w4_launch!(
            self,
            "w4_hc_grouped_rms_norm",
            (hc as u32, 1, 1),
            &last_hc,
            &self.hc_head.norm,
            &mut self.work.hc_xn,
            &w_i32,
            &hc_i32,
            &eps
        );
        q4e_project_few!(
            self,
            &self.hc_head.down,
            &self.work.hc_xn,
            &mut self.work.hc_lo,
            1
        );
        w4_launch!(
            self,
            "w4_hc_scale_silu",
            ((hc_lr_i32 as u32).div_ceil(256), 1, 1),
            &mut self.work.hc_lo,
            &hc_lr_i32,
            &inv_hc
        );
        q4e_project_few!(
            self,
            &self.hc_head.up,
            &self.work.hc_lo,
            &mut self.work.hc_gate,
            1
        );
        w4_launch!(
            self,
            "w4_hc_pre_mix",
            ((w as u32).div_ceil(256), 1, 1),
            &self.work.hc_xn,
            &self.work.hc_gate,
            &mut self.work.mixed,
            &w_i32,
            &hc_i32
        );
        Ok(())
    }

    fn run_eval(&mut self, tokens: &[i32], position: u32, copy_logits: bool) -> Result<()> {
        let slot_idx = self.active_slot;
        let trace_kind = if tokens.len() > 1 || position == 0 || (!copy_logits && !self.slots[slot_idx].in_decode) {
            TraceBatchKind::Prefill
        } else {
            TraceBatchKind::Decode
        };
        self.slots[slot_idx]
            .state
            .begin(tokens, position, &self.info)?;
        self.slots[slot_idx].sampled_token = None;

        let mut offset = 0usize;
        let mut last_count = 0usize;
        while offset < tokens.len() {
            let take = (tokens.len() - offset).min(self.capacity);
            self.forward_chunk(
                &tokens[offset..offset + take],
                position as usize + offset,
                trace_kind,
            )?;
            offset += take;
            last_count = take;
        }

        self.finish_eval_logits(last_count, tokens.len(), position, copy_logits)
    }

    fn run_eval_embeddings(
        &mut self,
        embeddings: &[f32],
        position: u32,
        copy_logits: bool,
    ) -> Result<()> {
        let w = self.params.width;
        if embeddings.is_empty() || !embeddings.len().is_multiple_of(w) {
            return Err(Error::Invalid(
                "qwen4exp embedding input length must be a positive multiple of hidden width".into(),
            ));
        }
        let total = embeddings.len() / w;
        let slot_idx = self.active_slot;
        let trace_kind = if total > 1 || position == 0 || (!copy_logits && !self.slots[slot_idx].in_decode) {
            TraceBatchKind::Prefill
        } else {
            TraceBatchKind::Decode
        };
        self.slots[slot_idx]
            .state
            .begin_embeddings(total, position, &self.info)?;
        self.slots[slot_idx].sampled_token = None;

        let mut offset = 0usize;
        let mut last_count = 0usize;
        while offset < total {
            let take = (total - offset).min(self.capacity);
            let slice = &embeddings[offset * w..(offset + take) * w];
            self.forward_chunk_embeddings(slice, position as usize + offset, trace_kind)?;
            offset += take;
            last_count = take;
        }
        self.finish_eval_logits(last_count, total, position, copy_logits)
    }

    fn finish_eval_logits(
        &mut self,
        last_count: usize,
        total: usize,
        position: u32,
        copy_logits: bool,
    ) -> Result<()> {
        let slot_idx = self.active_slot;
        self.eval_final_hc_head(last_count)?;

        let vocab_i32 = self.params.vocab as i32;
        let last_hidden = self.work.mixed.slice(0..self.params.width);
        let head = self
            .output
            .as_ref()
            .or_else(|| self.embedding.as_gpu())
            .expect("lm head");
        q4e_project_few!(self, head, &last_hidden, &mut self.work.logits, 1);

        if copy_logits {
            let host_logits = &mut self.slots[slot_idx].logits;
            self.stream
                .memcpy_dtoh(&self.work.logits, host_logits)
                .map_err(failure)?;
            self.check_tier_error()?;
            if self.slots[slot_idx].logits.iter().any(|x| !x.is_finite()) {
                self.slots[slot_idx].state.failed = true;
                return Err(Error::Backend("nonfinite qwen4exp CUDA logits".into()));
            }
        } else {
            let n_parts = ARGMAX_BLOCKS as i32;
            w4_launch!(
                self,
                "w4_argmax_stage1",
                (ARGMAX_BLOCKS as u32, 1, 1),
                &self.work.logits,
                &vocab_i32,
                &mut self.work.argmax_scores,
                &mut self.work.argmax_ids
            );
            w4_launch!(
                self,
                "w4_argmax_stage2",
                (1, 1, 1),
                &self.work.argmax_scores,
                &self.work.argmax_ids,
                &n_parts,
                &mut self.work.argmax_out
            );
            self.stream
                .memcpy_dtoh(&self.work.argmax_out, &mut self.pinned_tok)
                .map_err(failure)?;
            self.check_tier_error()?;
            let tok = self.pinned_tok.as_slice().map_err(failure)?[0];
            if tok < 0 || tok as usize >= self.params.vocab {
                self.slots[slot_idx].state.failed = true;
                return Err(Error::Backend(
                    "nonfinite qwen4exp CUDA logits during argmax".into(),
                ));
            }
            self.slots[slot_idx].sampled_token = Some(tok);
        }

        let new_pos = position as usize + total;
        self.memory.kv_live_bytes =
            (self.num_qsa_layers * 2 * new_pos * self.params.kv_width() * 4) as u64;
        self.slots[slot_idx].state.finish(total);
        Ok(())
    }
}

impl Qwen4ExpCuda {
    /// Feeds the MTP block the pairs `(h_{t-1}, x_t)` of the tokens just evaluated
    /// by the trunk, so its own KV cache covers every position, and keeps the last
    /// trunk residual as the pending `h` for the next draft.
    fn mtp_absorb(&mut self, tokens: &[i32], start_pos: usize) -> Result<()> {
        let count = tokens.len();
        let hc_dim = self.params.hc_dim();
        let slot_idx = self.active_slot;
        let slot = &mut self.slots[slot_idx];
        let pending_ok = start_pos > 0 && slot.mtp_pending_pos == Some(start_pos - 1);
        let unabsorbed = std::mem::take(&mut slot.mtp_unabsorbed);
        // The `h` rows to absorb: `held` from the pending buffer, then the trunk's rows
        // `0..count - 1`. Row `i` pairs with `absorb_toks[i]`.
        let (held, first_pos, absorb_toks) = if pending_ok {
            let u = unabsorbed.len();
            (u + 1, start_pos - u, [&unabsorbed[..], tokens].concat())
        } else {
            (0, start_pos + 1, tokens[1..].to_vec())
        };
        let mut first = 0;
        for toks in absorb_toks.chunks(SIDE_CHUNK) {
            let end = first + toks.len();
            let from_held = held.clamp(first, end) - first;
            let mw = self.mtp_work.as_mut().expect("mtp work");
            if from_held > 0 {
                let pending = self.slots[slot_idx].mtp_pending_h.as_ref().expect("mtp pending buffer");
                self.stream
                    .memcpy_dtod(
                        &pending.slice(first * hc_dim..(first + from_held) * hc_dim),
                        &mut mw.h_in.slice_mut(0..from_held * hc_dim),
                    )
                    .map_err(failure)?;
            }
            if from_held < toks.len() {
                let trunk = first + from_held - held..end - held;
                self.stream
                    .memcpy_dtod(
                        &self.work.res_hc.slice(trunk.start * hc_dim..trunk.end * hc_dim),
                        &mut mw.h_in.slice_mut(from_held * hc_dim..toks.len() * hc_dim),
                    )
                    .map_err(failure)?;
            }
            self.mtp_forward(toks, first_pos + first, false)?;
            first = end;
        }
        // After the loop: the first step reads the rows this replaces.
        let slot = &mut self.slots[slot_idx];
        let pending = slot.mtp_pending_h.as_mut().expect("mtp pending buffer");
        self.stream
            .memcpy_dtod(
                &self.work.res_hc.slice((count - 1) * hc_dim..count * hc_dim),
                &mut pending.slice_mut(0..hc_dim),
            )
            .map_err(failure)?;
        slot.mtp_pending_pos = Some(start_pos + count - 1);
        Ok(())
    }

    /// Stores the last trunk residual as the pending MTP `h` without running the block.
    fn mtp_keep_pending(&mut self, count: usize, start_pos: usize) -> Result<()> {
        let hc_dim = self.params.hc_dim();
        let slot = &mut self.slots[self.active_slot];
        slot.mtp_unabsorbed.clear();
        let pending = slot.mtp_pending_h.as_mut().expect("mtp pending buffer");
        self.stream
            .memcpy_dtod(
                &self.work.res_hc.slice((count - 1) * hc_dim..count * hc_dim),
                &mut pending.slice_mut(0..hc_dim),
            )
            .map_err(failure)?;
        slot.mtp_pending_pos = Some(start_pos + count - 1);
        Ok(())
    }

    /// Zeroes skipped MTP KV and QSA indexer rows `[from_pos, to_pos)` before writing at `to_pos`.
    fn mtp_zero_kv_gap(&mut self, from_pos: usize, to_pos: usize) -> Result<()> {
        if to_pos <= from_pos || self.mtp.is_none() {
            return Ok(());
        }
        let slot_idx = self.active_slot;
        let q_idx = self.num_qsa_layers.saturating_sub(1);
        let kv_w = self.params.kv_width();
        let slot = &mut self.slots[slot_idx];
        slot.keys[q_idx].zero_rows(&self.stream, from_pos, to_pos, kv_w)?;
        slot.values[q_idx].zero_rows(&self.stream, from_pos, to_pos, kv_w)?;
        if self.params.kpool > 0 {
            let ring = self.idx_raw_ring;
            let idx_dim = self.params.idx_head_dim;
            let span = to_pos - from_pos;
            if span >= ring {
                self.stream
                    .memset_zeros(&mut slot.idx_k_raw[q_idx])
                    .map_err(failure)?;
            } else {
                let s = from_pos & (ring - 1);
                let e = to_pos & (ring - 1);
                if s < e {
                    self.stream
                        .memset_zeros(&mut slot.idx_k_raw[q_idx].slice_mut(s * idx_dim..e * idx_dim))
                        .map_err(failure)?;
                } else {
                    self.stream
                        .memset_zeros(
                            &mut slot.idx_k_raw[q_idx]
                                .slice_mut(s * idx_dim..ring * idx_dim),
                        )
                        .map_err(failure)?;
                    if e > 0 {
                        self.stream
                            .memset_zeros(&mut slot.idx_k_raw[q_idx].slice_mut(0..e * idx_dim))
                            .map_err(failure)?;
                    }
                }
            }
            let p_start = (from_pos / self.params.kpool) * idx_dim;
            let p_end = (to_pos.div_ceil(self.params.kpool) * idx_dim)
                .min(slot.idx_k_pooled[q_idx].len());
            if p_start < p_end {
                self.stream
                    .memset_zeros(&mut slot.idx_k_pooled[q_idx].slice_mut(p_start..p_end))
                    .map_err(failure)?;
            }
        }
        Ok(())
    }

    /// Runs the MTP block on `tokens.len()` pairs whose `h` rows are in
    /// `mtp_work.h_in`, at positions `pos0..`. With `draft`, also returns the
    /// greedy token and top-1 softmax probability after the last pair and leaves
    /// that pair's output residual in `h_in` row 0 for the next chained draft.
    /// The trunk's `work.res_hc` is kept.
    fn mtp_forward(&mut self, tokens: &[i32], pos0: usize, draft: bool) -> Result<Option<(i32, f32)>> {
        self.ensure_tier_alive()?;
        let n = tokens.len();
        let slot_idx = self.active_slot;
        let kv_pos = self.slots[slot_idx].mtp_kv_pos;
        if kv_pos < pos0 {
            self.mtp_zero_kv_gap(kv_pos, pos0)?;
        }
        self.slots[slot_idx].mtp_kv_pos = pos0 + n;
        let w = self.params.width;
        let w_i32 = w as i32;
        let hc = self.params.hc;
        let hc_dim = self.params.hc_dim();
        let hc_dim_i32 = hc_dim as i32;
        let hc_i32 = hc as i32;
        let eps = self.params.epsilon;
        let n_i32 = n as i32;
        self.stream
            .memcpy_htod(tokens, &mut self.work.tokens.slice_mut(0..n))
            .map_err(failure)?;
        self.launch_prefill_embedding(n)?;
        {
            let mtp = self.mtp.as_ref().expect("mtp");
            let mw = self.mtp_work.as_mut().expect("mtp work");
            w4_launch!(
                self,
                "w4_hc_grouped_rms_norm",
                (1, n as u32, 1),
                &self.work.emb,
                &mtp.enorm,
                &mut mw.e_norm,
                &w_i32,
                &1i32,
                &eps
            );
            w4_launch!(
                self,
                "w4_hc_grouped_rms_norm",
                (1, n as u32, 1),
                &mw.h_in,
                &mtp.hnorm,
                &mut mw.h_norm,
                &hc_dim_i32,
                &1i32,
                &eps
            );
            w4_launch!(
                self,
                "w4_mtp_concat",
                ((2 * w as u32).div_ceil(256), hc as u32, n as u32),
                &mw.e_norm,
                &mw.h_norm,
                &mut mw.eh_in,
                &w_i32,
                &hc_i32
            );
        }
        // The MTP layer runs on its own residual; the trunk's stays intact.
        std::mem::swap(
            &mut self.work.res_hc,
            &mut self.mtp_work.as_mut().expect("mtp work").res_alt,
        );
        let result = self.mtp_layer_and_head(n, n_i32, hc, pos0, draft);
        std::mem::swap(
            &mut self.work.res_hc,
            &mut self.mtp_work.as_mut().expect("mtp work").res_alt,
        );
        result
    }

    fn mtp_layer_and_head(
        &mut self,
        n: usize,
        n_i32: i32,
        hc: usize,
        pos0: usize,
        draft: bool,
    ) -> Result<Option<(i32, f32)>> {
        let hc_dim = self.params.hc_dim();
        let eh_w = 2 * self.params.width;
        {
            let mtp = self.mtp.as_ref().expect("mtp");
            let mw = self.mtp_work.as_ref().expect("mtp work");
            if n <= 4 && self.matmul.f32_tiled() {
                for r in 0..n {
                    let eh_r = mw.eh_in.slice(r * hc * eh_w..(r + 1) * hc * eh_w);
                    let mut res_r = self.work.res_hc.slice_mut(r * hc_dim..(r + 1) * hc_dim);
                    q4e_project_few!(self, &mtp.eh_proj, &eh_r, &mut res_r, hc as i32);
                }
            } else {
                q4e_project!(self, &mtp.eh_proj, &mw.eh_in, &mut self.work.res_hc, n_i32 * hc as i32);
            }
        }
        self.run_layer_attn(self.params.layers, 0, n, pos0, false)?;
        if !draft {
            return Ok(None);
        }
        if n > 1 {
            let mw = self.mtp_work.as_mut().expect("mtp work");
            self.stream
                .memcpy_dtod(
                    &self.work.res_hc.slice((n - 1) * hc_dim..n * hc_dim),
                    &mut mw.h_in.slice_mut(0..hc_dim),
                )
                .map_err(failure)?;
            self.stream
                .memcpy_dtod(
                    &mw.h_in.slice(0..hc_dim),
                    &mut self.work.res_hc.slice_mut(0..hc_dim),
                )
                .map_err(failure)?;
        }
        if let Some(tier) = self.expert_tier.as_ref() {
            tier.wake();
        }
        if let Some(bell) = self.cpu_bell.as_ref() {
            bell.wake();
        }
        self.run_layer_ffn(self.params.layers, 1)?;
        if let Some(trace) = self.expert_trace.as_mut()
            && let Some(mtp_moe_idx) = trace.moe_layer_idx[self.params.layers]
        {
            trace.flush_mtp_draft(&self.stream, (pos0 + n - 1) as u32, mtp_moe_idx)?;
        }
        {
            let mw = self.mtp_work.as_mut().expect("mtp work");
            self.stream
                .memcpy_dtod(
                    &self.work.res_hc.slice(0..hc_dim),
                    &mut mw.h_in.slice_mut(0..hc_dim),
                )
                .map_err(failure)?;
        }
        self.hc_head_mix(0, true)?;
        let (tok, prob) = self.draft_argmax_prob()?;
        Ok(Some((tok, prob)))
    }

    /// The hyper-connection head over row `row` of `work.res_hc` into `work.mixed`,
    /// with the trunk head or (`mtp_head`) the MTP block's own.
    fn hc_head_mix(&mut self, row: usize, mtp_head: bool) -> Result<()> {
        self.hc_head_mix_into(row, mtp_head, 0)
    }

    /// `hc_head_mix` writing `work.mixed` row `out_row`.
    fn hc_head_mix_into(&mut self, row: usize, mtp_head: bool, out_row: usize) -> Result<()> {
        let w = self.params.width;
        let w_i32 = w as i32;
        let hc = self.params.hc;
        let hc_i32 = hc as i32;
        let hc_dim = self.params.hc_dim();
        let hc_lr_i32 = self.params.hc_lr as i32;
        let eps = self.params.epsilon;
        let inv_hc = 1.0f32 / hc as f32;
        let head = if mtp_head {
            &self.mtp.as_ref().expect("mtp").head
        } else {
            &self.hc_head
        };
        let row_hc = self.work.res_hc.slice(row * hc_dim..(row + 1) * hc_dim);
        w4_launch!(
            self,
            "w4_hc_grouped_rms_norm",
            (hc as u32, 1, 1),
            &row_hc,
            &head.norm,
            &mut self.work.hc_xn,
            &w_i32,
            &hc_i32,
            &eps
        );
        q4e_project_few!(self, &head.down, &self.work.hc_xn, &mut self.work.hc_lo, 1);
        w4_launch!(
            self,
            "w4_hc_scale_silu",
            ((hc_lr_i32 as u32).div_ceil(256), 1, 1),
            &mut self.work.hc_lo,
            &hc_lr_i32,
            &inv_hc
        );
        q4e_project_few!(self, &head.up, &self.work.hc_lo, &mut self.work.hc_gate, 1);
        let mut mixed_row = self.work.mixed.slice_mut(out_row * w..(out_row + 1) * w);
        w4_launch!(
            self,
            "w4_hc_pre_mix",
            ((w as u32).div_ceil(256), 1, 1),
            &self.work.hc_xn,
            &self.work.hc_gate,
            &mut mixed_row,
            &w_i32,
            &hc_i32
        );
        Ok(())
    }

    /// Truncated MTP draft LM head (`131,072` rows) + GPU top-1 argmax and softmax
    /// probability (`w4_likeliest`), returning `(token_id, prob)` via a single 8-byte D2H copy.
    fn draft_argmax_prob(&mut self) -> Result<(i32, f32)> {
        let draft_vocab = self.params.vocab.min(MTP_DRAFT_VOCAB);
        let draft_vocab_i32 = draft_vocab as i32;
        let last_hidden = self.work.mixed.slice(0..self.params.width);
        let head = self
            .output
            .as_ref()
            .or_else(|| self.embedding.as_gpu())
            .expect("lm head");
        if self.few_packed.is_some() && few_takes(head.kind, draft_vocab_i32, head.width, 1) {
            few_pack!(self, &last_hidden, head.width, 1);
            few_project!(self, head, &mut self.work.logits, 1, draft_vocab_i32);
        } else {
            let kernel = if self.matmul.f32_tiled() {
                "w4_matvec_fast"
            } else {
                crate::cuda::generic_matvec_kernel("matvec", head.kind)
            };
            let grid = matvec_grid(self.matmul, head.kind, draft_vocab_i32, 1, head.width);
            w4_launch!(
                self,
                kernel,
                grid,
                &head.bytes,
                &head.kind,
                &last_hidden,
                &mut self.work.logits,
                &head.width,
                &draft_vocab_i32,
                &self.work.zero_ids,
                &0i32,
                &0i32
            );
        }
        w4_launch!(
            self,
            "w4_likeliest",
            (1, 1, 1),
            &self.work.logits,
            &draft_vocab_i32,
            &mut self.work.argmax_out
        );
        self.stream
            .memcpy_dtoh(&self.work.argmax_out, &mut self.pinned_tok)
            .map_err(failure)?;
        self.check_tier_error()?;
        let out = self.pinned_tok.as_slice().map_err(failure)?;
        let tok = out[0];
        let prob = f32::from_bits(out[1] as u32);
        if tok < 0 || tok as usize >= draft_vocab {
            return Err(Error::Backend("nonfinite qwen4exp CUDA logits during draft argmax".into()));
        }
        Ok((tok, prob))
    }

    /// Greedy token after each of the first `rows` trunk rows, into
    /// `mtp_work.verify_ids`: batched hc head, then one output projection and batched argmax.
    fn verify_argmax(&mut self, rows: usize) -> Result<()> {
        let rows_i32 = rows as i32;
        let w = self.params.width;
        let w_i32 = w as i32;
        let hc = self.params.hc;
        let hc_i32 = hc as i32;
        let hc_lr = self.params.hc_lr;
        let tot_lo = (rows * hc_lr) as i32;
        let eps = self.params.epsilon;
        let inv_hc = 1.0f32 / hc as f32;
        w4_launch!(
            self,
            "w4_hc_grouped_rms_norm",
            (hc as u32, rows as u32, 1),
            &self.work.res_hc,
            &self.hc_head.norm,
            &mut self.work.hc_xn,
            &w_i32,
            &hc_i32,
            &eps
        );
        q4e_project_few!(
            self,
            &self.hc_head.down,
            &self.work.hc_xn,
            &mut self.work.hc_lo,
            rows_i32
        );
        w4_launch!(
            self,
            "w4_hc_scale_silu",
            ((tot_lo as u32).div_ceil(256), 1, 1),
            &mut self.work.hc_lo,
            &tot_lo,
            &inv_hc
        );
        q4e_project_few!(
            self,
            &self.hc_head.up,
            &self.work.hc_lo,
            &mut self.work.hc_gate,
            rows_i32
        );
        w4_launch!(
            self,
            "w4_hc_pre_mix",
            ((w as u32).div_ceil(256), rows as u32, 1),
            &self.work.hc_xn,
            &self.work.hc_gate,
            &mut self.work.mixed,
            &w_i32,
            &hc_i32
        );

        let vocab_i32 = self.params.vocab as i32;
        let n_parts = ARGMAX_BLOCKS as i32;
        let head = self
            .output
            .as_ref()
            .or_else(|| self.embedding.as_gpu())
            .expect("lm head");
        let mw = self.mtp_work.as_mut().expect("mtp work");
        q4e_project_few!(self, head, &self.work.mixed, &mut mw.verify_logits, rows_i32);
        w4_launch!(
            self,
            "w4_argmax_stage1",
            (ARGMAX_BLOCKS as u32, rows as u32, 1),
            &mw.verify_logits,
            &vocab_i32,
            &mut self.work.argmax_scores,
            &mut self.work.argmax_ids
        );
        w4_launch!(
            self,
            "w4_argmax_stage2",
            (1, rows as u32, 1),
            &self.work.argmax_scores,
            &self.work.argmax_ids,
            &n_parts,
            &mut mw.verify_ids
        );
        Ok(())
    }

    /// The drafting arm the slot's next sampling call uses, or None for plain decoding.
    /// MTP arms are governed per step by `SlotCache::mtp_window` (`1..=4`).
    fn slot_arm(&self, slot: &SlotCache) -> Option<DraftArm> {
        if self.draft_arms.is_empty() {
            None
        } else if !self.draft_adaptive || self.draft_arms[0].uses_mtp() {
            Some(self.draft_arms[0])
        } else {
            slot.draft_policy.arm().map(|i| self.draft_arms[i])
        }
    }

    /// Maximum verification width `1..=4` (`1 + max_drafts`) allowed for `MtpWindow`.
    /// Width selection relies on `MtpWindow`'s measured per-width verify cost and
    /// acceptance rather than clipping on cumulative expert hit rate (fixed `w=4`
    /// beats `w=3` on offloaded AD 12G math even below 0.97 hit).
    fn mtp_window_limit(&self, max_drafts: usize) -> usize {
        if max_drafts == 0 {
            1
        } else {
            (1 + max_drafts).min(4)
        }
    }

    /// Records an MTP round of verification width `width` (`1..=4`) and `committed`
    /// accepted tokens (`1..=width`) into `slot.mtp_window` using the slot's own turn
    /// duration (`turn_start.elapsed()`), when the cache is warm.
    fn record_mtp_round(
        &mut self,
        turn_start: std::time::Instant,
        width: usize,
        committed: usize,
        probs: &[f32],
    ) {
        let warm = self.expert_counts.is_none() || self.gpu_owns_cache || self.rebalances_done >= 4;
        let rebalanced = self.rebalanced_this_step;
        let slot = &mut self.slots[self.active_slot];
        slot.mtp_window.on_position(slot.state.position);
        if warm && !rebalanced {
            let ms = turn_start.elapsed().as_secs_f64() * 1000.0;
            if ms > 0.0 && ms <= 1000.0 {
                slot.mtp_window.observe(width, committed, probs, ms, false);
            }
        }
    }

    fn flush_deferred_eval(&mut self) -> Result<()> {
        let slot_idx = self.active_slot;
        if let Some(tok) = self.slots[slot_idx].deferred_token.take() {
            let pos = self.slots[slot_idx].state.position as u32;
            self.run_eval(&[tok], pos, false)?;
        }
        Ok(())
    }

    /// Greedy speculative step from a deferred 1-token `anchor` (the bonus token of
    /// the previous window, or the first token after prefill): drafts tokens after
    /// `anchor` with `arm` (joined with any unabsorbed MTP rows), verifies
    /// `[anchor, drafts]` in one trunk batch, and returns the accepted draft tokens
    /// plus the trunk's next token.
    fn speculative_step_from_anchor(
        &mut self,
        arm: DraftArm,
        anchor: i32,
        maximum: usize,
        mode: GenerationMode,
    ) -> Result<Vec<i32>> {
        let slot_idx = self.active_slot;
        let position = self.slots[slot_idx].state.position;
        let stop = |this: &Self, t: i32| mode == GenerationMode::UntilEog && this.eog.contains(&t);
        let room = (self.info.context_tokens as usize).saturating_sub(position + 1);
        let limit = |n: usize| {
            n.min(maximum)
                .min(room)
                .min(self.capacity.saturating_sub(1))
        };
        if maximum <= 1 || stop(self, anchor) || room == 0 {
            self.flush_deferred_eval()?;
            return Ok(vec![self.sample_greedy()?]);
        }
        let profiling = self.mtp_work.as_ref().is_some_and(|m| m.profile.is_some());
        let turn_start = std::time::Instant::now();
        let mut t0 = turn_start;
        let mut lap = |this: &mut Self, i: usize| -> Result<()> {
            if profiling {
                this.stream.synchronize().map_err(failure)?;
                let now = std::time::Instant::now();
                if let Some(p) = this.mtp_work.as_mut().and_then(|m| m.profile.as_mut()) {
                    p[i] += (now - t0).as_nanos() as u64;
                }
                t0 = now;
            }
            Ok(())
        };
        let lookup_drafts = if arm.uses_lookup() {
            super::lookup::draft(
                &self.slots[slot_idx].tok_history,
                anchor,
                limit(self.lookup_draft_max),
            )
        } else {
            Vec::new()
        };
        let from_lookup = !lookup_drafts.is_empty();
        let (drafts, probs) = if from_lookup {
            (lookup_drafts, Vec::new())
        } else if arm.uses_mtp()
            && limit(self.mtp_draft_max) > 0
            && self.slots[slot_idx].mtp_pending_pos == Some(position - 1)
        {
            let (d, p) = self.mtp_draft(anchor, position, limit(self.mtp_draft_max), &stop)?;
            if d.is_empty() {
                self.flush_deferred_eval()?;
                let out = vec![self.sample_greedy()?];
                self.record_mtp_round(turn_start, 1, 1, &[]);
                return Ok(out);
            }
            (d, p)
        } else {
            self.flush_deferred_eval()?;
            return Ok(vec![self.sample_greedy()?]);
        };
        self.slots[slot_idx].deferred_token = None;
        lap(self, 0)?;
        self.verify_drafts(
            anchor,
            drafts,
            probs,
            from_lookup,
            maximum,
            true,
            turn_start,
            &stop,
            &mut lap,
        )
    }

    /// Greedy speculative step when `g0` was already evaluated: drafts tokens with
    /// `arm`, verifies `[g0, drafts]` in one trunk batch, and returns `[g0, ..]`.
    fn speculative_step(
        &mut self,
        arm: DraftArm,
        maximum: usize,
        mode: GenerationMode,
    ) -> Result<Vec<i32>> {
        let slot_idx = self.active_slot;
        let g0 = self.sample_greedy()?;
        let position = self.slots[slot_idx].state.position;
        let stop = |this: &Self, t: i32| mode == GenerationMode::UntilEog && this.eog.contains(&t);
        let room = (self.info.context_tokens as usize).saturating_sub(position + 1);
        let limit = |n: usize| {
            n.min(maximum.saturating_sub(1))
                .min(room.saturating_sub(1))
                .min(self.capacity.saturating_sub(1))
        };
        if stop(self, g0) {
            return Ok(vec![g0]);
        }
        let profiling = self.mtp_work.as_ref().is_some_and(|m| m.profile.is_some());
        let turn_start = std::time::Instant::now();
        let mut t0 = turn_start;
        let mut lap = |this: &mut Self, i: usize| -> Result<()> {
            if profiling {
                this.stream.synchronize().map_err(failure)?;
                let now = std::time::Instant::now();
                if let Some(p) = this.mtp_work.as_mut().and_then(|m| m.profile.as_mut()) {
                    p[i] += (now - t0).as_nanos() as u64;
                }
                t0 = now;
            }
            Ok(())
        };
        let lookup_drafts = if arm.uses_lookup() {
            super::lookup::draft(
                &self.slots[slot_idx].tok_history,
                g0,
                limit(self.lookup_draft_max),
            )
        } else {
            Vec::new()
        };
        let from_lookup = !lookup_drafts.is_empty();
        let (drafts, probs) = if from_lookup {
            (lookup_drafts, Vec::new())
        } else if arm.uses_mtp()
            && limit(self.mtp_draft_max) > 0
            && self.slots[slot_idx].mtp_pending_pos == Some(position - 1)
        {
            let (d, p) = self.mtp_draft(g0, position, limit(self.mtp_draft_max), &stop)?;
            if d.is_empty() {
                return Ok(vec![g0]);
            }
            (d, p)
        } else {
            return Ok(vec![g0]);
        };
        lap(self, 0)?;
        self.verify_drafts(
            g0,
            drafts,
            probs,
            from_lookup,
            maximum,
            false,
            turn_start,
            &stop,
            &mut lap,
        )
    }

    /// Up to `n_draft` tokens after `g0` from the MTP block, joining any unabsorbed
    /// verified tokens from the previous window into the first MTP pass and choosing
    /// verification width `1..=4` (`0..=3` drafts) via `MtpWindow`.
    fn mtp_draft(
        &mut self,
        g0: i32,
        position: usize,
        n_draft: usize,
        stop: &dyn Fn(&Self, i32) -> bool,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        let slot_idx = self.active_slot;
        let max_w = self.mtp_window_limit(n_draft);
        let probe = if self.draft_adaptive {
            self.slots[slot_idx].mtp_window.probe(max_w)
        } else {
            max_w
        };
        let should_start = if self.draft_adaptive {
            probe > 1 || (probe == 0 && self.slots[slot_idx].mtp_window.start(false))
        } else {
            max_w > 1
        };
        if !should_start {
            return Ok((Vec::new(), Vec::new()));
        }
        let hc_dim = self.params.hc_dim();
        let mut first_toks = {
            let slot = &mut self.slots[slot_idx];
            let u = slot.mtp_unabsorbed.len();
            let mw = self.mtp_work.as_mut().expect("mtp work");
            self.stream
                .memcpy_dtod(
                    &slot.mtp_pending_h.as_ref().expect("pending").slice(0..(u + 1) * hc_dim),
                    &mut mw.h_in.slice_mut(0..(u + 1) * hc_dim),
                )
                .map_err(failure)?;
            std::mem::take(&mut slot.mtp_unabsorbed)
        };
        let first_pos = position - first_toks.len();
        first_toks.push(g0);
        let mut ahead = vec![g0];
        self.read_ngrams_ahead(&ahead, position);
        let mut drafts = Vec::with_capacity(n_draft);
        let mut probs = Vec::with_capacity(n_draft);
        let (first_next, first_prob) = self
            .mtp_forward(&first_toks, first_pos, true)?
            .expect("draft token");
        drafts.push(first_next);
        ahead.push(first_next);
        self.read_ngrams_ahead(&ahead, position);
        probs.push(first_prob);
        if !stop(self, first_next) {
            let mut tok = first_next;
            let mut width = 2usize;
            while width < max_w
                && if probe != 0 {
                    width < probe
                } else {
                    self.slots[slot_idx].mtp_window.extend(width, &probs)
                }
            {
                let k = width - 1;
                let (next, prob) = self
                    .mtp_forward(&[tok], position + k, true)?
                    .expect("draft token");
                drafts.push(next);
                ahead.push(next);
                self.read_ngrams_ahead(&ahead, position);
                probs.push(prob);
                width += 1;
                if stop(self, next) {
                    break;
                }
                tok = next;
            }
        }
        Ok((drafts, probs))
    }

    /// Verifies `[g0, drafts]` at the slot's position with one trunk batch and
    /// keeps the trunk's state at the last accepted token via per-row snapshots.
    #[allow(clippy::too_many_arguments)]
    fn verify_drafts(
        &mut self,
        g0: i32,
        drafts: Vec<i32>,
        probs: Vec<f32>,
        from_lookup: bool,
        maximum: usize,
        anchor_already_emitted: bool,
        turn_start: std::time::Instant,
        stop: &dyn Fn(&Self, i32) -> bool,
        lap: &mut dyn FnMut(&mut Self, usize) -> Result<()>,
    ) -> Result<Vec<i32>> {
        let slot_idx = self.active_slot;
        let position = self.slots[slot_idx].state.position;
        let mut batch = Vec::with_capacity(drafts.len() + 1);
        batch.push(g0);
        batch.extend_from_slice(&drafts);
        self.slots[slot_idx].state.begin(&batch, position as u32, &self.info)?;
        self.slots[slot_idx].sampled_token = None;
        self.forward_chunk_inner(&batch, position, true)?;
        self.verify_argmax(batch.len())?;
        let mut ids = vec![0i32; batch.len()];
        {
            let mw = self.mtp_work.as_ref().expect("mtp work");
            self.stream
                .memcpy_dtoh(&mw.verify_ids.slice(0..batch.len()), &mut ids)
                .map_err(failure)?;
        }
        self.check_tier_error()?;
        if ids.iter().any(|&t| t < 0 || t as usize >= self.params.vocab) {
            self.slots[slot_idx].state.failed = true;
            return Err(Error::Backend("nonfinite qwen4exp CUDA logits during verify".into()));
        }

        // ids[r] is the trunk's token after batch[r].
        let mut out = if anchor_already_emitted {
            Vec::with_capacity(drafts.len() + 1)
        } else {
            vec![g0]
        };
        let mut accepted = 0usize;
        for (r, &d) in drafts.iter().enumerate() {
            if ids[r] != d || out.len() >= maximum {
                break;
            }
            out.push(d);
            accepted += 1;
            if stop(self, d) {
                break;
            }
        }
        let last_is_stop = out.last().copied().unwrap_or(g0);
        if !stop(self, last_is_stop) && out.len() < maximum {
            out.push(ids[accepted]);
        }
        {
            let mw = self.mtp_work.as_mut().expect("mtp work");
            mw.proposed += drafts.len() as u64;
            mw.accepted += accepted as u64;
            mw.batches += 1;
            if from_lookup {
                mw.lookup_proposed += drafts.len() as u64;
                mw.lookup_accepted += accepted as u64;
            }
        }

        // Every token in `batch[..evaluated]` (all returned tokens except the bonus token at
        // the end of `out`, plus `g0` when `anchor_already_emitted`) is evaluated.
        let evaluated = if anchor_already_emitted {
            out.len()
        } else {
            out.len() - 1
        };
        if let Some(trace) = self.expert_trace.as_mut() {
            trace.flush_trunk_batch(
                &self.stream,
                position as u32,
                TraceBatchKind::Verify,
                batch.len(),
                evaluated,
                Some((accepted, drafts.len())),
            )?;
        }

        if self.use_gdn_ro && batch.len() > 1 {
            let k_heads_i32 = self.params.k_heads as i32;
            let v_heads_i32 = self.params.v_heads as i32;
            let state_dim_i32 = self.params.state_dim as i32;
            let eval_i32 = evaluated as i32;
            let stride_rows_i32 = self.verify_max as i32;
            let state_base = self.hist_rec_elems;
            let state_total = self.num_gdn_layers * self.gdn_state_elems;
            let mut states = self.slots[slot_idx]
                .recurrent_state
                .slice_mut(state_base..state_base + state_total);
            let mw = self.mtp_work.as_ref().expect("mtp work");
            let cfg_c = LaunchConfig {
                grid_dim: (
                    self.params.v_heads as u32,
                    (self.params.state_dim as u32).div_ceil(16),
                    self.num_gdn_layers as u32,
                ),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args_c = self
                .stream
                .launch_builder(&self.functions["w4_gdn_commit_ro"]);
            args_c.arg(&mw.ro_qkv);
            args_c.arg(&mw.ro_decay);
            args_c.arg(&mw.ro_beta);
            args_c.arg(&mut states);
            args_c.arg(&k_heads_i32);
            args_c.arg(&v_heads_i32);
            args_c.arg(&state_dim_i32);
            args_c.arg(&eval_i32);
            args_c.arg(&stride_rows_i32);
            unsafe { args_c.launch(cfg_c) }.map_err(failure)?;
        }

        if evaluated < batch.len() {
            lap(self, 1)?;
            if self.snap_elems > 0 {
                let snap_off = (evaluated - 1) * self.snap_elems;
                let mw = self.mtp_work.as_ref().expect("mtp work");
                self.stream
                    .memcpy_dtod(
                        &mw.snap_recurrent.slice(snap_off..snap_off + self.snap_elems),
                        &mut self.slots[slot_idx]
                            .recurrent_state
                            .slice_mut(0..self.snap_elems),
                    )
                    .map_err(failure)?;
            }
            self.slots[slot_idx].tok_history.truncate(position + evaluated);
        }

        if self.mtp.is_some() {
            let uses_mtp = self.slot_arm(&self.slots[slot_idx]).is_some_and(DraftArm::uses_mtp);
            if !from_lookup {
                // `mtp_draft` step k=0 already absorbed `g0` at `position`; queue any
                // accepted draft tokens `batch[1..evaluated]` and their trunk residuals
                // `res_hc[0..evaluated * hc_dim]` to join the next `mtp_draft` pass.
                let hc_dim = self.params.hc_dim();
                let slot = &mut self.slots[slot_idx];
                slot.mtp_unabsorbed.clear();
                slot.mtp_unabsorbed.extend_from_slice(&batch[1..evaluated]);
                let pending = slot.mtp_pending_h.as_mut().expect("mtp pending buffer");
                self.stream
                    .memcpy_dtod(
                        &self.work.res_hc.slice(0..evaluated * hc_dim),
                        &mut pending.slice_mut(0..evaluated * hc_dim),
                    )
                    .map_err(failure)?;
                slot.mtp_pending_pos = Some(position + evaluated - 1);
            } else if uses_mtp {
                self.mtp_absorb(&batch[..evaluated], position)?;
            } else {
                self.mtp_keep_pending(evaluated, position)?;
            }
        }
        let new_pos = position + evaluated;
        self.memory.kv_live_bytes =
            (self.num_qsa_layers * 2 * new_pos * self.params.kv_width() * 4) as u64;
        self.slots[slot_idx].state.finish(evaluated);
        self.slots[slot_idx].sampled_token = None;
        if evaluated == batch.len() {
            lap(self, 1)?;
        } else {
            lap(self, 2)?;
        }
        if self.counts_staged {
            self.rebalance_experts()?;
        }
        if !from_lookup {
            self.record_mtp_round(turn_start, batch.len(), evaluated, &probs);
        }
        Ok(out)
    }
}

impl Backend for Qwen4ExpCuda {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn logits(&self) -> Result<&[f32]> {
        let slot = &self.slots[self.active_slot];
        if slot.sampled_token.is_some() || slot.deferred_token.is_some() {
            return Err(Error::Invalid(
                "logits were not copied during evaluate_for_sampling; call evaluate()".into(),
            ));
        }
        slot.state.logits(&slot.logits)
    }

    fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        self.tokenizer
            .as_ref()
            .map_err(|e| Error::Backend(e.to_string()))?
            .tokenize(text)
    }

    fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        self.tokenizer
            .as_ref()
            .map_err(|e| Error::Backend(e.to_string()))?
            .detokenize(tokens)
    }

    fn reset(&mut self) -> Result<()> {
        self.reset_slot_state(self.active_slot)?;
        self.memory.kv_live_bytes = 0;
        Ok(())
    }

    fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.ensure_tier_alive()?;
        self.slots[self.active_slot].deferred_token = None;
        self.run_eval(tokens, position, true)
    }

    fn evaluate_for_sampling(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.ensure_tier_alive()?;
        let slot_idx = self.active_slot;
        self.slots[slot_idx].deferred_token = None;
        if tokens.len() == 1 && !self.draft_arms.is_empty() {
            self.slots[slot_idx]
                .state
                .begin(tokens, position, &self.info)?;
            self.slots[slot_idx].state.failed = false;
            self.slots[slot_idx].sampled_token = None;
            self.slots[slot_idx].deferred_token = Some(tokens[0]);
            if self.slots[slot_idx].mtp_last_end.is_none() {
                self.slots[slot_idx].mtp_last_end = Some(std::time::Instant::now());
            }
            return Ok(());
        }
        self.run_eval(tokens, position, false)
    }

    fn embedding_dim(&self) -> Option<usize> {
        Some(self.params.width)
    }

    fn evaluate_embeddings(&mut self, embeddings: &[f32], position: u32) -> Result<()> {
        self.ensure_tier_alive()?;
        self.slots[self.active_slot].deferred_token = None;
        self.run_eval_embeddings(embeddings, position, true)
    }

    fn evaluate_embeddings_for_sampling(
        &mut self,
        embeddings: &[f32],
        position: u32,
    ) -> Result<()> {
        self.ensure_tier_alive()?;
        self.slots[self.active_slot].deferred_token = None;
        self.run_eval_embeddings(embeddings, position, false)
    }

    fn sample_greedy(&mut self) -> Result<i32> {
        self.ensure_tier_alive()?;
        self.flush_deferred_eval()?;
        let slot = &mut self.slots[self.active_slot];
        if slot.state.failed || slot.state.position == 0 {
            return Err(Error::Invalid("no valid evaluation to sample from".into()));
        }
        slot.in_decode = true;
        if let Some(tok) = slot.sampled_token {
            return Ok(tok);
        }
        greedy(&slot.logits)
    }

    fn is_eog(&self, token: i32) -> bool {
        self.eog.contains(&token)
    }

    fn sample_tokens(&mut self, maximum: usize, mode: GenerationMode) -> Result<Vec<i32>> {
        self.ensure_tier_alive()?;
        if maximum == 0 {
            return Err(Error::Invalid("sample maximum must be positive".into()));
        }
        self.rebalanced_this_step = false;
        let slot = self.active_slot;
        if self.draft_arms.is_empty() {
            return Ok(vec![self.sample_greedy()?]);
        }
        let out = if let Some(anchor) = self.slots[slot].deferred_token {
            match self.slot_arm(&self.slots[slot]) {
                Some(arm) => self.speculative_step_from_anchor(arm, anchor, maximum, mode)?,
                None => vec![self.sample_greedy()?],
            }
        } else if self.slots[slot].sampled_token.is_some() {
            match self.slot_arm(&self.slots[slot]) {
                Some(arm) => self.speculative_step(arm, maximum, mode)?,
                None => vec![self.sample_greedy()?],
            }
        } else {
            return Ok(vec![self.sample_greedy()?]);
        };
        if !self.draft_arms.first().is_some_and(|a| a.uses_mtp()) {
            let now = std::time::Instant::now();
            let warm = self.expert_counts.is_none() || self.gpu_owns_cache || self.rebalances_done >= 4;
            let rebalanced = self.rebalanced_this_step;
            let s = &mut self.slots[slot];
            if warm && !rebalanced && let Some(prev) = s.mtp_last_end {
                s.draft_policy.record(out.len(), (now - prev).as_nanos() as u64);
            }
            s.mtp_last_end = Some(now);
        }
        self.slots[slot].in_decode = true;
        Ok(out)
    }

    fn speculation_stats(&self) -> Option<SpeculationStats> {
        if let Some(mw) = self.mtp_work.as_ref().filter(|m| m.profile.is_some()) {
            let p = mw.profile.expect("profile");
            eprintln!(
                "palito: draft profile ms draft={:.1} verify={:.1} reeval={:.1}; \
                 lookup {}/{} accepted, mtp {}/{} accepted",
                p[0] as f64 / 1e6,
                p[1] as f64 / 1e6,
                p[2] as f64 / 1e6,
                mw.lookup_accepted,
                mw.lookup_proposed,
                mw.accepted - mw.lookup_accepted,
                mw.proposed - mw.lookup_proposed,
            );
        }
        self.mtp_work.as_ref().map(|mw| SpeculationStats {
            proposed_tokens: mw.proposed,
            accepted_tokens: mw.accepted,
            verification_batches: mw.batches,
        })
    }

    fn memory_usage(&self) -> Option<MemoryUsage> {
        Some(self.memory.clone())
    }

    fn expert_tier_stats(&self) -> Option<crate::expert_ram::RamTierStats> {
        self.expert_tier
            .as_ref()
            .map(super::expert_tier::ExpertTier::stats)
    }

    fn expert_tier_timing(&self) -> Option<crate::expert_ram::TierTiming> {
        self.expert_tier
            .as_ref()
            .map(super::expert_tier::ExpertTier::timing)
    }

    fn kv_precision(&self) -> Option<&'static str> {
        Some("f32")
    }

    fn embed(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        self.ensure_tier_alive()?;
        if tokens.is_empty()
            || tokens.len() > self.info.context_tokens as usize
            || tokens
                .iter()
                .any(|&t| t < 0 || t as u32 >= self.info.vocab_tokens)
        {
            return Err(Error::Invalid(
                "empty tokens, invalid token ID, or input exceeds context".into(),
            ));
        }
        self.reset()?;
        let mut offset = 0usize;
        let mut last_count = 0usize;
        while offset < tokens.len() {
            let take = (tokens.len() - offset).min(self.capacity);
            self.forward_chunk(&tokens[offset..offset + take], offset, TraceBatchKind::Prefill)?;
            offset += take;
            last_count = take;
        }
        self.eval_final_hc_head(last_count)?;
        let w = self.params.width;
        let mut out = vec![0.0f32; w];
        self.stream
            .memcpy_dtoh(&self.work.mixed.slice(0..w), &mut out)
            .map_err(failure)?;
        self.check_tier_error()?;
        if out.iter().any(|x| !x.is_finite()) {
            return Err(Error::Backend("nonfinite qwen4exp CUDA embedding".into()));
        }
        l2_normalize(&mut out);
        self.reset()?;
        Ok(out)
    }
}

impl SlotBackend for Qwen4ExpCuda {
    fn slot_count(&self) -> usize {
        self.slots.len()
    }

    fn slot_allocated(&self, slot: usize) -> bool {
        self.slots.get(slot).is_some_and(|s| s.allocated)
    }

    fn shared_burst_tokens(&self) -> usize {
        if self.draft_arms.is_empty() { 1 } else { 4 }
    }

    fn select_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.slots.len() {
            return Err(Error::Invalid(format!("slot {slot} out of range")));
        }
        self.ensure_slot_allocated(slot)?;
        self.active_slot = slot;
        Ok(())
    }

    fn restorable(&self, _slot: usize, _prompt: &[i32]) -> usize {
        0
    }

    fn abandon_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.slots.len() {
            return Err(Error::Invalid(format!("slot {slot} out of range")));
        }
        self.stream.synchronize().map_err(failure)?;
        self.reset_slot_state(slot)
    }

    fn device_alive(&mut self) -> Result<()> {
        self.ensure_tier_alive()?;
        self.stream.synchronize().map_err(failure)?;
        if let Some(tier) = self.expert_tier.as_ref() {
            tier.release_lease();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::wave4_device::compile_wave4_functions;

    /// Verifies that offloaded MoE pointer launches with `zero_dptr = 0, force_warps1 = 1`
    /// (`matvec_warps_per_row`) produce bit-identical IEEE-754 outputs across verify batch
    /// sizes `count = 1..=4` (`sel = 8, 16, 24, 32`) on AD-IQ3_S expert shapes.
    #[test]
    fn offload_chunk_grows_only_while_the_expert_cache_can_pay() {
        const MIB: u64 = 1 << 20;
        let work = |chunk: usize| chunk as u64 * MIB;
        // Plenty of cache: the largest chunk.
        assert_eq!(offload_chunk(32, 512, 12_000 * MIB, work), 512);
        assert_eq!(offload_chunk(32, OFFLOAD_CHUNK_MAX, 30_000 * MIB, work), 2048);
        assert_eq!(offload_chunk(32, OFFLOAD_CHUNK_MAX, 12_000 * MIB, work), 1024);
        // 1/10 of the cache pays for 204 more tokens: 128 fits, 256 does not.
        assert_eq!(offload_chunk(32, 512, 2_040 * MIB, work), 128);
        // No cache left: the starting chunk, also when the fit made it smaller.
        assert_eq!(offload_chunk(32, 512, 0, work), 32);
        assert_eq!(offload_chunk(16, 512, 0, work), 16);
        // `--prefill-chunk` is the upper limit, power of two or not.
        assert_eq!(offload_chunk(32, 100, 12_000 * MIB, work), 100);
        assert_eq!(offload_chunk(8, 8, 12_000 * MIB, work), 8);
    }

    #[test]
    fn qwen4_offloaded_moe_ptrs_z_fw1_matches_single_row_bits() {
        let Ok(cuda) = CudaContext::new(0) else {
            return;
        };
        let stream = cuda.default_stream();
        let (major, minor) = cuda.compute_capability().unwrap();
        let f = compile_wave4_functions(&cuda, major, minor, None, KvFormat::F32).unwrap();

        let (width, rows, n_exp, k_used, max_t) = (2048usize, 512usize, 4usize, 8usize, 4usize);
        let x_host: Vec<f32> = (0..max_t * width)
            .map(|i| (((i * 7919 + 17) % 1009) as f32 - 504.0) / 300.0)
            .collect();
        let d_x = stream.clone_htod(&x_host).unwrap();
        let ids_host: Vec<i32> = (0..max_t * k_used)
            .map(|i| ((i * 3 + 1) % n_exp) as i32)
            .collect();
        let d_ids = stream.clone_htod(&ids_host).unwrap();
        let (w_i32, r_i32, zero_dptr, fw1) = (width as i32, rows as i32, 0u64, 1i32);

        for &(kind, block_bytes) in &[(21i32, 110usize), (23, 136), (12, 144)] {
            // Confirm `offload_warps_per_row` indeed shifts with `count` for IQ3_S/IQ4_XS,
            // while `matvec_warps_per_row` stays constant at 1 across count = 1..=4.
            for c in 1..=max_t {
                assert_eq!(
                    crate::cuda::matvec_warps_per_row(kind, rows as u32, (c * k_used) as u32, width as u32),
                    1
                );
            }
            if matches!(kind, 21 | 23) {
                assert_eq!(super::super::expert_cache::offload_warps_per_row(kind, 512, 8, 2048), 4);
                assert_eq!(super::super::expert_cache::offload_warps_per_row(kind, 512, 32, 2048), 1);
            }

            let exp_bytes = rows * (width / 256) * block_bytes;
            let make_w = |seed: usize| -> Vec<u8> {
                let mut b: Vec<u8> = (0..n_exp * exp_bytes)
                    .map(|i| (((i.wrapping_add(seed)).wrapping_mul(2654435761)) >> 11) as u8)
                    .collect();
                for blk in b.chunks_mut(block_bytes) {
                    // Valid small positive f16 scale(s) (`0x2400` = 0.015625, `0x2000` = 0.0078125).
                    blk[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
                    if kind == 12 {
                        blk[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
                    }
                }
                b
            };
            let d_gate = stream.clone_htod(&make_w(1)).unwrap();
            let d_up = stream.clone_htod(&make_w(7)).unwrap();
            let g_base = d_gate.device_ptr(&stream).0;
            let u_base = d_up.device_ptr(&stream).0;
            let g_ptrs: Vec<u64> = (0..n_exp).map(|e| g_base + (e * exp_bytes) as u64).collect();
            let u_ptrs: Vec<u64> = (0..n_exp).map(|e| u_base + (e * exp_bytes) as u64).collect();
            let d_g_ptrs = stream.clone_htod(&g_ptrs).unwrap();
            let d_u_ptrs = stream.clone_htod(&u_ptrs).unwrap();

            let launch_gu = |x_view: &cudarc::driver::CudaView<f32>,
                             ids_view: &cudarc::driver::CudaView<i32>,
                             y_out: &mut CudaSlice<f32>,
                             count: usize| {
                let sel = (count * k_used) as u32;
                let batched = if count > 1 { k_used as i32 } else { 0i32 };
                let cfg = LaunchConfig {
                    grid_dim: ((rows as u32).div_ceil(8), sel, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                if kind == 12 {
                    let mut b = stream.launch_builder(&f["w4_packed_gate_up_rows_ptrs_z"]);
                    b.arg(&d_g_ptrs).arg(&kind).arg(&d_u_ptrs).arg(&kind)
                        .arg(x_view).arg(y_out).arg(&w_i32).arg(&r_i32)
                        .arg(ids_view).arg(&batched).arg(&zero_dptr).arg(&fw1);
                    unsafe { b.launch(cfg) }.unwrap();
                } else {
                    let mut b = stream.launch_builder(&f["w4_iq_gate_up_rows_ptrs_z"]);
                    b.arg(&d_g_ptrs).arg(&d_u_ptrs).arg(&kind)
                        .arg(x_view).arg(y_out).arg(&w_i32).arg(&r_i32)
                        .arg(ids_view).arg(&batched).arg(&zero_dptr).arg(&fw1);
                    unsafe { b.launch(cfg) }.unwrap();
                }
            };

            let mut refs = Vec::with_capacity(max_t);
            for t in 0..max_t {
                let xv = d_x.slice(t * width..(t + 1) * width);
                let idv = d_ids.slice(t * k_used..(t + 1) * k_used);
                let mut y = stream.alloc_zeros::<f32>(k_used * rows).unwrap();
                launch_gu(&xv, &idv, &mut y, 1);
                refs.push(stream.clone_dtoh(&y).unwrap());
            }

            for count in 2..=max_t {
                let xv = d_x.slice(0..count * width);
                let idv = d_ids.slice(0..count * k_used);
                let mut y = stream.alloc_zeros::<f32>(count * k_used * rows).unwrap();
                launch_gu(&xv, &idv, &mut y, count);
                let got = stream.clone_dtoh(&y).unwrap();
                for t in 0..count {
                    let slice = &got[t * k_used * rows..(t + 1) * k_used * rows];
                    for (i, (g, e)) in slice.iter().zip(&refs[t]).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            e.to_bits(),
                            "kind={kind} count={count} t={t} elem={i}: got={g} exp={e}"
                        );
                    }
                }
            }
        }
    }

    /// `w4_qsa_select_tokens` keeps the best pools, ties to the lower pool, in ascending order.
    #[test]
    fn qsa_select_tokens_matches_a_sort() {
        let Ok(cuda) = CudaContext::new(0) else {
            return;
        };
        let stream = cuda.default_stream();
        let (major, minor) = cuda.compute_capability().unwrap();
        let f = compile_wave4_functions(&cuda, major, minor, None, KvFormat::F32).unwrap();
        let (kpool, count) = (4usize, 4usize);
        for (max_pools, start_pos) in [(512usize, 1000usize), (512, 2046), (512, 4214), (512, 8000), (3, 13), (512, 65_000)] {
            let n_pool_max = (start_pos + count) / kpool + 3;
            let stride = max_pools * kpool + kpool;
            // Few distinct values (many ties), both zeros, negatives and one infinity.
            for distinct in [5usize, 100_003] {
                let scores: Vec<f32> = (0..count * n_pool_max)
                    .map(|i| match i % 97 {
                        0 => -0.0,
                        1 => 0.0,
                        2 => f32::NEG_INFINITY,
                        _ => ((i * 7919 + 13) % distinct) as f32 * 0.37 - distinct as f32 * 0.2,
                    })
                    .collect();
                let d_scores = stream.clone_htod(&scores).unwrap();
                let mut d_sel = stream.clone_htod(&vec![-1i32; count * stride]).unwrap();
                let mut d_counts = stream.alloc_zeros::<i32>(count).unwrap();
                let args = [start_pos, kpool, max_pools, n_pool_max, stride].map(|v| v as i32);
                let mut b = stream.launch_builder(&f["w4_qsa_select_tokens"]);
                b.arg(&d_scores).arg(&mut d_sel).arg(&mut d_counts);
                for a in &args {
                    b.arg(a);
                }
                let cfg = LaunchConfig { grid_dim: (count as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                unsafe { b.launch(cfg) }.unwrap();
                let (sel, counts) = (stream.clone_dtoh(&d_sel).unwrap(), stream.clone_dtoh(&d_counts).unwrap());
                for t in 0..count {
                    let visible = start_pos + t + 1;
                    let pools = visible / kpool;
                    let row = &scores[t * n_pool_max..];
                    let mut order: Vec<usize> = (0..pools).collect();
                    order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap());
                    order.truncate(max_pools);
                    order.sort_unstable();
                    let expected: Vec<i32> = order
                        .iter()
                        .flat_map(|p| p * kpool..(p + 1) * kpool)
                        .chain(pools * kpool..visible)
                        .map(|v| v as i32)
                        .collect();
                    assert_eq!(counts[t] as usize, expected.len(), "start={start_pos} t={t}");
                    assert_eq!(sel[t * stride..][..expected.len()], expected[..], "start={start_pos} t={t} distinct={distinct}");
                }
            }
        }
    }

    /// The split decode kernels attend the selected tokens as `w4_qsa_attend_indexed` does.
    #[test]
    fn qsa_attend_split_matches_indexed() {
        let Ok(cuda) = CudaContext::new(0) else {
            return;
        };
        let stream = cuda.default_stream();
        let (major, minor) = cuda.compute_capability().unwrap();
        let f = compile_wave4_functions(&cuda, major, minor, None, KvFormat::F32).unwrap();
        let (heads, kv_heads, head_dim, stride) = (16usize, 2usize, 256usize, 2052usize);
        for (count, start_pos) in [(1usize, 2500usize), (4, 2500), (4, 2049)] {
            let n_ctx = start_pos + count;
            let q = stream.clone_htod(&test_wave(count * heads * head_dim, 7919)).unwrap();
            let k = stream.clone_htod(&test_wave(n_ctx * kv_heads * head_dim, 104_729)).unwrap();
            let v = stream.clone_htod(&test_wave(n_ctx * kv_heads * head_dim, 1_299_709)).unwrap();
            let counts: Vec<i32> = (0..count).map(|t| 2048 + t as i32 % 4).collect();
            let mut sel = vec![-1i32; count * stride];
            for t in 0..count {
                // Drop one run of tokens in the middle, a different one per row.
                let skip = start_pos + t + 1 - counts[t] as usize;
                let gap = 100 + 300 * t;
                for (i, s) in sel[t * stride..][..counts[t] as usize].iter_mut().enumerate() {
                    *s = (if i < gap { i } else { i + skip }) as i32;
                }
            }
            let (d_sel, d_counts) = (stream.clone_htod(&sel).unwrap(), stream.clone_htod(&counts).unwrap());
            let mut want = stream.alloc_zeros::<f32>(count * heads * head_dim).unwrap();
            let mut got = stream.alloc_zeros::<f32>(count * heads * head_dim).unwrap();
            let mut partials = stream.alloc_zeros::<f32>(count * heads * ATTN_MAX_SPLITS * (head_dim + 2)).unwrap();
            let [h, kvh, hd, st, pos, splits] =
                [heads, kv_heads, head_dim, stride, start_pos, ATTN_MAX_SPLITS].map(|x| x as i32);
            let cfg = |y: usize, z: usize| LaunchConfig {
                grid_dim: (heads as u32, y as u32, z as u32),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut b = stream.launch_builder(&f["w4_qsa_attend_indexed"]);
            b.arg(&q).arg(&k).arg(&v).arg(&d_sel).arg(&d_counts).arg(&st).arg(&mut want).arg(&h).arg(&kvh).arg(&hd);
            unsafe { b.launch(cfg(count, 1)) }.unwrap();
            let mut b = stream.launch_builder(&f["w4_qsa_attend_split"]);
            b.arg(&q).arg(&k).arg(&v).arg(&mut partials).arg(&h).arg(&kvh).arg(&hd).arg(&pos).arg(&splits);
            b.arg(&d_sel).arg(&d_counts).arg(&st);
            unsafe { b.launch(cfg(ATTN_MAX_SPLITS, count)) }.unwrap();
            let combine = if count == 1 { splits } else { -(pos + 1) };
            let mut b = stream.launch_builder(&f["w4_attend_combine_decode"]);
            b.arg(&partials).arg(&mut got).arg(&hd).arg(&combine).arg(&0i32);
            unsafe { b.launch(cfg(count, 1)) }.unwrap();
            let (want, got) = (stream.clone_dtoh(&want).unwrap(), stream.clone_dtoh(&got).unwrap());
            for (i, (w, g)) in want.iter().zip(&got).enumerate() {
                assert!((w - g).abs() < 1e-3, "count={count} start={start_pos} i={i}: {w} vs {g}");
            }
            assert!(want.iter().any(|w| w.abs() > 0.01));
        }
    }

    fn test_wave(n: usize, mul: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * mul) % 1999) as f32 - 999.0) / 512.0)
            .collect()
    }

    fn q8_0_bytes(rows: usize, width: usize, seed: u32) -> Vec<u8> {
        let nb = width / 32;
        let mut out = vec![0u8; rows * nb * 34];
        let mut s = seed;
        let scales: [u16; 4] = [0x3c00, 0x3800, 0xb400, 0x2e00];
        for b in 0..rows * nb {
            let p = &mut out[b * 34..(b + 1) * 34];
            let d = scales[(b + seed as usize) % scales.len()];
            p[0..2].copy_from_slice(&d.to_le_bytes());
            for j in 0..32 {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                p[2 + j] = (s >> 24) as u8;
            }
        }
        out
    }

    fn fill_quant_expert(bytes: usize, block_bytes: usize, scale_off: usize, seed: u32) -> Vec<u8> {
        let mut out = vec![0u8; bytes];
        let mut s = seed;
        let scales: [u16; 4] = [0x3400, 0x2c00, 0xb000, 0x3000];
        for b in 0..bytes / block_bytes {
            let p = &mut out[b * block_bytes..(b + 1) * block_bytes];
            for i in 0..block_bytes {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                p[i] = (s >> 24) as u8;
            }
            let d = scales[(b + seed as usize) % scales.len()];
            p[scale_off..scale_off + 2].copy_from_slice(&d.to_le_bytes());
            if matches!(block_bytes, 144 | 176) {
                let dm = scales[(b + seed as usize + 1) % scales.len()];
                p[2..4].copy_from_slice(&dm.to_le_bytes());
            }
        }
        out
    }

    fn setup_fns() -> (Arc<CudaContext>, Arc<cudarc::driver::CudaStream>, HashMap<&'static str, CudaFunction>) {
        let cuda = CudaContext::new(0).expect("cuda device");
        let (major, minor) = cuda.compute_capability().expect("compute capability");
        let stream = cuda.default_stream();
        let mut fns = compile_wave4_functions(&cuda, major, minor, None, KvFormat::F16).expect("wave4");
        compile_prefill_fast_functions(&cuda, major, minor, None, &mut fns).expect("prefill_fast");
        (cuda, stream, fns)
    }

    #[test]
    fn qwen4_prefill_q8_0_c8_4r_matches_prefill_matmul_8_bits() {
        let (_cuda, stream, fns) = setup_fns();
        let kind = 8i32;
        for &(rows, width, tokens) in &[
            (64usize, 512usize, 16usize),
            (67, 512, 11),
            (5, 96, 13),
            (19, 2048, 9),
            (512, 2048, 64),
        ] {
            let w_host = q8_0_bytes(rows, width, (rows * 31 + width) as u32);
            let x_host = test_wave(tokens * width, 73);
            let d_w = stream.clone_htod(&w_host).unwrap();
            let d_x = stream.clone_htod(&x_host).unwrap();
            let mut y_ref = stream.alloc_zeros::<f32>(tokens * rows).unwrap();
            let mut y_got = stream.alloc_zeros::<f32>(tokens * rows).unwrap();
            let (w_i32, r_i32, t_i32) = (width as i32, rows as i32, tokens as i32);
            unsafe {
                let mut a = stream.launch_builder(&fns["prefill_matmul_8"]);
                a.arg(&d_w).arg(&kind).arg(&d_x).arg(&mut y_ref).arg(&w_i32).arg(&r_i32).arg(&t_i32);
                a.launch(LaunchConfig {
                    grid_dim: (rows as u32, (tokens as u32).div_ceil(8), 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                }).unwrap();
                let mut b = stream.launch_builder(&fns["q4e_q8_0_c8_4r"]);
                b.arg(&d_w).arg(&d_x).arg(&mut y_got).arg(&w_i32).arg(&r_i32).arg(&t_i32);
                b.launch(LaunchConfig {
                    grid_dim: ((rows as u32).div_ceil(4), (tokens as u32).div_ceil(8), 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                }).unwrap();
            }
            let h_ref = stream.clone_dtoh(&y_ref).unwrap();
            let h_got = stream.clone_dtoh(&y_got).unwrap();
            for (i, (r, g)) in h_ref.iter().zip(h_got.iter()).enumerate() {
                assert_eq!(
                    r.to_bits(),
                    g.to_bits(),
                    "q4e_q8_0_c8_4r mismatch at ({rows}x{width}, T={tokens}) idx={i}: ref={r} got={g}"
                );
            }
        }
    }

    #[test]
    fn qwen4_prefill_q8_0_tiled_needs_enough_blocks() {
        // (rows, tokens, faster) as measured on an RTX 5090.
        for (rows, tokens, faster) in [
            (12288, 32, false),
            (12288, 64, true),
            (8192, 512, true),
            (2048, 128, false),
            (2048, 256, true),
            (1024, 256, false),
            (1024, 512, true),
            (260, 512, false),
        ] {
            assert_eq!(q8_tiled_is_faster(rows, tokens), faster, "{rows} rows, {tokens} tokens");
        }
    }

    fn launch_cfg(grid: (u32, u32, u32), block: u32, shared: u32) -> LaunchConfig {
        LaunchConfig { grid_dim: grid, block_dim: (block, 1, 1), shared_mem_bytes: shared }
    }

    fn f16_wave(n: usize, mul: usize) -> Vec<u16> {
        test_wave(n, mul).iter().map(|&v| half::f16::from_f32(v).to_bits()).collect()
    }

    /// Tensor-core prompt attention, over every key or over the selected ones, against the
    /// kernels that compute one head of one token at a time.
    #[test]
    fn qwen4_prefill_attention_matches_the_per_token_kernels() {
        let (_cuda, stream, fns) = setup_fns();
        if !fns.contains_key("q4e_attend_dense") {
            return;
        }
        let (heads, kv_heads, dim, stride, kpool) = (16usize, 2usize, 256usize, 2052usize, 4usize);
        let bench = std::env::var_os("Q4E_BENCH").is_some();
        for (start, count, top) in
            [(0usize, 256usize, 0usize), (0, 37, 0), (500, 33, 0), (1792, 256, 0), (3000, 256, 512), (2047, 77, 512), (43, 41, 3)]
        {
            let context = start + count;
            let n_pool_max = context / kpool;
            let q = stream.clone_htod(&test_wave(count * heads * dim, 7919)).unwrap();
            let k = stream.clone_htod(&f16_wave(context * kv_heads * dim, 104_729)).unwrap();
            let v = stream.clone_htod(&f16_wave(context * kv_heads * dim, 1_299_709)).unwrap();
            let mut want = stream.alloc_zeros::<f32>(count * heads * dim).unwrap();
            let mut got = stream.clone_htod(&vec![f32::NAN; count * heads * dim + 64]).unwrap();
            let [h, kvh, d, st, pos, n, npm] =
                [heads, kv_heads, dim, stride, start, count, n_pool_max].map(|x| x as i32);
            let scale = 1.0 / (dim as f32).sqrt();
            // Each token selects another set of pools, plus the keys of the unfinished pool.
            let (mut sel, mut counts) = (vec![-1i32; count * stride], vec![0i32; count]);
            for t in 0..count {
                let (visible, row) = (start + t + 1, &mut sel[t * stride..][..stride]);
                let pools = visible / kpool;
                let skip = (t * 7) % (pools.saturating_sub(top) + 1);
                let keys = (skip..skip + top.min(pools))
                    .flat_map(|p| p * kpool..(p + 1) * kpool)
                    .chain(pools * kpool..visible);
                for key in keys {
                    row[counts[t] as usize] = key as i32;
                    counts[t] += 1;
                }
            }
            let mut d_sel = stream.clone_htod(&sel).unwrap();
            let mut d_counts = stream.clone_htod(&counts).unwrap();
            let mut scratch =
                stream.clone_htod(&vec![-1i32; count * n_pool_max + 1]).unwrap();
            let grid = (n as u32).div_ceil(PREFILL_ATTN_TOKENS);
            for round in 0..2 {
                stream.synchronize().unwrap();
                let started = std::time::Instant::now();
                let name = if top == 0 { "w4_nope_attend_batch" } else { "w4_qsa_attend_indexed" };
                let mut a = stream.launch_builder(&fns[name]);
                a.arg(&q).arg(&k).arg(&v);
                if top > 0 {
                    a.arg(&d_sel).arg(&d_counts).arg(&st);
                }
                a.arg(&mut want).arg(&h).arg(&kvh).arg(&d);
                if top == 0 {
                    a.arg(&pos);
                }
                if round == 0 || top == 0 {
                    unsafe { a.launch(launch_cfg((heads as u32, count as u32, 1), 256, 0)) }.unwrap();
                }
                stream.synchronize().unwrap();
                let old = started.elapsed();
                let started = std::time::Instant::now();
                if top > 0 && round == 0 {
                    let mut a = stream.launch_builder(&fns["q4e_merge_pools"]);
                    a.arg(&mut scratch).arg(&mut d_sel).arg(&mut d_counts).arg(&pos).arg(&n).arg(&npm).arg(&st);
                    unsafe { a.launch(launch_cfg((grid, 1, 1), 256, 0)) }.unwrap();
                }
                let name = if top == 0 { "q4e_attend_dense" } else { "q4e_attend_pooled" };
                let mut a = stream.launch_builder(&fns[name]);
                a.arg(&q).arg(&k).arg(&v).arg(&mut got).arg(&h).arg(&kvh).arg(&pos).arg(&n).arg(&scale);
                if top > 0 {
                    a.arg(&d_sel).arg(&d_counts).arg(&st);
                }
                unsafe { a.launch(launch_cfg((grid, kv_heads as u32, 1), 256, PREFILL_ATTN_SHARED)) }.unwrap();
                stream.synchronize().unwrap();
                if bench {
                    println!("BENCH attention start={start} n={count} top={top}: {old:?} -> {:?}", started.elapsed());
                }
            }
            let (want, got) = (stream.clone_dtoh(&want).unwrap(), stream.clone_dtoh(&got).unwrap());
            assert!(got[want.len()..].iter().all(|v| v.is_nan()), "wrote past the output");
            let err = relative_error(&want, &got[..want.len()]);
            assert!(err < 3e-3, "start={start} count={count} top={top}: error {err}");
            assert!(want.iter().any(|w| w.abs() > 0.01));
        }
    }

    /// The prompt versions of the recurrent kernels: the state stays bit-exact, the
    /// outputs differ by rounding.
    #[test]
    fn qwen4_prefill_recurrent_kernels_match_the_decode_kernels() {
        let (_cuda, stream, fns) = setup_fns();
        let (k_heads, v_heads, dim) = (16usize, 32usize, 128usize);
        let conv_ch = (2 * k_heads + v_heads) * dim;
        let bench = std::env::var_os("Q4E_BENCH").is_some();
        for count in [256usize, 32, 37] {
            let scaled = |n: usize, mul: usize, by: f32, add: f32| -> Vec<f32> {
                test_wave(n, mul).iter().map(|v| v * by + add).collect()
            };
            let mut qkv = [0; 2].map(|_| stream.clone_htod(&test_wave(count * conv_ch, 7919)).unwrap());
            let mut hist = [0; 2].map(|_| stream.clone_htod(&test_wave(conv_ch * 3, 31)).unwrap());
            let mut state = [0; 2].map(|_| stream.clone_htod(&scaled(v_heads * dim * dim, 97, 0.1, 0.0)).unwrap());
            let mut out = [0; 2].map(|_| stream.alloc_zeros::<f32>(count * v_heads * dim).unwrap());
            let weights = stream.clone_htod(&test_wave(conv_ch * 4, 53)).unwrap();
            let decay = stream.clone_htod(&scaled(count * v_heads, 41, 0.05, 0.9)).unwrap();
            let beta = stream.clone_htod(&scaled(count * v_heads, 43, 0.2, 0.5)).unwrap();
            let mut dummy = stream.alloc_zeros::<f32>(1).unwrap();
            let [kh, vh, d, n, kern] = [k_heads, v_heads, dim, count, 4].map(|x| x as i32);
            let (eps, stride) = (1e-6f32, 0u64);
            let mut times = Vec::new();
            for new in [0usize, 1] {
                stream.synchronize().unwrap();
                let started = std::time::Instant::now();
                let mut a = stream.launch_builder(&fns[["w4_gdn_conv_l2", "q4e_gdn_conv"][new]]);
                a.arg(&mut qkv[new]).arg(&mut hist[new]).arg(&weights).arg(&kh).arg(&vh);
                if new == 0 {
                    a.arg(&d).arg(&kern);
                }
                a.arg(&n).arg(&eps);
                if new == 0 {
                    a.arg(&mut dummy).arg(&stride);
                }
                let heads = (2 * k_heads + v_heads) as u32;
                unsafe { a.launch(launch_cfg((heads, 1, 1), [256, 128][new], 0)) }.unwrap();
                stream.synchronize().unwrap();
                times.push(started.elapsed());
                let started = std::time::Instant::now();
                let mut a = stream.launch_builder(&fns[["w4_gdn_update_regs", "q4e_gdn_update"][new]]);
                // Both read the same inputs, so that the states can be compared bit by bit.
                a.arg(&qkv[0]).arg(&decay).arg(&beta).arg(&mut state[new]).arg(&mut out[new]).arg(&kh).arg(&vh);
                if new == 0 {
                    a.arg(&d);
                }
                a.arg(&n);
                if new == 0 {
                    a.arg(&mut dummy).arg(&stride);
                }
                unsafe { a.launch(launch_cfg((v_heads as u32, 8, 1), 128, 0)) }.unwrap();
                stream.synchronize().unwrap();
                times.push(started.elapsed());
            }
            if bench {
                println!("BENCH recurrent n={count}: conv {:?} -> {:?}, update {:?} -> {:?}", times[0], times[2], times[1], times[3]);
            }
            let read = |b: &[CudaSlice<f32>; 2]| [0, 1].map(|i| stream.clone_dtoh(&b[i]).unwrap());
            let [want, got] = read(&qkv);
            let err = relative_error(&want, &got);
            assert!(err < 1e-6, "conv, {count} tokens: error {err}");
            let [want, got] = read(&out);
            let err = relative_error(&want, &got);
            assert!(err < 1e-6, "output, {count} tokens: error {err}");
            for (what, buffers) in [("history", &hist), ("state", &state)] {
                let [want, got] = read(buffers);
                assert!(want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}, {count} tokens");
            }
        }
    }

    /// The tiled kernel adds in another order than `prefill_matmul_8`, so it is held to the
    /// exact sum (f64) instead of to the same bits: its error must stay at f32 rounding level.
    #[test]
    fn qwen4_prefill_q8_0_tiled_matches_the_exact_sum() {
        let (_cuda, stream, fns) = setup_fns();
        const GUARD: usize = 64;
        for &(rows, width, tokens) in &[
            (64usize, 512usize, 64usize),
            (67, 512, 75),
            (5, 96, 13),
            (130, 2048, 129),
            (1, 32, 1),
        ] {
            let w_host = q8_0_bytes(rows, width, (rows * 31 + width) as u32);
            let x_host = test_wave(tokens * width, 73);
            let d_w = stream.clone_htod(&w_host).unwrap();
            let d_x = stream.clone_htod(&x_host).unwrap();
            let mut d_y = stream.clone_htod(&vec![f32::NAN; tokens * rows + GUARD]).unwrap();
            let (w_i32, r_i32, t_i32) = (width as i32, rows as i32, tokens as i32);
            unsafe {
                let mut a = stream.launch_builder(&fns["q4e_q8_0_tiled"]);
                a.arg(&d_w).arg(&d_x).arg(&mut d_y).arg(&w_i32).arg(&r_i32).arg(&t_i32);
                a.launch(LaunchConfig {
                    grid_dim: (
                        (tokens as u32).div_ceil(Q8_TILE),
                        (rows as u32).div_ceil(Q8_TILE),
                        1,
                    ),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                }).unwrap();
            }
            let got = stream.clone_dtoh(&d_y).unwrap();
            assert!(got[tokens * rows..].iter().all(|v| v.is_nan()), "wrote past the output");
            let row_bytes = width / 32 * 34;
            for t in 0..tokens {
                for r in 0..rows {
                    let (mut sum, mut size) = (0f64, 0f64);
                    for (b, block) in w_host[r * row_bytes..][..row_bytes].chunks(34).enumerate() {
                        let d = half::f16::from_le_bytes([block[0], block[1]]).to_f64();
                        for e in 0..32 {
                            let x = x_host[t * width + b * 32 + e] as f64;
                            let term = d * (block[2 + e] as i8) as f64 * x;
                            sum += term;
                            size += term.abs();
                        }
                    }
                    let g = got[t * rows + r] as f64;
                    assert!(
                        (g - sum).abs() <= 1e-6 * size,
                        "({rows}x{width}, T={tokens}) row {r} token {t}: got {g}, exact {sum}"
                    );
                }
            }
        }
    }

    /// The int8 tensor-core path rounds activations to about 15 bits, so it is held to the
    /// f32 kernels within that rounding, including row and token counts that end mid-tile.
    #[test]
    fn qwen4_prefill_int8_matches_the_f32_kernels() {
        let (cuda, stream, mut fns) = setup_fns();
        let (major, minor) = cuda.compute_capability().unwrap();
        if major < 8 {
            return;
        }
        const GUARD: usize = 64;
        let mut int8 =
            load_int8_prefill(&cuda, major, minor, None, &stream, &mut fns, 129 * 8192).unwrap();
        for &(kind, rows, width, tokens) in &[
            (12i32, 8192usize, 256usize, 64usize),
            (12, 12288, 2048, 75),
            (13, 2048, 4096, 129),
            (13, 512, 2048, 16),
            (8, 260, 8192, 75),
            (8, 2048, 4096, 64),
        ] {
            let seed = (rows + width) as u32;
            let (w_host, name, grid) = match kind {
                8 => (q8_0_bytes(rows, width, seed), "q4e_q8_0_c8_4r", 8),
                12 => (fill_quant_expert(rows * width / 256 * 144, 144, 0, seed), "q4e_q4k_c16", 16),
                _ => (fill_quant_expert(rows * width / 256 * 176, 176, 0, seed), "q4e_q5k_c16", 16),
            };
            let d_w = stream.clone_htod(&w_host).unwrap();
            let d_x = stream.clone_htod(&test_wave(tokens * width, 73)).unwrap();
            let mut y_ref = stream.alloc_zeros::<f32>(tokens * rows).unwrap();
            let mut y_got = stream.clone_htod(&vec![f32::NAN; tokens * rows + GUARD]).unwrap();
            let (w_i32, r_i32, t_i32) = (width as i32, rows as i32, tokens as i32);
            unsafe {
                let mut a = stream.launch_builder(&fns[name]);
                a.arg(&d_w).arg(&d_x).arg(&mut y_ref).arg(&w_i32).arg(&r_i32).arg(&t_i32);
                a.launch(LaunchConfig {
                    grid_dim: ((rows as u32).div_ceil(4), (tokens as u32).div_ceil(grid), 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                }).unwrap();
            }
            assert!(int8.holds(w_i32, tokens));
            int8.project(&stream, &fns, &d_w, kind, w_i32, r_i32, &d_x, &mut y_got, t_i32).unwrap();
            let (want, got) = (stream.clone_dtoh(&y_ref).unwrap(), stream.clone_dtoh(&y_got).unwrap());
            assert!(got[tokens * rows..].iter().all(|v| v.is_nan()), "wrote past the output");
            let (mut err, mut size) = (0f64, 0f64);
            for (a, b) in want.iter().zip(&got) {
                err += (*a as f64 - *b as f64).powi(2);
                size += (*a as f64).powi(2);
            }
            let rel = (err / size).sqrt();
            assert!(rel < 1e-4, "kind {kind} {rows}x{width} T={tokens}: relative error {rel:.2e}");
        }
        assert!(!int8.holds(8192, 4096), "more activations than the buffer has");
    }

    /// Small projections stay on the f32 kernels, and so does every decode and MTP batch.
    #[test]
    fn qwen4_prefill_int8_takes_only_large_projections() {
        assert!(int8_prefill_is_faster(12, 8192, 256, 16));
        assert!(int8_prefill_is_faster(13, 512, 2048, 64));
        assert!(int8_prefill_is_faster(8, 260, 8192, 64));
        assert!(!int8_prefill_is_faster(12, 12288, 2048, 8), "too few tokens");
        assert!(!int8_prefill_is_faster(8, 64, 2048, 128), "too little work");
        assert!(!int8_prefill_is_faster(8, 260, 8192, 16), "too little work");
        assert!(!int8_prefill_is_faster(12, 8192, 384, 64), "width not a multiple of 256");
        assert!(!int8_prefill_is_faster(30, 8192, 2048, 64), "format without an int8 kernel");
    }

    /// Bytes of random experts of `kind`, as `[n_expert][rows][width]`.
    fn moe_expert_bytes(kind: i32, n_expert: usize, rows: usize, width: usize, seed: u32) -> Vec<u8> {
        let blocks = n_expert * rows * width / 256;
        match kind {
            8 => q8_0_bytes(n_expert * rows, width, seed),
            12 => fill_quant_expert(blocks * 144, 144, 0, seed),
            21 => fill_quant_expert(blocks * 110, 110, 0, seed),
            23 => fill_quant_expert(blocks * 136, 136, 0, seed),
            _ => ud_expert_bytes(kind, n_expert, rows, width, seed),
        }
    }

    fn relative_error(want: &[f32], got: &[f32]) -> f64 {
        let (mut err, mut size) = (0f64, 0f64);
        for (a, b) in want.iter().zip(got) {
            err += (*a as f64 - *b as f64).powi(2);
            size += (*a as f64).powi(2);
        }
        (err / size).sqrt()
    }

    /// Runs one expert projection with the f32 kernels and on int8 tensor cores. Returns both
    /// outputs, after checking that the int8 kernel wrote nothing past its own.
    #[allow(clippy::too_many_arguments)]
    fn compare_moe_kernels(
        stream: &Arc<cudarc::driver::CudaStream>,
        fns: &HashMap<&'static str, CudaFunction>,
        int8: &mut MmqWork,
        (kind, gate_up): (i32, bool),
        (n_expert, rows, width): (usize, usize, usize),
        tokens: usize,
        pointers: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        const GUARD: usize = 64;
        let k_used = 8usize;
        let n_sel = tokens * k_used;
        // Distinct experts per token, unevenly spread.
        let ids: Vec<i32> = (0..n_sel)
            .map(|i| {
                let (t, k) = (i / k_used, i % k_used);
                ((t * t * 7 + t * 3 + k * (n_expert / k_used)) % n_expert) as i32
            })
            .collect();
        let d_ids = stream.clone_htod(&ids).unwrap();
        let mut d_off = stream.alloc_zeros::<i32>(n_expert + 1).unwrap();
        let mut d_sel = stream.alloc_zeros::<i32>(n_sel).unwrap();
        let inputs = if gate_up { tokens } else { n_sel };
        let a_w = stream.clone_htod(&moe_expert_bytes(kind, n_expert, rows, width, 11)).unwrap();
        let b_w = stream.clone_htod(&moe_expert_bytes(kind, n_expert, rows, width, 37)).unwrap();
        let bytes = (a_w.len() / n_expert) as u64;
        let table = |base: u64| (0..n_expert as u64).map(|e| base + e * bytes).collect::<Vec<_>>();
        let (a_base, b_base) = (a_w.device_ptr(stream).0, b_w.device_ptr(stream).0);
        let a_ptrs = stream.clone_htod(&table(a_base)).unwrap();
        let b_ptrs = stream.clone_htod(&table(b_base)).unwrap();
        let d_x = stream.clone_htod(&test_wave(inputs * width, 73)).unwrap();
        let mut y_ref = stream.alloc_zeros::<f32>(n_sel * rows).unwrap();
        let mut y_got = stream.clone_htod(&vec![f32::NAN; n_sel * rows + GUARD]).unwrap();
        let (ne, ns, k) = (n_expert as i32, n_sel as i32, k_used as i32);
        let (w, r, plane) = (width as i32, rows as i32, (inputs * width) as i32);
        let lc = |x: usize| LaunchConfig {
            grid_dim: (x as u32, n_expert as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ud = matches!(kind, 16 | 17 | 19 | 29);
        let name = match (kind, gate_up) {
            (8, true) => "q4e_grouped_q8_0_gate_up_ptrs",
            (21, true) => "q4e_grouped_iq3s_gate_up_ptrs",
            (23, true) => "q4e_grouped_iq4xs_gate_up_ptrs",
            (_, true) => "q4e_grouped_ud_gate_up_ptrs",
            (8, false) => "q4e_grouped_q8_0_down_ptrs",
            (12, false) => "q4e_grouped_q4k_down_ptrs",
            (23, false) => "q4e_grouped_iq4xs_down_ptrs",
            (_, false) => "q4e_grouped_ud_down_ptrs",
        };
        let ref_grid = match (ud, gate_up) {
            (true, true) => rows.div_ceil(UD_GU_ROWS_PER_CTA as usize),
            (true, false) => rows.div_ceil(UD_DN_ROWS_PER_CTA as usize),
            _ => rows.div_ceil(8),
        };
        unsafe {
            let mut a = stream.launch_builder(&fns["q4e_group_moe_ids"]);
            a.arg(&d_ids).arg(&mut d_off).arg(&mut d_sel).arg(&ne).arg(&ns);
            a.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
                .unwrap();
        }
        unsafe {
            let mut a = stream.launch_builder(&fns[name]);
            a.arg(&a_ptrs);
            if gate_up {
                a.arg(&b_ptrs);
            }
            if ud {
                a.arg(&kind);
            }
            a.arg(&d_x).arg(&mut y_ref).arg(&w).arg(&r).arg(&d_off).arg(&d_sel);
            if gate_up {
                a.arg(&k);
            }
            a.launch(lc(ref_grid)).unwrap();
        }
        int8.quantize_pair(stream, fns, &d_x, plane).unwrap();
        // Whole tensors, or pointer tables: the other one is null.
        let (a_ptr, b_ptr, a_tab, b_tab) = if pointers {
            (0, 0, a_ptrs.device_ptr(stream).0, b_ptrs.device_ptr(stream).0)
        } else {
            (a_base, b_base, 0, 0)
        };
        unsafe {
            if gate_up {
                let mut a = stream.launch_builder(&fns["q4e_int8_moe_gate_up"]);
                a.arg(&a_ptr).arg(&b_ptr).arg(&a_tab).arg(&b_tab).arg(&kind)
                    .arg(&int8.values).arg(&int8.scales).arg(&int8.sums).arg(&plane)
                    .arg(&mut y_got).arg(&w).arg(&r).arg(&d_off).arg(&d_sel).arg(&k);
                a.launch(lc(rows.div_ceil(INT8_MOE_GU_ROWS_PER_CTA as usize))).unwrap();
            } else {
                let mut a = stream.launch_builder(&fns["q4e_int8_moe_down"]);
                a.arg(&a_ptr).arg(&a_tab).arg(&kind)
                    .arg(&int8.values).arg(&int8.scales).arg(&int8.sums).arg(&plane)
                    .arg(&mut y_got).arg(&w).arg(&r).arg(&d_off).arg(&d_sel);
                a.launch(lc(rows.div_ceil(INT8_MOE_DN_ROWS_PER_CTA as usize))).unwrap();
            }
        }
        let (want, got) = (stream.clone_dtoh(&y_ref).unwrap(), stream.clone_dtoh(&y_got).unwrap());
        assert!(got[n_sel * rows..].iter().all(|v| v.is_nan()), "wrote past the output");
        (want, got[..n_sel * rows].to_vec())
    }

    /// The int8 expert kernels must agree with the f32 ones for every format, in both layouts,
    /// with experts of no, few and more than 32 tokens and a last block of fewer rows.
    #[test]
    fn qwen4_prefill_int8_experts_match_the_f32_kernels() {
        let (cuda, stream, mut fns) = setup_fns();
        let (major, minor) = cuda.compute_capability().unwrap();
        if major < 8 {
            return;
        }
        let mut int8 =
            load_int8_prefill(&cuda, major, minor, None, &stream, &mut fns, 1 << 20).unwrap();
        for &(kind, gate_up) in &[
            (8, true), (8, false), (12, false), (16, true), (16, false), (17, true), (17, false),
            (19, true), (19, false), (21, true), (23, true), (23, false), (29, true), (29, false),
        ] {
            for &(rows, width, tokens) in &[(200usize, 512usize, 5usize), (512, 2048, 60)] {
                for pointers in [false, true] {
                    let (want, got) = compare_moe_kernels(
                        &stream, &fns, &mut int8, (kind, gate_up), (16, rows, width), tokens,
                        pointers,
                    );
                    let rel = relative_error(&want, &got);
                    assert!(
                        rel < 2e-4,
                        "kind {kind} gate_up {gate_up} {rows}x{width} T={tokens}: error {rel:.2e}"
                    );
                }
            }
        }
    }

    /// The two halves of an offloaded chunk: experts whose pointer is in the VRAM range, and
    /// the others. Together they must hold every selection once.
    #[test]
    fn qwen4_prefill_group_moe_ids_splits_resident_and_host_experts() {
        let (_cuda, stream, fns) = setup_fns();
        let ids: Vec<i32> = vec![3, 0, 2, 3, 1, 0, 3, 2];
        let (n_expert, n_sel) = (4i32, ids.len() as i32);
        let d_ids = stream.clone_htod(&ids).unwrap();
        // Experts 0 and 3 are in [100, 200): the end is excluded.
        let table = stream.clone_htod(&[100u64, 200, 99, 199]).unwrap();
        for (inside, want_off, want_sel) in [
            (1i32, vec![0, 2, 2, 2, 5], vec![vec![1, 5], vec![0, 3, 6]]),
            (0, vec![0, 0, 1, 3, 3], vec![vec![4], vec![2, 7]]),
        ] {
            let mut d_off = stream.alloc_zeros::<i32>(5).unwrap();
            let mut d_sel = stream.alloc_zeros::<i32>(ids.len()).unwrap();
            unsafe {
                let mut a = stream.launch_builder(&fns["q4e_group_moe_ids_where"]);
                a.arg(&d_ids).arg(&mut d_off).arg(&mut d_sel).arg(&n_expert).arg(&n_sel)
                    .arg(&table).arg(&100u64).arg(&200u64).arg(&inside);
                a.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                }).unwrap();
            }
            let off = stream.clone_dtoh(&d_off).unwrap();
            let sel = stream.clone_dtoh(&d_sel).unwrap();
            assert_eq!(off, want_off, "inside = {inside}");
            let groups: Vec<Vec<i32>> = off
                .windows(2)
                .filter(|w| w[0] < w[1])
                .map(|w| {
                    let mut g = sel[w[0] as usize..w[1] as usize].to_vec();
                    g.sort();
                    g
                })
                .collect();
            assert_eq!(groups, want_sel, "inside = {inside}");
        }
    }

    #[test]
    fn qwen4_prefill_group_moe_ids_builds_exact_csr() {
        let (_cuda, stream, fns) = setup_fns();
        let n_expert = 8usize;
        let ids: Vec<i32> = vec![7, 0, 3, 7, 7, 1, 3, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 1];
        let n_sel = ids.len();
        let d_ids = stream.clone_htod(&ids).unwrap();
        let mut d_off = stream.alloc_zeros::<i32>(n_expert + 1).unwrap();
        let mut d_sel = stream.alloc_zeros::<i32>(n_sel).unwrap();
        let (ne_i32, ns_i32) = (n_expert as i32, n_sel as i32);
        unsafe {
            let mut a = stream.launch_builder(&fns["q4e_group_moe_ids"]);
            a.arg(&d_ids).arg(&mut d_off).arg(&mut d_sel).arg(&ne_i32).arg(&ns_i32);
            a.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            }).unwrap();
        }
        let off = stream.clone_dtoh(&d_off).unwrap();
        let sel = stream.clone_dtoh(&d_sel).unwrap();
        assert_eq!(off[0], 0);
        assert_eq!(off[n_expert], n_sel as i32);
        let mut seen = vec![false; n_sel];
        for e in 0..n_expert {
            let expected = ids.iter().filter(|&&x| x == e as i32).count() as i32;
            assert_eq!(off[e + 1] - off[e], expected, "expert {e} count");
            for pos in off[e]..off[e + 1] {
                let idx = sel[pos as usize] as usize;
                assert_eq!(ids[idx], e as i32);
                assert!(!seen[idx]);
                seen[idx] = true;
            }
        }
        assert!(seen.into_iter().all(|v| v));
    }

    #[test]
    fn qwen4_prefill_grouped_moe_kernels_match_ptrs_bits() {
        let (_cuda, stream, fns) = setup_fns();
        let n_expert = 4usize;
        let k_used = 2usize;
        // Expert 0 gets 10 assignments (exercises >8 fallback loop), expert 1 gets 0,
        // expert 2 gets 1, expert 3 gets 3.
        let tokens = 7usize;
        let ids: Vec<i32> = vec![0, 2, 0, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0];
        assert_eq!(ids.len(), tokens * k_used);
        let n_sel = ids.len();
        let d_ids = stream.clone_htod(&ids).unwrap();
        let mut d_off = stream.alloc_zeros::<i32>(n_expert + 1).unwrap();
        let mut d_sel = stream.alloc_zeros::<i32>(n_sel).unwrap();
        let (ne_i32, ns_i32, k_i32) = (n_expert as i32, n_sel as i32, k_used as i32);
        let zero_dptr = 0u64;
        let fw1 = 1i32;
        unsafe {
            let mut a = stream.launch_builder(&fns["q4e_group_moe_ids"]);
            a.arg(&d_ids).arg(&mut d_off).arg(&mut d_sel).arg(&ne_i32).arg(&ns_i32);
            a.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            }).unwrap();
        }

        // Gate+up parity for IQ4_XS (23) and IQ3_S (21), covering nsb=8 fast path and nsb=2 fallback.
        // Use rows % 8 != 0 and rows * n_sel >= 4096 so reference `w4_iq_gate_up_rows_ptrs_z` runs warps=1.
        for &(kind, block_bytes, gu_name) in &[
            (23i32, 136usize, "q4e_grouped_iq4xs_gate_up_ptrs"),
            (21i32, 110usize, "q4e_grouped_iq3s_gate_up_ptrs"),
        ] {
            for &(rows, width) in &[(517usize, 2048usize), (515usize, 512usize)] {
                let exp_bytes = rows * (width / 256) * block_bytes;
                let mut g_bufs = Vec::with_capacity(n_expert);
                let mut u_bufs = Vec::with_capacity(n_expert);
                let mut g_ptrs = Vec::with_capacity(n_expert);
                let mut u_ptrs = Vec::with_capacity(n_expert);
                for e in 0..n_expert {
                    let gb = stream.clone_htod(&fill_quant_expert(exp_bytes, block_bytes, 0, 100 + e as u32 * 17 + kind as u32)).unwrap();
                    let ub = stream.clone_htod(&fill_quant_expert(exp_bytes, block_bytes, 0, 500 + e as u32 * 23 + kind as u32)).unwrap();
                    g_ptrs.push(gb.device_ptr(&stream).0);
                    u_ptrs.push(ub.device_ptr(&stream).0);
                    g_bufs.push(gb);
                    u_bufs.push(ub);
                }
                let d_gp = stream.clone_htod(&g_ptrs).unwrap();
                let d_up = stream.clone_htod(&u_ptrs).unwrap();
                let d_x = stream.clone_htod(&test_wave(tokens * width, 41)).unwrap();
                let mut y_ref = stream.alloc_zeros::<f32>(n_sel * rows).unwrap();
                let mut y_got = stream.alloc_zeros::<f32>(n_sel * rows).unwrap();
                let (w_i32, r_i32) = (width as i32, rows as i32);
                unsafe {
                    let mut a = stream.launch_builder(&fns["w4_iq_gate_up_rows_ptrs_z"]);
                    a.arg(&d_gp).arg(&d_up).arg(&kind).arg(&d_x).arg(&mut y_ref)
                        .arg(&w_i32).arg(&r_i32).arg(&d_ids).arg(&k_i32).arg(&zero_dptr).arg(&fw1);
                    a.launch(LaunchConfig {
                        grid_dim: ((rows as u32).div_ceil(8), n_sel as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    }).unwrap();
                    let mut b = stream.launch_builder(&fns[gu_name]);
                    b.arg(&d_gp).arg(&d_up).arg(&d_x).arg(&mut y_got)
                        .arg(&w_i32).arg(&r_i32).arg(&d_off).arg(&d_sel).arg(&k_i32);
                    b.launch(LaunchConfig {
                        grid_dim: ((rows as u32).div_ceil(8), n_expert as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    }).unwrap();
                }
                let h_ref = stream.clone_dtoh(&y_ref).unwrap();
                let h_got = stream.clone_dtoh(&y_got).unwrap();
                for (i, (r, g)) in h_ref.iter().zip(h_got.iter()).enumerate() {
                    assert_eq!(
                        r.to_bits(),
                        g.to_bits(),
                        "{gu_name} mismatch (rows={rows}, width={width}) idx={i}: ref={r} got={g}"
                    );
                }
            }
        }

        // Down parity for IQ4_XS (23: nsb=2 fast, nsb=4 fallback) and Q4_K (12: nsb=2, nsb=1, nsb=3).
        for &(kind, block_bytes, down_name, width) in &[
            (23i32, 136usize, "q4e_grouped_iq4xs_down_ptrs", 512usize),
            (23i32, 136usize, "q4e_grouped_iq4xs_down_ptrs", 1024usize),
            (12i32, 144usize, "q4e_grouped_q4k_down_ptrs", 512usize),
            (12i32, 144usize, "q4e_grouped_q4k_down_ptrs", 256usize),
            (12i32, 144usize, "q4e_grouped_q4k_down_ptrs", 768usize),
        ] {
            let rows = 515usize;
            let exp_bytes = rows * (width / 256) * block_bytes;
            let mut d_bufs = Vec::with_capacity(n_expert);
            let mut d_ptrs = Vec::with_capacity(n_expert);
            for e in 0..n_expert {
                let db = stream.clone_htod(&fill_quant_expert(exp_bytes, block_bytes, 0, 900 + e as u32 * 29 + width as u32)).unwrap();
                d_ptrs.push(db.device_ptr(&stream).0);
                d_bufs.push(db);
            }
            let d_dp = stream.clone_htod(&d_ptrs).unwrap();
            let d_x = stream.clone_htod(&test_wave(n_sel * width, 59)).unwrap();
            let mut y_ref = stream.alloc_zeros::<f32>(n_sel * rows).unwrap();
            let mut y_got = stream.alloc_zeros::<f32>(n_sel * rows).unwrap();
            let (w_i32, r_i32, moe, batched) = (width as i32, rows as i32, 1i32, 1i32);
            unsafe {
                let mut a = stream.launch_builder(&fns["w4_matvec_fast_ptrs_z"]);
                a.arg(&d_dp).arg(&kind).arg(&d_x).arg(&mut y_ref)
                    .arg(&w_i32).arg(&r_i32).arg(&d_ids).arg(&moe).arg(&batched).arg(&zero_dptr).arg(&fw1);
                a.launch(LaunchConfig {
                    grid_dim: ((rows as u32).div_ceil(8), n_sel as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                }).unwrap();
                let mut b = stream.launch_builder(&fns[down_name]);
                b.arg(&d_dp).arg(&d_x).arg(&mut y_got)
                    .arg(&w_i32).arg(&r_i32).arg(&d_off).arg(&d_sel);
                b.launch(LaunchConfig {
                    grid_dim: ((rows as u32).div_ceil(8), n_expert as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                }).unwrap();
            }
            let h_ref = stream.clone_dtoh(&y_ref).unwrap();
            let h_got = stream.clone_dtoh(&y_got).unwrap();
            for (i, (r, g)) in h_ref.iter().zip(h_got.iter()).enumerate() {
                assert_eq!(
                    r.to_bits(),
                    g.to_bits(),
                    "{down_name} mismatch (rows={rows}, width={width}) idx={i}: ref={r} got={g}"
                );
            }
        }
    }


    /// The grouped Q8_0 prefill kernels must give the same bits as the per-selection kernels
    /// they replace, for every width they accept, a partial last row block, an expert nobody
    /// uses and one used by many tokens.
    #[test]
    fn qwen4_prefill_grouped_q8_0_kernels_match_ptrs_bits() {
        let (_cuda, stream, fns) = setup_fns();
        let (n_expert, k_used, tokens) = (4usize, 2usize, 7usize);
        let ids: Vec<i32> = vec![0, 2, 0, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0];
        let n_sel = ids.len();
        assert_eq!(n_sel, tokens * k_used);
        let d_ids = stream.clone_htod(&ids).unwrap();
        let mut d_off = stream.alloc_zeros::<i32>(n_expert + 1).unwrap();
        let mut d_sel = stream.alloc_zeros::<i32>(n_sel).unwrap();
        let (ne_i32, ns_i32, k_i32) = (n_expert as i32, n_sel as i32, k_used as i32);
        let (kind, zero_dptr, one) = (8i32, 0u64, 1i32);
        let cfg = |x: u32, y: usize| LaunchConfig {
            grid_dim: (x, y as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut a = stream.launch_builder(&fns["q4e_group_moe_ids"]);
            a.arg(&d_ids).arg(&mut d_off).arg(&mut d_sel).arg(&ne_i32).arg(&ns_i32);
            a.launch(cfg(1, 1)).unwrap();
        }
        // rows * n_sel >= 16384 keeps the reference kernels at one warp per row.
        let rows = 1173usize;
        for width in Q8_GROUPED_WIDTHS.map(|w| w as usize) {
            assert_eq!(
                crate::cuda::matvec_warps_per_row(kind, rows as u32, n_sel as u32, width as u32),
                1
            );
            let upload = |seed: u32| -> Vec<CudaSlice<u8>> {
                (0..n_expert as u32)
                    .map(|e| stream.clone_htod(&q8_0_bytes(rows, width, seed + e * 17)).unwrap())
                    .collect()
            };
            let (gates, ups) = (upload(100), upload(500));
            let ptrs = |v: &[CudaSlice<u8>]| {
                let p: Vec<u64> = v.iter().map(|b| b.device_ptr(&stream).0).collect();
                stream.clone_htod(&p).unwrap()
            };
            let (d_gp, d_up) = (ptrs(&gates), ptrs(&ups));
            let d_x = stream.clone_htod(&test_wave(tokens * width, 41)).unwrap();
            let d_acts = stream.clone_htod(&test_wave(n_sel * width, 59)).unwrap();
            let mut out: Vec<CudaSlice<f32>> =
                (0..4).map(|_| stream.alloc_zeros::<f32>(n_sel * rows).unwrap()).collect();
            let (w_i32, r_i32) = (width as i32, rows as i32);
            let gx = (rows as u32).div_ceil(8);
            unsafe {
                let mut a = stream.launch_builder(&fns["w4_packed_gate_up_rows_ptrs_z"]);
                a.arg(&d_gp).arg(&kind).arg(&d_up).arg(&kind).arg(&d_x).arg(&mut out[0])
                    .arg(&w_i32).arg(&r_i32).arg(&d_ids).arg(&k_i32).arg(&zero_dptr).arg(&one);
                a.launch(cfg(gx, n_sel)).unwrap();
                let mut b = stream.launch_builder(&fns["q4e_grouped_q8_0_gate_up_ptrs"]);
                b.arg(&d_gp).arg(&d_up).arg(&d_x).arg(&mut out[1])
                    .arg(&w_i32).arg(&r_i32).arg(&d_off).arg(&d_sel).arg(&k_i32);
                b.launch(cfg(gx, n_expert)).unwrap();
                let mut c = stream.launch_builder(&fns["w4_matvec_fast_ptrs_z"]);
                c.arg(&d_gp).arg(&kind).arg(&d_acts).arg(&mut out[2]).arg(&w_i32).arg(&r_i32)
                    .arg(&d_ids).arg(&one).arg(&one).arg(&zero_dptr).arg(&one);
                c.launch(cfg(gx, n_sel)).unwrap();
                let mut d = stream.launch_builder(&fns["q4e_grouped_q8_0_down_ptrs"]);
                d.arg(&d_gp).arg(&d_acts).arg(&mut out[3]).arg(&w_i32).arg(&r_i32)
                    .arg(&d_off).arg(&d_sel);
                d.launch(cfg(gx, n_expert)).unwrap();
            }
            let host: Vec<Vec<f32>> = out.iter().map(|b| stream.clone_dtoh(b).unwrap()).collect();
            assert!(host[0].iter().any(|v| *v != 0.0) && host[2].iter().any(|v| *v != 0.0));
            assert_bits(&format!("gate_up width={width}"), &host[0], &host[1]);
            assert_bits(&format!("down width={width}"), &host[2], &host[3]);
        }
    }

    fn ud_expert_bytes(kind: i32, n_expert: usize, rows: usize, width: usize, seed: u32) -> Vec<u8> {
        let bs = match kind {
            16 => 66,
            17 => 74,
            19 => 50,
            _ => 56,
        };
        // IQ2_XXS / IQ2_XS / IQ1_S keep their f16 scale in bytes 0..2.
        let mut b = fill_quant_expert(n_expert * rows * (width / 256) * bs, bs, 0, seed);
        if kind == 29 {
            // IQ1_M spreads its f16 scale over the top nibbles of bytes 48..56: keep the
            // exponent small and finite (top nibble of byte 55 = 0x2).
            for blk in b.chunks_mut(bs) {
                blk[55] = (blk[55] & 0x0f) | 0x20;
            }
        }
        b
    }

    fn assert_bits(name: &str, a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (r, g)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(r.to_bits(), g.to_bits(), "{name} idx={i}: ref={r} got={g}");
        }
    }

    /// The grouped UD-IQ1_S MoE prefill kernels (`q4e_grouped_ud_*`) must reproduce, bit for
    /// bit, the per-chunk path they replace in `forward_chunk`: chunks of `MOE_GROUP` tokens
    /// through `w4_iq_gate_up_rows` (or, for a 1-token tail chunk, `w4_matvec_fast` gate and
    /// up + `w4_swiglu`) and `w4_matvec_fast` down. Covers every UD kind, tail chunks of
    /// 1/2/3 tokens, nsb = 2/3/5/8, experts with > 8 routed selections and the
    /// pointer-table (offloaded) variants.
    #[test]
    fn qwen4_prefill_grouped_ud_kernels_match_chunked_bits() {
        let (_cuda, stream, fns) = setup_fns();
        let (n_expert, k_used) = (16usize, 8usize);
        let k_i32 = k_used as i32;
        let ne_i32 = n_expert as i32;
        let lc = |grid: (u32, u32, u32)| LaunchConfig {
            grid_dim: grid,
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // (gate/up kind, down kind, n_ff rows, width, tokens)
        let cases: &[(i32, i32, usize, usize, usize)] = &[
            (19, 16, 512, 2048, 8),
            (19, 17, 512, 2048, 13),
            (29, 16, 512, 2048, 11),
            (16, 17, 512, 2048, 21),
            (17, 16, 512, 2048, 9),
            (16, 16, 768, 768, 10),
            (29, 19, 512, 512, 15),
            (19, 29, 768, 1280, 22),
        ];
        for &(gk, dk, n_ff, w, tokens) in cases {
            let n_sel = tokens * k_used;
            // Distinct top-k experts per token.
            let ids: Vec<i32> = (0..n_sel)
                .map(|i| ((i / k_used) * 5 + (i % k_used) * 3 + (i / k_used) % 3) as i32 % ne_i32)
                .collect();
            for t in 0..tokens {
                let mut row = ids[t * k_used..(t + 1) * k_used].to_vec();
                row.sort();
                row.dedup();
                assert_eq!(row.len(), k_used, "test ids must be distinct per token");
            }
            assert_eq!(crate::cuda::matvec_warps_per_row(gk, n_ff as u32, k_used as u32, w as u32), 1);
            assert_eq!(crate::cuda::matvec_warps_per_row(dk, w as u32, k_used as u32, n_ff as u32), 1);
            let d_ids = stream.clone_htod(&ids).unwrap();
            let d_gate = stream.clone_htod(&ud_expert_bytes(gk, n_expert, n_ff, w, 11 + gk as u32)).unwrap();
            let d_up = stream.clone_htod(&ud_expert_bytes(gk, n_expert, n_ff, w, 37 + gk as u32)).unwrap();
            let d_down = stream.clone_htod(&ud_expert_bytes(dk, n_expert, w, n_ff, 71 + dk as u32)).unwrap();
            let d_x = stream.clone_htod(&test_wave(tokens * w, 43)).unwrap();
            let (gw, gr, dw, dr) = (w as i32, n_ff as i32, n_ff as i32, w as i32);

            // Reference: the per-chunk loop of `forward_chunk` for resident split experts.
            let mut acts_ref = stream.alloc_zeros::<f32>(n_sel * n_ff).unwrap();
            let mut tmp_up = stream.alloc_zeros::<f32>(k_used * n_ff).unwrap();
            let mut downs_ref = stream.alloc_zeros::<f32>(n_sel * w).unwrap();
            for t0 in (0..tokens).step_by(MOE_GROUP) {
                let g = MOE_GROUP.min(tokens - t0);
                let sel = (g * k_used) as u32;
                let x_t = d_x.slice(t0 * w..(t0 + g) * w);
                let ids_t = d_ids.slice(t0 * k_used..(t0 + g) * k_used);
                let mut acts_t = acts_ref.slice_mut(t0 * k_used * n_ff..(t0 + g) * k_used * n_ff);
                unsafe {
                    if g > 1 {
                        let mut a = stream.launch_builder(&fns["w4_iq_gate_up_rows"]);
                        a.arg(&d_gate).arg(&d_up).arg(&gk).arg(&x_t).arg(&mut acts_t)
                            .arg(&gw).arg(&gr).arg(&ids_t).arg(&1i32).arg(&k_i32);
                        a.launch(lc(((n_ff as u32).div_ceil(8), sel, 1))).unwrap();
                    } else {
                        let mut a = stream.launch_builder(&fns["w4_matvec_fast"]);
                        a.arg(&d_gate).arg(&gk).arg(&x_t).arg(&mut acts_t)
                            .arg(&gw).arg(&gr).arg(&ids_t).arg(&1i32).arg(&0i32);
                        a.launch(lc(((n_ff as u32).div_ceil(8), sel, 1))).unwrap();
                        let mut b = stream.launch_builder(&fns["w4_matvec_fast"]);
                        b.arg(&d_up).arg(&gk).arg(&x_t).arg(&mut tmp_up)
                            .arg(&gw).arg(&gr).arg(&ids_t).arg(&1i32).arg(&0i32);
                        b.launch(lc(((n_ff as u32).div_ceil(8), sel, 1))).unwrap();
                        let tot = (k_used * n_ff) as i32;
                        let mut c = stream.launch_builder(&fns["w4_swiglu"]);
                        c.arg(&mut acts_t).arg(&tmp_up).arg(&tot);
                        c.launch(lc(((tot as u32).div_ceil(256), 1, 1))).unwrap();
                    }
                }
                let acts_in = acts_ref.slice(t0 * k_used * n_ff..(t0 + g) * k_used * n_ff);
                let mut downs_t = downs_ref.slice_mut(t0 * k_used * w..(t0 + g) * k_used * w);
                unsafe {
                    let mut a = stream.launch_builder(&fns["w4_matvec_fast"]);
                    a.arg(&d_down).arg(&dk).arg(&acts_in).arg(&mut downs_t)
                        .arg(&dw).arg(&dr).arg(&ids_t).arg(&1i32).arg(&1i32);
                    a.launch(lc(((w as u32).div_ceil(8), sel, 1))).unwrap();
                }
            }

            // Grouped: CSR over all tokens, then one gate+up and one down launch.
            let mut d_off = stream.alloc_zeros::<i32>(n_expert + 1).unwrap();
            let mut d_sel = stream.alloc_zeros::<i32>(n_sel).unwrap();
            let ns_i32 = n_sel as i32;
            let mut acts_got = stream.alloc_zeros::<f32>(n_sel * n_ff).unwrap();
            let mut downs_got = stream.alloc_zeros::<f32>(n_sel * w).unwrap();
            let gu_grid = ((n_ff as u32).div_ceil(UD_GU_ROWS_PER_CTA), n_expert as u32, 1);
            let dn_grid = ((w as u32).div_ceil(UD_DN_ROWS_PER_CTA), n_expert as u32, 1);
            unsafe {
                let mut a = stream.launch_builder(&fns["q4e_group_moe_ids"]);
                a.arg(&d_ids).arg(&mut d_off).arg(&mut d_sel).arg(&ne_i32).arg(&ns_i32);
                a.launch(lc((1, 1, 1))).unwrap();
                let mut b = stream.launch_builder(&fns["q4e_grouped_ud_gate_up"]);
                b.arg(&d_gate).arg(&d_up).arg(&gk).arg(&d_x).arg(&mut acts_got)
                    .arg(&gw).arg(&gr).arg(&d_off).arg(&d_sel).arg(&k_i32);
                b.launch(lc(gu_grid)).unwrap();
                // Down from the reference activations, to compare the projection alone.
                let mut c = stream.launch_builder(&fns["q4e_grouped_ud_down"]);
                c.arg(&d_down).arg(&dk).arg(&acts_ref).arg(&mut downs_got)
                    .arg(&dw).arg(&dr).arg(&d_off).arg(&d_sel);
                c.launch(lc(dn_grid)).unwrap();
            }
            let tag = format!("kinds=({gk},{dk}) n_ff={n_ff} w={w} T={tokens}");
            let h_acts_ref = stream.clone_dtoh(&acts_ref).unwrap();
            let h_downs_ref = stream.clone_dtoh(&downs_ref).unwrap();
            assert!(h_acts_ref.iter().all(|v| v.is_finite()), "{tag}: non-finite reference");
            assert!(h_downs_ref.iter().any(|v| *v != 0.0), "{tag}: zero reference");
            assert_bits(&format!("q4e_grouped_ud_gate_up {tag}"), &h_acts_ref, &stream.clone_dtoh(&acts_got).unwrap());
            assert_bits(&format!("q4e_grouped_ud_down {tag}"), &h_downs_ref, &stream.clone_dtoh(&downs_got).unwrap());

            // Pointer-table variants (offloaded experts) against the same reference.
            let ptrs_of = |d: &CudaSlice<u8>, rows: usize, width: usize, kind: i32| -> CudaSlice<u64> {
                let bs = match kind { 16 => 66, 17 => 74, 19 => 50, _ => 56 };
                let base = d.device_ptr(&stream).0;
                let eb = (rows * (width / 256) * bs) as u64;
                stream.clone_htod(&(0..n_expert as u64).map(|e| base + e * eb).collect::<Vec<u64>>()).unwrap()
            };
            let (gp, upp, dp) = (ptrs_of(&d_gate, n_ff, w, gk), ptrs_of(&d_up, n_ff, w, gk), ptrs_of(&d_down, w, n_ff, dk));
            let mut acts_p = stream.alloc_zeros::<f32>(n_sel * n_ff).unwrap();
            let mut downs_p = stream.alloc_zeros::<f32>(n_sel * w).unwrap();
            unsafe {
                let mut b = stream.launch_builder(&fns["q4e_grouped_ud_gate_up_ptrs"]);
                b.arg(&gp).arg(&upp).arg(&gk).arg(&d_x).arg(&mut acts_p)
                    .arg(&gw).arg(&gr).arg(&d_off).arg(&d_sel).arg(&k_i32);
                b.launch(lc(gu_grid)).unwrap();
                let mut c = stream.launch_builder(&fns["q4e_grouped_ud_down_ptrs"]);
                c.arg(&dp).arg(&dk).arg(&acts_ref).arg(&mut downs_p)
                    .arg(&dw).arg(&dr).arg(&d_off).arg(&d_sel);
                c.launch(lc(dn_grid)).unwrap();
            }
            assert_bits(&format!("q4e_grouped_ud_gate_up_ptrs {tag}"), &h_acts_ref, &stream.clone_dtoh(&acts_p).unwrap());
            assert_bits(&format!("q4e_grouped_ud_down_ptrs {tag}"), &h_downs_ref, &stream.clone_dtoh(&downs_p).unwrap());
        }
    }


    /// `q4e_q4k_c16` / `q4e_q5k_c16` must match `prefill_matmul_8` bit for bit, including
    /// tail row blocks (rows % 4 != 0), tail token tiles (tokens % 16 != 0) and nsb = 1..16.
    #[test]
    fn qwen4_prefill_qk_c16_matches_prefill_matmul_8_bits() {
        let (_cuda, stream, fns) = setup_fns();
        for &(kind, size, name) in &[(12i32, 144usize, "q4e_q4k_c16"), (13, 176, "q4e_q5k_c16")] {
            for &(rows, width, tokens) in &[
                (128usize, 2048usize, 8usize),
                (130, 256, 9),
                (515, 4096, 13),
                (257, 512, 64),
                (1031, 2048, 21),
                (129, 768, 3),
                (300, 2048, 73),
            ] {
                let nb = rows * (width / 256);
                let mut w_host = fill_quant_expert(nb * size, size, 0, (rows * 7 + width + kind as usize) as u32);
                // `fill_quant_expert` sets d (bytes 0..2) and, for 144-byte blocks, dmin.
                if size == 176 {
                    for (b, blk) in w_host.chunks_mut(size).enumerate() {
                        let dm: u16 = [0x2c00, 0x3000, 0xa800, 0x2400][b % 4];
                        blk[2..4].copy_from_slice(&dm.to_le_bytes());
                    }
                }
                let x_host = test_wave(tokens * width, 61);
                let d_w = stream.clone_htod(&w_host).unwrap();
                let d_x = stream.clone_htod(&x_host).unwrap();
                let mut y_ref = stream.alloc_zeros::<f32>(tokens * rows).unwrap();
                let mut y_got = stream.alloc_zeros::<f32>(tokens * rows).unwrap();
                let (w_i32, r_i32, t_i32) = (width as i32, rows as i32, tokens as i32);
                unsafe {
                    let mut a = stream.launch_builder(&fns["prefill_matmul_8"]);
                    a.arg(&d_w).arg(&kind).arg(&d_x).arg(&mut y_ref).arg(&w_i32).arg(&r_i32).arg(&t_i32);
                    a.launch(LaunchConfig {
                        grid_dim: (rows as u32, (tokens as u32).div_ceil(8), 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    }).unwrap();
                }
                let h_ref = stream.clone_dtoh(&y_ref).unwrap();
                assert!(h_ref.iter().all(|v| v.is_finite()) && h_ref.iter().any(|v| *v != 0.0));
                unsafe {
                    let mut b = stream.launch_builder(&fns[name]);
                    b.arg(&d_w).arg(&d_x).arg(&mut y_got).arg(&w_i32).arg(&r_i32).arg(&t_i32);
                    b.launch(LaunchConfig {
                        grid_dim: ((rows as u32).div_ceil(4), (tokens as u32).div_ceil(16), 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    }).unwrap();
                }
                assert_bits(&format!("{name} ({rows}x{width}, T={tokens})"), &h_ref, &stream.clone_dtoh(&y_got).unwrap());
            }
        }
    }

    fn blocks(x: u32, y: u32, block: u32) -> LaunchConfig {
        LaunchConfig { grid_dim: (x, y, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 }
    }

    #[test]
    fn few_token_projections_match_f32_whatever_the_token_count() {
        let (_cuda, stream, fns) = setup_fns();
        for &(kind, block) in &[(8i32, 272usize), (12, 144), (13, 176)] {
            // The narrow one shares rows among warps, the others columns.
            for &(rows, width) in &[(2048usize, 1024usize), (1000, 2304), (4352, 2048)] {
                let bytes = match kind {
                    8 => q8_0_bytes(rows, width, 7),
                    _ => fill_quant_expert(rows * width / 256 * block, block, 0, 7),
                };
                let weights = stream.clone_htod(&bytes).unwrap();
                let inputs = test_wave(4 * width, 73);
                let (w, r) = (width as i32, rows as i32);
                let run = |x: &[f32]| -> Vec<f32> {
                    let n = (x.len() / width) as i32;
                    let x = stream.clone_htod(x).unwrap();
                    let mut packed =
                        stream.alloc_zeros::<i32>(width / 256 * FEW_UNIT_INTS).unwrap();
                    let mut y = stream.alloc_zeros::<f32>(4 * rows).unwrap();
                    let split = i32::from(width < 8 * 256);
                    let name = ["q4e_few_q8_0", "q4e_few_q4k", "q4e_few_q5k"]
                        [[8, 12, 13].iter().position(|&k| k == kind).unwrap()];
                    unsafe {
                        let mut a = stream.launch_builder(&fns["q4e_few_pack"]);
                        a.arg(&x).arg(&mut packed).arg(&w).arg(&n).arg(&0i32).arg(&0u64);
                        a.launch(blocks(width as u32 / 256, 1, 128)).unwrap();
                        let mut a = stream.launch_builder(&fns[name]);
                        a.arg(&weights).arg(&packed).arg(&mut y).arg(&w).arg(&r).arg(&n).arg(&split);
                        let block_rows = if split == 1 { 64 } else { 16 };
                        a.launch(blocks((rows as u32).div_ceil(block_rows), 1, 128)).unwrap();
                    }
                    let mut y = stream.clone_dtoh(&y).unwrap();
                    y.truncate(n as usize * rows);
                    y
                };
                let all = run(&inputs);
                let x = stream.clone_htod(&inputs).unwrap();
                let mut want = stream.alloc_zeros::<f32>(4 * rows).unwrap();
                let grid = crate::cuda::matvec_grid(CudaMatmul::Int8Fast, kind, r, 4, w);
                unsafe {
                    let mut a = stream.launch_builder(&fns["w4_matvec_fast"]);
                    let zero = stream.alloc_zeros::<i32>(4).unwrap();
                    a.arg(&weights).arg(&kind).arg(&x).arg(&mut want).arg(&w).arg(&r);
                    a.arg(&zero).arg(&0i32).arg(&1i32);
                    a.launch(LaunchConfig {
                        grid_dim: grid,
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
                }
                let error = relative_error(&stream.clone_dtoh(&want).unwrap(), &all);
                assert!(error < 2e-4, "kind {kind} {rows}x{width}: error {error:.1e}");
                for n in 1..4 {
                    assert!(run(&inputs[..n * width]) == all[..n * rows], "{n} of 4, kind {kind}");
                }
                assert!(run(&inputs[2 * width..3 * width]) == all[2 * rows..3 * rows]);
            }
        }
    }

    /// The fused kernels give what the kernels they replace give, and pack it the same way.
    #[test]
    fn few_token_fused_kernels_match_the_separate_ones() {
        let (_cuda, stream, fns) = setup_fns();
        const W: usize = 2048;
        const HC: usize = 4;
        const LO: usize = 256;
        let (hc, eps) = (HC as i32, 1e-6f32);
        for n in 1..=4usize {
            let tokens = n as i32;
            let x = stream.clone_htod(&test_wave(n * HC * W, 73)).unwrap();
            let gamma = stream.clone_htod(&test_wave(HC * W, 31)).unwrap();
            let units = HC * W / 256;
            let mut xn = stream.alloc_zeros::<f32>(n * HC * W).unwrap();
            let mut want_xn = stream.alloc_zeros::<f32>(n * HC * W).unwrap();
            let mut packed = stream.alloc_zeros::<i32>(units * FEW_UNIT_INTS).unwrap();
            let mut want_packed = stream.alloc_zeros::<i32>(units * FEW_UNIT_INTS).unwrap();
            unsafe {
                let mut a = stream.launch_builder(&fns["q4e_few_norm_pack"]);
                a.arg(&x).arg(&gamma).arg(&mut xn).arg(&mut packed).arg(&hc).arg(&eps);
                a.launch(blocks(HC as u32, n as u32, 256)).unwrap();
                let mut a = stream.launch_builder(&fns["w4_hc_grouped_rms_norm"]);
                a.arg(&x).arg(&gamma).arg(&mut want_xn).arg(&(W as i32)).arg(&hc).arg(&eps);
                a.launch(blocks(HC as u32, n as u32, 256)).unwrap();
                let mut a = stream.launch_builder(&fns["q4e_few_pack"]);
                a.arg(&xn).arg(&mut want_packed).arg(&((HC * W) as i32)).arg(&tokens);
                a.arg(&0i32).arg(&0u64);
                a.launch(blocks(units as u32, 1, 128)).unwrap();
            }
            let error = relative_error(
                &stream.clone_dtoh(&want_xn).unwrap(),
                &stream.clone_dtoh(&xn).unwrap(),
            );
            assert!(error < 1e-6, "norm of {n} tokens: error {error:.1e}");
            assert!(
                stream.clone_dtoh(&packed).unwrap() == stream.clone_dtoh(&want_packed).unwrap(),
                "packed norm of {n} tokens"
            );

            let raw = stream.clone_htod(&test_wave(n * (LO + HC), 57)).unwrap();
            let mut inject = stream.alloc_zeros::<f32>(n * HC).unwrap();
            let mut want_inject = stream.alloc_zeros::<f32>(n * HC).unwrap();
            let mut lo = stream.alloc_zeros::<f32>(n * LO).unwrap();
            let mut packed = stream.alloc_zeros::<i32>(FEW_UNIT_INTS).unwrap();
            let mut want_packed = stream.alloc_zeros::<i32>(FEW_UNIT_INTS).unwrap();
            unsafe {
                let mut a = stream.launch_builder(&fns["q4e_few_split_pack"]);
                a.arg(&raw).arg(&mut inject).arg(&mut packed).arg(&hc).arg(&tokens);
                a.launch(blocks(1, 1, 128)).unwrap();
                let mut a = stream.launch_builder(&fns["w4_hc_split_lo_inject"]);
                a.arg(&raw).arg(&mut lo).arg(&mut want_inject).arg(&(LO as i32)).arg(&hc);
                a.launch(blocks(2, n as u32, 256)).unwrap();
                let mut a = stream.launch_builder(&fns["q4e_few_pack"]);
                a.arg(&lo).arg(&mut want_packed).arg(&(LO as i32)).arg(&tokens);
                a.arg(&0i32).arg(&0u64);
                a.launch(blocks(1, 1, 128)).unwrap();
            }
            assert!(
                stream.clone_dtoh(&inject).unwrap() == stream.clone_dtoh(&want_inject).unwrap(),
                "inject of {n} tokens"
            );
            assert!(
                stream.clone_dtoh(&packed).unwrap() == stream.clone_dtoh(&want_packed).unwrap(),
                "packed lo of {n} tokens"
            );
        }

        const ROWS: usize = 256;
        let weights = stream.clone_htod(&test_wave(ROWS * W, 91)).unwrap();
        let x = stream.clone_htod(&test_wave(4 * W, 73)).unwrap();
        let mut y = stream.alloc_zeros::<f32>(4 * ROWS).unwrap();
        let mut want = stream.alloc_zeros::<f32>(4 * ROWS).unwrap();
        unsafe {
            let mut a = stream.launch_builder(&fns["q4e_few_f32"]);
            a.arg(&weights).arg(&x).arg(&mut y).arg(&(ROWS as i32));
            a.launch(blocks(ROWS as u32, 1, 256)).unwrap();
            let mut a = stream.launch_builder(&fns["w4_matvec_f32_cols"]);
            a.arg(&weights).arg(&x).arg(&mut want).arg(&(W as i32)).arg(&(ROWS as i32)).arg(&4i32);
            a.launch(blocks(ROWS as u32, 1, 256)).unwrap();
        }
        let error =
            relative_error(&stream.clone_dtoh(&want).unwrap(), &stream.clone_dtoh(&y).unwrap());
        assert!(error < 1e-5, "router: error {error:.1e}");
    }

    /// Experts of one layer, and the kernels that run 1 to 4 tokens through them.
    struct FewExperts {
        stream: Arc<cudarc::driver::CudaStream>,
        fns: HashMap<&'static str, CudaFunction>,
        kind: i32,
        /// gate, up and down of `EXPERTS` experts
        bytes: [Vec<u8>; 3],
        vram: [CudaSlice<u8>; 3],
    }

    const EXPERTS: usize = 64;
    const PICKS: usize = 8;

    impl FewExperts {
        fn new(
            stream: &Arc<cudarc::driver::CudaStream>,
            fns: &HashMap<&'static str, CudaFunction>,
            kind: i32,
            block: usize,
        ) -> Self {
            let bytes = [7, 11, 13].map(|seed| match kind {
                8 => q8_0_bytes(EXPERTS * 512, 2048, seed),
                _ => {
                    let scale = if kind == 29 { 54 } else { 0 };
                    fill_quant_expert(EXPERTS * 512 * 8 * block, block, scale, seed)
                }
            });
            let vram = std::array::from_fn(|i| stream.clone_htod(&bytes[i]).unwrap());
            Self { stream: stream.clone(), fns: fns.clone(), kind, bytes, vram }
        }

        /// `y[selection][2048]` and the groups. `tables`: gate, up and down tables of pointers,
        /// or null to read `vram`.
        fn run(
            &self,
            ids: &[i32],
            x: &[f32],
            tables: [u64; 3],
            cold: u64,
            share: i32,
            cache: u64,
        ) -> (Vec<f32>, Vec<i32>) {
            let (stream, fns) = (&self.stream, &self.fns);
            let (n_sel, n) = (ids.len(), (ids.len() / PICKS) as i32);
            let ids = stream.clone_htod(ids).unwrap();
            let x = stream.clone_htod(x).unwrap();
            let mut groups = stream.alloc_zeros::<i32>(n_sel * 9).unwrap();
            let mut packed = stream.alloc_zeros::<i32>(8 * FEW_UNIT_INTS).unwrap();
            let mut packed_acts = stream.alloc_zeros::<i32>(n_sel * 2 * FEW_UNIT_INTS).unwrap();
            let mut acts = stream.alloc_zeros::<f32>(n_sel * 4 * 512).unwrap();
            let mut y = stream.alloc_zeros::<f32>(n_sel * 2048).unwrap();
            let (sel, picks) = (n_sel as i32, PICKS as i32);
            let (width, inner, pairs) = (2048i32, 512i32, few_moe_pairs(self.kind));
            let by_pointer = i32::from(tables[0] != 0);
            let at: [u64; 3] = std::array::from_fn(|i| match by_pointer {
                1 => tables[i],
                _ => self.vram[i].device_ptr(stream).0,
            });
            unsafe {
                let mut a = stream.launch_builder(&fns["q4e_few_moe_group"]);
                a.arg(&ids).arg(&mut groups).arg(&sel).arg(&picks).arg(&cold).arg(&0u64);
                a.arg(&share).arg(&cache);
                a.launch(blocks(1, 1, 256)).unwrap();
                let mut a = stream.launch_builder(&fns["q4e_few_pack"]);
                a.arg(&x).arg(&mut packed).arg(&width).arg(&n).arg(&pairs).arg(&0u64);
                a.launch(blocks(8, 1, 128)).unwrap();
                let mut a = stream.launch_builder(&fns[few_moe_kernel(self.kind, true)]);
                a.arg(&at[0]).arg(&at[1]).arg(&by_pointer).arg(&packed).arg(&mut acts);
                a.arg(&inner).arg(&groups).arg(&cache);
                a.launch(blocks(32, n_sel as u32, 256)).unwrap();
                let mut a = stream.launch_builder(&fns["q4e_few_pack"]);
                a.arg(&acts).arg(&mut packed_acts).arg(&inner).arg(&4i32).arg(&pairs).arg(&groups);
                a.launch(blocks(2, n_sel as u32, 128)).unwrap();
                let mut a = stream.launch_builder(&fns[few_moe_kernel(self.kind, false)]);
                a.arg(&at[2]).arg(&by_pointer).arg(&packed_acts).arg(&mut y);
                a.arg(&width).arg(&groups).arg(&cache);
                a.launch(blocks(16, n_sel as u32, 256)).unwrap();
            }
            (stream.clone_dtoh(&y).unwrap(), stream.clone_dtoh(&groups).unwrap())
        }

        /// The same through the f32 kernels.
        fn run_f32(&self, ids: &[i32], x: &[f32]) -> Vec<f32> {
            let (stream, fns, kind) = (&self.stream, &self.fns, self.kind);
            let n_sel = ids.len();
            let ids = stream.clone_htod(ids).unwrap();
            let x = stream.clone_htod(x).unwrap();
            let batched = if n_sel > PICKS { PICKS as i32 } else { 0 };
            let project = |m: &CudaSlice<u8>, x: &CudaSlice<f32>, width: i32, rows: i32, per: i32| {
                let mut y = stream.alloc_zeros::<f32>(n_sel * rows as usize).unwrap();
                let grid = crate::cuda::matvec_grid(
                    CudaMatmul::Int8Fast, kind, rows, n_sel as u32, width,
                );
                let mut a = stream.launch_builder(&fns["w4_matvec_fast"]);
                a.arg(m).arg(&kind).arg(x).arg(&mut y).arg(&width).arg(&rows);
                a.arg(&ids).arg(&1i32).arg(&per);
                let config =
                    LaunchConfig { grid_dim: grid, block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                unsafe { a.launch(config) }.unwrap();
                y
            };
            let mut gate = project(&self.vram[0], &x, 2048, 512, batched);
            let up = project(&self.vram[1], &x, 2048, 512, batched);
            let total = (n_sel * 512) as i32;
            unsafe {
                let mut a = stream.launch_builder(&fns["w4_swiglu"]);
                a.arg(&mut gate).arg(&up).arg(&total);
                a.launch(blocks((total as u32).div_ceil(256), 1, 256)).unwrap();
            }
            stream.clone_dtoh(&project(&self.vram[2], &gate, 512, 2048, 1)).unwrap()
        }
    }

    const FEW_KINDS: [(i32, usize); 8] =
        [(8, 272), (12, 144), (16, 66), (17, 74), (19, 50), (21, 110), (23, 136), (29, 56)];

    /// Picks of `n` tokens, the first `shared` of them the same for every token. As with the
    /// router, a token never picks an expert twice.
    fn picks(n: usize, shared: usize) -> Vec<i32> {
        (0..n * PICKS)
            .map(|i| if i % PICKS < shared { i % PICKS } else { PICKS + i * 5 % 56 } as i32)
            .collect()
    }

    #[test]
    fn few_token_experts_match_f32_whatever_the_token_count() {
        let (_cuda, stream, fns) = setup_fns();
        for (kind, block) in FEW_KINDS {
            let experts = FewExperts::new(&stream, &fns, kind, block);
            let x = test_wave(4 * 2048, 73);
            for shared in [0, 4, 8] {
                let ids = picks(4, shared);
                let (all, _) = experts.run(&ids, &x, [0; 3], 0, 0, 0);
                let error = relative_error(&experts.run_f32(&ids, &x), &all);
                assert!(error < 5e-4, "kind {kind}, {shared} shared: error {error:.1e}");
                for t in 0..4 {
                    let (one, _) = experts.run(
                        &ids[t * PICKS..][..PICKS], &x[t * 2048..][..2048], [0; 3], 0, 0, 0,
                    );
                    let same = one == all[t * PICKS * 2048..][..PICKS * 2048];
                    assert!(same, "kind {kind}, {shared} shared: token {t} alone differs");
                }
            }
        }
    }

    #[test]
    fn few_token_experts_leave_the_cpu_its_share() {
        let (_cuda, stream, fns) = setup_fns();
        let experts = FewExperts::new(&stream, &fns, 21, 110);
        let (ids, x) = (picks(4, 4), test_wave(4 * 2048, 73));
        let (all, _) = experts.run(&ids, &x, [0; 3], 0, 0, 0);
        // Every third expert is outside VRAM.
        let cold: Vec<u64> = (0..EXPERTS).map(|e| u64::from(e % 3 != 0)).collect();
        let cold_at = stream.clone_htod(&cold).unwrap();
        let missing: std::collections::BTreeSet<i32> =
            ids.iter().copied().filter(|e| e % 3 == 0).collect();
        for share in [0usize, 128, 256] {
            let (y, groups) = experts.run(
                &ids, &x, [0; 3], cold_at.device_ptr(&stream).0, share as i32, 0,
            );
            let on_cpu = &groups[ids.len() * 8..];
            let left: std::collections::BTreeSet<i32> =
                ids.iter().zip(on_cpu).filter(|(_, c)| **c == 1).map(|(e, _)| *e).collect();
            assert!(left.is_subset(&missing));
            assert_eq!(left.len(), missing.len() - missing.len() * share / 256);
            for (i, e) in ids.iter().enumerate() {
                let (got, want) = (&y[i * 2048..][..2048], &all[i * 2048..][..2048]);
                assert_eq!(on_cpu[i] == 1, left.contains(e), "every pick of an expert agrees");
                match on_cpu[i] {
                    1 => assert!(got.iter().all(|v| *v == 0.0)),
                    _ => assert!(got == want),
                }
            }
        }
    }

    #[test]
    fn experts_cached_by_the_gpu_stay_intact() {
        const SLOTS: usize = 40;
        let (cuda, stream, fns) = setup_fns();
        for (kind, block) in [(8, 272), (19, 50), (23, 136)] {
            let experts = FewExperts::new(&stream, &fns, kind, block);
            let size: [usize; 3] = std::array::from_fn(|t| experts.bytes[t].len() / EXPERTS);
            let ram: [MappedHostBuffer<u8>; 3] = std::array::from_fn(|t| {
                let mut ram = MappedHostBuffer::alloc_zeroed(&cuda, experts.bytes[t].len()).unwrap();
                ram.as_mut_slice().copy_from_slice(&experts.bytes[t]);
                ram
            });
            // Experts 0..SLOTS start in VRAM.
            let slots: [CudaSlice<u8>; 3] = std::array::from_fn(|t| {
                stream.clone_htod(&experts.bytes[t][..SLOTS * size[t]]).unwrap()
            });
            let first = |t: usize| slots[t].device_ptr(&stream).0;
            let in_ram = |t: usize, e: usize| ram[t].device_ptr() + (e * size[t]) as u64;
            let tables: [CudaSlice<u64>; 3] = std::array::from_fn(|t| {
                let at = |e| if e < SLOTS { first(t) + (e * size[t]) as u64 } else { in_ram(t, e) };
                stream.clone_htod(&(0..EXPERTS).map(at).collect::<Vec<u64>>()).unwrap()
            });
            let scores = stream.alloc_zeros::<f32>(EXPERTS).unwrap();
            let stats = stream.alloc_zeros::<u32>(2).unwrap();
            let table = |t: usize| tables[t].device_ptr(&stream).0;
            let words: Vec<u64> = (0..3)
                .map(table)
                .chain([0; 3])
                .chain((0..3).map(|t| in_ram(t, 0)))
                .chain(size.iter().map(|&b| b as u64))
                .chain([EXPERTS as u64, 0, scores.device_ptr(&stream).0, stats.device_ptr(&stream).0])
                .collect();
            assert_eq!(words.len(), GPU_CACHE_WORDS);
            let cache = stream.clone_htod(&words).unwrap();
            let mut moved = 0;
            for step in 0..60usize {
                // Favourites that drift, so that experts come and go.
                let n = 1 + step % 4;
                let ids: Vec<i32> = (0..n * PICKS)
                    .map(|i| {
                        let (token, pick) = (i / PICKS, i % PICKS);
                        ((step / 6 * 7 + pick * 8 + (step * 5 + token * 3) % 8) % EXPERTS) as i32
                    })
                    .collect();
                let x = test_wave(n * 2048, 73 + step);
                let (want, _) = experts.run(&ids, &x, [0; 3], 0, 0, 0);
                let at = [table(0), table(1), table(2)];
                let (got, groups) =
                    experts.run(&ids, &x, at, 0, 256, cache.device_ptr(&stream).0);
                assert!(got == want, "kind {kind}: step {step} differs from experts in VRAM");
                moved += groups[..ids.len() * 8].chunks(8).filter(|g| g[6] == 1).count();
            }
            assert!(moved > SLOTS, "kind {kind}: only {moved} experts moved");
            let mut slot_of: [Vec<Option<usize>>; 3] = Default::default();
            for t in 0..3 {
                let held = stream.clone_dtoh(&slots[t]).unwrap();
                for (e, at) in stream.clone_dtoh(&tables[t]).unwrap().into_iter().enumerate() {
                    if at == in_ram(t, e) {
                        slot_of[t].push(None);
                        continue;
                    }
                    let slot = (at - first(t)) as usize / size[t];
                    assert!(held[slot * size[t]..][..size[t]] == experts.bytes[t][e * size[t]..][..size[t]]);
                    slot_of[t].push(Some(slot));
                }
            }
            assert!(slot_of[0] == slot_of[1] && slot_of[0] == slot_of[2]);
            let used: std::collections::BTreeSet<usize> = slot_of[0].iter().flatten().copied().collect();
            assert_eq!(used.len(), SLOTS, "every slot holds one expert");
            assert_eq!(slot_of[0].iter().flatten().count(), SLOTS);
        }
    }
}
