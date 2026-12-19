//! Batched greedy decode across server slots: one forward pass computes the next
//! token of up to `MAX_ROWS` slots.
//!
//! - PLT1 dense models: prepacked `f16x2` inputs (`hyb_small_k_multi_prepacked`), fused
//!   split-K reductions (`slot_splitk_qkv_rope_cache_f16`, `slot_combine_rows_o_prep`,
//!   `slot_splitk_residual_unit_norm_prep`, `hyb_splitk_swiglu_prep_b1`) eliminating all
//!   redundant CTA FWHT256 stages and intermediate split-K global roundtrips, captured
//!   into a reusable CUDA Graph per `(rows, prefix_len, prefix_chunks, chunks)` shape.
//! - GGUF `Q6_K` models: 256-thread (`128`-row/CTA + Split-K) FP16 `hi+lo` Tensor-Core
//!   projections (`q6k_mma128_splitk`) for multi-slot decode, plus `BN = 32` FP16 `hi+lo`
//!   Tensor-Core projections (`q6k_prefill_mma32`) for multi-slot prompt prefill.

use super::{
    CompileOptions, CudaBackend, CudaMatmul, DeviceTensor, ResidualFormat, cache, failure, invalid,
    kv,
};
use crate::{Result, slots::BatchRow as SlotToken};
use cudarc::driver::{
    CudaFunction, CudaGraph, CudaSlice, DevicePtr, LaunchConfig, PushKernelArg, sys,
};
use std::collections::HashMap;

#[cfg(feature = "qtip-research")]
use super::plt1::Plt1GpuTensor;
#[cfg(feature = "qtip-research")]
use crate::plt1::{SectionKind, tensor_flags};

/// Rows per pass: the batched LM head (`matvec_q6k_mma16`) and the small-batch
/// PLT1 projections take at most 16 tokens.
pub(super) const MAX_ROWS: usize = 16;

/// Keys per attention chunk (a multiple of the kernel's 32-key stage).
const CHUNK_KEYS: usize = 128;
const MAX_CHUNKS: usize = 32;

/// Shortest shared prefix attended once for all rows (cascade attention).
const MIN_SHARED_PREFIX: usize = 256;
/// Keys per shared-prefix chunk, and the most such chunks: one block per chunk
/// and KV head serves every row, so smaller chunks keep the SMs busy.
const PREFIX_CHUNK_KEYS: usize = 64;
const MAX_PREFIX_CHUNKS: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SlotGraphKey {
    rows: usize,
    prefix_len: i32,
    prefix_chunks: i32,
    chunks: i32,
}

#[cfg(feature = "qtip-research")]
struct Plt1PrepackedSet {
    k8_prepacked: CudaFunction,
    k16_prepacked: CudaFunction,
}

#[cfg(feature = "qtip-research")]
struct Plt1SlotRuntime {
    sets: HashMap<(u8, bool, bool), Plt1PrepackedSet>,
    swiglu_prep_fn: CudaFunction,
    prep_f16x2_fn: CudaFunction,
    splitk_qkv_rope_fn: CudaFunction,
    combine_o_prep_fn: CudaFunction,
    splitk_res_norm_prep_fn: CudaFunction,
    partials: CudaSlice<f32>,
    xr_h2: CudaSlice<u32>,
    sm_count: usize,
}

struct Q6kSlotKernels {
    all_q6k: bool,
    warp_multi4: CudaFunction,
    mma128_splitk: CudaFunction,
    splitk_reduce_multi: CudaFunction,
    dequant_f16: CudaFunction,
    prefill_small64: CudaFunction,
    dp4a_multi1: CudaFunction,
    dp4a_multi2: CudaFunction,
    dp4a_multi4: CudaFunction,
    dp4a_multi8: CudaFunction,
    dp4a_multi16: CudaFunction,
    rmsnorm_q8_1: CudaFunction,
    res_rmsnorm_q8_1: CudaFunction,
    combine_o_q8_1: CudaFunction,
    swiglu_q8_1: CudaFunction,
    partials: CudaSlice<f32>,
    f16_scratch: Option<CudaSlice<u16>>,
    x_qs4: CudaSlice<i32>,
    x_d: CudaSlice<f32>,
}

#[cfg(feature = "qtip-research")]
const PLT1_FUSED_SLOT_CUDA_SRC: &str = r#"
typedef unsigned char u8;
typedef unsigned short kv_f16;
typedef unsigned long long u64;

#define ATTENTION_KV_DIM 128
#define ATTENTION_ROW_BATCH 32

__device__ __forceinline__ float slot_warp_sum(float val) {
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1)
        val += __shfl_xor_sync(0xffffffffu, val, stride);
    return val;
}

__device__ __forceinline__ float slot_sum_block256(float value) {
    __shared__ float partial[256];
    int lane = threadIdx.x;
    partial[lane] = value;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        __syncthreads();
    }
    return partial[0];
}

__device__ __forceinline__ kv_f16 slot_f32_to_f16(float x) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ int slot_attention_row_chunk(int count, int chunks) {
    int per = (count + chunks - 1) / chunks;
    return max(ATTENTION_ROW_BATCH,
               (per + ATTENTION_ROW_BATCH - 1) / ATTENTION_ROW_BATCH * ATTENTION_ROW_BATCH);
}

__device__ __forceinline__ void slot_fwht256_warp(float (&v)[8]) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if ((e & span) == 0) {
                const float a = v[e], b = v[e + span];
                v[e] = __fadd_rn(a, b);
                v[e + span] = __fsub_rn(a, b);
            }
        }
    }
    #pragma unroll
    for (int span = 1; span < 32; span <<= 1) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float other = __shfl_xor_sync(0xffffffffu, v[e], span);
            v[e] = (lane & span) ? __fsub_rn(other, v[e]) : __fadd_rn(v[e], other);
        }
    }
}

// Packs [tokens][cols] f32 into [tokens][cols / 2] f16x2 (with optional RHT when !skip_in_rht).
// Grid: (cols / 256, tokens, 1), Block: 32.
extern "C" __global__ void __launch_bounds__(32)
slot_prep_f16x2(const float *x_norm, const float *col_signs, unsigned int *xr_h2,
                int cols, int skip_in_rht) {
    const int lane = threadIdx.x & 31;
    const int c = (int)blockIdx.x * 256;
    const int tok = (int)blockIdx.y;
    const float *src = x_norm + (u64)tok * cols + c;
    float v[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] = __ldg(src + lane + 32 * e);
    }
    if (!skip_in_rht) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] *= __ldg(col_signs + c + lane + 32 * e);
        }
        slot_fwht256_warp(v);
    }
    unsigned int *dst = xr_h2 + (u64)tok * (cols >> 1) + (c >> 1);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float other = __shfl_xor_sync(0xffffffffu, v[e], 1);
        if ((lane & 1) == 0) {
            unsigned int h2;
            asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h2) : "f"(v[e]), "f"(other));
            dst[(lane >> 1) + 16 * e] = h2;
        }
    }
}

// Fused Q+K+V split-K reduction + Q/K per-head RMSNorm + RoPE + per-slot FP16 KV cache write.
// Grid: (heads + kv_heads, tokens, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
slot_splitk_qkv_rope_cache_f16(
    const float *partials,
    float *q_out, const float *k_direct, const float *v_direct,
    const u8 *q_norm, int heads,
    const u8 *k_norm, const unsigned long long *keys, const unsigned long long *values,
    int kv_heads, float epsilon, const int *positions, float base, int neox,
    int tokens, int splits) {
    __shared__ float normed[128];
    const int b = (int)blockIdx.x;
    const int tok = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const bool is_q = b < heads;
    const int head = is_q ? b : (b - heads);
    if (!is_q && head >= kv_heads) return;

    const int q_rows = heads * 128;
    const int k_rows = kv_heads * 128;
    const int total_rows = q_rows + 2 * k_rows;
    const u64 split_stride = (u64)tokens * total_rows;
    const int position = positions[tok];

    float val = 0.0f;
    if (tid < 128) {
        if (splits > 1) {
            const int col = (is_q ? (head * 128) : (q_rows + head * 128)) + tid;
            const float *p = partials + (u64)tok * total_rows + col;
            float acc = 0.0f;
            for (int s = 0; s < splits; ++s) {
                acc += __ldg(p + (u64)s * split_stride);
            }
            val = acc;
        } else {
            const float *src = is_q
                ? (q_out + ((u64)tok * heads + head) * 128)
                : (k_direct + ((u64)tok * kv_heads + head) * 128);
            val = src[tid];
        }
    }
    const float sq = tid < 128 ? (val * val) : 0.0f;
    const float inverse = 1.0f / sqrtf(slot_sum_block256(sq) / 128.0f + epsilon);
    const float *nw = (const float *)(is_q ? q_norm : k_norm);
    if (tid < 128) {
        normed[tid] = val * (inverse * nw[tid]);
    }
    __syncthreads();

    if (tid < 64) {
        const int pair = tid;
        const int a = neox ? pair : (2 * pair);
        const int b_idx = neox ? (a + 64) : (a + 1);
        const float angle = (float)position * powf(base, -(float)(2 * pair) / 128.0f);
        const float sine = sinf(angle), cosine = cosf(angle);
        const float u = normed[a], w_val = normed[b_idx];
        const float ra = u * cosine - w_val * sine;
        const float rb = u * sine + w_val * cosine;
        if (is_q) {
            float *qd = q_out + ((u64)tok * heads + head) * 128;
            qd[a] = ra;
            qd[b_idx] = rb;
        } else {
            kv_f16 *kd = (kv_f16 *)keys[tok] + ((u64)position * kv_heads + head) * 128;
            kd[a] = slot_f32_to_f16(ra);
            kd[b_idx] = slot_f32_to_f16(rb);
        }
    }
    if (!is_q && tid >= 128) {
        const int i = tid - 128;
        float v_val = 0.0f;
        if (splits > 1) {
            const int col = q_rows + k_rows + head * 128 + i;
            const float *p = partials + (u64)tok * total_rows + col;
            for (int s = 0; s < splits; ++s) {
                v_val += __ldg(p + (u64)s * split_stride);
            }
        } else {
            v_val = v_direct[((u64)tok * kv_heads + head) * 128 + i];
        }
        kv_f16 *vd = (kv_f16 *)values[tok] + ((u64)position * kv_heads + head) * 128;
        vd[i] = slot_f32_to_f16(v_val);
    }
}

// Fused multi-slot attention combine (both non-cascade and cascade) + O input RHT + f16x2 pack.
// Grid: (heads / 2, tokens, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
slot_combine_rows_o_prep(
    const float *partial, unsigned int *xr_h2, const float *o_col_signs,
    int heads, int prefix_chunks, int suffix_chunks, int prefix_len,
    const int *positions, int skip_in_rht) {
    __shared__ float weights[2][64];
    __shared__ float denom[2];
    __shared__ float smem_att[256];

    const int dim = ATTENTION_KV_DIM;
    const int r = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int sub = tid >> 7;
    const int local_tid = tid & 127;
    const int lane = tid & 31;
    const int head = (int)blockIdx.x * 2 + sub;

    const int count = positions[r] + 1;
    const int stride = prefix_chunks + suffix_chunks;
    int prefix_active = 0;
    int active = 0;
    if (prefix_len > 0) {
        const int p_chunk = slot_attention_row_chunk(prefix_len, prefix_chunks);
        prefix_active = (prefix_len + p_chunk - 1) / p_chunk;
        const int suffix = count - prefix_len;
        const int s_chunk = slot_attention_row_chunk(suffix, suffix_chunks);
        const int suffix_active = (suffix + s_chunk - 1) / s_chunk;
        active = prefix_active + suffix_active;
    } else {
        const int chunk = slot_attention_row_chunk(count, suffix_chunks);
        active = (count + chunk - 1) / chunk;
    }

    const float *base = partial + ((u64)r * heads + head) * stride * (dim + 2);
    auto chunk_at = [&](int j) -> u64 {
        if (prefix_len > 0) {
            return (u64)(j < prefix_active ? j : (prefix_chunks + (j - prefix_active))) * (dim + 2);
        }
        return (u64)j * (dim + 2);
    };

    if (local_tid < 32) {
        float maximum = -__int_as_float(0x7f800000);
        for (int j = lane; j < active; j += 32) {
            maximum = fmaxf(maximum, base[chunk_at(j) + dim]);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
        }
        float total = 0.0f;
        for (int j = lane; j < active; j += 32) {
            const float *stats = base + chunk_at(j) + dim;
            const float weight = expf(stats[0] - maximum);
            weights[sub][j] = weight;
            total += weight * stats[1];
        }
        total = slot_warp_sum(total);
        if (lane == 0) denom[sub] = total;
    }
    __syncthreads();

    float value = 0.0f;
    for (int j = 0; j < active; ++j) {
        value = fmaf(weights[sub][j], base[chunk_at(j) + local_tid], value);
    }
    smem_att[sub * 128 + local_tid] = value / denom[sub];
    __syncthreads();

    if (tid < 32) {
        const int c = (int)blockIdx.x * 256;
        float v[8];
        if (!skip_in_rht) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int idx = lane + 32 * e;
                v[e] = smem_att[idx] * __ldg(o_col_signs + c + idx);
            }
            slot_fwht256_warp(v);
        } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = smem_att[lane + 32 * e];
        }
        const int pair_lane = lane & ~1;
        unsigned int *dst = xr_h2 + (u64)r * (heads * 64) + (c >> 1) + (lane >> 1);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float partner = __shfl_xor_sync(0xffffffffu, v[e], 1);
            if (lane == pair_lane) {
                unsigned int packed;
                asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(packed) : "f"(v[e]), "f"(partner));
                dst[16 * e] = packed;
            }
        }
    }
}

// Fused split-K reduction (O or Down) + residual add + unit RMSNorm + optional f16x2 pack.
// Grid: (tokens, 1, 1), Block: width / 4 (1024 for width == 4096).
extern "C" __global__ void __launch_bounds__(1024)
slot_splitk_residual_unit_norm_prep(
    float *x, const float *partials, const float *delta_direct,
    float *norm_out, unsigned int *xr_h2,
    int width, float epsilon, int tokens, int splits) {
    __shared__ float partial[32];
    const int tok = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = blockDim.x >> 5;
    const int n4 = width >> 2;

    float4 *xt4 = reinterpret_cast<float4 *>(x + (u64)tok * width);
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sum = 0.0f;
    if (tid < n4) {
        float4 dv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (splits > 1) {
            const u64 split_stride4 = (u64)tokens * n4;
            const float4 *p4 = reinterpret_cast<const float4 *>(partials) + (u64)tok * n4 + tid;
            for (int s = 0; s < splits; ++s) {
                const float4 sv = __ldg(p4 + (u64)s * split_stride4);
                dv.x += sv.x;
                dv.y += sv.y;
                dv.z += sv.z;
                dv.w += sv.w;
            }
        } else {
            dv = reinterpret_cast<const float4 *>(delta_direct + (u64)tok * width)[tid];
        }
        const float4 xv = xt4[tid];
        v = make_float4(xv.x + dv.x, xv.y + dv.y, xv.z + dv.z, xv.w + dv.w);
        xt4[tid] = v;
        sum = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    sum = slot_warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (xr_h2 == nullptr && norm_out == nullptr) return;
    float total = (lane < nwarps) ? partial[lane] : 0.0f;
    total = slot_warp_sum(total);
    const float inverse = rsqrtf(total / (float)width + epsilon);
    if (tid < n4) {
        const float4 nv = make_float4(v.x * inverse, v.y * inverse, v.z * inverse, v.w * inverse);
        if (xr_h2 != nullptr) {
            unsigned int p0, p1;
            asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(p0) : "f"(nv.x), "f"(nv.y));
            asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(p1) : "f"(nv.z), "f"(nv.w));
            reinterpret_cast<uint2 *>(xr_h2)[(u64)tok * n4 + tid] = make_uint2(p0, p1);
        }
        if (norm_out != nullptr) {
            reinterpret_cast<float4 *>(norm_out + (u64)tok * width)[tid] = nv;
        }
    }
}
"#;

const Q6K_SLOT_CUDA_SRC: &str = r#"
typedef unsigned char u8;
typedef unsigned long long u64;

#define Q6M_WARPS 8
#define Q6M_XSTRIDE (256 + 8)

__device__ __forceinline__ float q6s_half(const u8 *bytes) {
    unsigned short bits = __ldg((const unsigned short *)bytes);
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
    return out;
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned int q6s_pack(float lo, float hi) {
    unsigned int out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ unsigned int q6s_word(const u8 *p) {
    const unsigned short *h = (const unsigned short *)p;
    return (unsigned int)__ldg(&h[0]) | ((unsigned int)__ldg(&h[1]) << 16);
}

__device__ __forceinline__ unsigned int q6s_pair(unsigned int low, unsigned int high, int b,
                                                 int lshift, int hshift) {
    int q0 = ((low >> (8 * b + lshift)) & 15) | (((high >> (8 * b + hshift)) & 3) << 4);
    int q1 = ((low >> (8 * b + 8 + lshift)) & 15) | (((high >> (8 * b + 8 + hshift)) & 3) << 4);
    return q6s_pack((float)(q0 - 32), (float)(q1 - 32));
}

__device__ __forceinline__ void q6s_mma(float c[4], const unsigned int a[4], unsigned int b0,
                                        unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// Coalesced 1-warp-per-row Q6_K multi-vector kernel with shared-memory `x` staging:
// - All 32 lanes of a warp read 2 contiguous 210-byte superblocks of ONE output row (100% coalesced!)
// - `xs[MAX_T][516]` stages `x` (and optional SwiGLU) once per 8 rows in shared memory (zero L1/L2 re-reads!)
// - Zero Split-K, zero partials buffer, exact FP32 accumulation!
template<int MAX_T, bool F16Round = false>
__device__ __forceinline__ void q6k_warp_multi_impl(
    const u8 *w0, const u8 *w1, const u8 *w2,
    float *y0, float *y1, float *y2,
    int rows0, int rows1, int rows2,
    int rb0, int rb1,
    const float *x, const float *x_up,
    int width, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ float xs[MAX_T][516];

    const int blk = (int)blockIdx.x;
    const u8 *w;
    float *y;
    int rows, local_blk;
    if (blk < rb0) {
        w = w0; y = y0; rows = rows0; local_blk = blk;
    } else if (blk < rb0 + rb1) {
        w = w1; y = y1; rows = rows1; local_blk = blk - rb0;
    } else {
        w = w2; y = y2; rows = rows2; local_blk = blk - rb0 - rb1;
    }

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = local_blk * 8 + warp;
    const int safe_row = min(row, rows - 1);
    const int superblocks = width / 256;

    const int sb_off = lane >> 4;
    const int sub = lane & 15;
    const int h = sub >> 3;
    const int col = (sub & 7) * 4;

    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; t++) acc[t] = 0.0f;

    const int active_t = min(tokens, MAX_T);
    for (int sb = 0; sb < superblocks; sb += 2) {
        __syncthreads();
        const int col_base = sb * 256;
        const int rem_cols = min(512, width - col_base);
        for (int idx = tid; idx < active_t * (rem_cols >> 2); idx += 256) {
            const int c4 = rem_cols >> 2;
            const int tok = idx / c4;
            const int c = (idx % c4) * 4;
            const u64 off = (u64)tok * width + col_base + c;
            float4 xv = __ldg((const float4 *)(x + off));
            if (x_up != nullptr) {
                float4 uv = __ldg((const float4 *)(x_up + off));
                xv.x = (xv.x / (1.0f + expf(-xv.x))) * uv.x;
                xv.y = (xv.y / (1.0f + expf(-xv.y))) * uv.y;
                xv.z = (xv.z / (1.0f + expf(-xv.z))) * uv.z;
                xv.w = (xv.w / (1.0f + expf(-xv.w))) * uv.w;
            }
            if constexpr (F16Round) {
                unsigned int p0 = q6s_pack(xv.x, xv.y);
                unsigned int p1 = q6s_pack(xv.z, xv.w);
                asm("{.reg .f16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b;}"
                    : "=f"(xv.x), "=f"(xv.y) : "r"(p0));
                asm("{.reg .f16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b;}"
                    : "=f"(xv.z), "=f"(xv.w) : "r"(p1));
            }
            float *dst = &xs[tok][c];
            dst[0] = xv.x;
            dst[1] = xv.y;
            dst[2] = xv.z;
            dst[3] = xv.w;
        }
        __syncthreads();

        if (row < rows && sb + sb_off < superblocks) {
            const u8 *p = w + ((u64)safe_row * superblocks + sb + sb_off) * 210;
            const float d = q6s_half(p + 208);
            const unsigned int lo0 = q6s_word(p + h * 64 + col);
            const unsigned int lo1 = q6s_word(p + h * 64 + 32 + col);
            const unsigned int hi = q6s_word(p + 128 + h * 32 + col);

            #pragma unroll
            for (int quarter = 0; quarter < 4; quarter++) {
                const unsigned int low = (quarter & 1) ? lo1 : lo0;
                const int group = h * 8 + quarter * 2 + (col >> 4);
                const float ds = d * (float)__ldg((const signed char *)p + 192 + group);
                const int lshift = (quarter >> 1) * 4;
                const int hshift = quarter * 2;
                float wd[4];
                #pragma unroll
                for (int b = 0; b < 4; b++) {
                    const int ql = (low >> (8 * b + lshift)) & 15;
                    const int qh = (hi >> (8 * b + hshift)) & 3;
                    float wv = ds * (float)((ql | (qh << 4)) - 32);
                    if constexpr (F16Round) {
                        unsigned short wh;
                        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(wh) : "f"(wv));
                        asm("cvt.f32.f16 %0, %1;" : "=f"(wv) : "h"(wh));
                    }
                    wd[b] = wv;
                }
                const int xoff = sb_off * 256 + h * 128 + quarter * 32 + col;
                #pragma unroll
                for (int t = 0; t < MAX_T; t++) {
                    if (t < tokens) {
                        const float *xp = &xs[t][xoff];
                        acc[t] = fmaf(wd[0], xp[0], acc[t]);
                        acc[t] = fmaf(wd[1], xp[1], acc[t]);
                        acc[t] = fmaf(wd[2], xp[2], acc[t]);
                        acc[t] = fmaf(wd[3], xp[3], acc[t]);
                    }
                }
            }
        }
    }

    if (row >= rows) return;
    #pragma unroll
    for (int t = 0; t < MAX_T; t++) {
        if (t < tokens) {
            float sum = acc[t];
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, s);
            }
            if (lane == 0) {
                y[(u64)t * rows + row] = sum;
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(256)
q6k_warp_multi4(
    const u8 *w0, const u8 *w1, const u8 *w2,
    float *y0, float *y1, float *y2,
    int rows0, int rows1, int rows2,
    int rb0, int rb1,
    const float *x, const float *x_up,
    int width, int tokens) {
    q6k_warp_multi_impl<4, false>(w0, w1, w2, y0, y1, y2, rows0, rows1, rows2, rb0, rb1, x, x_up, width, tokens);
}

// 128 rows/CTA (8 warps x 1 tile), 16.5 KB SMEM (xh + xl = 2e-6 FP32 accuracy) => 5 CTAs/SM for n >= 4!
extern "C" __global__ void __launch_bounds__(256)
q6k_mma128_splitk(
    const u8 *w0, const u8 *w1, const u8 *w2,
    float *y0, float *y1, float *y2,
    float *partials,
    int rows0, int rows1, int rows2,
    int rb0, int rb1,
    const float *x, const float *x_up,
    int width, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short xh[16 * Q6M_XSTRIDE];
    __shared__ __align__(16) unsigned short xl[16 * Q6M_XSTRIDE];

    const int blk = (int)blockIdx.x;
    const u8 *w;
    float *y;
    int rows, local_blk, row_offset;
    if (blk < rb0) {
        w = w0; y = y0; rows = rows0; local_blk = blk; row_offset = 0;
    } else if (blk < rb0 + rb1) {
        w = w1; y = y1; rows = rows1; local_blk = blk - rb0; row_offset = rows0;
    } else {
        w = w2; y = y2; rows = rows2; local_blk = blk - rb0 - rb1; row_offset = rows0 + rows1;
    }

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row_base = (local_blk * Q6M_WARPS + warp) * 16;
    const int superblocks = width / 256;
    const int splits = (int)gridDim.y;
    const int sb_per = (superblocks + splits - 1) / splits;
    const int sb_begin = (int)blockIdx.y * sb_per;
    const int sb_end = min(superblocks, sb_begin + sb_per);
    if (sb_begin >= sb_end) return;

    const u8 *wr[2] = {
        w + (u64)min(row_base + g, rows - 1) * superblocks * 210,
        w + (u64)min(row_base + 8 + g, rows - 1) * superblocks * 210,
    };
    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    for (int sb = sb_begin; sb < sb_end; sb++) {
        __syncthreads();
        for (int i = tid; i < 16 * 128; i += 256) {
            int token = i >> 7, pair = i & 127;
            float2 v = make_float2(0.0f, 0.0f);
            if (token < tokens) {
                u64 off = (u64)token * width + sb * 256 + 2 * pair;
                v = __ldg((const float2 *)(x + off));
                if (x_up != nullptr) {
                    float2 u = __ldg((const float2 *)(x_up + off));
                    v.x = (v.x / (1.0f + expf(-v.x))) * u.x;
                    v.y = (v.y / (1.0f + expf(-v.y))) * u.y;
                }
            }
            unsigned int hi = q6s_pack(v.x, v.y);
            float l0, h0;
            asm("{.reg .f16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h;}"
                : "=f"(l0), "=f"(h0) : "r"(hi));
            *(unsigned int *)&xh[token * Q6M_XSTRIDE + 2 * pair] = hi;
            *(unsigned int *)&xl[token * Q6M_XSTRIDE + 2 * pair] =
                q6s_pack(v.x - l0, v.y - h0);
        }
        __syncthreads();
        if (row_base >= rows) continue;
        const u8 *p0 = wr[0] + (u64)sb * 210;
        const u8 *p1 = wr[1] + (u64)sb * 210;
        const float d0 = q6s_half(p0 + 208);
        const float d1 = q6s_half(p1 + 208);
        #pragma unroll
        for (int hs = 0; hs < 4; hs++) {
            int h = hs >> 1, l = (hs & 1) * 16 + 4 * t;
            unsigned int low0[2] = {q6s_word(p0 + h * 64 + l), q6s_word(p1 + h * 64 + l)};
            unsigned int low1[2] = {q6s_word(p0 + h * 64 + 32 + l), q6s_word(p1 + h * 64 + 32 + l)};
            unsigned int high[2] = {q6s_word(p0 + 128 + h * 32 + l), q6s_word(p1 + 128 + h * 32 + l)};
            #pragma unroll
            for (int qd = 0; qd < 4; qd++) {
                int lshift = (qd >> 1) * 4, hshift = 2 * qd;
                int column = h * 128 + qd * 32 + l;
                unsigned int bh[2][2], bl[2][2];
                #pragma unroll
                for (int nt = 0; nt < 2; nt++) {
                    const unsigned short *xr = &xh[(nt * 8 + g) * Q6M_XSTRIDE + column];
                    const unsigned short *yr = &xl[(nt * 8 + g) * Q6M_XSTRIDE + column];
                    bh[nt][0] = *(const unsigned int *)xr;
                    bh[nt][1] = *(const unsigned int *)(xr + 2);
                    bl[nt][0] = *(const unsigned int *)yr;
                    bl[nt][1] = *(const unsigned int *)(yr + 2);
                }
                int scale = 192 + h * 8 + (hs & 1) + 2 * qd;
                unsigned int lo_0 = (qd & 1) ? low1[0] : low0[0];
                unsigned int lo_1 = (qd & 1) ? low1[1] : low0[1];
                unsigned int a[4] = {
                    q6s_pair(lo_0, high[0], 0, lshift, hshift),
                    q6s_pair(lo_1, high[1], 0, lshift, hshift),
                    q6s_pair(lo_0, high[0], 2, lshift, hshift),
                    q6s_pair(lo_1, high[1], 2, lshift, hshift),
                };
                float ds0 = d0 * (float)__ldg((const signed char *)p0 + scale);
                float ds1 = d1 * (float)__ldg((const signed char *)p1 + scale);
                #pragma unroll
                for (int nt = 0; nt < 2; nt++) {
                    float step[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    q6s_mma(step, a, bh[nt][0], bh[nt][1]);
                    q6s_mma(step, a, bl[nt][0], bl[nt][1]);
                    acc[nt][0] = fmaf(ds0, step[0], acc[nt][0]);
                    acc[nt][1] = fmaf(ds0, step[1], acc[nt][1]);
                    acc[nt][2] = fmaf(ds1, step[2], acc[nt][2]);
                    acc[nt][3] = fmaf(ds1, step[3], acc[nt][3]);
                }
            }
        }
    }
    const int total_rows = rows0 + rows1 + rows2;
    #pragma unroll
    for (int nt = 0; nt < 2; nt++) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int row = row_base + g + (e >> 1) * 8;
            int token = nt * 8 + 2 * t + (e & 1);
            if (row < rows && token < tokens) {
                if (splits == 1) {
                    y[(u64)token * rows + row] = acc[nt][e];
                } else {
                    partials[((u64)blockIdx.y * tokens + token) * total_rows + row_offset + row] =
                        acc[nt][e];
                }
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(32)
q6k_splitk_reduce_multi(
    const float *partials,
    float *y0, float *y1, float *y2,
    int rows0, int rows1, int rows2,
    int tokens, int splits) {
    const int total_rows4 = (rows0 + rows1 + rows2) >> 2;
    const int g4 = (int)blockIdx.x * 32 + (int)threadIdx.x;
    const int tok = (int)blockIdx.y;
    if (g4 >= total_rows4 || tok >= tokens) return;
    const u64 split_stride4 = (u64)tokens * total_rows4;
    const float4 *base = reinterpret_cast<const float4 *>(partials) + (u64)tok * total_rows4 + g4;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < splits; ++s) {
        const float4 v = __ldg(base + (u64)s * split_stride4);
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    const int r0_4 = rows0 >> 2;
    const int r1_4 = rows1 >> 2;
    if (g4 < r0_4) {
        reinterpret_cast<float4 *>(y0)[(u64)tok * r0_4 + g4] = acc;
    } else if (g4 < r0_4 + r1_4) {
        reinterpret_cast<float4 *>(y1)[(u64)tok * r1_4 + (g4 - r0_4)] = acc;
    } else {
        const int r2_4 = rows2 >> 2;
        reinterpret_cast<float4 *>(y2)[(u64)tok * r2_4 + (g4 - r0_4 - r1_4)] = acc;
    }
}

// Fast short-chunk Q6_K prefill (tokens <= 48, e.g. c=1..2 suffix with Prefix Cache ON):
// Grid: (total_rb_8, ceil(tokens / 16), 1), Block: 256, 32.2 KB SMEM (3 CTAs/SM)!
extern "C" __global__ void __launch_bounds__(256)
q6k_prefill_small16(
    const u8 *w0, const u8 *w1, const u8 *w2,
    float *y0, float *y1, float *y2,
    int rows0, int rows1, int rows2,
    int rb0, int rb1,
    const float *x, const float *x_up,
    int width, int tokens) {
    const int tok_off = (int)blockIdx.y * 16;
    const int rem = min(16, tokens - tok_off);
    if (rem <= 0) return;
    q6k_warp_multi_impl<16, true>(
        w0, w1, w2,
        y0 + (u64)tok_off * rows0,
        y1 + (u64)tok_off * rows1,
        y2 + (u64)tok_off * rows2,
        rows0, rows1, rows2, rb0, rb1,
        x + (u64)tok_off * width,
        x_up != nullptr ? (x_up + (u64)tok_off * width) : nullptr,
        width, rem);
}

// Coalesced Q6_K -> FP16 dequantizer into reusable 1-tensor scratch for `gemm_f16`:
// Grid: (ceil(total_superblocks / 8), 1, 1), Block: 256 (8 warps = 8 superblocks/CTA).
// Each lane unpacks 8 consecutive weights (same scale!) and writes one coalesced uint4 (16B).
extern "C" __global__ void __launch_bounds__(256)
q6k_dequant_f16(const u8 *w, unsigned int *dst4, int total_superblocks) {
#if __CUDA_ARCH__ >= 800
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int sb = (int)blockIdx.x * 8 + warp;
    if (sb >= total_superblocks) return;

    const u8 *p = w + (u64)sb * 210;
    const float d = q6s_half(p + 208);
    const int h = lane >> 4;
    const int qd = (lane >> 2) & 3;
    const int sub = lane & 3;
    const int scale_idx = 192 + h * 8 + qd * 2 + (sub >> 1);
    const float ds = d * (float)__ldg((const signed char *)p + scale_idx);

    const u8 *ql = p + h * 64 + (qd & 1) * 32 + 8 * sub;
    const u8 *qh = p + 128 + h * 32 + 8 * sub;
    const unsigned int ql0 = q6s_word(ql);
    const unsigned int ql1 = q6s_word(ql + 4);
    const unsigned int qh0 = q6s_word(qh);
    const unsigned int qh1 = q6s_word(qh + 4);
    const int lshift = (qd >> 1) * 4;
    const int hshift = 2 * qd;

    auto dec_pair = [&](unsigned int lo_w, unsigned int hi_w, int byte_off) -> unsigned int {
        int q0 = ((lo_w >> (8 * byte_off + lshift)) & 15)
               | (((hi_w >> (8 * byte_off + hshift)) & 3) << 4);
        int q1 = ((lo_w >> (8 * (byte_off + 1) + lshift)) & 15)
               | (((hi_w >> (8 * (byte_off + 1) + hshift)) & 3) << 4);
        return q6s_pack(ds * (float)(q0 - 32), ds * (float)(q1 - 32));
    };

    uint4 out;
    out.x = dec_pair(ql0, qh0, 0);
    out.y = dec_pair(ql0, qh0, 2);
    out.z = dec_pair(ql1, qh1, 0);
    out.w = dec_pair(ql1, qh1, 2);
    reinterpret_cast<uint4 *>(dst4)[(u64)sb * 32 + lane] = out;
#endif
}

// ============================================================================
// Ultra-fast coalesced `Q6_K x Q8_1` (`dp4a`) multi-token slot decode engine:
// - Loads each 210-byte Q6_K superblock in ONLY TWO 4-byte-aligned coalesced
//   `__ldg` instructions across the 32 warp lanes (53 u32s, 2x sb unrolled!)
// - Transposed Q8_1 input layout `[block][pair8][tok]` (stride = 1,2,4,8,16)
//   for vectorized `int4`/`float4` L1-cached broadcasts across all tokens
// - Fused RMSNorm+Q8_1, Residual+RMSNorm+Q8_1, AttentionCombine+Q8_1, SwiGLU+Q8_1
// ============================================================================
#define Q6S_ATTN_DIM 128
#define Q6S_ATTN_ROW_BATCH 32

__device__ __forceinline__ int q6s_dp4a_s8(int a, int b, int c) {
    int res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

__device__ __forceinline__ float q6s_warp_sum(float val) {
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1)
        val += __shfl_xor_sync(0xffffffffu, val, s);
    return val;
}

__device__ __forceinline__ int q6s_attn_row_chunk(int count, int chunks) {
    int per = (count + chunks - 1) / chunks;
    return max(Q6S_ATTN_ROW_BATCH,
               (per + Q6S_ATTN_ROW_BATCH - 1) / Q6S_ATTN_ROW_BATCH * Q6S_ATTN_ROW_BATCH);
}

// Quantizes 32 contiguous elements held as 8 lanes x float4 (`lane8 = lane & 7`)
// directly into transposed `(x_qs4, x_d)` with only 3 xor shuffles and zero pack shuffles.
__device__ __forceinline__ void q6s_store_q8_group8(
    int *x_qs4, float *x_d, int blk, int lane8, int tok, int stride, float4 v, int *status) {
    int bad = (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) ? 1 : 0;
    bad |= __shfl_xor_sync(0xffffffffu, bad, 1);
    bad |= __shfl_xor_sync(0xffffffffu, bad, 2);
    bad |= __shfl_xor_sync(0xffffffffu, bad, 4);
    if (bad) {
        if (lane8 == 0) {
            if (status != nullptr) atomicOr(status, 1);
            x_d[(u64)blk * stride + tok] = 0.0f;
        }
        x_qs4[((u64)blk * 8 + lane8) * stride + tok] = 0;
        return;
    }
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    float d = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    auto q8 = [&](float f) -> unsigned int {
        int q = __float2int_rn(f * inv_d);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        return (unsigned int)(q & 0xff);
    };
    int packed = (int)(q8(v.x) | (q8(v.y) << 8) | (q8(v.z) << 16) | (q8(v.w) << 24));
    x_qs4[((u64)blk * 8 + lane8) * stride + tok] = packed;
    if (lane8 == 0) x_d[(u64)blk * stride + tok] = d;
}

// Quantizes 32 contiguous elements held across 32 lanes of a warp into transposed `(x_qs4, x_d)`.
__device__ __forceinline__ void q6s_store_q8_warp32(
    int *x_qs4, float *x_d, int blk, int lane, int tok, int stride, float val, int *status) {
    if (__any_sync(0xffffffffu, !isfinite(val))) {
        if (lane == 0) {
            if (status != nullptr) atomicOr(status, 1);
            x_d[(u64)blk * stride + tok] = 0.0f;
        }
        if ((lane & 3) == 0) {
            x_qs4[((u64)blk * 8 + (lane >> 2)) * stride + tok] = 0;
        }
        return;
    }
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float d = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv_d);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    unsigned int b0 = (unsigned int)(q & 0xff);
    unsigned int b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    unsigned int b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    unsigned int b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    if ((lane & 3) == 0) {
        x_qs4[((u64)blk * 8 + (lane >> 2)) * stride + tok] =
            (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) x_d[(u64)blk * stride + tok] = d;
}

// Fused RMSNorm -> transposed Q8_1 `(x_qs4, x_d)`.
// Grid: (stride, 1, 1), Block: min(1024, width / 4) (multiple of 32).
extern "C" __global__ void __launch_bounds__(1024)
slot_q6k_rmsnorm_q8_1(
    const float *x, const float *norm_w,
    int *x_qs4, float *x_d,
    int width, float epsilon, int tokens, int stride, int *status) {
    __shared__ float partial[32];
    const int tok = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = (int)blockDim.x >> 5;
    const int n4 = width >> 2;

    if (tok >= tokens) {
        for (int i = tid; i < n4; i += (int)blockDim.x) {
            const int blk = i >> 3;
            const int lane8 = i & 7;
            x_qs4[((u64)blk * 8 + lane8) * stride + tok] = 0;
            if (lane8 == 0) x_d[(u64)blk * stride + tok] = 0.0f;
        }
        return;
    }

    const float4 *xt4 = reinterpret_cast<const float4 *>(x + (u64)tok * width);
    const float4 *nw4 = norm_w != nullptr ? reinterpret_cast<const float4 *>(norm_w) : nullptr;
    if (epsilon < 0.0f) {
        // Pure Q8_1 quantization without RMSNorm (e.g. prefill `attended -> x_q8`).
        for (int i = tid; i < n4; i += (int)blockDim.x) {
            float4 v = __ldg(xt4 + i);
            q6s_store_q8_group8(x_qs4, x_d, i >> 3, i & 7, tok, stride, v, status);
        }
        return;
    }
    float4 cached = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sum = 0.0f;
    if (n4 <= (int)blockDim.x) {
        if (tid < n4) {
            cached = __ldg(xt4 + tid);
            sum = cached.x * cached.x + cached.y * cached.y + cached.z * cached.z + cached.w * cached.w;
        }
    } else {
        for (int i = tid; i < n4; i += (int)blockDim.x) {
            float4 v = __ldg(xt4 + i);
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    sum = q6s_warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    float total = (lane < nwarps) ? partial[lane] : 0.0f;
    total = q6s_warp_sum(total);
    const float inv = 1.0f / sqrtf(total / (float)width + epsilon);

    if (n4 <= (int)blockDim.x) {
        if (tid < n4) {
            float4 wv = nw4 != nullptr ? __ldg(nw4 + tid) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float4 nv = make_float4(
                cached.x * (inv * wv.x), cached.y * (inv * wv.y),
                cached.z * (inv * wv.z), cached.w * (inv * wv.w));
            q6s_store_q8_group8(x_qs4, x_d, tid >> 3, tid & 7, tok, stride, nv, status);
        }
    } else {
        for (int i = tid; i < n4; i += (int)blockDim.x) {
            float4 v = __ldg(xt4 + i);
            float4 wv = nw4 != nullptr ? __ldg(nw4 + i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float4 nv = make_float4(
                v.x * (inv * wv.x), v.y * (inv * wv.y),
                v.z * (inv * wv.z), v.w * (inv * wv.w));
            q6s_store_q8_group8(x_qs4, x_d, i >> 3, i & 7, tok, stride, nv, status);
        }
    }
}

// Fused residual add (`x += delta`) + RMSNorm -> transposed Q8_1 `(x_qs4, x_d)`.
// Grid: (stride, 1, 1), Block: min(1024, width / 4) (multiple of 32).
extern "C" __global__ void __launch_bounds__(1024)
slot_q6k_res_rmsnorm_q8_1(
    float *x, const float *delta, const float *norm_w,
    int *x_qs4, float *x_d,
    int width, float epsilon, int tokens, int stride, int *status) {
    __shared__ float partial[32];
    const int tok = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = (int)blockDim.x >> 5;
    const int n4 = width >> 2;

    if (tok >= tokens) {
        for (int i = tid; i < n4; i += (int)blockDim.x) {
            const int blk = i >> 3;
            const int lane8 = i & 7;
            x_qs4[((u64)blk * 8 + lane8) * stride + tok] = 0;
            if (lane8 == 0) x_d[(u64)blk * stride + tok] = 0.0f;
        }
        return;
    }

    float4 *xt4 = reinterpret_cast<float4 *>(x + (u64)tok * width);
    const float4 *dt4 = reinterpret_cast<const float4 *>(delta + (u64)tok * width);
    const float4 *nw4 = norm_w != nullptr ? reinterpret_cast<const float4 *>(norm_w) : nullptr;
    float4 cached = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sum = 0.0f;
    if (n4 <= (int)blockDim.x) {
        if (tid < n4) {
            float4 xv = xt4[tid];
            float4 dv = __ldg(dt4 + tid);
            cached = make_float4(xv.x + dv.x, xv.y + dv.y, xv.z + dv.z, xv.w + dv.w);
            xt4[tid] = cached;
            sum = cached.x * cached.x + cached.y * cached.y + cached.z * cached.z + cached.w * cached.w;
        }
    } else {
        for (int i = tid; i < n4; i += (int)blockDim.x) {
            float4 xv = xt4[i];
            float4 dv = __ldg(dt4 + i);
            float4 v = make_float4(xv.x + dv.x, xv.y + dv.y, xv.z + dv.z, xv.w + dv.w);
            xt4[i] = v;
            sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    sum = q6s_warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    float total = (lane < nwarps) ? partial[lane] : 0.0f;
    total = q6s_warp_sum(total);
    const float inv = 1.0f / sqrtf(total / (float)width + epsilon);

    if (n4 <= (int)blockDim.x) {
        if (tid < n4) {
            float4 wv = nw4 != nullptr ? __ldg(nw4 + tid) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float4 nv = make_float4(
                cached.x * (inv * wv.x), cached.y * (inv * wv.y),
                cached.z * (inv * wv.z), cached.w * (inv * wv.w));
            q6s_store_q8_group8(x_qs4, x_d, tid >> 3, tid & 7, tok, stride, nv, status);
        }
    } else {
        for (int i = tid; i < n4; i += (int)blockDim.x) {
            float4 v = xt4[i];
            float4 wv = nw4 != nullptr ? __ldg(nw4 + i) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float4 nv = make_float4(
                v.x * (inv * wv.x), v.y * (inv * wv.y),
                v.z * (inv * wv.z), v.w * (inv * wv.w));
            q6s_store_q8_group8(x_qs4, x_d, i >> 3, i & 7, tok, stride, nv, status);
        }
    }
}

// Fused multi-slot attention combine (cascade + non-cascade) -> transposed Q8_1 `(x_qs4, x_d)`.
// Grid: (heads, stride, 1), Block: 128 (4 warps = 4 Q8_1 blocks of 32 elements per head).
extern "C" __global__ void __launch_bounds__(128)
slot_q6k_combine_o_q8_1(
    const float *partial, int *x_qs4, float *x_d,
    int heads, int prefix_chunks, int suffix_chunks, int prefix_len,
    const int *positions, int tokens, int stride, int *status) {
    __shared__ float weights[64];
    __shared__ float denom;

    const int head = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blk = head * 4 + warp;

    if (r >= tokens) {
        if ((lane & 3) == 0) x_qs4[((u64)blk * 8 + (lane >> 2)) * stride + r] = 0;
        if (lane == 0) x_d[(u64)blk * stride + r] = 0.0f;
        return;
    }

    const int dim = Q6S_ATTN_DIM;
    const int count = positions[r] + 1;
    const int c_stride = prefix_chunks + suffix_chunks;
    int prefix_active = 0;
    int active = 0;
    if (prefix_len > 0) {
        const int p_chunk = q6s_attn_row_chunk(prefix_len, prefix_chunks);
        prefix_active = (prefix_len + p_chunk - 1) / p_chunk;
        const int suffix = count - prefix_len;
        const int s_chunk = q6s_attn_row_chunk(suffix, suffix_chunks);
        const int suffix_active = (suffix + s_chunk - 1) / s_chunk;
        active = prefix_active + suffix_active;
    } else {
        const int chunk = q6s_attn_row_chunk(count, suffix_chunks);
        active = (count + chunk - 1) / chunk;
    }

    const float *base = partial + ((u64)r * heads + head) * c_stride * (dim + 2);
    auto chunk_at = [&](int j) -> u64 {
        if (prefix_len > 0) {
            return (u64)(j < prefix_active ? j : (prefix_chunks + (j - prefix_active))) * (dim + 2);
        }
        return (u64)j * (dim + 2);
    };

    if (warp == 0) {
        float maximum = -__int_as_float(0x7f800000);
        for (int j = lane; j < active; j += 32) {
            maximum = fmaxf(maximum, base[chunk_at(j) + dim]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, off));
        }
        float total = 0.0f;
        for (int j = lane; j < active; j += 32) {
            const float *stats = base + chunk_at(j) + dim;
            const float weight = expf(stats[0] - maximum);
            weights[j] = weight;
            total += weight * stats[1];
        }
        total = q6s_warp_sum(total);
        if (lane == 0) denom = total;
    }
    __syncthreads();

    float value = 0.0f;
    for (int j = 0; j < active; ++j) {
        value = fmaf(weights[j], base[chunk_at(j) + tid], value);
    }
    q6s_store_q8_warp32(x_qs4, x_d, blk, lane, r, stride, value / denom, status);
}

// Fused SwiGLU(gate, up) -> transposed Q8_1 `(x_qs4, x_d)`.
// Grid: (hidden / 128, stride, 1), Block: 32 (1 warp = 32 float4s = 128 elements = 4 Q8_1 blocks).
extern "C" __global__ void __launch_bounds__(32)
slot_q6k_swiglu_q8_1(
    const float *gate, const float *up,
    int *x_qs4, float *x_d,
    int hidden, int tokens, int stride, int *status) {
    const int lane = (int)threadIdx.x;
    const int tok = (int)blockIdx.y;
    const int i4 = (int)blockIdx.x * 32 + lane;
    const int blk = i4 >> 3;
    const int lane8 = i4 & 7;

    if (tok >= tokens) {
        x_qs4[((u64)blk * 8 + lane8) * stride + tok] = 0;
        if (lane8 == 0) x_d[(u64)blk * stride + tok] = 0.0f;
        return;
    }

    const u64 off4 = (u64)tok * (hidden >> 2) + i4;
    const float4 gv = __ldg(reinterpret_cast<const float4 *>(gate) + off4);
    const float4 uv = __ldg(reinterpret_cast<const float4 *>(up) + off4);
    float4 v;
    v.x = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
    v.y = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
    v.z = (gv.z / (1.0f + expf(-gv.z))) * uv.z;
    v.w = (gv.w / (1.0f + expf(-gv.w))) * uv.w;
    q6s_store_q8_group8(x_qs4, x_d, blk, lane8, tok, stride, v, status);
}

// Loads one 210-byte Q6_K superblock at 2-byte-aligned address `p` in TWO 4-byte-aligned
// coalesced `__ldg` loads across 32 warp lanes (53 u32s = 212B, 100% in-bounds!).
__device__ __forceinline__ void q6k_load_sb_coalesced(
    const u8 *p, int lane, unsigned int &w0, unsigned int &w1) {
    const unsigned int *pa = reinterpret_cast<const unsigned int *>((u64)p & ~3ull);
    w0 = __ldg(pa + lane);
    w1 = (lane < 21) ? __ldg(pa + 32 + lane) : 0u;
}

__device__ __forceinline__ void q6k_unpack_sb(
    unsigned int w0, unsigned int w1, bool un, int lane,
    int &wA, int &wB, float &scA, float &scB) {
    const int h = lane >> 4;
    const int sub16 = lane & 15;
    const int q_odd = sub16 >> 3;
    const int pair8 = sub16 & 7;
    const int sub_sc = pair8 >> 2;
    const int hsh0 = q_odd * 2;
    const int sc_sh = (q_odd * 2 + sub_sc) * 8;

    unsigned int dw_word = __shfl_sync(0xffffffffu, w1, 20);
    unsigned short dw_bits = un ? (unsigned short)(dw_word >> 16) : (unsigned short)(dw_word & 0xffffu);
    float dw;
    asm("cvt.f32.f16 %0, %1;" : "=f"(dw) : "h"(dw_bits));

    unsigned int lo, w1a;
    if (!un) {
        lo = w0;
        w1a = w1;
    } else {
        unsigned int w0_next = __shfl_down_sync(0xffffffffu, w0, 1);
        unsigned int w1_lane0 = __shfl_sync(0xffffffffu, w1, 0);
        if (lane == 31) w0_next = w1_lane0;
        lo = __byte_perm(w0, w0_next, 0x5432);
        unsigned int w1_next = __shfl_down_sync(0xffffffffu, w1, 1);
        w1a = __byte_perm(w1, w1_next, 0x5432);
    }

    unsigned int hi = __shfl_sync(0xffffffffu, w1a, h * 8 + pair8);
    unsigned int sc_lo = __shfl_sync(0xffffffffu, w1a, 16 + h * 2);
    unsigned int sc_hi = __shfl_sync(0xffffffffu, w1a, 17 + h * 2);

    wA = (int)(((lo & 0x0f0f0f0fu) | (((hi >> hsh0) & 0x03030303u) << 4)) + 0x60606060u) ^ (int)0x80808080u;
    wB = (int)((((lo >> 4) & 0x0f0f0f0fu) | (((hi >> (hsh0 + 4)) & 0x03030303u) << 4)) + 0x60606060u) ^ (int)0x80808080u;
    scA = dw * (float)(signed char)(sc_lo >> sc_sh);
    scB = dw * (float)(signed char)(sc_hi >> sc_sh);
}

template<int STRIDE>
__device__ __forceinline__ void q6k_dp4a_accum_sb(
    const int *x_qs4, const float *x_d,
    int bA, int bB, int pair8,
    int wA, int wB, float scA, float scB,
    float (&acc)[STRIDE]) {
    const u64 idxA = ((u64)bA * 8 + pair8) * STRIDE;
    const u64 idxB = ((u64)bB * 8 + pair8) * STRIDE;
    const u64 dIdxA = (u64)bA * STRIDE;
    const u64 dIdxB = (u64)bB * STRIDE;

    if constexpr (STRIDE == 1) {
        int xA = __ldg(x_qs4 + idxA);
        int xB = __ldg(x_qs4 + idxB);
        float dA = __ldg(x_d + dIdxA);
        float dB = __ldg(x_d + dIdxB);
        acc[0] = fmaf(scA, (float)q6s_dp4a_s8(wA, xA, 0) * dA,
                      fmaf(scB, (float)q6s_dp4a_s8(wB, xB, 0) * dB, acc[0]));
    } else if constexpr (STRIDE == 2) {
        int2 xA = __ldg(reinterpret_cast<const int2 *>(x_qs4 + idxA));
        int2 xB = __ldg(reinterpret_cast<const int2 *>(x_qs4 + idxB));
        float2 dA = __ldg(reinterpret_cast<const float2 *>(x_d + dIdxA));
        float2 dB = __ldg(reinterpret_cast<const float2 *>(x_d + dIdxB));
        acc[0] = fmaf(scA, (float)q6s_dp4a_s8(wA, xA.x, 0) * dA.x,
                      fmaf(scB, (float)q6s_dp4a_s8(wB, xB.x, 0) * dB.x, acc[0]));
        acc[1] = fmaf(scA, (float)q6s_dp4a_s8(wA, xA.y, 0) * dA.y,
                      fmaf(scB, (float)q6s_dp4a_s8(wB, xB.y, 0) * dB.y, acc[1]));
    } else {
        constexpr int G4 = STRIDE / 4;
        const int4 *qsA4 = reinterpret_cast<const int4 *>(x_qs4 + idxA);
        const int4 *qsB4 = reinterpret_cast<const int4 *>(x_qs4 + idxB);
        const float4 *dsA4 = reinterpret_cast<const float4 *>(x_d + dIdxA);
        const float4 *dsB4 = reinterpret_cast<const float4 *>(x_d + dIdxB);
        #pragma unroll
        for (int g = 0; g < G4; ++g) {
            int4 xA = __ldg(qsA4 + g);
            int4 xB = __ldg(qsB4 + g);
            float4 dA = __ldg(dsA4 + g);
            float4 dB = __ldg(dsB4 + g);
            const int t0 = g * 4;
            acc[t0 + 0] = fmaf(scA, (float)q6s_dp4a_s8(wA, xA.x, 0) * dA.x,
                               fmaf(scB, (float)q6s_dp4a_s8(wB, xB.x, 0) * dB.x, acc[t0 + 0]));
            acc[t0 + 1] = fmaf(scA, (float)q6s_dp4a_s8(wA, xA.y, 0) * dA.y,
                               fmaf(scB, (float)q6s_dp4a_s8(wB, xB.y, 0) * dB.y, acc[t0 + 1]));
            acc[t0 + 2] = fmaf(scA, (float)q6s_dp4a_s8(wA, xA.z, 0) * dA.z,
                               fmaf(scB, (float)q6s_dp4a_s8(wB, xB.z, 0) * dB.z, acc[t0 + 2]));
            acc[t0 + 3] = fmaf(scA, (float)q6s_dp4a_s8(wA, xA.w, 0) * dA.w,
                               fmaf(scB, (float)q6s_dp4a_s8(wB, xB.w, 0) * dB.w, acc[t0 + 3]));
        }
    }
}

template<int STRIDE>
__device__ __forceinline__ void q6k_dp4a_multi_impl(
    const u8 *w0, const u8 *w1, const u8 *w2,
    float *y0, float *y1, float *y2,
    int rows0, int rows1, int rows2,
    int rb0, int rb1,
    const int *x_qs4, const float *x_d,
    int width, int tokens, int wpr) {
    __shared__ float smem[8][STRIDE];

    const int blk = (int)blockIdx.x;
    const u8 *w;
    float *y;
    int rows, local_blk;
    if (blk < rb0) {
        w = w0; y = y0; rows = rows0; local_blk = blk;
    } else if (blk < rb0 + rb1) {
        w = w1; y = y1; rows = rows1; local_blk = blk - rb0;
    } else {
        w = w2; y = y2; rows = rows2; local_blk = blk - rb0 - rb1;
    }

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rpb = 8 / wpr;
    const int part = warp % wpr;
    const int row = local_blk * rpb + warp / wpr;
    const int safe_row = min(row, rows - 1);
    const int num_sb = width >> 8;
    const u8 *row_ptr = w + ((u64)safe_row * num_sb) * 210;

    const int h = lane >> 4;
    const int sub16 = lane & 15;
    const int q_odd = sub16 >> 3;
    const int pair8 = sub16 & 7;

    float acc[STRIDE];
    #pragma unroll
    for (int t = 0; t < STRIDE; ++t) acc[t] = 0.0f;

    int sb = part;
    if constexpr (STRIDE <= 8) {
        const int step2 = wpr * 2;
        for (; sb + wpr < num_sb; sb += step2) {
            const int sb0 = sb;
            const int sb1 = sb + wpr;
            const u8 *p0 = row_ptr + (u64)sb0 * 210;
            const u8 *p1 = row_ptr + (u64)sb1 * 210;
            const bool un0 = ((((u64)p0) & 2ull) != 0ull);
            const bool un1 = ((((u64)p1) & 2ull) != 0ull);

            unsigned int a0, a1, b0_w, b1_w;
            q6k_load_sb_coalesced(p0, lane, a0, a1);
            q6k_load_sb_coalesced(p1, lane, b0_w, b1_w);

            int wA0, wB0;
            float scA0, scB0;
            q6k_unpack_sb(a0, a1, un0, lane, wA0, wB0, scA0, scB0);
            const int bA0 = sb0 * 8 + h * 4 + q_odd;
            q6k_dp4a_accum_sb<STRIDE>(x_qs4, x_d, bA0, bA0 + 2, pair8, wA0, wB0, scA0, scB0, acc);

            int wA1, wB1;
            float scA1, scB1;
            q6k_unpack_sb(b0_w, b1_w, un1, lane, wA1, wB1, scA1, scB1);
            const int bA1 = sb1 * 8 + h * 4 + q_odd;
            q6k_dp4a_accum_sb<STRIDE>(x_qs4, x_d, bA1, bA1 + 2, pair8, wA1, wB1, scA1, scB1, acc);
        }
        if (sb < num_sb) {
            const u8 *p = row_ptr + (u64)sb * 210;
            const bool un = ((((u64)p) & 2ull) != 0ull);
            unsigned int a0, a1;
            q6k_load_sb_coalesced(p, lane, a0, a1);
            int wA, wB;
            float scA, scB;
            q6k_unpack_sb(a0, a1, un, lane, wA, wB, scA, scB);
            const int bA = sb * 8 + h * 4 + q_odd;
            q6k_dp4a_accum_sb<STRIDE>(x_qs4, x_d, bA, bA + 2, pair8, wA, wB, scA, scB, acc);
        }
    } else {
        for (; sb < num_sb; sb += wpr) {
            const u8 *p = row_ptr + (u64)sb * 210;
            const bool un = ((((u64)p) & 2ull) != 0ull);
            unsigned int a0, a1;
            q6k_load_sb_coalesced(p, lane, a0, a1);
            int wA, wB;
            float scA, scB;
            q6k_unpack_sb(a0, a1, un, lane, wA, wB, scA, scB);
            const int bA = sb * 8 + h * 4 + q_odd;
            q6k_dp4a_accum_sb<STRIDE>(x_qs4, x_d, bA, bA + 2, pair8, wA, wB, scA, scB, acc);
        }
    }

    #pragma unroll
    for (int t = 0; t < STRIDE; ++t) {
        if (t < tokens) acc[t] = q6s_warp_sum(acc[t]);
    }

    if (wpr == 1) {
        if (lane == 0 && row < rows) {
            #pragma unroll
            for (int t = 0; t < STRIDE; ++t) {
                if (t < tokens) y[(u64)t * rows + row] = acc[t];
            }
        }
        return;
    }

    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < STRIDE; ++t) {
            if (t < tokens) smem[warp][t] = acc[t];
        }
    }
    __syncthreads();
    if (part == 0 && row < rows && lane < tokens) {
        float sum = smem[warp][lane];
        for (int p = 1; p < wpr; ++p) sum += smem[warp + p][lane];
        y[(u64)lane * rows + row] = sum;
    }
}

#define DEFINE_Q6K_DP4A_MULTI(NAME, STRIDE, MIN_BLOCKS) \
extern "C" __global__ void __launch_bounds__(256, MIN_BLOCKS) \
NAME(const u8 *w0, const u8 *w1, const u8 *w2, \
     float *y0, float *y1, float *y2, \
     int rows0, int rows1, int rows2, \
     int rb0, int rb1, \
     const int *x_qs4, const float *x_d, \
     int width, int tokens, int wpr) { \
    q6k_dp4a_multi_impl<STRIDE>(w0, w1, w2, y0, y1, y2, rows0, rows1, rows2, rb0, rb1, x_qs4, x_d, width, tokens, wpr); \
}

DEFINE_Q6K_DP4A_MULTI(q6k_dp4a_multi1, 1, 6)
DEFINE_Q6K_DP4A_MULTI(q6k_dp4a_multi2, 2, 6)
DEFINE_Q6K_DP4A_MULTI(q6k_dp4a_multi4, 4, 5)
DEFINE_Q6K_DP4A_MULTI(q6k_dp4a_multi8, 8, 4)
DEFINE_Q6K_DP4A_MULTI(q6k_dp4a_multi16, 16, 3)
"#;

/// Device state of one multi-slot pass.
pub(super) struct SlotBatch {
    /// Captured CUDA Graphs keyed by `(rows, prefix_len, prefix_chunks, chunks)` — first so
    /// graphs drop before the slices whose device addresses they capture.
    graphs: HashMap<SlotGraphKey, CudaGraph>,
    #[cfg(feature = "qtip-research")]
    plt1_rt: Option<Plt1SlotRuntime>,
    q6k_kernels: Option<Q6kSlotKernels>,
    /// Position of each row's token.
    pub positions: CudaSlice<i32>,
    /// Per layer, per row: the base address of the row's slot cache.
    pub keys: CudaSlice<u64>,
    pub values: CudaSlice<u64>,
    /// attention_decode_mma partials: rows x heads x chunks x (dim + 2); with a
    /// shared prefix, rows x heads x (prefix_chunks + chunks) x (dim + 2).
    pub partials: CudaSlice<f32>,
    pub chunks: i32,
    /// Leading positions whose K/V every row's slot holds byte for byte (0: none).
    /// Row 0's cache serves them for all rows; `chunks` then covers the rest.
    pub prefix_len: i32,
    pub prefix_chunks: i32,
    /// Cached `(slot, layer0_key_ptr)` from the last pass to elide redundant HtoD uploads.
    last_slots: Vec<(usize, u64)>,
    /// Per-slot live prompt tokens currently in VRAM for the active request ONLY
    /// (wiped on every `restore_slot_prompt` / `abandon_slot` so zero cross-request
    /// caching occurs when `--no-prefix-cache` is set).
    live_prompts: Vec<Vec<i32>>,
}

impl SlotBatch {
    pub(super) fn clear_graphs(&mut self) {
        self.graphs.clear();
        self.last_slots.clear();
    }

    pub(super) fn has_q6k_kernels(&self) -> bool {
        self.q6k_kernels.is_some()
    }
}

impl CudaBackend {
    pub(super) fn ensure_slot_batch_init(&mut self) -> Result<()> {
        if self.slot_batch.is_some() {
            return Ok(());
        }
        let layers = self.keys.len();
        let slots = self.parked.len();
        let partials = {
            let s = &self.weights.spec;
            MAX_ROWS * s.heads * MAX_CHUNKS * (s.dim + 2)
        };
        #[cfg(feature = "qtip-research")]
        let plt1_rt = self.compile_plt1_slot_runtime()?;
        let q6k_kernels = self.compile_q6k_slot_kernels()?;
        self.slot_batch = Some(SlotBatch {
            graphs: HashMap::new(),
            #[cfg(feature = "qtip-research")]
            plt1_rt,
            q6k_kernels,
            positions: self.stream.alloc_zeros(MAX_ROWS).map_err(failure)?,
            keys: self.stream.alloc_zeros(layers * MAX_ROWS).map_err(failure)?,
            values: self.stream.alloc_zeros(layers * MAX_ROWS).map_err(failure)?,
            partials: self.stream.alloc_zeros(partials).map_err(failure)?,
            chunks: 1,
            prefix_len: 0,
            prefix_chunks: 0,
            last_slots: Vec::new(),
            live_prompts: vec![Vec::new(); slots],
        });
        Ok(())
    }

    pub(super) fn clear_slot_live_prompt(&mut self, slot: usize) {
        if let Some(sb) = &mut self.slot_batch
            && let Some(lp) = sb.live_prompts.get_mut(slot)
        {
            lp.clear();
        }
    }

    pub(super) fn record_slot_live_prompt(&mut self, slot: usize, tokens: &[i32], position: usize) {
        if self.ensure_slot_batch_init().is_err() {
            return;
        }
        if let Some(sb) = &mut self.slot_batch
            && let Some(lp) = sb.live_prompts.get_mut(slot)
        {
            if position < lp.len() {
                lp.truncate(position);
            }
            if position == lp.len() {
                lp.extend_from_slice(tokens);
            }
        }
    }

    /// Pure `&self` check for whether slot prompt evaluation is chunk-invariant
    /// (either PLT1 IMMA or all-Q6_K `q6k_prefill_mma64` slot prefill).
    pub(super) fn exact_slot_prefix(&self) -> bool {
        self.prompt_chunk_invariant() || self.is_all_q6k_slot_prefill()
    }

    fn is_all_q6k_slot_prefill(&self) -> bool {
        #[cfg(feature = "qtip-research")]
        if self.plt1_hyb.is_some() || self.qtip.is_some() {
            return false;
        }
        let s = &self.weights.spec;
        let has_prefill_gemm = self.functions.contains_key("gemm_f16")
            || self.functions.contains_key("mmq_c1_pipe32");
        if self.slot_prefill_capacity() == 0
            || !has_prefill_gemm
            || self.compute_cap.0 < 8
            || s.info.architecture == "olmo2"
            || s.residual_scale != 1.0
            || s.parallel_residual
            || std::env::var_os("PALITO_NO_Q6K_MMA").is_some()
            || std::env::var_os("PALITO_NO_EXACT_PREFIX").is_some()
        {
            return false;
        }
        self.weights.layers.iter().all(|l| {
            l.affine.is_none()
                && l.post_norms.is_none()
                && l.qkv_bias.is_none()
                && l.q_norm.is_some()
                && l.k_norm.is_some()
                && l.gate.as_ref().is_some_and(|g| {
                    [&l.q, &l.k, &l.v, &l.output, g, &l.up, &l.down]
                        .into_iter()
                        .all(|t| t.kind == 14 && t.width % 256 == 0 && t.rows % 16 == 0)
                })
        })
    }

    fn q6k_prefill_mmq_available(&self) -> bool {
        self.work.residual_mma3.is_some()
            && std::env::var_os("PALITO_NO_Q6K_PREFILL_MMQ").is_none()
            && [
                "quantize32_q8",
                "swiglu_quantize32_q8",
                "mmq_c1_pipe32",
                "mmq_c1_pipe32_splitk",
                "mmq_c1_pipe64",
                "mmq_c1_pipe128",
                "mmq_splitk_reduce",
            ]
            .iter()
            .all(|name| self.functions.contains_key(*name))
    }

    /// Whether all layer projections are `Q6_K` and `q6k_slot_prefill_forward` can run `prefill_slot_chunks`.
    pub(super) fn q6k_slot_prefill_supported(&mut self) -> bool {
        if !self.is_all_q6k_slot_prefill() {
            return false;
        }
        if self.ensure_slot_batch_init().is_err() {
            return false;
        }
        self.slot_batch
            .as_ref()
            .is_some_and(|sb| sb.q6k_kernels.is_some())
    }

    /// Runs `prefill_slot_chunks` forward pass on Q6_K (`q6k_dp4a_multi` for `n <= 16`,
    /// `mmq_c1_pipe{32,64,128}` INT8 Tensor Cores for `n > 16`, zero FP16 dequantization).
    pub(super) fn q6k_slot_prefill_forward(&mut self, tokens: &[i32]) -> Result<()> {
        let slot_prefill = self
            .slot_prefill
            .take()
            .ok_or_else(|| failure("slot prompt batch state missing"))?;
        let mut batch = self
            .slot_batch
            .take()
            .ok_or_else(|| failure("slot batch state missing"))?;
        let res = self.q6k_slot_prefill_forward_inner(tokens, &slot_prefill, &mut batch);
        self.slot_batch = Some(batch);
        drop(slot_prefill);
        res
    }

    fn q6k_slot_prefill_forward_inner(
        &mut self,
        tokens: &[i32],
        p: &super::slot_prefill::SlotPrefill,
        batch: &mut SlotBatch,
    ) -> Result<()> {
        let q6k = batch
            .q6k_kernels
            .as_mut()
            .ok_or_else(|| failure("Q6_K slot kernels missing"))?;
        let n = tokens.len();
        let n_i32 = n as i32;
        let (width_u, w, heads, kv_heads, used, hidden_u, hidden_i32, embedding_scale, rope_base, neox, epsilon) = {
            let s = &self.weights.spec;
            (
                s.width,
                s.width as i32,
                s.heads as i32,
                s.kv_heads as i32,
                s.used as i32,
                s.hidden,
                s.hidden as i32,
                s.embedding_scale,
                s.rope_base,
                i32::from(s.neox),
                s.epsilon,
            )
        };
        let activated = hidden_i32 * used * n_i32;
        let use_dp4a_small = n <= 24
            && width_u % 256 == 0
            && hidden_u % 128 == 0
            && std::env::var_os("PALITO_NO_Q6K_DP4A_SLOT").is_none();
        let use_mmq = !use_dp4a_small && n <= 96 && self.q6k_prefill_mmq_available();
        let gemm_fn = if !use_dp4a_small && !use_mmq {
            Some(self.functions["gemm_f16"].clone())
        } else {
            None
        };
        let total_width = w * n_i32;
        let vector = |size: i32| ((size as u32).div_ceil(256), 1, 1);
        {
            let ids = self
                .work
                .tokens
                .as_mut()
                .ok_or_else(|| failure("batched prefill token workspace missing"))?;
            self.stream
                .memcpy_htod(tokens, &mut ids.slice_mut(..n))
                .map_err(failure)?;
        }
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
        let segments = p.count;
        for index in 0..n_layers {
            if use_dp4a_small {
                let l = &self.weights.layers[index];
                let x_base = self.work.x.device_ptr(&self.stream).0;
                let q_base = self.work.q.device_ptr(&self.stream).0;
                let k_base = self.work.k.device_ptr(&self.stream).0;
                let v_base = self.work.v.device_ptr(&self.stream).0;
                for off in (0..n).step_by(8) {
                    let cnt = (n - off).min(8) as i32;
                    let x_ptr = x_base + (off * width_u * 4) as u64;
                    let q_ptr = q_base + (off * l.q.rows as usize * 4) as u64;
                    let k_ptr = k_base + (off * l.k.rows as usize * 4) as u64;
                    let v_ptr = v_base + (off * l.v.rows as usize * 4) as u64;
                    Self::launch_q6k_rmsnorm_q8_ptr(
                        &self.stream,
                        q6k,
                        x_ptr,
                        l.norm.as_ref(),
                        w,
                        epsilon,
                        cnt,
                        &mut self.work.status,
                    )?;
                    Self::launch_q6k_dp4a_multi_ptr(
                        &self.stream,
                        q6k,
                        (&l.q, q_ptr),
                        Some((&l.k, k_ptr)),
                        Some((&l.v, v_ptr)),
                        cnt,
                    )?;
                }
            } else {
                {
                    let l = &self.weights.layers[index];
                    transformer_norm!(
                        self,
                        &self.work.x,
                        l.norm.as_ref(),
                        None::<&DeviceTensor>,
                        n_i32,
                        w,
                        epsilon
                    );
                }
                if use_mmq {
                    self.quantize_slot_q8_from_normalized(n_i32 * w)?;
                    self.launch_q6k_prefill_mmq(index, SlotProj::Q, n_i32, &mut q6k.partials)?;
                    self.launch_q6k_prefill_mmq(index, SlotProj::K, n_i32, &mut q6k.partials)?;
                    self.launch_q6k_prefill_mmq(index, SlotProj::V, n_i32, &mut q6k.partials)?;
                } else if n <= 48 {
                    let l = &self.weights.layers[index];
                    Self::launch_q6k_prefill_small24(
                        &self.stream,
                        &q6k.prefill_small64,
                        (&l.q, &mut self.work.q),
                        Some((&l.k, &mut self.work.k)),
                        Some((&l.v, &mut self.work.v)),
                        &self.work.normalized,
                        None,
                        n_i32,
                    )?;
                } else {
                    let f16_scratch = q6k
                        .f16_scratch
                        .as_ref()
                        .ok_or_else(|| failure("Q6_K f16 scratch missing"))?;
                    let gemm_fn = gemm_fn.as_ref().unwrap();
                    let l = &self.weights.layers[index];
                    Self::launch_q6k_dequant_gemm_f16(
                        &self.stream,
                        &q6k.dequant_f16,
                        gemm_fn,
                        f16_scratch,
                        &l.q,
                        &self.work.normalized,
                        &mut self.work.q,
                        n_i32,
                    )?;
                    Self::launch_q6k_dequant_gemm_f16(
                        &self.stream,
                        &q6k.dequant_f16,
                        gemm_fn,
                        f16_scratch,
                        &l.k,
                        &self.work.normalized,
                        &mut self.work.k,
                        n_i32,
                    )?;
                    Self::launch_q6k_dequant_gemm_f16(
                        &self.stream,
                        &q6k.dequant_f16,
                        gemm_fn,
                        f16_scratch,
                        &l.v,
                        &self.work.normalized,
                        &mut self.work.v,
                        n_i32,
                    )?;
                }
            }
            {
                let l = &self.weights.layers[index];
                let qn = l.q_norm.as_ref().unwrap();
                let kn = l.k_norm.as_ref().unwrap();
                let row_keys = p.row_keys.slice(index * n..(index + 1) * n);
                let row_values = p.row_values.slice(index * n..(index + 1) * n);
                launch!(
                    self,
                    "qkv_rope_cache_slots",
                    ((heads + kv_heads) as u32, n as u32, 1),
                    &mut self.work.q,
                    &qn.bytes,
                    &heads,
                    &mut self.work.k,
                    &kn.bytes,
                    &self.work.v,
                    &row_keys,
                    &row_values,
                    &kv_heads,
                    &epsilon,
                    &p.positions,
                    &rope_base,
                    &neox
                );
            }
            {
                let seg_keys = p.segment_keys.slice(index * segments..(index + 1) * segments);
                let seg_values = p.segment_values.slice(index * segments..(index + 1) * segments);
                launch!(
                    self,
                    "attention_prefill_slots",
                    (kv_heads as u32, p.tiles, segments as u32); 128,
                    &self.work.q,
                    &seg_keys,
                    &seg_values,
                    &mut self.work.attended,
                    &heads,
                    &kv_heads,
                    &p.segments
                );
            }
            if use_dp4a_small {
                let l = &self.weights.layers[index];
                let gate = l.gate.as_ref().unwrap();
                let o_w = l.output.width as usize;
                let x_base = self.work.x.device_ptr(&self.stream).0;
                let att_base = self.work.attended.device_ptr(&self.stream).0;
                let proj_base = self.work.projected.device_ptr(&self.stream).0;
                let gate_base = self.work.gate.device_ptr(&self.stream).0;
                let up_base = self.work.up.device_ptr(&self.stream).0;
                let down_base = self.work.down.device_ptr(&self.stream).0;
                for off in (0..n).step_by(8) {
                    let cnt = (n - off).min(8) as i32;
                    let x_ptr = x_base + (off * width_u * 4) as u64;
                    let att_ptr = att_base + (off * o_w * 4) as u64;
                    let down_ptr = down_base + (off * width_u * 4) as u64;
                    Self::launch_q6k_rmsnorm_q8_ptr(
                        &self.stream,
                        q6k,
                        att_ptr,
                        None,
                        l.output.width,
                        -1.0,
                        cnt,
                        &mut self.work.status,
                    )?;
                    Self::launch_q6k_dp4a_multi_ptr(
                        &self.stream,
                        q6k,
                        (&l.output, proj_base),
                        None,
                        None,
                        cnt,
                    )?;
                    Self::launch_q6k_res_rmsnorm_q8_ptr(
                        &self.stream,
                        q6k,
                        x_ptr,
                        proj_base,
                        l.ffn_norm.as_ref(),
                        w,
                        epsilon,
                        cnt,
                        &mut self.work.status,
                    )?;
                    Self::launch_q6k_dp4a_multi_ptr(
                        &self.stream,
                        q6k,
                        (gate, gate_base),
                        Some((&l.up, up_base)),
                        None,
                        cnt,
                    )?;
                    Self::launch_q6k_swiglu_q8(
                        &self.stream,
                        q6k,
                        &self.work.gate,
                        &self.work.up,
                        hidden_i32,
                        cnt,
                        &mut self.work.status,
                    )?;
                    Self::launch_q6k_dp4a_multi_ptr(
                        &self.stream,
                        q6k,
                        (&l.down, down_ptr),
                        None,
                        None,
                        cnt,
                    )?;
                }
                launch!(
                    self,
                    "residual",
                    vector(total_width),
                    &mut self.work.x,
                    &self.work.down,
                    &total_width
                );
                continue;
            }
            if use_mmq {
                let o_count = n_i32 * self.weights.layers[index].output.width;
                {
                    let work = self
                        .work
                        .residual_mma3
                        .as_mut()
                        .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                    work.format = ResidualFormat::Single;
                    launch!(
                        self,
                        "quantize32_q8",
                        ((o_count as u32).div_ceil(256), 1, 1),
                        &self.work.attended,
                        &mut work.values,
                        &mut work.scales,
                        &mut work.sums,
                        &o_count,
                        &mut self.work.status
                    );
                }
                self.launch_q6k_prefill_mmq(index, SlotProj::Output, n_i32, &mut q6k.partials)?;
            } else if n <= 48 {
                let l = &self.weights.layers[index];
                Self::launch_q6k_prefill_small24(
                    &self.stream,
                    &q6k.prefill_small64,
                    (&l.output, &mut self.work.projected),
                    None,
                    None,
                    &self.work.attended,
                    None,
                    n_i32,
                )?;
            } else {
                let f16_scratch = q6k
                    .f16_scratch
                    .as_ref()
                    .ok_or_else(|| failure("Q6_K f16 scratch missing"))?;
                let gemm_fn = gemm_fn.as_ref().unwrap();
                let l = &self.weights.layers[index];
                Self::launch_q6k_dequant_gemm_f16(
                    &self.stream,
                    &q6k.dequant_f16,
                    gemm_fn,
                    f16_scratch,
                    &l.output,
                    &self.work.attended,
                    &mut self.work.projected,
                    n_i32,
                )?;
            }
            launch!(
                self,
                "residual",
                vector(total_width),
                &mut self.work.x,
                &self.work.projected,
                &total_width
            );
            {
                let l = &self.weights.layers[index];
                transformer_norm!(
                    self,
                    &self.work.x,
                    l.ffn_norm.as_ref(),
                    None::<&DeviceTensor>,
                    n_i32,
                    w,
                    epsilon
                );
            }
            if use_mmq {
                self.quantize_slot_q8_from_normalized(n_i32 * w)?;
                self.launch_q6k_prefill_mmq(index, SlotProj::Gate, n_i32, &mut q6k.partials)?;
                self.launch_q6k_prefill_mmq(index, SlotProj::Up, n_i32, &mut q6k.partials)?;
                {
                    let work = self
                        .work
                        .residual_mma3
                        .as_mut()
                        .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                    work.format = ResidualFormat::Single;
                    launch!(
                        self,
                        "swiglu_quantize32_q8",
                        ((activated as u32).div_ceil(256), 1, 1),
                        &self.work.gate,
                        &self.work.up,
                        &mut work.values,
                        &mut work.scales,
                        &mut work.sums,
                        &activated,
                        &mut self.work.status
                    );
                }
                self.launch_q6k_prefill_mmq(index, SlotProj::Down, n_i32, &mut q6k.partials)?;
            } else if n <= 48 {
                let l = &self.weights.layers[index];
                let gate = l.gate.as_ref().unwrap();
                Self::launch_q6k_prefill_small24(
                    &self.stream,
                    &q6k.prefill_small64,
                    (gate, &mut self.work.gate),
                    Some((&l.up, &mut self.work.up)),
                    None,
                    &self.work.normalized,
                    None,
                    n_i32,
                )?;
                Self::launch_q6k_prefill_small24(
                    &self.stream,
                    &q6k.prefill_small64,
                    (&l.down, &mut self.work.down),
                    None,
                    None,
                    &self.work.gate,
                    Some(&self.work.up),
                    n_i32,
                )?;
            } else {
                let f16_scratch = q6k
                    .f16_scratch
                    .as_ref()
                    .ok_or_else(|| failure("Q6_K f16 scratch missing"))?;
                let gemm_fn = gemm_fn.as_ref().unwrap();
                {
                    let l = &self.weights.layers[index];
                    let gate = l.gate.as_ref().unwrap();
                    Self::launch_q6k_dequant_gemm_f16(
                        &self.stream,
                        &q6k.dequant_f16,
                        gemm_fn,
                        f16_scratch,
                        gate,
                        &self.work.normalized,
                        &mut self.work.gate,
                        n_i32,
                    )?;
                    Self::launch_q6k_dequant_gemm_f16(
                        &self.stream,
                        &q6k.dequant_f16,
                        gemm_fn,
                        f16_scratch,
                        &l.up,
                        &self.work.normalized,
                        &mut self.work.up,
                        n_i32,
                    )?;
                }
                launch!(
                    self,
                    "swiglu",
                    vector(activated),
                    &mut self.work.gate,
                    &self.work.up,
                    &activated
                );
                {
                    let l = &self.weights.layers[index];
                    Self::launch_q6k_dequant_gemm_f16(
                        &self.stream,
                        &q6k.dequant_f16,
                        gemm_fn,
                        f16_scratch,
                        &l.down,
                        &self.work.gate,
                        &mut self.work.down,
                        n_i32,
                    )?;
                }
            }
            launch!(
                self,
                "combine_batch",
                ((w as u32).div_ceil(256), n as u32, 1),
                &mut self.work.x,
                &self.work.down,
                &self.work.probabilities,
                &w,
                &used
            );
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

    /// Most rows `decode_slots` takes in one pass; 0 when this backend cannot batch.
    pub(super) fn slot_batch_capacity(&self) -> usize {
        let s = &self.weights.spec;
        let supported = self.parked.len() > 1
            && self.matmul == CudaMatmul::Int8Fast
            && self.kv_format == kv::KvFormat::F16
            && s.dim == 128
            && s.rotary_dim == s.dim
            && s.experts == 0
            && s.kv_heads > 0
            && s.heads % s.kv_heads == 0
            && (1..=8).contains(&(s.heads / s.kv_heads))
            && s.attention_scale.is_none()
            && self.weights.embedding_norm.is_none()
            && self.weights.position_embedding.is_none()
            && self.weights.gemma.is_none()
            && self.eagle3.is_none()
            && self.sparse_kv_tokens.is_none()
            && self.diagnostic.is_none()
            && ["cache_kv_slots", "attention_decode_mma_slots", "attention_combine_rows_slots"]
                .iter()
                .all(|name| self.functions.contains_key(name))
            && std::env::var_os("PALITO_NO_SLOT_BATCH").is_none();
        if supported { MAX_ROWS.min(self.parked.len()) } else { 0 }
    }

    /// Whether `decode_slots` can run the streamlined graphed forward pass (`slot_batch_forward_device`).
    fn slot_batch_fast_supported(&self) -> bool {
        let s = &self.weights.spec;
        if s.info.architecture == "olmo2"
            || s.residual_scale != 1.0
            || s.parallel_residual
            || self.work.tokens.is_none()
        {
            return false;
        }
        let clean_layers = self.weights.layers.iter().all(|l| {
            l.affine.is_none()
                && l.post_norms.is_none()
                && l.qkv_bias.is_none()
                && l.gate.is_some()
        });
        if !clean_layers {
            return false;
        }
        #[cfg(feature = "qtip-research")]
        if let Some(plt1) = &self.plt1_hyb {
            return plt1.layers.iter().all(|pl| !pl.moe_ffn);
        }
        #[cfg(feature = "qtip-research")]
        if self.qtip.is_some() {
            return false;
        }
        self.compute_cap.0 >= 8
            && self.weights.layers.iter().all(|l| {
                let gate = l.gate.as_ref().unwrap();
                [&l.q, &l.k, &l.v, &l.output, gate, &l.up, &l.down]
                    .into_iter()
                    .all(|t| matches!(t.kind, 12 | 14) && t.width % 256 == 0)
            })
    }

    /// Pure `&self` check for whether all layer + output projections are `Q6_K` and eligible
    /// for the fused `Q6_K x Q8_1` (`dp4a`) graphed slot decode engine (`1 <= n <= 16`).
    fn is_all_q6k_dp4a_candidate(&self) -> bool {
        #[cfg(feature = "qtip-research")]
        if self.plt1_hyb.is_some() || self.qtip.is_some() {
            return false;
        }
        if self.compute_cap.0 < 8
            || std::env::var_os("PALITO_NO_Q6K_DP4A_SLOT").is_some()
            || !self.slot_batch_fast_supported()
        {
            return false;
        }
        let s = &self.weights.spec;
        if s.width % 256 != 0
            || s.hidden % 128 != 0
            || s.dim != 128
            || s.used != 1
            || self.weights.output_norm_bias.is_some()
            || self.weights.rope_factors.is_some()
            || !self.functions.contains_key("qkv_rope_cache_slots")
        {
            return false;
        }
        let out = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.embedding);
        if out.kind != 14 || out.width % 256 != 0 {
            return false;
        }
        self.weights.layers.iter().all(|l| {
            l.q_norm.is_some()
                && l.k_norm.is_some()
                && l.gate.as_ref().is_some_and(|g| {
                    [&l.q, &l.k, &l.v, &l.output, g, &l.up, &l.down]
                        .into_iter()
                        .all(|t| t.kind == 14 && t.width % 256 == 0)
                })
        })
    }

    fn slot_batch_q6k_dp4a_eligible_with(&self, batch: &SlotBatch, n: usize) -> bool {
        (1..=8).contains(&n)
            && self.is_all_q6k_dp4a_candidate()
            && batch.q6k_kernels.as_ref().is_some_and(|q| q.all_q6k)
    }

    fn slot_batch_q6k_dp4a_eligible(&self, n: usize) -> bool {
        self.slot_batch
            .as_ref()
            .is_some_and(|b| self.slot_batch_q6k_dp4a_eligible_with(b, n))
    }

    /// Leading positions whose K/V every slot in `rows` holds byte for byte, when
    /// long enough to attend once for all rows; else 0.
    fn shared_slot_prefix(&self, rows: &[SlotToken]) -> usize {
        if rows.len() < 2 {
            return 0;
        }
        let cascade = [
            "attention_slots_prefix",
            "attention_slots_suffix",
            "attention_combine_rows_slots_cascade",
        ]
        .iter()
        .all(|name| self.functions.contains_key(name))
            && std::env::var_os("PALITO_NO_SLOT_CASCADE").is_none();
        if !cascade {
            return 0;
        }
        let exact = self.exact_slot_prefix();
        if self.prefix.is_none() {
            // When cross-request prefix caching is disabled (`--no-prefix-cache`), live
            // slots in the same wave still hold byte-identical prompt K/V on chunk-invariant
            // backends; cascade attends that live prompt once without cross-request caching.
            if !exact {
                return 0;
            }
            let Some(sb) = &self.slot_batch else {
                return 0;
            };
            let Some(first) = sb.live_prompts.get(rows[0].slot) else {
                return 0;
            };
            let mut shared = rows
                .iter()
                .map(|r| r.position as usize)
                .min()
                .unwrap_or(0)
                .min(first.len());
            for row in &rows[1..] {
                let Some(other) = sb.live_prompts.get(row.slot) else {
                    return 0;
                };
                let common = first[..shared]
                    .iter()
                    .zip(other)
                    .take_while(|(a, b)| a == b)
                    .count();
                shared = shared.min(common);
            }
            return if shared >= MIN_SHARED_PREFIX { shared } else { 0 };
        }

        let cache = |slot: usize| {
            if slot == self.active_slot {
                self.prefix.as_ref()
            } else {
                self.parked
                    .get(slot)
                    .and_then(Option::as_ref)
                    .and_then(|parked| parked.prefix.as_ref())
            }
        };
        let Some(first) = cache(rows[0].slot) else {
            return 0;
        };
        let mut shared = rows.iter().map(|row| row.position as usize).min().unwrap_or(0);
        for row in &rows[1..] {
            let Some(other) = cache(row.slot) else {
                return 0;
            };
            shared = shared.min(first.shared_with(other, exact));
        }
        if shared >= MIN_SHARED_PREFIX { shared } else { 0 }
    }

    /// Evaluates each row's token on its slot and returns each slot's greedy next
    /// token. Every slot must be ready to evaluate at `position` (its live context).
    /// For `rows.len() == 1`, runs only on all-Q6_K graphed decode (`q6k_dp4a_multi1`);
    /// other backends (such as PLT1, which uses its pipelined solo decode graph) return
    /// an empty Vec to signal the scheduler to fall through to `turn()`.
    pub(super) fn decode_slots(&mut self, rows: &[SlotToken]) -> Result<Vec<i32>> {
        let n = rows.len();
        if n == 1 {
            if self.slot_batch_capacity() < 2
                || !self.is_all_q6k_dp4a_candidate()
                || std::env::var_os("PALITO_NO_SLOT_GRAPH").is_some()
            {
                return Ok(Vec::new());
            }
        } else if n < 2 || n > self.slot_batch_capacity() {
            return Err(invalid("slot batch size out of range"));
        }
        let context = self.weights.spec.info.context_tokens as usize;
        let vocabulary = self.weights.spec.info.vocab_tokens;
        for (i, row) in rows.iter().enumerate() {
            if rows[..i].iter().any(|other| other.slot == row.slot) {
                return Err(invalid("slot batch repeats a slot"));
            }
            let state = self.slot_state(row.slot)?;
            if state.failed
                || state.position != row.position as usize
                || row.position as usize + 1 > context
                || row.token < 0
                || row.token as u32 >= vocabulary
            {
                return Err(invalid("slot batch row does not continue its slot"));
            }
        }
        let fast = self.slot_batch_fast_supported();
        self.prepare_slot_batch(rows, fast)?;
        for row in rows {
            self.mark_slot_evaluating(row.slot, row.position as usize)?;
        }
        let tokens: Vec<i32> = rows.iter().map(|row| row.token).collect();
        self.ensure_slot_batch_outputs()?;

        if fast {
            {
                let ids = self
                    .work
                    .tokens
                    .as_mut()
                    .ok_or_else(|| failure("batched prefill token workspace missing"))?;
                self.stream
                    .memcpy_htod(&tokens, &mut ids.slice_mut(..n))
                    .map_err(failure)?;
            }
            let key = {
                let b = self.slot_batch.as_ref().unwrap();
                SlotGraphKey {
                    rows: n,
                    prefix_len: b.prefix_len,
                    prefix_chunks: b.prefix_chunks,
                    chunks: b.chunks,
                }
            };
            let use_graph = std::env::var_os("PALITO_NO_SLOT_GRAPH").is_none();
            if use_graph {
                let has_graph = self.slot_batch.as_ref().unwrap().graphs.contains_key(&key);
                if !has_graph {
                    if self.slot_batch.as_ref().unwrap().graphs.len() >= 16 {
                        self.slot_batch.as_mut().unwrap().graphs.clear();
                    }
                    self.stream.synchronize().map_err(failure)?;
                    self.stream
                        .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                        .map_err(failure)?;
                    let submitted = self
                        .slot_batch_forward_device(n)
                        .and_then(|()| self.slot_batch_tail(n));
                    let captured = self.stream.end_capture(
                        sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
                    );
                    submitted?;
                    let graph = captured
                        .map_err(failure)?
                        .ok_or_else(|| failure("slot batch graph capture was empty"))?;
                    self.slot_batch.as_mut().unwrap().graphs.insert(key, graph);
                }
                self.slot_batch.as_ref().unwrap().graphs[&key]
                    .launch()
                    .map_err(failure)?;
            } else {
                self.slot_batch_forward_device(n)?;
                self.slot_batch_tail(n)?;
            }
        } else {
            self.stream.synchronize().map_err(failure)?;
            self.batched_prefill_inner(&tokens, 0, false, None, false, true)?;
            self.verify_chain_tail(n)?;
        }

        let mut next = vec![0i32; n];
        let mut status = [0i32];
        let batch_tokens = self.work.batch_tokens.as_ref().unwrap();
        self.stream
            .memcpy_dtoh(&batch_tokens.slice(..n), &mut next[..])
            .map_err(failure)?;
        self.stream
            .memcpy_dtoh(&self.work.status, &mut status[..])
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if status[0] != 0 || next.iter().any(|&t| t < 0 || t as u32 >= vocabulary) {
            self.stream
                .memset_zeros(&mut self.work.status)
                .map_err(failure)?;
            return Err(failure(
                "nonfinite router scores/logits or invalid device sample; request poisoned",
            ));
        }
        for row in rows {
            let state = self.slot_state_mut(row.slot)?;
            state.finish(1);
            // No host logits: the slot's next turn evaluates or batches again.
            state.valid = false;
        }
        Ok(next)
    }

    /// Streamlined graph-capturable multi-slot forward pass (`2 <= n <= 16`).
    fn slot_batch_forward_device(&mut self, n: usize) -> Result<()> {
        let batch = self
            .slot_batch
            .take()
            .ok_or_else(|| failure("slot batch state missing"))?;
        let res = self.slot_batch_forward_inner(n, &batch);
        self.slot_batch = Some(batch);
        res
    }

    fn slot_batch_forward_inner(&mut self, n: usize, batch: &SlotBatch) -> Result<()> {
        #[cfg(feature = "qtip-research")]
        if let Some(prt) = &batch.plt1_rt
            && std::env::var_os("PALITO_NO_FUSED_SLOT_PLT1").is_none()
        {
            return self.slot_batch_forward_plt1_prepacked(n, batch, prt);
        }
        if self.slot_batch_q6k_dp4a_eligible_with(batch, n) {
            let q6k = batch
                .q6k_kernels
                .as_ref()
                .expect("checked slot_batch_q6k_dp4a_eligible_with");
            return self.slot_batch_forward_q6k_dp4a(n, batch, q6k);
        }

        let (
            width_u,
            w,
            qw,
            kw,
            dim,
            heads,
            kv_heads,
            neox,
            used,
            activated,
            embedding_scale,
            rope_base,
            rope_attn_factor,
            epsilon,
        ) = {
            let s = &self.weights.spec;
            let n_i32 = n as i32;
            (
                s.width,
                s.width as i32,
                (s.heads * s.dim) as i32,
                (s.kv_heads * s.dim) as i32,
                s.dim as i32,
                s.heads as i32,
                s.kv_heads as i32,
                i32::from(s.neox),
                s.used as i32,
                s.hidden as i32 * s.used as i32 * n_i32,
                s.embedding_scale,
                s.rope_base,
                s.rope_attn_factor,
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
        #[cfg(feature = "qtip-research")]
        if let Some(plt1) = &self.plt1_hyb {
            plt1.r1_enter(&mut self.work.x, width_u, n)?;
        }

        let n_layers = self.weights.layers.len();
        let mut plt1_attn_normed = false;
        let unit_norm_threads = if width_u % 4 == 0 && width_u <= 4096 {
            ((width_u / 4).next_power_of_two().clamp(32, 1024)) as u32
        } else {
            256
        };
        #[cfg(feature = "qtip-research")]
        let plt1_fused_norm = self.plt1_hyb.as_ref().is_some_and(|p| p.folded_rmsnorm)
            && self.functions.contains_key("residual_unit_norm");
        #[cfg(not(feature = "qtip-research"))]
        let plt1_fused_norm = false;

        let has_fused_qkv_rope = self.weights.rope_factors.is_none()
            && self.functions.contains_key("qkv_rope_cache_slots");

        for index in 0..n_layers {
            if !std::mem::take(&mut plt1_attn_normed) {
                let l = &self.weights.layers[index];
                transformer_norm!(
                    self,
                    &self.work.x,
                    l.norm.as_ref(),
                    None::<&DeviceTensor>,
                    n_i32,
                    w,
                    epsilon
                );
            }

            // 1. Q, K, V projections
            #[cfg(feature = "qtip-research")]
            let ran_plt1_qkv = if let Some(plt1) = &self.plt1_hyb {
                let pl = &plt1.layers[index];
                plt1.run_multi(
                    &[
                        (&pl.q, &mut self.work.q),
                        (&pl.k, &mut self.work.k),
                        (&pl.v, &mut self.work.v),
                    ],
                    &self.work.normalized,
                    None,
                    n,
                    &[],
                    false,
                )?;
                true
            } else {
                false
            };
            #[cfg(not(feature = "qtip-research"))]
            let ran_plt1_qkv = false;

            if !ran_plt1_qkv {
                let l = &self.weights.layers[index];
                if let Some(q6k) = &batch.q6k_kernels
                    && l.q.kind == 14
                    && l.k.kind == 14
                    && l.v.kind == 14
                {
                    Self::launch_q6k_decode(
                        &self.stream,
                        q6k,
                        (&l.q, &mut self.work.q),
                        Some((&l.k, &mut self.work.k)),
                        Some((&l.v, &mut self.work.v)),
                        &self.work.normalized,
                        None,
                        n_i32,
                    )?;
                } else {
                    self.gguf_slot_projections_qkv(index, n_i32, batch.q6k_kernels.as_ref())?;
                }
            }

            // 2. Fused Q/K head norm + RoPE + per-slot KV cache write
            let l = &self.weights.layers[index];
            let key_table = batch.keys.slice(index * n..(index + 1) * n);
            let value_table = batch.values.slice(index * n..(index + 1) * n);
            if has_fused_qkv_rope && l.q_norm.is_some() && l.k_norm.is_some() {
                let qn = l.q_norm.as_ref().unwrap();
                let kn = l.k_norm.as_ref().unwrap();
                launch!(
                    self,
                    "qkv_rope_cache_slots",
                    ((heads + kv_heads) as u32, n as u32, 1),
                    &mut self.work.q,
                    &qn.bytes,
                    &heads,
                    &mut self.work.k,
                    &kn.bytes,
                    &self.work.v,
                    &key_table,
                    &value_table,
                    &kv_heads,
                    &epsilon,
                    &batch.positions,
                    &rope_base,
                    &neox
                );
            } else {
                for (norm, values, size) in [
                    (&l.q_norm, &mut self.work.q, qw),
                    (&l.k_norm, &mut self.work.k, kw),
                ] {
                    if let Some(norm) = norm {
                        launch!(
                            self,
                            "head_norm",
                            ((size / dim * n_i32) as u32, 1, 1),
                            &mut *values,
                            &norm.bytes,
                            &dim,
                            &epsilon
                        );
                    }
                    let grid = (((size / 2) as u32).div_ceil(256), n as u32, 1);
                    if let Some(factors) = &self.weights.rope_factors {
                        launch!(
                            self,
                            "rotary_factored_tree",
                            grid; 256,
                            values,
                            &size,
                            &dim,
                            &batch.positions,
                            &rope_base,
                            &neox,
                            &factors.bytes,
                            &rope_attn_factor
                        );
                    } else {
                        launch!(
                            self,
                            "rotary_tree",
                            grid,
                            values,
                            &size,
                            &dim,
                            &batch.positions,
                            &rope_base,
                            &neox
                        );
                    }
                }
                launch!(
                    self,
                    "cache_kv_slots",
                    ((kw as u32).div_ceil(256), n as u32, 1),
                    &self.work.k,
                    &self.work.v,
                    &key_table,
                    &value_table,
                    &kw,
                    &batch.positions
                );
            }

            // 3. Multi-slot attention (cascade when shared prefix >= 256, else per-slot MMA)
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

            // 4. Output projection
            #[cfg(feature = "qtip-research")]
            let ran_plt1_o = if let Some(plt1) = &self.plt1_hyb {
                let pl = &plt1.layers[index];
                plt1.run_multi(
                    &[(&pl.o, &mut self.work.projected)],
                    &self.work.attended,
                    None,
                    n,
                    &[],
                    false,
                )?;
                true
            } else {
                false
            };
            #[cfg(not(feature = "qtip-research"))]
            let ran_plt1_o = false;

            if !ran_plt1_o {
                let t = &self.weights.layers[index].output;
                if let Some(q6k) = &batch.q6k_kernels
                    && t.kind == 14
                {
                    Self::launch_q6k_decode(
                        &self.stream,
                        q6k,
                        (t, &mut self.work.projected),
                        None,
                        None,
                        &self.work.attended,
                        None,
                        n_i32,
                    )?;
                } else {
                    self.gguf_slot_mmq_single(index, SlotProj::Output, n_i32)?;
                }
            }

            // 5. Post-attention residual + FFN norm
            let l = &self.weights.layers[index];
            if plt1_fused_norm {
                launch!(
                    self,
                    "residual_unit_norm",
                    (n as u32, 1, 1); unit_norm_threads,
                    &mut self.work.x,
                    &self.work.projected,
                    &mut self.work.normalized,
                    &w,
                    &epsilon
                );
            } else {
                launch!(
                    self,
                    "residual",
                    vector(total_width),
                    &mut self.work.x,
                    &self.work.projected,
                    &total_width
                );
                transformer_norm!(
                    self,
                    &self.work.x,
                    l.ffn_norm.as_ref(),
                    None::<&DeviceTensor>,
                    n_i32,
                    w,
                    epsilon
                );
            }

            // 6. Dense FFN (Gate + Up + SwiGLU + Down)
            #[cfg(feature = "qtip-research")]
            let ran_plt1_ffn = if let Some(plt1) = &self.plt1_hyb {
                let pl = &plt1.layers[index];
                plt1.run_dense_mlp_multi(
                    &pl.gate,
                    &pl.up,
                    &pl.down,
                    &self.work.normalized,
                    &mut self.work.gate,
                    &mut self.work.up,
                    &mut self.work.down,
                    n,
                )?;
                true
            } else {
                false
            };
            #[cfg(not(feature = "qtip-research"))]
            let ran_plt1_ffn = false;

            if !ran_plt1_ffn {
                let l = &self.weights.layers[index];
                let gate = l.gate.as_ref().unwrap();
                if let Some(q6k) = &batch.q6k_kernels
                    && gate.kind == 14
                    && l.up.kind == 14
                    && l.down.kind == 14
                {
                    Self::launch_q6k_decode(
                        &self.stream,
                        q6k,
                        (gate, &mut self.work.gate),
                        Some((&l.up, &mut self.work.up)),
                        None,
                        &self.work.normalized,
                        None,
                        n_i32,
                    )?;
                    Self::launch_q6k_decode(
                        &self.stream,
                        q6k,
                        (&l.down, &mut self.work.down),
                        None,
                        None,
                        &self.work.gate,
                        Some(&self.work.up),
                        n_i32,
                    )?;
                } else {
                    self.gguf_slot_ffn(index, n_i32, activated, batch.q6k_kernels.as_ref())?;
                }
            }

            // 7. Post-FFN residual (+ next layer's fused attn norm on PLT1)
            if plt1_fused_norm && index + 1 < n_layers {
                launch!(
                    self,
                    "residual_unit_norm",
                    (n as u32, 1, 1); unit_norm_threads,
                    &mut self.work.x,
                    &self.work.down,
                    &mut self.work.normalized,
                    &w,
                    &epsilon
                );
                plt1_attn_normed = true;
            } else {
                launch!(
                    self,
                    "combine_batch",
                    ((w as u32).div_ceil(256), n as u32, 1),
                    &mut self.work.x,
                    &self.work.down,
                    &self.work.probabilities,
                    &w,
                    &used
                );
            }
        }

        #[cfg(feature = "qtip-research")]
        if let Some(plt1) = &self.plt1_hyb {
            plt1.r1_exit(&mut self.work.x, width_u, n)?;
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

    /// Zero-redundant-FWHT prepacked PLT1 forward pass for `2 <= n <= 16`.
    #[cfg(feature = "qtip-research")]
    fn slot_batch_forward_plt1_prepacked(
        &mut self,
        n: usize,
        batch: &SlotBatch,
        prt: &Plt1SlotRuntime,
    ) -> Result<()> {
        let (width_u, w, heads, kv_heads, neox, embedding_scale, rope_base, epsilon) = {
            let s = &self.weights.spec;
            (
                s.width,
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
        let norm_threads = (width_u / 4) as u32;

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

        let plt1 = self.plt1_hyb.as_ref().expect("checked plt1_rt");
        plt1.r1_enter(&mut self.work.x, width_u, n)?;

        // Layer 0 attn norm -> normalized, then pack xr_h2 once for Layer 0 QKV.
        {
            let l0 = &self.weights.layers[0];
            transformer_norm!(
                self,
                &self.work.x,
                l0.norm.as_ref(),
                None::<&DeviceTensor>,
                n_i32,
                w,
                epsilon
            );
        }
        let plt1 = self.plt1_hyb.as_ref().expect("checked plt1_rt");
        {
            let q0 = &plt1.layers[0].q;
            let skip_q0 = i32::from((q0.desc.flags & tensor_flags::SKIP_IN_RHT) != 0);
            let q0_col_signs =
                q0.signs.device_ptr(&self.stream).0 + (q0.desc.rows as usize * 4) as u64;
            let mut pb = self.stream.launch_builder(&prt.prep_f16x2_fn);
            pb.arg(&self.work.normalized)
                .arg(&q0_col_signs)
                .arg(&prt.xr_h2)
                .arg(&w)
                .arg(&skip_q0);
            unsafe {
                pb.launch(LaunchConfig {
                    grid_dim: ((width_u / 256) as u32, n as u32, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map(|_| ())
            .map_err(failure)?;
        }

        let n_layers = self.weights.layers.len();
        let xr_ptr = prt.xr_h2.device_ptr(&self.stream).0;
        let partials_ptr = prt.partials.device_ptr(&self.stream).0;

        for index in 0..n_layers {
            let pl = &plt1.layers[index];
            let l = &self.weights.layers[index];
            let key_table = batch.keys.slice(index * n..(index + 1) * n);
            let value_table = batch.values.slice(index * n..(index + 1) * n);

            // 1. Prepacked Q+K+V projection -> prt.partials
            let qkv_splits = Self::launch_plt1_prepacked(
                &self.stream,
                prt,
                &[
                    (&pl.q, &mut self.work.q),
                    (&pl.k, &mut self.work.k),
                    (&pl.v, &mut self.work.v),
                ],
                xr_ptr,
                n,
            )?;

            // 2. Fused Q+K+V split-K reduce + Q/K RMSNorm + RoPE + slot KV cache write
            {
                let qn = l.q_norm.as_ref().unwrap();
                let kn = l.k_norm.as_ref().unwrap();
                let splits_i = qkv_splits as i32;
                let mut b = self.stream.launch_builder(&prt.splitk_qkv_rope_fn);
                b.arg(&prt.partials)
                    .arg(&mut self.work.q)
                    .arg(&self.work.k)
                    .arg(&self.work.v)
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
                    .arg(&splits_i);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: ((heads + kv_heads) as u32, n as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map(|_| ())
                .map_err(failure)?;
            }

            // 3. Multi-slot attention + fused combine + O input RHT + f16x2 pack -> xr_h2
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
            let plt1 = self.plt1_hyb.as_ref().expect("checked plt1_rt");
            let pl = &plt1.layers[index];
            {
                let (o_col_signs, o_skip) = plt1.o_col_signs_ptr_and_skip(&pl.o);
                let mut cb = self.stream.launch_builder(&prt.combine_o_prep_fn);
                cb.arg(&batch.partials)
                    .arg(&prt.xr_h2)
                    .arg(&o_col_signs)
                    .arg(&heads)
                    .arg(&batch.prefix_chunks)
                    .arg(&batch.chunks)
                    .arg(&batch.prefix_len)
                    .arg(&batch.positions)
                    .arg(&o_skip);
                unsafe {
                    cb.launch(LaunchConfig {
                        grid_dim: ((heads / 2) as u32, n as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map(|_| ())
                .map_err(failure)?;
            }

            // 4. Prepacked O projection -> prt.partials
            let o_splits = Self::launch_plt1_prepacked(
                &self.stream,
                prt,
                &[(&pl.o, &mut self.work.projected)],
                xr_ptr,
                n,
            )?;

            // 5. Fused O split-K reduce + residual add + unit RMSNorm + f16x2 pack -> xr_h2
            {
                let splits_i = o_splits as i32;
                let null_f32 = 0u64;
                let mut rb = self.stream.launch_builder(&prt.splitk_res_norm_prep_fn);
                rb.arg(&mut self.work.x)
                    .arg(&prt.partials)
                    .arg(&self.work.projected)
                    .arg(&null_f32)
                    .arg(&prt.xr_h2)
                    .arg(&w)
                    .arg(&epsilon)
                    .arg(&n_i32)
                    .arg(&splits_i);
                unsafe {
                    rb.launch(LaunchConfig {
                        grid_dim: (n as u32, 1, 1),
                        block_dim: (norm_threads, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map(|_| ())
                .map_err(failure)?;
            }

            // 6. Prepacked Gate+Up -> swiglu_prep -> prepacked Down
            let gu_splits = Self::launch_plt1_prepacked(
                &self.stream,
                prt,
                &[
                    (&pl.gate, &mut self.work.gate),
                    (&pl.up, &mut self.work.up),
                ],
                xr_ptr,
                n,
            )?;
            {
                let d_cols = pl.down.desc.cols as usize;
                let d_rows = pl.down.desc.rows as usize;
                let d_skip_in = i32::from((pl.down.desc.flags & tensor_flags::SKIP_IN_RHT) != 0);
                let d_col_signs = pl.down.signs.device_ptr(&self.stream).0 + (d_rows * 4) as u64;
                let gate_buf_ptr = self.work.gate.device_ptr(&self.stream).0;
                let (d_cols_i, splits_i) = (d_cols as i32, gu_splits as i32);
                let mut pb = self.stream.launch_builder(&prt.swiglu_prep_fn);
                pb.arg(&partials_ptr)
                    .arg(&d_col_signs)
                    .arg(&gate_buf_ptr)
                    .arg(&d_cols_i)
                    .arg(&n_i32)
                    .arg(&splits_i)
                    .arg(&d_skip_in);
                unsafe {
                    pb.launch(LaunchConfig {
                        grid_dim: ((d_cols / 256) as u32, n as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map(|_| ())
                .map_err(failure)?;
            }
            let gate_buf_ptr = self.work.gate.device_ptr(&self.stream).0;
            let down_splits = Self::launch_plt1_prepacked(
                &self.stream,
                prt,
                &[(&pl.down, &mut self.work.down)],
                gate_buf_ptr,
                n,
            )?;

            // 7. Fused Down split-K reduce + residual add (+ next layer's unit_norm + f16x2 pack!)
            {
                let splits_i = down_splits as i32;
                let null_ptr = 0u64;
                let next_xr = if index + 1 < n_layers { xr_ptr } else { 0u64 };
                let mut rb = self.stream.launch_builder(&prt.splitk_res_norm_prep_fn);
                rb.arg(&mut self.work.x)
                    .arg(&prt.partials)
                    .arg(&self.work.down)
                    .arg(&null_ptr)
                    .arg(&next_xr)
                    .arg(&w)
                    .arg(&epsilon)
                    .arg(&n_i32)
                    .arg(&splits_i);
                unsafe {
                    rb.launch(LaunchConfig {
                        grid_dim: (n as u32, 1, 1),
                        block_dim: (norm_threads, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map(|_| ())
                .map_err(failure)?;
            }
        }

        let plt1 = self.plt1_hyb.as_ref().expect("checked plt1_rt");
        plt1.r1_exit(&mut self.work.x, width_u, n)?;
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

    #[cfg(feature = "qtip-research")]
    fn launch_plt1_prepacked(
        stream: &cudarc::driver::CudaStream,
        prt: &Plt1SlotRuntime,
        matrices: &[(&Plt1GpuTensor, &mut CudaSlice<f32>)],
        xr_ptr: u64,
        tokens: usize,
    ) -> Result<usize> {
        let first = matrices[0].0;
        let skip_in = (first.desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
        let skip_out = (first.desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
        let kset = &prt.sets[&(first.desc.pair_bits, skip_in, skip_out)];
        let func = if tokens <= 8 {
            &kset.k8_prepacked
        } else {
            &kset.k16_prepacked
        };

        let cols = first.desc.cols as usize;
        let mut tiles = [0u64; 3];
        let mut luts = [0u64; 3];
        let mut col_signs = [0u64; 3];
        let mut row_signs = [0u64; 3];
        let mut ys = [0u64; 3];
        let mut scales = [0.0f32; 3];
        let mut rows_arr = [0i32; 3];
        let mut rbs = [0usize; 3];
        let mut total_rb = 0usize;

        for (i, (t, y)) in matrices.iter().enumerate() {
            let r = t.desc.rows as usize;
            tiles[i] = t.tiles.device_ptr(stream).0;
            luts[i] = t.lut.device_ptr(stream).0;
            let s_ptr = t.signs.device_ptr(stream).0;
            row_signs[i] = s_ptr;
            col_signs[i] = s_ptr + (r * 4) as u64;
            ys[i] = y.device_ptr(stream).0;
            scales[i] = t.desc.scale;
            rows_arr[i] = r as i32;
            rbs[i] = r / 256;
            total_rb += rbs[i];
        }

        let rb0 = rbs[0] as i32;
        let rb1 = if matrices.len() >= 2 {
            rbs[1] as i32
        } else {
            total_rb as i32
        };
        let total_chunks = cols / 256;
        let target_blocks = prt.sm_count * 3;
        let splits = (target_blocks / total_rb).clamp(1, total_chunks);
        let cps = total_chunks.div_ceil(splits);
        let splits = total_chunks.div_ceil(cps);
        let partials_ptr = if splits > 1 {
            prt.partials.device_ptr(stream).0
        } else {
            0u64
        };
        let x_up_ptr = 0u64;
        let zs = [0u64; 3];
        let ns = [0i32; 3];
        let (cols_i, tokens_i, cps_i) = (cols as i32, tokens as i32, cps as i32);

        let mut b = stream.launch_builder(func);
        for g in [&tiles, &luts, &col_signs, &row_signs, &ys] {
            b.arg(&g[0]).arg(&g[1]).arg(&g[2]);
        }
        b.arg(&scales[0]).arg(&scales[1]).arg(&scales[2]);
        b.arg(&rows_arr[0]).arg(&rows_arr[1]).arg(&rows_arr[2]);
        b.arg(&rb0).arg(&rb1).arg(&xr_ptr).arg(&x_up_ptr);
        b.arg(&zs[0]).arg(&zs[1]).arg(&zs[2]);
        b.arg(&ns[0]).arg(&ns[1]).arg(&ns[2]);
        b.arg(&cols_i).arg(&tokens_i).arg(&cps_i).arg(&partials_ptr);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (total_rb as u32, splits as u32, 1),
                block_dim: (512, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)?;
        Ok(splits)
    }

    /// Fused `Q6_K x Q8_1` (`dp4a`) graphed multi-slot forward pass (`1 <= n <= 16`).
    /// Leaves `output_norm(x)` quantized in `(q6k.x_qs4, q6k.x_d)` for `slot_batch_tail`.
    fn slot_batch_forward_q6k_dp4a(
        &mut self,
        n: usize,
        batch: &SlotBatch,
        q6k: &Q6kSlotKernels,
    ) -> Result<()> {
        let (w, heads, kv_heads, hidden_i32, neox, embedding_scale, rope_base, epsilon) = {
            let s = &self.weights.spec;
            (
                s.width as i32,
                s.heads as i32,
                s.kv_heads as i32,
                s.hidden as i32,
                i32::from(s.neox),
                s.embedding_scale,
                s.rope_base,
                s.epsilon,
            )
        };
        let n_i32 = n as i32;
        let total_width = w * n_i32;
        let stride_u = (n.next_power_of_two()).clamp(1, MAX_ROWS) as u32;
        let stride_i = stride_u as i32;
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

        // Layer 0 Attn RMSNorm -> transposed Q8_1 `(x_qs4, x_d)`.
        {
            let l0 = &self.weights.layers[0];
            Self::launch_q6k_rmsnorm_q8(
                &self.stream,
                q6k,
                &self.work.x,
                l0.norm.as_ref(),
                w,
                epsilon,
                n_i32,
                &mut self.work.status,
            )?;
        }

        let n_layers = self.weights.layers.len();
        for index in 0..n_layers {
            let key_table = batch.keys.slice(index * n..(index + 1) * n);
            let value_table = batch.values.slice(index * n..(index + 1) * n);

            // 1. Fused Q + K + V projection (2 aligned __ldg/sb, 2x sb unroll, 0 SMEM)
            {
                let l = &self.weights.layers[index];
                Self::launch_q6k_dp4a_multi(
                    &self.stream,
                    q6k,
                    (&l.q, &mut self.work.q),
                    Some((&l.k, &mut self.work.k)),
                    Some((&l.v, &mut self.work.v)),
                    n_i32,
                )?;
            }

            // 2. Fused Q/K head norm + RoPE + per-slot FP16 KV cache write
            {
                let l = &self.weights.layers[index];
                let qn = l.q_norm.as_ref().unwrap();
                let kn = l.k_norm.as_ref().unwrap();
                launch!(
                    self,
                    "qkv_rope_cache_slots",
                    ((heads + kv_heads) as u32, n as u32, 1),
                    &mut self.work.q,
                    &qn.bytes,
                    &heads,
                    &mut self.work.k,
                    &kn.bytes,
                    &self.work.v,
                    &key_table,
                    &value_table,
                    &kv_heads,
                    &epsilon,
                    &batch.positions,
                    &rope_base,
                    &neox
                );
            }

            // 3. Multi-slot attention (cascade when shared prefix >= 256, else per-slot MMA)
            if batch.prefix_len > 0 {
                let group = (heads / kv_heads) as u32;
                let c_stride = batch.prefix_chunks + batch.chunks;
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
                    &c_stride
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

            // 4. Fused attention combine + Q8_1 quantization directly into `(x_qs4, x_d)`
            {
                let mut cb = self.stream.launch_builder(&q6k.combine_o_q8_1);
                cb.arg(&batch.partials)
                    .arg(&q6k.x_qs4)
                    .arg(&q6k.x_d)
                    .arg(&heads)
                    .arg(&batch.prefix_chunks)
                    .arg(&batch.chunks)
                    .arg(&batch.prefix_len)
                    .arg(&batch.positions)
                    .arg(&n_i32)
                    .arg(&stride_i)
                    .arg(&mut self.work.status);
                unsafe {
                    cb.launch(LaunchConfig {
                        grid_dim: (heads as u32, stride_u, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map(|_| ())
                .map_err(failure)?;
            }

            // 5. Output projection
            {
                let l = &self.weights.layers[index];
                Self::launch_q6k_dp4a_multi(
                    &self.stream,
                    q6k,
                    (&l.output, &mut self.work.projected),
                    None,
                    None,
                    n_i32,
                )?;
            }

            // 6. Fused post-attention residual + FFN RMSNorm -> `(x_qs4, x_d)`
            {
                let l = &self.weights.layers[index];
                Self::launch_q6k_res_rmsnorm_q8(
                    &self.stream,
                    q6k,
                    &mut self.work.x,
                    &self.work.projected,
                    l.ffn_norm.as_ref(),
                    w,
                    epsilon,
                    n_i32,
                    &mut self.work.status,
                )?;
            }

            // 7. Fused Gate + Up projection
            {
                let l = &self.weights.layers[index];
                let gate = l.gate.as_ref().unwrap();
                Self::launch_q6k_dp4a_multi(
                    &self.stream,
                    q6k,
                    (gate, &mut self.work.gate),
                    Some((&l.up, &mut self.work.up)),
                    None,
                    n_i32,
                )?;
            }

            // 8. Fused SwiGLU + Q8_1 quantization -> `(x_qs4, x_d)`
            Self::launch_q6k_swiglu_q8(
                &self.stream,
                q6k,
                &self.work.gate,
                &self.work.up,
                hidden_i32,
                n_i32,
                &mut self.work.status,
            )?;

            // 9. Down projection
            {
                let l = &self.weights.layers[index];
                Self::launch_q6k_dp4a_multi(
                    &self.stream,
                    q6k,
                    (&l.down, &mut self.work.down),
                    None,
                    None,
                    n_i32,
                )?;
            }

            // 10. Fused post-FFN residual + next layer Attn RMSNorm (or final output_norm!) -> `(x_qs4, x_d)`
            let next_norm = if index + 1 < n_layers {
                self.weights.layers[index + 1].norm.as_ref()
            } else {
                self.weights.output_norm.as_ref()
            };
            Self::launch_q6k_res_rmsnorm_q8(
                &self.stream,
                q6k,
                &mut self.work.x,
                &self.work.down,
                next_norm,
                w,
                epsilon,
                n_i32,
                &mut self.work.status,
            )?;
        }
        Ok(())
    }

    /// Runs `output_norm` + `q6k_dp4a_multi` LM head from `self.work.x[0 .. k * width]`
    /// into `self.work.batch_logits` (`1 <= k <= 8`) for `slot_prefill`.
    pub(super) fn slot_batch_q6k_lmhead_from_x(&mut self, k: usize) -> Result<bool> {
        if !(1..=8).contains(&k)
            || self.weights.output_norm_bias.is_some()
            || std::env::var_os("PALITO_NO_Q6K_DP4A_SLOT").is_some()
        {
            return Ok(false);
        }
        let out_t = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.embedding);
        if out_t.kind != 14 || out_t.width % 256 != 0 {
            return Ok(false);
        }
        if self.ensure_slot_batch_init().is_err() {
            return Ok(false);
        }
        let has_q6k = self
            .slot_batch
            .as_ref()
            .is_some_and(|sb| sb.q6k_kernels.is_some());
        if !has_q6k {
            return Ok(false);
        }
        self.ensure_slot_batch_outputs()?;
        let k_i32 = k as i32;
        let w = self.weights.spec.width as i32;
        let eps = self.weights.spec.epsilon;
        let q6k = self
            .slot_batch
            .as_ref()
            .unwrap()
            .q6k_kernels
            .as_ref()
            .unwrap();
        Self::launch_q6k_rmsnorm_q8(
            &self.stream,
            q6k,
            &self.work.x,
            self.weights.output_norm.as_ref(),
            w,
            eps,
            k_i32,
            &mut self.work.status,
        )?;
        let out_t = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.embedding);
        let batch_logits = self.work.batch_logits.as_mut().unwrap();
        Self::launch_q6k_dp4a_multi(
            &self.stream,
            q6k,
            (out_t, batch_logits),
            None,
            None,
            k_i32,
        )?;
        Ok(true)
    }

    /// Output norm + batched LM head + argmax.
    fn slot_batch_tail(&mut self, n: usize) -> Result<()> {
        let n_i32 = n as i32;
        let width_i32 = self.weights.spec.width as i32;
        let vocab_i32 = self.weights.spec.info.vocab_tokens as i32;

        if self.slot_batch_q6k_dp4a_eligible(n) {
            // `slot_batch_forward_q6k_dp4a` already ran fused `output_norm -> (x_qs4, x_d)`.
            let q6k = self
                .slot_batch
                .as_ref()
                .unwrap()
                .q6k_kernels
                .as_ref()
                .unwrap();
            let t = self
                .weights
                .output
                .as_ref()
                .unwrap_or(&self.weights.embedding);
            let batch_logits = self.work.batch_logits.as_mut().unwrap();
            Self::launch_q6k_dp4a_multi(
                &self.stream,
                q6k,
                (t, batch_logits),
                None,
                None,
                n_i32,
            )?;
            let batch_logits_ref = self.work.batch_logits.as_ref().unwrap();
            let batch_tokens = self.work.batch_tokens.as_mut().unwrap();
            launch!(
                self,
                "greedy_batch_argmax",
                (n as u32, 1, 1),
                batch_logits_ref,
                &vocab_i32,
                batch_tokens,
                &mut self.work.status
            );
            return Ok(());
        }

        transformer_norm!(
            self,
            &self.work.x,
            self.weights.output_norm.as_ref(),
            self.weights.output_norm_bias.as_ref(),
            n_i32,
            width_i32,
            self.weights.spec.epsilon
        );

        let t = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.embedding);
        {
            let batch_logits = self.work.batch_logits.as_mut().unwrap();
            let q6k_mma = self.functions.contains_key("matvec_q6k_mma16")
                && std::env::var_os("PALITO_NO_Q6K_MMA").is_none();
            if t.kind == 14 && t.width % 256 == 0 && q6k_mma {
                launch!(
                    self,
                    "matvec_q6k_mma16",
                    ((t.rows as u32).div_ceil(256), 1, 1); 256,
                    &t.bytes,
                    &self.work.normalized,
                    batch_logits,
                    &t.width,
                    &t.rows,
                    &n_i32
                );
            } else if t.kind == 14 && t.width % 256 == 0 {
                let kernel = if n <= 8 {
                    "matvec_q6k_multi8"
                } else {
                    "matvec_q6k_multi16"
                };
                launch!(
                    self,
                    kernel,
                    ((t.rows as u32).div_ceil(8), 1, 1),
                    &t.bytes,
                    &self.work.normalized,
                    batch_logits,
                    &t.width,
                    &t.rows,
                    &n_i32
                );
            } else if t.kind == 12 && t.width % 256 == 0 && n <= 8 {
                launch!(
                    self,
                    "matvec_q4k_multi8",
                    ((t.rows as u32).div_ceil(2), 1, 1),
                    &t.bytes,
                    &self.work.normalized,
                    batch_logits,
                    &t.width,
                    &t.rows,
                    &n_i32
                );
            } else {
                launch!(
                    self,
                    "prefill_matmul_8",
                    (t.rows as u32, (n as u32).div_ceil(8), 1),
                    &t.bytes,
                    &t.kind,
                    &self.work.normalized,
                    batch_logits,
                    &t.width,
                    &t.rows,
                    &n_i32
                );
            }
        }

        let batch_logits_ref = self.work.batch_logits.as_ref().unwrap();
        let batch_tokens = self.work.batch_tokens.as_mut().unwrap();
        launch!(
            self,
            "greedy_batch_argmax",
            (n as u32, 1, 1),
            batch_logits_ref,
            &vocab_i32,
            batch_tokens,
            &mut self.work.status
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_q6k_rmsnorm_q8_ptr(
        stream: &cudarc::driver::CudaStream,
        q6k: &Q6kSlotKernels,
        x_ptr: u64,
        norm_w: Option<&DeviceTensor>,
        width: i32,
        epsilon: f32,
        tokens: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let stride = (tokens as usize).next_power_of_two().clamp(1, MAX_ROWS) as i32;
        let nw_ptr = norm_w.map_or(0u64, |t| t.bytes.device_ptr(stream).0);
        let n4 = (width as u32 / 4).clamp(32, 1024);
        let threads = (n4 / 32) * 32;
        let mut b = stream.launch_builder(&q6k.rmsnorm_q8_1);
        b.arg(&x_ptr)
            .arg(&nw_ptr)
            .arg(&q6k.x_qs4)
            .arg(&q6k.x_d)
            .arg(&width)
            .arg(&epsilon)
            .arg(&tokens)
            .arg(&stride)
            .arg(status);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (stride as u32, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_q6k_rmsnorm_q8(
        stream: &cudarc::driver::CudaStream,
        q6k: &Q6kSlotKernels,
        x: &CudaSlice<f32>,
        norm_w: Option<&DeviceTensor>,
        width: i32,
        epsilon: f32,
        tokens: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let x_ptr = x.device_ptr(stream).0;
        Self::launch_q6k_rmsnorm_q8_ptr(stream, q6k, x_ptr, norm_w, width, epsilon, tokens, status)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_q6k_res_rmsnorm_q8_ptr(
        stream: &cudarc::driver::CudaStream,
        q6k: &Q6kSlotKernels,
        x_ptr: u64,
        delta_ptr: u64,
        norm_w: Option<&DeviceTensor>,
        width: i32,
        epsilon: f32,
        tokens: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let stride = (tokens as usize).next_power_of_two().clamp(1, MAX_ROWS) as i32;
        let nw_ptr = norm_w.map_or(0u64, |t| t.bytes.device_ptr(stream).0);
        let n4 = (width as u32 / 4).clamp(32, 1024);
        let threads = (n4 / 32) * 32;
        let mut b = stream.launch_builder(&q6k.res_rmsnorm_q8_1);
        b.arg(&x_ptr)
            .arg(&delta_ptr)
            .arg(&nw_ptr)
            .arg(&q6k.x_qs4)
            .arg(&q6k.x_d)
            .arg(&width)
            .arg(&epsilon)
            .arg(&tokens)
            .arg(&stride)
            .arg(status);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (stride as u32, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_q6k_res_rmsnorm_q8(
        stream: &cudarc::driver::CudaStream,
        q6k: &Q6kSlotKernels,
        x: &mut CudaSlice<f32>,
        delta: &CudaSlice<f32>,
        norm_w: Option<&DeviceTensor>,
        width: i32,
        epsilon: f32,
        tokens: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let x_ptr = x.device_ptr(stream).0;
        let delta_ptr = delta.device_ptr(stream).0;
        Self::launch_q6k_res_rmsnorm_q8_ptr(
            stream, q6k, x_ptr, delta_ptr, norm_w, width, epsilon, tokens, status,
        )
    }

    fn launch_q6k_swiglu_q8(
        stream: &cudarc::driver::CudaStream,
        q6k: &Q6kSlotKernels,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        hidden: i32,
        tokens: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let stride = (tokens as usize).next_power_of_two().clamp(1, MAX_ROWS) as i32;
        let mut b = stream.launch_builder(&q6k.swiglu_q8_1);
        b.arg(gate)
            .arg(up)
            .arg(&q6k.x_qs4)
            .arg(&q6k.x_d)
            .arg(&hidden)
            .arg(&tokens)
            .arg(&stride)
            .arg(status);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: ((hidden as u32) / 128, stride as u32, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    fn launch_q6k_dp4a_multi_ptr(
        stream: &cudarc::driver::CudaStream,
        q6k: &Q6kSlotKernels,
        m0: (&DeviceTensor, u64),
        m1: Option<(&DeviceTensor, u64)>,
        m2: Option<(&DeviceTensor, u64)>,
        tokens: i32,
    ) -> Result<()> {
        let rows0 = m0.0.rows;
        let rows1 = m1.as_ref().map_or(0, |m| m.0.rows);
        let rows2 = m2.as_ref().map_or(0, |m| m.0.rows);
        let total_rows = (rows0 + rows1 + rows2) as usize;
        let superblocks = (m0.0.width as usize / 256).max(1);
        let mut wpr = 1i32;
        while wpr < 4
            && (wpr as usize) * 4 <= superblocks
            && total_rows * (wpr as usize) < 16384
        {
            wpr *= 2;
        }
        let rpb = 8 / wpr;
        let rb0 = (rows0 + rpb - 1) / rpb;
        let rb1 = if rows1 > 0 { (rows1 + rpb - 1) / rpb } else { 0 };
        let rb2 = if rows2 > 0 { (rows2 + rpb - 1) / rpb } else { 0 };
        let total_rb = (rb0 + rb1 + rb2) as u32;

        let w0_ptr = m0.0.bytes.device_ptr(stream).0;
        let w1_ptr = m1.as_ref().map_or(w0_ptr, |m| m.0.bytes.device_ptr(stream).0);
        let w2_ptr = m2.as_ref().map_or(w0_ptr, |m| m.0.bytes.device_ptr(stream).0);
        let y0_ptr = m0.1;
        let y1_ptr = m1.as_ref().map_or(y0_ptr, |m| m.1);
        let y2_ptr = m2.as_ref().map_or(y0_ptr, |m| m.1);

        let func = match tokens {
            ..=1 => &q6k.dp4a_multi1,
            2 => &q6k.dp4a_multi2,
            3..=4 => &q6k.dp4a_multi4,
            5..=8 => &q6k.dp4a_multi8,
            _ => &q6k.dp4a_multi16,
        };
        let mut b = stream.launch_builder(func);
        b.arg(&w0_ptr)
            .arg(&w1_ptr)
            .arg(&w2_ptr)
            .arg(&y0_ptr)
            .arg(&y1_ptr)
            .arg(&y2_ptr)
            .arg(&rows0)
            .arg(&rows1)
            .arg(&rows2)
            .arg(&rb0)
            .arg(&rb1)
            .arg(&q6k.x_qs4)
            .arg(&q6k.x_d)
            .arg(&m0.0.width)
            .arg(&tokens)
            .arg(&wpr);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (total_rb, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    fn launch_q6k_dp4a_multi(
        stream: &cudarc::driver::CudaStream,
        q6k: &Q6kSlotKernels,
        m0: (&DeviceTensor, &mut CudaSlice<f32>),
        m1: Option<(&DeviceTensor, &mut CudaSlice<f32>)>,
        m2: Option<(&DeviceTensor, &mut CudaSlice<f32>)>,
        tokens: i32,
    ) -> Result<()> {
        let y0 = m0.1.device_ptr(stream).0;
        let m1p = m1.map(|(t, y)| (t, y.device_ptr(stream).0));
        let m2p = m2.map(|(t, y)| (t, y.device_ptr(stream).0));
        Self::launch_q6k_dp4a_multi_ptr(stream, q6k, (m0.0, y0), m1p, m2p, tokens)
    }

    fn launch_q6k_prefill_mmq(
        &mut self,
        layer: usize,
        proj: SlotProj,
        tokens: i32,
        partials: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let l = &self.weights.layers[layer];
        let t = match proj {
            SlotProj::Q => &l.q,
            SlotProj::K => &l.k,
            SlotProj::V => &l.v,
            SlotProj::Output => &l.output,
            SlotProj::Gate => l.gate.as_ref().unwrap(),
            SlotProj::Up => &l.up,
            SlotProj::Down => &l.down,
        };
        let out = match proj {
            SlotProj::Q => &mut self.work.q,
            SlotProj::K => &mut self.work.k,
            SlotProj::V => &mut self.work.v,
            SlotProj::Output => &mut self.work.projected,
            SlotProj::Gate => &mut self.work.gate,
            SlotProj::Up => &mut self.work.up,
            SlotProj::Down => &mut self.work.down,
        };
        let work = self
            .work
            .residual_mma3
            .as_ref()
            .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
        let groups = self.work.groups.as_ref().unwrap_or(&self.work.ids);
        let row_tiles = (t.rows as u32).div_ceil(128);
        let use_pipe128 = tokens > 192;
        let use_pipe64 =
            !use_pipe128 && tokens > 48 && row_tiles * (tokens as u32).div_ceil(64) >= 128;
        let (kernel, col_tiles, splits) = if use_pipe128 {
            ("mmq_c1_pipe128", (tokens as u32).div_ceil(128), 1u32)
        } else if use_pipe64 {
            ("mmq_c1_pipe64", (tokens as u32).div_ceil(64), 1u32)
        } else {
            let ct = (tokens as u32).div_ceil(32);
            let base_grid = row_tiles * ct;
            let mut sp = 1u32;
            if tokens <= 96 && base_grid < 170 {
                let sbs = (t.width as u32 / 256).max(1);
                let out_elems = (tokens as usize) * (t.rows as usize);
                let max_sp = (partials.len() / out_elems.max(1)).min(sbs as usize) as u32;
                let target = 170u32.div_ceil(base_grid.max(1)).min(max_sp);
                for cand in (2..=target).rev() {
                    if sbs % cand == 0 {
                        sp = cand;
                        break;
                    }
                }
            }
            if sp > 1 {
                ("mmq_c1_pipe32_splitk", ct, sp)
            } else {
                ("mmq_c1_pipe32", ct, 1u32)
            }
        };
        let used = self.weights.spec.used as i32;
        let zero = 0i32;
        let major = i32::from(matches!(proj, SlotProj::Down));
        if splits > 1 {
            let splits_i = splits as i32;
            let count = (tokens as usize) * (t.rows as usize);
            let count_i = count as i32;
            launch_shared!(
                self,
                kernel,
                (row_tiles, col_tiles, splits); 256,
                &t.bytes,
                &t.kind,
                &work.values,
                &work.scales,
                &work.sums,
                &mut *partials,
                &t.width,
                &t.rows,
                &tokens,
                groups,
                &used,
                &zero,
                &major,
                &mut self.work.status
            );
            launch!(
                self,
                "mmq_splitk_reduce",
                ((count as u32).div_ceil(256), 1, 1); 256,
                &*partials,
                out,
                &count_i,
                &splits_i,
                &mut self.work.status
            );
        } else {
            launch_shared!(
                self,
                kernel,
                (row_tiles, col_tiles, 1); 256,
                &t.bytes,
                &t.kind,
                &work.values,
                &work.scales,
                &work.sums,
                out,
                &t.width,
                &t.rows,
                &tokens,
                groups,
                &used,
                &zero,
                &major,
                &mut self.work.status
            );
        }
        Ok(())
    }

    fn launch_q6k_decode(
        stream: &cudarc::driver::CudaStream,
        q6k: &Q6kSlotKernels,
        m0: (&DeviceTensor, &mut CudaSlice<f32>),
        m1: Option<(&DeviceTensor, &mut CudaSlice<f32>)>,
        m2: Option<(&DeviceTensor, &mut CudaSlice<f32>)>,
        x: &CudaSlice<f32>,
        x_up: Option<&CudaSlice<f32>>,
        tokens: i32,
    ) -> Result<()> {
        let rows0 = m0.0.rows;
        let rows1 = m1.as_ref().map_or(0, |m| m.0.rows);
        let rows2 = m2.as_ref().map_or(0, |m| m.0.rows);
        let w0_ptr = m0.0.bytes.device_ptr(stream).0;
        let w1_ptr = m1.as_ref().map_or(w0_ptr, |m| m.0.bytes.device_ptr(stream).0);
        let w2_ptr = m2.as_ref().map_or(w0_ptr, |m| m.0.bytes.device_ptr(stream).0);
        let y0_ptr = m0.1.device_ptr(stream).0;
        let y1_ptr = m1.as_ref().map_or(y0_ptr, |m| m.1.device_ptr(stream).0);
        let y2_ptr = m2.as_ref().map_or(y0_ptr, |m| m.1.device_ptr(stream).0);
        let up_ptr = x_up.map_or(0u64, |u| u.device_ptr(stream).0);

        if tokens <= 3 || (tokens == 4 && q6k.all_q6k) {
            let rb0 = (rows0 + 7) / 8;
            let rb1 = (rows1 + 7) / 8;
            let rb2 = (rows2 + 7) / 8;
            let total_rb = (rb0 + rb1 + rb2) as u32;
            let mut b = stream.launch_builder(&q6k.warp_multi4);
            b.arg(&w0_ptr)
                .arg(&w1_ptr)
                .arg(&w2_ptr)
                .arg(&y0_ptr)
                .arg(&y1_ptr)
                .arg(&y2_ptr)
                .arg(&rows0)
                .arg(&rows1)
                .arg(&rows2)
                .arg(&rb0)
                .arg(&rb1)
                .arg(x)
                .arg(&up_ptr)
                .arg(&m0.0.width)
                .arg(&tokens);
            return unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (total_rb, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map(|_| ())
            .map_err(failure);
        }

        let rb0 = (rows0 + 127) / 128;
        let rb1 = (rows1 + 127) / 128;
        let rb2 = (rows2 + 127) / 128;
        let total_rb = (rb0 + rb1 + rb2) as usize;
        let superblocks = (m0.0.width / 256).max(1) as usize;
        let splits = (510usize / total_rb.max(1)).clamp(1, superblocks);
        let sb_per = superblocks.div_ceil(splits);
        let splits = superblocks.div_ceil(sb_per) as u32;
        let total_rb = total_rb as u32;
        let partials_ptr = q6k.partials.device_ptr(stream).0;

        {
            let mut b = stream.launch_builder(&q6k.mma128_splitk);
            b.arg(&w0_ptr)
                .arg(&w1_ptr)
                .arg(&w2_ptr)
                .arg(&y0_ptr)
                .arg(&y1_ptr)
                .arg(&y2_ptr)
                .arg(&partials_ptr)
                .arg(&rows0)
                .arg(&rows1)
                .arg(&rows2)
                .arg(&rb0)
                .arg(&rb1)
                .arg(x)
                .arg(&up_ptr)
                .arg(&m0.0.width)
                .arg(&tokens);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (total_rb, splits, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map(|_| ())
            .map_err(failure)?;
        }

        if splits > 1 {
            let total_rows = (rows0 + rows1 + rows2) as u32;
            let splits_i = splits as i32;
            let mut rb = stream.launch_builder(&q6k.splitk_reduce_multi);
            rb.arg(&partials_ptr)
                .arg(&y0_ptr)
                .arg(&y1_ptr)
                .arg(&y2_ptr)
                .arg(&rows0)
                .arg(&rows1)
                .arg(&rows2)
                .arg(&tokens)
                .arg(&splits_i);
            unsafe {
                rb.launch(LaunchConfig {
                    grid_dim: (total_rows.div_ceil(128), tokens as u32, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map(|_| ())
            .map_err(failure)?;
        }
        Ok(())
    }

    fn launch_q6k_prefill_small24(
        stream: &cudarc::driver::CudaStream,
        func: &CudaFunction,
        m0: (&DeviceTensor, &mut CudaSlice<f32>),
        m1: Option<(&DeviceTensor, &mut CudaSlice<f32>)>,
        m2: Option<(&DeviceTensor, &mut CudaSlice<f32>)>,
        x: &CudaSlice<f32>,
        x_up: Option<&CudaSlice<f32>>,
        tokens: i32,
    ) -> Result<()> {
        let rows0 = m0.0.rows;
        let rows1 = m1.as_ref().map_or(0, |m| m.0.rows);
        let rows2 = m2.as_ref().map_or(0, |m| m.0.rows);
        let rb0 = (rows0 + 7) / 8;
        let rb1 = (rows1 + 7) / 8;
        let rb2 = (rows2 + 7) / 8;
        let total_rb = (rb0 + rb1 + rb2) as u32;
        let tok_tiles = (tokens as u32).div_ceil(16);
        let w0_ptr = m0.0.bytes.device_ptr(stream).0;
        let w1_ptr = m1.as_ref().map_or(w0_ptr, |m| m.0.bytes.device_ptr(stream).0);
        let w2_ptr = m2.as_ref().map_or(w0_ptr, |m| m.0.bytes.device_ptr(stream).0);
        let y0_ptr = m0.1.device_ptr(stream).0;
        let y1_ptr = m1.as_ref().map_or(y0_ptr, |m| m.1.device_ptr(stream).0);
        let y2_ptr = m2.as_ref().map_or(y0_ptr, |m| m.1.device_ptr(stream).0);
        let up_ptr = x_up.map_or(0u64, |u| u.device_ptr(stream).0);

        let mut b = stream.launch_builder(func);
        b.arg(&w0_ptr)
            .arg(&w1_ptr)
            .arg(&w2_ptr)
            .arg(&y0_ptr)
            .arg(&y1_ptr)
            .arg(&y2_ptr)
            .arg(&rows0)
            .arg(&rows1)
            .arg(&rows2)
            .arg(&rb0)
            .arg(&rb1)
            .arg(x)
            .arg(&up_ptr)
            .arg(&m0.0.width)
            .arg(&tokens);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (total_rb, tok_tiles, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_q6k_dequant_gemm_f16(
        stream: &cudarc::driver::CudaStream,
        dequant_fn: &CudaFunction,
        gemm_fn: &CudaFunction,
        f16_scratch: &CudaSlice<u16>,
        t: &DeviceTensor,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        tokens: i32,
    ) -> Result<()> {
        let total_sbs = (t.rows as usize * (t.width as usize / 256)) as i32;
        let f16_ptr = f16_scratch.device_ptr(stream).0;
        {
            let mut db = stream.launch_builder(dequant_fn);
            db.arg(&t.bytes).arg(&f16_ptr).arg(&total_sbs);
            unsafe {
                db.launch(LaunchConfig {
                    grid_dim: ((total_sbs as u32).div_ceil(8), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map(|_| ())
            .map_err(failure)?;
        }
        let kind_f16 = 1i32;
        let mut gb = stream.launch_builder(gemm_fn);
        gb.arg(&f16_ptr)
            .arg(&kind_f16)
            .arg(x)
            .arg(y)
            .arg(&t.width)
            .arg(&t.rows)
            .arg(&tokens);
        unsafe {
            gb.launch(LaunchConfig {
                grid_dim: ((t.rows as u32).div_ceil(128), (tokens as u32).div_ceil(128), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    fn gguf_slot_projections_qkv(
        &mut self,
        layer: usize,
        n: i32,
        q6k: Option<&Q6kSlotKernels>,
    ) -> Result<()> {
        let width = self.weights.layers[layer].q.width;
        let need_q8 = {
            let l = &self.weights.layers[layer];
            [&l.q, &l.k, &l.v]
                .into_iter()
                .any(|t| t.kind != 14 || q6k.is_none())
        };
        if need_q8 {
            self.quantize_slot_q8_from_normalized(n * width)?;
        }
        for proj in [SlotProj::Q, SlotProj::K, SlotProj::V] {
            let kind = match proj {
                SlotProj::Q => self.weights.layers[layer].q.kind,
                SlotProj::K => self.weights.layers[layer].k.kind,
                SlotProj::V => self.weights.layers[layer].v.kind,
                _ => unreachable!(),
            };
            if let Some(q6k) = q6k
                && kind == 14
            {
                let t = match proj {
                    SlotProj::Q => &self.weights.layers[layer].q,
                    SlotProj::K => &self.weights.layers[layer].k,
                    SlotProj::V => &self.weights.layers[layer].v,
                    _ => unreachable!(),
                };
                let out = match proj {
                    SlotProj::Q => &mut self.work.q,
                    SlotProj::K => &mut self.work.k,
                    SlotProj::V => &mut self.work.v,
                    _ => unreachable!(),
                };
                Self::launch_q6k_decode(
                    &self.stream,
                    q6k,
                    (t, out),
                    None,
                    None,
                    &self.work.normalized,
                    None,
                    n,
                )?;
            } else {
                self.launch_mmq_pipe32_prequantized(layer, proj, n)?;
            }
        }
        Ok(())
    }

    fn gguf_slot_ffn(
        &mut self,
        layer: usize,
        n: i32,
        activated: i32,
        q6k: Option<&Q6kSlotKernels>,
    ) -> Result<()> {
        let width = self.weights.spec.width as i32;
        let (gate_kind, up_kind, down_kind) = {
            let l = &self.weights.layers[layer];
            (l.gate.as_ref().unwrap().kind, l.up.kind, l.down.kind)
        };
        if gate_kind != 14 || up_kind != 14 || q6k.is_none() {
            self.quantize_slot_q8_from_normalized(n * width)?;
        }
        if let Some(q6k) = q6k
            && gate_kind == 14
        {
            Self::launch_q6k_decode(
                &self.stream,
                q6k,
                (
                    self.weights.layers[layer].gate.as_ref().unwrap(),
                    &mut self.work.gate,
                ),
                None,
                None,
                &self.work.normalized,
                None,
                n,
            )?;
        } else {
            self.launch_mmq_pipe32_prequantized(layer, SlotProj::Gate, n)?;
        }
        if let Some(q6k) = q6k
            && up_kind == 14
        {
            Self::launch_q6k_decode(
                &self.stream,
                q6k,
                (&self.weights.layers[layer].up, &mut self.work.up),
                None,
                None,
                &self.work.normalized,
                None,
                n,
            )?;
        } else {
            self.launch_mmq_pipe32_prequantized(layer, SlotProj::Up, n)?;
        }
        if let Some(q6k) = q6k
            && down_kind == 14
        {
            Self::launch_q6k_decode(
                &self.stream,
                q6k,
                (&self.weights.layers[layer].down, &mut self.work.down),
                None,
                None,
                &self.work.gate,
                Some(&self.work.up),
                n,
            )?;
        } else {
            {
                let work = self
                    .work
                    .residual_mma3
                    .as_mut()
                    .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
                work.format = ResidualFormat::Single;
                launch!(
                    self,
                    "swiglu_quantize32_q8",
                    ((activated as u32).div_ceil(256), 1, 1),
                    &self.work.gate,
                    &self.work.up,
                    &mut work.values,
                    &mut work.scales,
                    &mut work.sums,
                    &activated,
                    &mut self.work.status
                );
            }
            self.launch_mmq_pipe32_prequantized(layer, SlotProj::Down, n)?;
        }
        Ok(())
    }

    fn gguf_slot_mmq_single(&mut self, layer: usize, proj: SlotProj, n: i32) -> Result<()> {
        let count = n * self.weights.layers[layer].output.width;
        {
            let work = self
                .work
                .residual_mma3
                .as_mut()
                .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
            work.format = ResidualFormat::Single;
            launch!(
                self,
                "quantize32_q8",
                ((count as u32).div_ceil(256), 1, 1),
                &self.work.attended,
                &mut work.values,
                &mut work.scales,
                &mut work.sums,
                &count,
                &mut self.work.status
            );
        }
        self.launch_mmq_pipe32_prequantized(layer, proj, n)
    }

    fn quantize_slot_q8_from_normalized(&mut self, count: i32) -> Result<()> {
        let work = self
            .work
            .residual_mma3
            .as_mut()
            .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
        work.format = ResidualFormat::Single;
        launch!(
            self,
            "quantize32_q8",
            ((count as u32).div_ceil(256), 1, 1),
            &self.work.normalized,
            &mut work.values,
            &mut work.scales,
            &mut work.sums,
            &count,
            &mut self.work.status
        );
        Ok(())
    }

    fn launch_mmq_pipe32_prequantized(
        &mut self,
        layer: usize,
        proj: SlotProj,
        tokens: i32,
    ) -> Result<()> {
        let l = &self.weights.layers[layer];
        let t = match proj {
            SlotProj::Q => &l.q,
            SlotProj::K => &l.k,
            SlotProj::V => &l.v,
            SlotProj::Output => &l.output,
            SlotProj::Gate => l.gate.as_ref().unwrap(),
            SlotProj::Up => &l.up,
            SlotProj::Down => &l.down,
        };
        let out = match proj {
            SlotProj::Q => &mut self.work.q,
            SlotProj::K => &mut self.work.k,
            SlotProj::V => &mut self.work.v,
            SlotProj::Output => &mut self.work.projected,
            SlotProj::Gate => &mut self.work.gate,
            SlotProj::Up => &mut self.work.up,
            SlotProj::Down => &mut self.work.down,
        };
        let work = self
            .work
            .residual_mma3
            .as_ref()
            .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
        let groups = self.work.groups.as_ref().unwrap_or(&self.work.ids);
        let row_tiles = (t.rows as u32).div_ceil(128);
        let col_tiles = (tokens as u32).div_ceil(32);
        let used = self.weights.spec.used as i32;
        let zero = 0i32;
        let major = i32::from(matches!(proj, SlotProj::Down));
        launch_shared!(
            self,
            "mmq_c1_pipe32",
            (row_tiles, col_tiles, 1); 256,
            &t.bytes,
            &t.kind,
            &work.values,
            &work.scales,
            &work.sums,
            out,
            &t.width,
            &t.rows,
            &tokens,
            groups,
            &used,
            &zero,
            &major,
            &mut self.work.status
        );
        Ok(())
    }

    #[cfg(feature = "qtip-research")]
    fn compile_plt1_slot_runtime(&self) -> Result<Option<Plt1SlotRuntime>> {
        let Some(plt1) = &self.plt1_hyb else {
            return Ok(None);
        };
        let s = &self.weights.spec;
        if !plt1.folded_rmsnorm
            || s.width % 256 != 0
            || s.width > 4096
            || s.dim != 128
            || s.heads % 2 != 0
            || self.weights.rope_factors.is_some()
        {
            return Ok(None);
        }
        let eligible = self.weights.layers.iter().zip(&plt1.layers).all(|(l, pl)| {
            !pl.moe_ffn
                && l.q_norm.is_some()
                && l.k_norm.is_some()
                && (pl.q.desc.flags & tensor_flags::SKIP_IN_RHT) != 0
                && pl.q.desc.flags == pl.k.desc.flags
                && pl.q.desc.flags == pl.v.desc.flags
                && pl.q.desc.pair_bits == pl.k.desc.pair_bits
                && pl.q.desc.pair_bits == pl.v.desc.pair_bits
                && (pl.gate.desc.flags & tensor_flags::SKIP_IN_RHT) != 0
                && pl.gate.desc.flags == pl.up.desc.flags
                && pl.gate.desc.pair_bits == pl.up.desc.pair_bits
        });
        if !eligible {
            return Ok(None);
        }

        let state_bits: u32 = self
            .plt1_path
            .as_ref()
            .and_then(|path| {
                use std::io::{Read, Seek, SeekFrom};
                if plt1.index.header.flags == 0 {
                    return None;
                }
                let sec = plt1
                    .index
                    .sections
                    .iter()
                    .find(|sec| sec.kind == SectionKind::MetadataJson)?;
                let mut f = std::fs::File::open(path).ok()?;
                f.seek(SeekFrom::Start(sec.offset)).ok()?;
                let mut buf = vec![0u8; sec.size as usize];
                f.read_exact(&mut buf).ok()?;
                let v: serde_json::Value = serde_json::from_slice(&buf).ok()?;
                v.get("state_bits")?.as_u64().map(|n| n as u32)
            })
            .unwrap_or(12);

        let ctx = self.stream.context();
        let sm_count = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .map(|n| (n as usize).max(1))
            .unwrap_or(170);
        let arch_flag = format!(
            "--gpu-architecture=compute_{}{}",
            self.compute_cap.0, self.compute_cap.1
        );

        let mut kernel_keys = Vec::new();
        let mut max_split_elems = 1usize;
        let mut max_cols = s.width;
        for pl in &plt1.layers {
            for t in [&pl.q, &pl.k, &pl.v, &pl.o, &pl.gate, &pl.up, &pl.down] {
                let skip_in = (t.desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
                let skip_out = (t.desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
                let k = (t.desc.pair_bits, skip_in, skip_out);
                if !kernel_keys.contains(&k) {
                    kernel_keys.push(k);
                }
                max_cols = max_cols.max(t.desc.cols as usize);
            }
            let qkv_rows = (pl.q.desc.rows + pl.k.desc.rows + pl.v.desc.rows) as usize;
            let gu_rows = (pl.gate.desc.rows + pl.up.desc.rows) as usize;
            for (rows, cols) in [
                (qkv_rows, pl.q.desc.cols as usize),
                (pl.o.desc.rows as usize, pl.o.desc.cols as usize),
                (gu_rows, pl.gate.desc.cols as usize),
                (pl.down.desc.rows as usize, pl.down.desc.cols as usize),
            ] {
                let rb = rows / 256;
                let chunks = cols / 256;
                let sp = (sm_count * 3 / rb.max(1)).clamp(1, chunks);
                max_split_elems = max_split_elems.max(sp * MAX_ROWS * rows);
            }
        }

        let mut sets = HashMap::new();
        let mut swiglu_prep_fn = None;
        const HYB_COALESCED_EXT: &str = r#"
extern "C" __global__ void __launch_bounds__(512)
slot_hyb_prepacked_coalesced(HYB_SMALL_K_MULTI_PARAMS) {
#if HYB_B == 6
    int row_block = blockIdx.x;
    const unsigned *tiles = t0, *lut_global = l0;
    const float *row_signs = r0;
    float *y = y0;
    float scale = s0;
    int rows = rows0;
    if (row_block >= rb0) {
        row_block -= rb0;
        tiles = t1; lut_global = l1; row_signs = r1; y = y1; scale = s1; rows = rows1;
        if (row_block >= rb1) {
            row_block -= rb1;
            tiles = t2; lut_global = l2; row_signs = r2; y = y2; scale = s2; rows = rows2;
        }
    }
    const int total_rows = gridDim.x * HYB_CHUNK;
    const int split = blockIdx.y;
    const int global_row_block = blockIdx.x;

    __shared__ unsigned xs_h2[HYB_MAX_K][HYB_CHUNK / 2 + 4];
    __shared__ float partial[HYB_MAX_K][HYB_CHUNK];

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const unsigned reg_lut = __ldg(lut_global + lane);

    const int col_tiles = cols / HYB_TILE;
    const int total_chunks = cols / HYB_CHUNK;
    const int ch0 = split * chunks_per_split;
    const int ch1 = min(ch0 + chunks_per_split, total_chunks);

    const int group = row_block * HYB_FUSED_WARPS + warp;
    const int bit = lane * 4 * HYB_B;
    const int w0_idx = (bit / 32) % HYB_WORDS;
    const int w1_idx = (w0_idx + 1) % HYB_WORDS;
    const int w2_idx = (w0_idx + 2) % HYB_WORDS;
    const int shift = bit & 31;

    const unsigned *base = tiles + (size_t)group * col_tiles * HYB_WORDS;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if HYB_MAX_K > 8
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    const bool has_hi = tokens > 8;
#endif

    for (int ch = ch0; ch < ch1; ++ch) {
        const int c = ch * HYB_CHUNK;
        if (warp < tokens) {
            const unsigned *xh = reinterpret_cast<const unsigned *>(x) + ((size_t)warp * cols + c) / 2;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                xs_h2[warp][lane + 32 * e] = __ldg(xh + lane + 32 * e);
            }
        }
        __syncthreads();

        auto mma_tile6 = [&](unsigned src_reg, int off, int tile_in_chunk) {
            const unsigned r0_w = __shfl_sync(0xffffffffu, src_reg, (off + w0_idx) & 31);
            const unsigned r1_w = __shfl_sync(0xffffffffu, src_reg, (off + w1_idx) & 31);
            const unsigned r2_w = __shfl_sync(0xffffffffu, src_reg, (off + w2_idx) & 31);
            const unsigned bits0 = __funnelshift_r(r0_w, r1_w, shift);
            const unsigned bits1 = __funnelshift_r(r1_w, r2_w, shift);
            unsigned a[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const unsigned state = (p < 3)
                    ? ((bits0 >> (p * 6)) & HYB_STATE_MASK)
                    : (((bits0 >> 18) | (bits1 << 14)) & HYB_STATE_MASK);
                const unsigned h = state * HYB_HASH_MULT;
                a[p] = __shfl_sync(0xffffffffu, reg_lut, (h >> 5) & 31u) ^ (h & 0x80008000u);
            }
            const int xoff = tile_in_chunk * 8 + tid;
            const unsigned b0 = (group_id < tokens) ? xs_h2[group_id][xoff] : 0u;
            const unsigned b1 = (group_id < tokens) ? xs_h2[group_id][xoff + 4] : 0u;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#if HYB_MAX_K > 8
            if (has_hi) {
                const int g_hi = 8 + group_id;
                const unsigned b2 = (g_hi < tokens) ? xs_h2[g_hi][xoff] : 0u;
                const unsigned b3 = (g_hi < tokens) ? xs_h2[g_hi][xoff + 4] : 0u;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(e0), "+f"(e1), "+f"(e2), "+f"(e3)
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b2), "r"(b3));
            }
#endif
        };

        const unsigned *cbase = base + (size_t)ch * 384 + lane;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const unsigned *qbase = cbase + q * 96;
            const unsigned cw0 = __ldg(qbase);
            const unsigned cw1 = __ldg(qbase + 32);
            const unsigned cw2 = __ldg(qbase + 64);
            const int t_idx = q * 4;
            mma_tile6(cw0, 0, t_idx + 0);
            mma_tile6((lane >= 24) ? cw0 : cw1, 24, t_idx + 1);
            mma_tile6((lane >= 16) ? cw1 : cw2, 16, t_idx + 2);
            mma_tile6(cw2, 8, t_idx + 3);
        }
        __syncthreads();
    }

    const int tok0 = 2 * tid;
    const int tok1 = tok0 + 1;
    if (tok0 < tokens) {
        partial[tok0][warp * HYB_TILE + group_id] = d0;
        partial[tok0][warp * HYB_TILE + group_id + 8] = d2;
    }
    if (tok1 < tokens) {
        partial[tok1][warp * HYB_TILE + group_id] = d1;
        partial[tok1][warp * HYB_TILE + group_id + 8] = d3;
    }
#if HYB_MAX_K > 8
    if (has_hi) {
        if (8 + tok0 < tokens) {
            partial[8 + tok0][warp * HYB_TILE + group_id] = e0;
            partial[8 + tok0][warp * HYB_TILE + group_id + 8] = e2;
        }
        if (8 + tok1 < tokens) {
            partial[8 + tok1][warp * HYB_TILE + group_id] = e1;
            partial[8 + tok1][warp * HYB_TILE + group_id + 8] = e3;
        }
    }
#endif
    __syncthreads();

    if (warp < tokens) {
        float v[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] = partial[warp][lane + 32 * e];
        }
#if !HYB_SKIP_OUT_RHT
        hyb_fwht256_warp(v);
#endif
        if (gridDim.y == 1) {
            float *yt = y + (size_t)warp * rows;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row_block * HYB_CHUNK + lane + 32 * e;
#if !HYB_SKIP_OUT_RHT
                yt[row] = v[e] * __ldg(row_signs + row) * scale;
#else
                yt[row] = v[e] * scale;
#endif
            }
        } else {
            float *pt = partials + ((size_t)split * tokens + warp) * total_rows
                + global_row_block * HYB_CHUNK;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int local_r = lane + 32 * e;
#if !HYB_SKIP_OUT_RHT
                const int row = row_block * HYB_CHUNK + local_r;
                pt[local_r] = v[e] * __ldg(row_signs + row) * scale;
#else
                pt[local_r] = v[e] * scale;
#endif
            }
        }
    }
#else
    hyb_small_k_multi_body<false, true>(HYB_SMALL_K_MULTI_ARGS);
#endif
}
"#;
        for (pair_bits, skip_in, skip_out) in kernel_keys {
            let load_k =
                |max_k: u32, need_sw: bool| -> Result<(CudaFunction, Option<CudaFunction>)> {
                    let src = format!(
                        "#define HYB_L {state_bits}\n#define HYB_B {pair_bits}\n#define HYB_Q 5\n#define HYB_UNROLL 4\n\
                         #define HYB_SKIP_IN_RHT {}\n#define HYB_SKIP_OUT_RHT {}\n\
                         #define HYB_MAX_K {max_k}\n#define HYB_VEC_K 8\n{}\n{HYB_COALESCED_EXT}",
                        usize::from(skip_in),
                        usize::from(skip_out),
                        include_str!("../qtip/hyb_matvec.cu")
                    );
                    let ptx = cache::compile(
                        self.kernel_cache_dir.as_deref(),
                        &src,
                        CompileOptions {
                            options: vec![arch_flag.clone()],
                            ..Default::default()
                        },
                    )?;
                    let module = ctx.load_module(ptx).map_err(failure)?;
                    let pre = module
                        .load_function("slot_hyb_prepacked_coalesced")
                        .map_err(failure)?;
                    let sw = if need_sw {
                        Some(
                            module
                                .load_function("hyb_splitk_swiglu_prep_b1")
                                .map_err(failure)?,
                        )
                    } else {
                        None
                    };
                    Ok((pre, sw))
                };
            let (k8_prepacked, sw) = load_k(8, swiglu_prep_fn.is_none())?;
            if let Some(sw) = sw {
                swiglu_prep_fn = Some(sw);
            }
            let (k16_prepacked, _) = load_k(16, false)?;
            sets.insert(
                (pair_bits, skip_in, skip_out),
                Plt1PrepackedSet {
                    k8_prepacked,
                    k16_prepacked,
                },
            );
        }

        let fused_ptx = cache::compile(
            self.kernel_cache_dir.as_deref(),
            PLT1_FUSED_SLOT_CUDA_SRC,
            CompileOptions {
                fmad: Some(false),
                arch: None,
                options: vec![arch_flag],
                ..Default::default()
            },
        )?;
        let fused_mod = ctx.load_module(fused_ptx).map_err(failure)?;

        Ok(Some(Plt1SlotRuntime {
            sets,
            swiglu_prep_fn: swiglu_prep_fn
                .ok_or_else(|| failure("missing hyb_splitk_swiglu_prep_b1"))?,
            prep_f16x2_fn: fused_mod
                .load_function("slot_prep_f16x2")
                .map_err(failure)?,
            splitk_qkv_rope_fn: fused_mod
                .load_function("slot_splitk_qkv_rope_cache_f16")
                .map_err(failure)?,
            combine_o_prep_fn: fused_mod
                .load_function("slot_combine_rows_o_prep")
                .map_err(failure)?,
            splitk_res_norm_prep_fn: fused_mod
                .load_function("slot_splitk_residual_unit_norm_prep")
                .map_err(failure)?,
            partials: self.stream.alloc_zeros(max_split_elems).map_err(failure)?,
            xr_h2: self
                .stream
                .alloc_zeros(MAX_ROWS * (max_cols / 2))
                .map_err(failure)?,
            sm_count,
        }))
    }

    fn compile_q6k_slot_kernels(&self) -> Result<Option<Q6kSlotKernels>> {
        #[cfg(feature = "qtip-research")]
        if self.plt1_hyb.is_some() || self.qtip.is_some() {
            return Ok(None);
        }
        if self.compute_cap.0 < 8 {
            return Ok(None);
        }
        let mut max_split_elems = 2usize * 1024 * 1024;
        let mut max_f16_elems = 1usize;
        let mut max_cols = self.weights.spec.width.max(self.weights.spec.hidden);
        if let Some(out) = &self.weights.output {
            max_cols = max_cols.max(out.width as usize);
        }
        let has_q6k = self.weights.layers.iter().any(|l| {
            let gate_q6 = l.gate.as_ref().is_some_and(|g| g.kind == 14);
            let qkv_rows = (l.q.rows + l.k.rows + l.v.rows) as usize;
            let gu_rows = l.gate.as_ref().map_or(0, |g| (g.rows + l.up.rows) as usize);
            for (rows, width) in [
                (qkv_rows, l.q.width as usize),
                (l.output.rows as usize, l.output.width as usize),
                (gu_rows, l.up.width as usize),
                (l.down.rows as usize, l.down.width as usize),
            ] {
                max_cols = max_cols.max(width);
                if rows > 0 && width >= 256 {
                    let rb = rows.div_ceil(128);
                    let sbs = width / 256;
                    let sp = (510usize / rb.max(1)).clamp(1, sbs);
                    max_split_elems = max_split_elems.max(sp * MAX_ROWS * rows);
                }
            }
            for t in [&l.q, &l.k, &l.v, &l.output, &l.up, &l.down]
                .into_iter()
                .chain(l.gate.as_ref())
            {
                if t.kind == 14 {
                    max_f16_elems = max_f16_elems.max(t.rows as usize * t.width as usize);
                }
            }
            l.q.kind == 14
                || l.k.kind == 14
                || l.v.kind == 14
                || l.output.kind == 14
                || gate_q6
                || l.up.kind == 14
                || l.down.kind == 14
        }) || self
            .weights
            .output
            .as_ref()
            .is_some_and(|t| t.kind == 14);
        if !has_q6k {
            return Ok(None);
        }
        let arch_flag = format!(
            "--gpu-architecture=compute_{}{}",
            self.compute_cap.0, self.compute_cap.1
        );
        let ptx = cache::compile(
            self.kernel_cache_dir.as_deref(),
            Q6K_SLOT_CUDA_SRC,
            CompileOptions {
                fmad: Some(false),
                arch: None,
                options: vec![arch_flag],
                ..Default::default()
            },
        )?;
        let module = self.stream.context().load_module(ptx).map_err(failure)?;
        let partials = self
            .stream
            .alloc_zeros(max_split_elems)
            .map_err(failure)?;
        let f16_scratch = Some(self.stream.alloc_zeros(max_f16_elems).map_err(failure)?);
        let max_blks = max_cols.div_ceil(32).max(1);
        let x_qs4 = self
            .stream
            .alloc_zeros(max_blks * 8 * MAX_ROWS)
            .map_err(failure)?;
        let x_d = self
            .stream
            .alloc_zeros(max_blks * MAX_ROWS)
            .map_err(failure)?;
        let all_q6k = self.weights.layers.iter().all(|l| {
            l.gate.as_ref().is_some_and(|g| {
                [&l.q, &l.k, &l.v, &l.output, g, &l.up, &l.down]
                    .into_iter()
                    .all(|t| t.kind == 14)
            })
        });
        Ok(Some(Q6kSlotKernels {
            all_q6k,
            warp_multi4: module.load_function("q6k_warp_multi4").map_err(failure)?,
            mma128_splitk: module.load_function("q6k_mma128_splitk").map_err(failure)?,
            splitk_reduce_multi: module
                .load_function("q6k_splitk_reduce_multi")
                .map_err(failure)?,
            dequant_f16: module.load_function("q6k_dequant_f16").map_err(failure)?,
            prefill_small64: module.load_function("q6k_prefill_small16").map_err(failure)?,
            dp4a_multi1: module.load_function("q6k_dp4a_multi1").map_err(failure)?,
            dp4a_multi2: module.load_function("q6k_dp4a_multi2").map_err(failure)?,
            dp4a_multi4: module.load_function("q6k_dp4a_multi4").map_err(failure)?,
            dp4a_multi8: module.load_function("q6k_dp4a_multi8").map_err(failure)?,
            dp4a_multi16: module.load_function("q6k_dp4a_multi16").map_err(failure)?,
            rmsnorm_q8_1: module
                .load_function("slot_q6k_rmsnorm_q8_1")
                .map_err(failure)?,
            res_rmsnorm_q8_1: module
                .load_function("slot_q6k_res_rmsnorm_q8_1")
                .map_err(failure)?,
            combine_o_q8_1: module
                .load_function("slot_q6k_combine_o_q8_1")
                .map_err(failure)?,
            swiglu_q8_1: module
                .load_function("slot_q6k_swiglu_q8_1")
                .map_err(failure)?,
            partials,
            f16_scratch,
            x_qs4,
            x_d,
        }))
    }

    fn slot_state(&self, slot: usize) -> Result<&crate::reference::state::State> {
        if slot == self.active_slot {
            return Ok(&self.state);
        }
        self.parked
            .get(slot)
            .and_then(Option::as_ref)
            .map(|parked| &parked.state)
            .ok_or_else(|| invalid("slot out of range"))
    }

    fn slot_state_mut(&mut self, slot: usize) -> Result<&mut crate::reference::state::State> {
        if slot == self.active_slot {
            return Ok(&mut self.state);
        }
        self.parked
            .get_mut(slot)
            .and_then(Option::as_mut)
            .map(|parked| &mut parked.state)
            .ok_or_else(|| invalid("slot out of range"))
    }

    /// As `State::begin` and the prefix-cache bookkeeping of `evaluate_inner`.
    fn mark_slot_evaluating(&mut self, slot: usize, position: usize) -> Result<()> {
        if let Some(sb) = &mut self.slot_batch
            && let Some(lp) = sb.live_prompts.get_mut(slot)
            && position < lp.len()
        {
            lp.truncate(position);
        }
        let (state, prefix, decode) = if slot == self.active_slot {
            (&mut self.state, self.prefix.as_mut(), self.decode.as_mut())
        } else {
            let parked = self.parked[slot]
                .as_mut()
                .ok_or_else(|| invalid("slot out of range"))?;
            (&mut parked.state, parked.prefix.as_mut(), parked.decode.as_mut())
        };
        state.valid = false;
        state.failed = true;
        if let Some(prefix) = prefix {
            prefix.overwrite(position);
        }
        if let Some(decode) = decode {
            decode.sampled = None;
        }
        Ok(())
    }

    /// Uploads positions and (when the slot list changed) per-layer cache address tables.
    fn prepare_slot_batch(&mut self, rows: &[SlotToken], bucket_chunks: bool) -> Result<()> {
        self.ensure_slot_batch_init()?;
        let n = rows.len();
        let layers = self.keys.len();
        let longest = rows.iter().map(|r| r.position as usize + 1).max().unwrap_or(1);
        let prefix_len = self.shared_slot_prefix(rows);
        let prefix_chunks = if prefix_len > 0 {
            prefix_len.div_ceil(PREFIX_CHUNK_KEYS).clamp(1, MAX_PREFIX_CHUNKS)
        } else {
            0
        };
        let raw_chunks = (longest - prefix_len)
            .div_ceil(CHUNK_KEYS)
            .clamp(1, MAX_CHUNKS - prefix_chunks);
        let chunks = if bucket_chunks {
            raw_chunks
                .next_multiple_of(4)
                .clamp(1, MAX_CHUNKS - prefix_chunks)
        } else {
            raw_chunks
        };
        let mut cur_slots = Vec::with_capacity(n);
        for row in rows {
            let k0 = if row.slot == self.active_slot {
                self.keys[0].device_address(&self.stream)
            } else {
                let parked = self.parked[row.slot]
                    .as_ref()
                    .ok_or_else(|| invalid("slot out of range"))?;
                parked.keys[0].device_address(&self.stream)
            };
            cur_slots.push((row.slot, k0));
        }
        let need_tables = self.slot_batch.as_ref().unwrap().last_slots != cur_slots;
        let mut keys = Vec::new();
        let mut values = Vec::new();
        if need_tables {
            keys.resize(layers * n, 0u64);
            values.resize(layers * n, 0u64);
            for (r, row) in rows.iter().enumerate() {
                let (k, v) = if row.slot == self.active_slot {
                    (&self.keys, &self.values)
                } else {
                    let parked = self.parked[row.slot]
                        .as_ref()
                        .ok_or_else(|| invalid("slot out of range"))?;
                    (&parked.keys, &parked.values)
                };
                for layer in 0..layers {
                    keys[layer * n + r] = k[layer].device_address(&self.stream);
                    values[layer * n + r] = v[layer].device_address(&self.stream);
                }
            }
        }
        let positions: Vec<i32> = rows.iter().map(|r| r.position as i32).collect();
        let batch = self.slot_batch.as_mut().unwrap();
        batch.chunks = chunks as i32;
        batch.prefix_len = prefix_len as i32;
        batch.prefix_chunks = prefix_chunks as i32;
        self.stream
            .memcpy_htod(&positions, &mut batch.positions.slice_mut(..n))
            .map_err(failure)?;
        if need_tables {
            self.stream
                .memcpy_htod(&keys, &mut batch.keys.slice_mut(..layers * n))
                .map_err(failure)?;
            self.stream
                .memcpy_htod(&values, &mut batch.values.slice_mut(..layers * n))
                .map_err(failure)?;
            batch.last_slots = cur_slots;
        }
        Ok(())
    }

    /// The batched LM head and argmax buffers of `verify_chain_tail`.
    pub(super) fn ensure_slot_batch_outputs(&mut self) -> Result<()> {
        let vocabulary = self.weights.spec.info.vocab_tokens as usize;
        let mut reallocated = false;
        if self
            .work
            .batch_logits
            .as_ref()
            .is_none_or(|l| l.len() < MAX_ROWS * vocabulary)
        {
            self.work.batch_logits =
                Some(self.stream.alloc_zeros(MAX_ROWS * vocabulary).map_err(failure)?);
            reallocated = true;
        }
        if self.work.batch_tokens.as_ref().is_none_or(|t| t.len() < MAX_ROWS) {
            self.work.batch_tokens = Some(self.stream.alloc_zeros(MAX_ROWS).map_err(failure)?);
            reallocated = true;
        }
        if reallocated && let Some(sb) = &mut self.slot_batch {
            sb.clear_graphs();
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum SlotProj {
    Q,
    K,
    V,
    Output,
    Gate,
    Up,
    Down,
}
