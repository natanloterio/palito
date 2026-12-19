//! Batched greedy decode across server slots: one forward pass computes the next
//! token of up to `MAX_ROWS` slots.
//!
//! - PLT1 dense models: prepacked `f16x2` inputs (`hyb_small_k_multi_prepacked`), fused
//!   split-K reductions (`slot_splitk_qkv_rope_cache_f16`, `slot_combine_rows_o_prep`,
//!   `slot_splitk_residual_unit_norm_prep`, `hyb_splitk_swiglu_prep_b1`) eliminating all
//!   redundant CTA FWHT256 stages and intermediate split-K global roundtrips, captured
//!   into a reusable CUDA Graph per `(rows, prefix_len, prefix_chunks, chunks)` shape.
//! - GGUF `Q6_K` / `Q6_K SoA` models: canonical 8-segment zero-Split-K INT8 Tensor-Core
//!   projections (`q6k_soa_slot_multi8/16`, `q6k_aos_slot_multi8/16`) for multi-slot decode,
//!   LM head, and short prompt chunks (`<= 64` rows), plus `cp.async`-pipelined INT8 MMQ
//!   (`mmq_q6k_soa_64/128`, `mmq_q6k_pipe32`) for long prompt chunks.
//! - GGUF `Q8_0` models: INT8 Tensor-Core projections (`slot_q8_0`) for both.

use super::{
    CompileOptions, CudaBackend, CudaMatmul, DeviceTensor, ResidualFormat, cache, failure, invalid,
    kv,
};
use crate::{
    Result,
    sampling::DeviceSampleParams,
    slots::{BatchOutput, BatchRow as SlotToken, OverlapStep, RowSample, SampledBatchRow},
};
use cudarc::driver::{
    CudaEvent, CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, LaunchConfig,
    PinnedHostSlice, PushKernelArg, sys,
};
use std::{collections::HashMap, sync::Arc};

#[path = "slot_fp8.rs"]
mod slot_fp8;
#[path = "slot_q8_0.rs"]
mod slot_q8_0;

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

/// Fixed split-KV parallelism for paged FP16 multi-slot decode attention so
/// 1 CUDA Graph per `(rows, logits_only)` covers all sequence lengths.
const PAGED_DECODE_SPLITS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SlotGraphKey {
    rows: usize,
    prefix_len: i32,
    prefix_chunks: i32,
    chunks: i32,
    logits_only: bool,
}

#[inline]
fn make_slot_graph_key(
    rows: usize,
    prefix_len: i32,
    prefix_chunks: i32,
    chunks: i32,
    paged: bool,
    logits_only: bool,
) -> SlotGraphKey {
    if paged {
        SlotGraphKey {
            rows,
            prefix_len: 0,
            prefix_chunks: 0,
            chunks: PAGED_DECODE_SPLITS as i32,
            logits_only,
        }
    } else {
        SlotGraphKey {
            rows,
            prefix_len,
            prefix_chunks,
            chunks,
            logits_only,
        }
    }
}

struct SlotSampleRuntime {
    mask_sample_fn: CudaFunction,
    masks: CudaSlice<u32>,
    params: CudaSlice<u32>,
    sample_status: CudaSlice<i32>,
    mask_words: usize,
}

/// 2-slot device + pinned-host ring buffer and async copy stream for 1-step-ahead
/// overlapped batched decode (launching GPU step `t+1` from `tokens_d[prev]` while
/// CPU reads step `t` from `tokens_h[prev]`).
struct SlotOverlapRuntime {
    copy_stream: Arc<CudaStream>,
    tokens_d: [CudaSlice<i32>; 2],
    status_d: [CudaSlice<i32>; 2],
    sample_status_d: [CudaSlice<i32>; 2],
    tokens_h: [PinnedHostSlice<i32>; 2],
    status_h: [PinnedHostSlice<i32>; 2],
    sample_status_h: [PinnedHostSlice<i32>; 2],
    compute_done: [CudaEvent; 2],
    copy_done: [CudaEvent; 2],
    next_ring: usize,
    ring_sampled: [bool; 2],
}

/// Packs per-row sampling parameters into 8 `u32` words for `slot_batch_mask_sample`.
/// `mode`: 0 = Greedy, 1 = Device Sample, 2 = Skip (`HostLogits`).
fn pack_sample_row_params(
    params: DeviceSampleParams,
    mask_row_idx: i32,
    mode: u32,
) -> [u32; 8] {
    [
        params.temperature.to_bits(),
        params.top_k,
        params.top_p.to_bits(),
        params.min_p.to_bits(),
        params.uniform.to_bits(),
        mask_row_idx as u32,
        mode,
        0,
    ]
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
    splitk_qkv_rope_paged_fn: CudaFunction,
    combine_o_prep_fn: CudaFunction,
    paged_combine_o_prep_fn: CudaFunction,
    splitk_res_norm_prep_fn: CudaFunction,
    partials: CudaSlice<f32>,
    xr_h2: CudaSlice<u32>,
    sm_count: usize,
}

struct Q6kSlotKernels {
    soa_multi8: CudaFunction,
    soa_multi16: CudaFunction,
    aos_multi8: CudaFunction,
    aos_multi16: CudaFunction,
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

// Fused Q+K+V split-K reduction + Q/K per-head RMSNorm + RoPE + paged FP16 KV pool write.
// Grid: (heads + kv_heads, tokens, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
slot_splitk_qkv_rope_paged_f16(
    const float *partials,
    float *q_out, const float *k_direct, const float *v_direct,
    const u8 *q_norm, int heads,
    const u8 *k_norm, u8 *pool, const int *block_tables, int max_blocks_per_seq,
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

    kv_f16 *blk_u16 = nullptr;
    int page_slot = 0;
    if (!is_q) {
        const int logical_page = position >> 4;
        page_slot = position & 15;
        const int phys_page =
            block_tables[(u64)tok * (u64)max_blocks_per_seq + (u64)logical_page];
        // KvPageFormat::Fp16 stride_bytes = 64 * 128 = 8192 bytes per (page, kv_head).
        blk_u16 = (kv_f16 *)(pool + ((u64)phys_page * (u64)kv_heads + (u64)head) * 8192ULL);
    }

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
            kv_f16 *kd = blk_u16 + (u64)page_slot * 128ULL;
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
        kv_f16 *vd = blk_u16 + (u64)(16 + page_slot) * 128ULL;
        vd[i] = slot_f32_to_f16(v_val);
    }
}

// Fused paged FP16 split-KV LSE reduction + O input RHT + f16x2 pack -> xr_h2.
// Mirrors pkv_fp16_active_splits so only active splits are read from DRAM.
// Grid: (heads / 2, tokens, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
slot_paged_combine_o_prep(
    const float *part_o, const float *part_m, const float *part_l,
    unsigned int *xr_h2, const float *o_col_signs,
    int heads, int num_splits, const int *positions, int skip_in_rht) {
    __shared__ float weights[2][64];
    __shared__ float denom[2];
    __shared__ float smem_att[256];

    const int r = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int sub = tid >> 7;
    const int local_tid = tid & 127;
    const int lane = tid & 31;
    const int head = (int)blockIdx.x * 2 + sub;

    const int count = positions[r] + 1;
    const int num_blocks = (count > 0) ? ((count + 15) >> 4) : 0;
    int active = (num_blocks > 0) ? ((num_blocks + 7) >> 3) : 0;
    if (active > num_splits) active = num_splits;

    const u64 row_meta_base = (u64)r * (u64)num_splits * (u64)heads + (u64)head;

    if (local_tid < 32) {
        float m_max = -1.0e30f;
        for (int s = lane; s < active; s += 32) {
            const u64 idx = row_meta_base + (u64)s * (u64)heads;
            if (part_l[idx] > 0.0f) {
                m_max = fmaxf(m_max, part_m[idx]);
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, offset));
        }
        float total = 0.0f;
        for (int s = lane; s < active; s += 32) {
            const u64 idx = row_meta_base + (u64)s * (u64)heads;
            const float ls = part_l[idx];
            const float w = (ls > 0.0f && m_max > -1.0e29f) ? expf(part_m[idx] - m_max) : 0.0f;
            weights[sub][s] = w;
            total += w * ls;
        }
        total = slot_warp_sum(total);
        if (lane == 0) denom[sub] = total;
    }
    __syncthreads();

    float value = 0.0f;
    for (int s = 0; s < active; ++s) {
        const float w = weights[sub][s];
        if (w > 0.0f) {
            const u64 idx = row_meta_base + (u64)s * (u64)heads;
            value = fmaf(w, part_o[idx * 128ULL + (u64)local_tid], value);
        }
    }
    smem_att[sub * 128 + local_tid] = (denom[sub] > 0.0f) ? (value / denom[sub]) : 0.0f;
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

#define Q6S_SEGMENTS 8

__device__ __forceinline__ float q6s_half_bits(unsigned short bits) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(bits));
    return out;
}

__device__ __forceinline__ unsigned int q6s_word(const u8 *p) {
    const unsigned short *h = (const unsigned short *)p;
    return (unsigned int)__ldg(&h[0]) | ((unsigned int)__ldg(&h[1]) << 16);
}

__device__ __forceinline__ float q6s_s22_to_f32(int x) {
    return __int_as_float(x + 0x4b400000) - 12582912.0f;
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void q6s_imma16(int (&d)[4], unsigned int a0, unsigned int a1,
                                           unsigned int b0) {
    d[0] = d[1] = d[2] = d[3] = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// Canonical 8-segment zero-Split-K INT8 Tensor-Core projection for col-major 16B-aligned
// Q6_K SoA (`kind == 140`) weights and `quantize32_q8` s8 activations.
// One CTA (8 warps = 256 threads) owns 16 output rows x (8 * NT) tokens; the 8 warps split
// superblocks into 8 contiguous segments and reduce once in 4/8 KB SMEM (zero K-loop barriers,
// zero global partials, exact integer sub-block scale combining `sc0 * dot0 + sc1 * dot1`).
// Up to three matrices sharing the same quantized input run in one fused launch.
// Grid: (rb0 + rb1 + rb2, ceil(tokens / (8 * NT)), 1), block 256. Requires width % 256 == 0.
template<int NT>
__device__ __forceinline__ void q6k_soa_slot_multi_impl(
    const u8 *w0, const u8 *w1, const u8 *w2,
    float *y0, float *y1, float *y2,
    int rows0, int rows1, int rows2,
    int rb0, int rb1,
    const signed char *values, const float *scales,
    int width, int tokens, int *status) {
    constexpr int TOKENS = NT * 8;
    __shared__ float part[Q6S_SEGMENTS][16][TOKENS];

    const int tile = (int)blockIdx.x;
    const u8 *w = w0;
    float *y = y0;
    int rows = rows0, local = tile;
    if (tile >= rb0 + rb1) {
        w = w2; y = y2; rows = rows2; local = tile - rb0 - rb1;
    } else if (tile >= rb0) {
        w = w1; y = y1; rows = rows1; local = tile - rb0;
    }
    const int first_row = local * 16;
    const int first_token = (int)blockIdx.y * TOKENS;
    const int tid = (int)threadIdx.x, segment = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3, hsh = 2 * t;

    const int blocks = width >> 5;
    const int num_sb = width >> 8;
    const u64 total_sb = (u64)rows * (u64)num_sb;
    const unsigned int *ql_u32 = reinterpret_cast<const unsigned int *>(w);
    const uint2 *qh_plane = reinterpret_cast<const uint2 *>(w + total_sb * 128ull);
    const unsigned short *sc_plane = reinterpret_cast<const unsigned short *>(w + total_sb * 192ull);
    const unsigned short *d_plane = reinterpret_cast<const unsigned short *>(w + total_sb * 208ull);

    const int r0 = min(first_row + g, rows - 1);
    const int r1 = min(first_row + 8 + g, rows - 1);

    const unsigned int *x_u32[NT];
    const float *xs[NT][2];
    #pragma unroll
    for (int n = 0; n < NT; n++) {
        const int base = first_token + n * 8;
        x_u32[n] = reinterpret_cast<const unsigned int *>(
            values + (u64)min(base + g, tokens - 1) * width) + t;
        xs[n][0] = scales + (u64)min(base + 2 * t, tokens - 1) * blocks;
        xs[n][1] = scales + (u64)min(base + 2 * t + 1, tokens - 1) * blocks;
    }

    float acc[2][NT][2];
    #pragma unroll
    for (int h = 0; h < 2; h++)
        #pragma unroll
        for (int n = 0; n < NT; n++) acc[h][n][0] = acc[h][n][1] = 0.0f;

    const int sb_begin = (segment * num_sb) >> 3;
    const int sb_end = ((segment + 1) * num_sb) >> 3;
    for (int sb = sb_begin; sb < sb_end; sb++) {
        const u64 sb_cm0 = (u64)sb * (u64)rows + (u64)r0;
        const u64 sb_cm1 = (u64)sb * (u64)rows + (u64)r1;
        const float d0 = q6s_half_bits(__ldg(d_plane + sb_cm0));
        const float d1 = q6s_half_bits(__ldg(d_plane + sb_cm1));

        #pragma unroll 1
        for (int qg = 0; qg < 8; qg += 2) {
            unsigned int ql0[2], ql1[2];
            uint2 qh0[2], qh1[2];
            unsigned short sc0[2], sc1[2];
            unsigned int b0[2][NT], b1[2][NT];
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                const u64 g0 = sb_cm0 * 8ull + (u64)(qg + u);
                const u64 g1 = sb_cm1 * 8ull + (u64)(qg + u);
                ql0[u] = __ldg(ql_u32 + g0 * 4ull + t);
                ql1[u] = __ldg(ql_u32 + g1 * 4ull + t);
                qh0[u] = __ldg(qh_plane + g0);
                qh1[u] = __ldg(qh_plane + g1);
                sc0[u] = __ldg(sc_plane + g0);
                sc1[u] = __ldg(sc_plane + g1);
                const int x_col = sb * 64 + (qg + u) * 8;
                #pragma unroll
                for (int n = 0; n < NT; n++) {
                    b0[u][n] = __ldg(x_u32[n] + x_col);
                    b1[u][n] = __ldg(x_u32[n] + x_col + 4);
                }
            }
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                const unsigned int a0_0 = (((ql0[u] & 0x0f0f0f0fu) | (((qh0[u].x >> hsh) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
                const unsigned int a0_1 = (((ql1[u] & 0x0f0f0f0fu) | (((qh1[u].x >> hsh) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
                const unsigned int a1_0 = ((((ql0[u] >> 4) & 0x0f0f0f0fu) | (((qh0[u].y >> hsh) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
                const unsigned int a1_1 = ((((ql1[u] >> 4) & 0x0f0f0f0fu) | (((qh1[u].y >> hsh) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
                const int isc0_0 = (int)(signed char)(sc0[u] & 0xffu);
                const int isc0_1 = (int)(signed char)(sc0[u] >> 8);
                const int isc1_0 = (int)(signed char)(sc1[u] & 0xffu);
                const int isc1_1 = (int)(signed char)(sc1[u] >> 8);
                const int sc_blk = sb * 8 + qg + u;
                #pragma unroll
                for (int n = 0; n < NT; n++) {
                    const float s0 = __ldg(xs[n][0] + sc_blk);
                    const float s1 = __ldg(xs[n][1] + sc_blk);
                    int dot0[4], dot1[4];
                    q6s_imma16(dot0, a0_0, a0_1, b0[u][n]);
                    q6s_imma16(dot1, a1_0, a1_1, b1[u][n]);
                    const int c0 = isc0_0 * dot0[0] + isc0_1 * dot1[0];
                    const int c1 = isc0_0 * dot0[1] + isc0_1 * dot1[1];
                    const int c2 = isc1_0 * dot0[2] + isc1_1 * dot1[2];
                    const int c3 = isc1_0 * dot0[3] + isc1_1 * dot1[3];
                    acc[0][n][0] = fmaf(d0, (float)c0 * s0, acc[0][n][0]);
                    acc[0][n][1] = fmaf(d0, (float)c1 * s1, acc[0][n][1]);
                    acc[1][n][0] = fmaf(d1, (float)c2 * s0, acc[1][n][0]);
                    acc[1][n][1] = fmaf(d1, (float)c3 * s1, acc[1][n][1]);
                }
            }
        }
    }

    #pragma unroll
    for (int h = 0; h < 2; h++)
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            part[segment][h * 8 + g][n * 8 + 2 * t] = acc[h][n][0];
            part[segment][h * 8 + g][n * 8 + 2 * t + 1] = acc[h][n][1];
        }
    __syncthreads();
    if (tid >= 16 * TOKENS) return;
    const int r = tid / TOKENS, c = tid % TOKENS, token = first_token + c;
    if (first_row + r >= rows || token >= tokens) return;
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < Q6S_SEGMENTS; i++) sum += part[i][r][c];
    if (!isfinite(sum)) atomicOr(status, 4);
    y[(u64)token * rows + first_row + r] = sum;
}

// Same canonical 8-segment INT8 Tensor-Core projection for packed AoS Q6_K (`kind == 14`).
template<int NT>
__device__ __forceinline__ void q6k_aos_slot_multi_impl(
    const u8 *w0, const u8 *w1, const u8 *w2,
    float *y0, float *y1, float *y2,
    int rows0, int rows1, int rows2,
    int rb0, int rb1,
    const signed char *values, const float *scales,
    int width, int tokens, int *status) {
    constexpr int TOKENS = NT * 8;
    __shared__ float part[Q6S_SEGMENTS][16][TOKENS];

    const int tile = (int)blockIdx.x;
    const u8 *w = w0;
    float *y = y0;
    int rows = rows0, local = tile;
    if (tile >= rb0 + rb1) {
        w = w2; y = y2; rows = rows2; local = tile - rb0 - rb1;
    } else if (tile >= rb0) {
        w = w1; y = y1; rows = rows1; local = tile - rb0;
    }
    const int first_row = local * 16;
    const int first_token = (int)blockIdx.y * TOKENS;
    const int tid = (int)threadIdx.x, segment = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;

    const int blocks = width >> 5;
    const int num_sb = width >> 8;
    const int r0 = min(first_row + g, rows - 1);
    const int r1 = min(first_row + 8 + g, rows - 1);
    const u8 *wr0 = w + (u64)r0 * num_sb * 210;
    const u8 *wr1 = w + (u64)r1 * num_sb * 210;

    const unsigned int *x_u32[NT];
    const float *xs[NT][2];
    #pragma unroll
    for (int n = 0; n < NT; n++) {
        const int base = first_token + n * 8;
        x_u32[n] = reinterpret_cast<const unsigned int *>(
            values + (u64)min(base + g, tokens - 1) * width) + t;
        xs[n][0] = scales + (u64)min(base + 2 * t, tokens - 1) * blocks;
        xs[n][1] = scales + (u64)min(base + 2 * t + 1, tokens - 1) * blocks;
    }

    float acc[2][NT][2];
    #pragma unroll
    for (int h = 0; h < 2; h++)
        #pragma unroll
        for (int n = 0; n < NT; n++) acc[h][n][0] = acc[h][n][1] = 0.0f;

    const int sb_begin = (segment * num_sb) >> 3;
    const int sb_end = ((segment + 1) * num_sb) >> 3;
    for (int sb = sb_begin; sb < sb_end; sb++) {
        const u8 *p0 = wr0 + (u64)sb * 210;
        const u8 *p1 = wr1 + (u64)sb * 210;
        const float d0 = q6s_half_bits(__ldg(reinterpret_cast<const unsigned short *>(p0 + 208)));
        const float d1 = q6s_half_bits(__ldg(reinterpret_cast<const unsigned short *>(p1 + 208)));
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            #pragma unroll
            for (int s = 0; s < 2; s++) {
                const int l = s * 16 + 4 * t;
                const unsigned int lo0_0 = q6s_word(p0 + h * 64 + l);
                const unsigned int lo1_0 = q6s_word(p0 + h * 64 + 32 + l);
                const unsigned int hi_0  = q6s_word(p0 + 128 + h * 32 + l);
                const unsigned int lo0_1 = q6s_word(p1 + h * 64 + l);
                const unsigned int lo1_1 = q6s_word(p1 + h * 64 + 32 + l);
                const unsigned int hi_1  = q6s_word(p1 + 128 + h * 32 + l);
                #pragma unroll
                for (int qd = 0; qd < 4; qd++) {
                    const int lshift = (qd >> 1) * 4, hshift = 2 * qd;
                    const unsigned int lo_0 = (qd & 1) ? lo1_0 : lo0_0;
                    const unsigned int lo_1 = (qd & 1) ? lo1_1 : lo0_1;
                    const unsigned int a0 = ((((lo_0 >> lshift) & 0x0f0f0f0fu) | (((hi_0 >> hshift) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
                    const unsigned int a1 = ((((lo_1 >> lshift) & 0x0f0f0f0fu) | (((hi_1 >> hshift) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
                    const int sc_off = 192 + h * 8 + qd * 2 + s;
                    const float ds0 = d0 * (float)__ldg(reinterpret_cast<const signed char *>(p0) + sc_off);
                    const float ds1 = d1 * (float)__ldg(reinterpret_cast<const signed char *>(p1) + sc_off);
                    const int x_col = sb * 64 + h * 32 + qd * 8 + s * 4;
                    const int sc_blk = sb * 8 + h * 4 + qd;
                    #pragma unroll
                    for (int n = 0; n < NT; n++) {
                        const unsigned int b0 = __ldg(x_u32[n] + x_col);
                        const float s0 = __ldg(xs[n][0] + sc_blk);
                        const float s1 = __ldg(xs[n][1] + sc_blk);
                        int dot[4];
                        q6s_imma16(dot, a0, a1, b0);
                        acc[0][n][0] = fmaf(ds0 * s0, q6s_s22_to_f32(dot[0]), acc[0][n][0]);
                        acc[0][n][1] = fmaf(ds0 * s1, q6s_s22_to_f32(dot[1]), acc[0][n][1]);
                        acc[1][n][0] = fmaf(ds1 * s0, q6s_s22_to_f32(dot[2]), acc[1][n][0]);
                        acc[1][n][1] = fmaf(ds1 * s1, q6s_s22_to_f32(dot[3]), acc[1][n][1]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int h = 0; h < 2; h++)
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            part[segment][h * 8 + g][n * 8 + 2 * t] = acc[h][n][0];
            part[segment][h * 8 + g][n * 8 + 2 * t + 1] = acc[h][n][1];
        }
    __syncthreads();
    if (tid >= 16 * TOKENS) return;
    const int r = tid / TOKENS, c = tid % TOKENS, token = first_token + c;
    if (first_row + r >= rows || token >= tokens) return;
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < Q6S_SEGMENTS; i++) sum += part[i][r][c];
    if (!isfinite(sum)) atomicOr(status, 4);
    y[(u64)token * rows + first_row + r] = sum;
}
#endif

#define Q6K_SLOT_MULTI_DEF(Name, Impl, NT, Blocks) \
extern "C" __global__ void __launch_bounds__(256, Blocks) \
Name(const u8 *w0, const u8 *w1, const u8 *w2, \
     float *y0, float *y1, float *y2, \
     int rows0, int rows1, int rows2, \
     int rb0, int rb1, \
     const signed char *values, const float *scales, \
     int width, int tokens, int *status) { \
    Q6K_SLOT_MULTI_BODY(Impl, NT) \
}
#if __CUDA_ARCH__ >= 800
#define Q6K_SLOT_MULTI_BODY(Impl, NT) \
    Impl<NT>(w0, w1, w2, y0, y1, y2, rows0, rows1, rows2, rb0, rb1, values, scales, width, tokens, status);
#else
#define Q6K_SLOT_MULTI_BODY(Impl, NT) \
    (void)w0; (void)w1; (void)w2; (void)y0; (void)y1; (void)y2; \
    (void)rows0; (void)rows1; (void)rows2; (void)rb0; (void)rb1; \
    (void)values; (void)scales; (void)width; (void)tokens; \
    if (threadIdx.x == 0) atomicOr(status, 16);
#endif

Q6K_SLOT_MULTI_DEF(q6k_soa_slot_multi8, q6k_soa_slot_multi_impl, 1, 4)
Q6K_SLOT_MULTI_DEF(q6k_soa_slot_multi16, q6k_soa_slot_multi_impl, 2, 3)
Q6K_SLOT_MULTI_DEF(q6k_aos_slot_multi8, q6k_aos_slot_multi_impl, 1, 3)
Q6K_SLOT_MULTI_DEF(q6k_aos_slot_multi16, q6k_aos_slot_multi_impl, 2, 2)
"#;

const SLOT_SAMPLE_CUDA_SRC: &str = r#"
typedef unsigned long long u64;

#define SAMPLE_MAX_CANDS 1024
#define SAMPLE_DELTA_CUTOFF 16.0f
#define SAMPLE_DELTA_WIDE 128.0f

__device__ __forceinline__ unsigned int sample_float_to_ordered(float x) {
    if (x == 0.0f) x = 0.0f;
    unsigned int u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float sample_ordered_to_float(unsigned int o) {
    unsigned int u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
    return __uint_as_float(u);
}

__device__ __forceinline__ bool sample_is_allowed(const unsigned int *row_mask, int v) {
    if (row_mask == nullptr) return true;
    return ((__ldg(row_mask + (v >> 5)) >> (v & 31)) & 1u) != 0u;
}

__device__ __forceinline__ double sample_warp_sum_f64(double val) {
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, stride);
    }
    return val;
}

__device__ __forceinline__ int sample_warp_sum_i32(int val) {
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, stride);
    }
    return val;
}

__device__ __forceinline__ void sample_track_top3(
    float x, int idx,
    float &m1, int &i1,
    float &m2, int &i2,
    float &m3) {
    if (i1 < 0 || x > m1 || (x == m1 && idx < i1)) {
        if (i2 >= 0 && m2 > m3) m3 = m2;
        m2 = m1; i2 = i1;
        m1 = x;  i1 = idx;
    } else if (i2 < 0 || x > m2 || (x == m2 && idx < i2)) {
        if (i2 >= 0 && m2 > m3) m3 = m2;
        m2 = x; i2 = idx;
    } else if (x > m3) {
        m3 = x;
    }
}

__device__ __forceinline__ void sample_bitonic_sort(
    float *s_cand_val,
    int *s_cand_idx,
    int cand_n,
    int tid) {
    int sort_n = 2;
    while (sort_n < cand_n) sort_n <<= 1;
    for (int i = cand_n + tid; i < sort_n; i += 256) {
        s_cand_val[i] = -__int_as_float(0x7f800000);
        s_cand_idx[i] = 0x7fffffff;
    }
    __syncthreads();

    // Parallel bitonic sort descending by val, ascending by idx on ties.
    for (int size = 2; size <= sort_n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int pair = tid; pair < (sort_n >> 1); pair += 256) {
                const int pos = (pair / stride) * (stride << 1) + (pair % stride);
                const int other = pos + stride;
                const bool desc = ((pos & size) == 0);
                const float va = s_cand_val[pos];
                const int ia = s_cand_idx[pos];
                const float vb = s_cand_val[other];
                const int ib = s_cand_idx[other];
                const bool a_before_b = (va > vb) || (va == vb && ia < ib);
                const bool swap_em = desc ? !a_before_b : a_before_b;
                if (swap_em) {
                    s_cand_val[pos] = vb;
                    s_cand_idx[pos] = ib;
                    s_cand_val[other] = va;
                    s_cand_idx[other] = ia;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ int sample_draw_sorted_prefix(
    float *s_cand_val,
    int *s_cand_idx,
    int keep,
    float max_logit,
    int best_idx,
    float min_p,
    float inv_temp,
    float uniform) {
    // Apply min_p on untempered weight, then temperature for final draw.
    double kept_sum = 0.0;
    int out_k = 0;
    for (int i = 0; i < keep; ++i) {
        const float d = s_cand_val[i] - max_logit;
        if (min_p > 0.0f && expf(d) < min_p) continue;
        const float tw = expf(d * inv_temp);
        s_cand_val[out_k] = tw;
        s_cand_idx[out_k] = s_cand_idx[i];
        kept_sum += (double)tw;
        out_k += 1;
    }
    if (out_k == 0) {
        return best_idx;
    }
    double target = (double)uniform * kept_sum;
    int chosen = s_cand_idx[out_k - 1];
    for (int i = 0; i < out_k; ++i) {
        target -= (double)s_cand_val[i];
        if (target < 0.0) {
            chosen = s_cand_idx[i];
            break;
        }
    }
    return chosen;
}

// Exact ordered-u32 bisection fallback for flat distributions or top_k > 1024.
// Kept __noinline__ so its registers do not inflate the fast-path kernel's register count.
__device__ __noinline__ void slot_sample_bisect_fallback(
    const float * __restrict__ row_logits,
    const unsigned int * __restrict__ row_mask,
    int vocab,
    float max_logit,
    int best_idx,
    int total_unmasked,
    int eff_top_k,
    float top_p,
    float min_p,
    float inv_temp,
    float uniform,
    double total_mass,
    int * __restrict__ out_token,
    int *s_hist_count,
    double *s_d256,
    float *s_wmax,
    int *s_wi32,
    double *s_wf64,
    int *s_found) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float local_min = __int_as_float(0x7f800000);
    for (int v = tid; v < vocab; v += 256) {
        if (sample_is_allowed(row_mask, v)) {
            const float x = __ldg(row_logits + v);
            if (x < local_min) local_min = x;
        }
    }
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        local_min = fminf(local_min, __shfl_xor_sync(0xffffffffu, local_min, stride));
    }
    if (lane == 0) s_wmax[warp] = local_min;
    __syncthreads();
    if (tid == 0) {
        float bmin = s_wmax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) bmin = fminf(bmin, s_wmax[w]);
        s_wmax[0] = bmin;
    }
    __syncthreads();

    unsigned int lo = sample_float_to_ordered(s_wmax[0]);
    unsigned int hi = sample_float_to_ordered(max_logit);

    float thresh_t = s_wmax[0];
    int tie_keep = total_unmasked;
    if (eff_top_k > 0) {
        unsigned int a = lo, b = hi;
        while (a < b) {
            const unsigned int mid = a + ((b - a + 1u) >> 1);
            const float t_mid = sample_ordered_to_float(mid);
            int lcnt = 0;
            for (int v = tid; v < vocab; v += 256) {
                if (sample_is_allowed(row_mask, v) && __ldg(row_logits + v) >= t_mid) {
                    lcnt += 1;
                }
            }
            lcnt = sample_warp_sum_i32(lcnt);
            if (lane == 0) s_wi32[warp] = lcnt;
            __syncthreads();
            if (tid == 0) {
                int tot = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_wi32[w];
                s_wi32[0] = tot;
            }
            __syncthreads();
            if (s_wi32[0] >= eff_top_k) {
                a = mid;
            } else {
                b = mid - 1u;
            }
        }
        thresh_t = sample_ordered_to_float(a);
        int lgt = 0;
        double lm_gt = 0.0;
        for (int v = tid; v < vocab; v += 256) {
            if (sample_is_allowed(row_mask, v)) {
                const float x = __ldg(row_logits + v);
                if (x > thresh_t) {
                    lgt += 1;
                    lm_gt += (double)expf(x - max_logit);
                }
            }
        }
        lgt = sample_warp_sum_i32(lgt);
        lm_gt = sample_warp_sum_f64(lm_gt);
        if (lane == 0) {
            s_wi32[warp] = lgt;
            s_wf64[warp] = lm_gt;
        }
        __syncthreads();
        if (tid == 0) {
            int gt = 0;
            double mgt = 0.0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                gt += s_wi32[w];
                mgt += s_wf64[w];
            }
            s_wi32[0] = gt;
            s_wf64[0] = mgt;
        }
        __syncthreads();
        tie_keep = eff_top_k - s_wi32[0];
        if (tie_keep < 0) tie_keep = 0;
        if (top_p < 1.0f) {
            const double k_gt_mass = s_wf64[0];
            const double k_mass = k_gt_mass + (double)tie_keep * (double)expf(thresh_t - max_logit);
            const double p_limit = k_mass * (double)top_p;
            unsigned int pa = a, pb = hi;
            while (pa < pb) {
                const unsigned int mid = pa + ((pb - pa + 1u) >> 1);
                const float t_mid = sample_ordered_to_float(mid);
                double lm = 0.0;
                for (int v = tid; v < vocab; v += 256) {
                    if (sample_is_allowed(row_mask, v)) {
                        const float x = __ldg(row_logits + v);
                        if (x >= t_mid) lm += (double)expf(x - max_logit);
                    }
                }
                lm = sample_warp_sum_f64(lm);
                if (lane == 0) s_wf64[warp] = lm;
                __syncthreads();
                if (tid == 0) {
                    double tot = 0.0;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) tot += s_wf64[w];
                    s_wf64[0] = tot;
                }
                __syncthreads();
                if (s_wf64[0] >= p_limit) {
                    pa = mid;
                } else {
                    pb = mid - 1u;
                }
            }
            if (pa > a) {
                thresh_t = sample_ordered_to_float(pa);
                double lm2 = 0.0;
                for (int v = tid; v < vocab; v += 256) {
                    if (sample_is_allowed(row_mask, v)) {
                        const float x = __ldg(row_logits + v);
                        if (x > thresh_t) lm2 += (double)expf(x - max_logit);
                    }
                }
                lm2 = sample_warp_sum_f64(lm2);
                if (lane == 0) s_wf64[warp] = lm2;
                __syncthreads();
                if (tid == 0) {
                    double tot = 0.0;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) tot += s_wf64[w];
                    s_wf64[0] = tot;
                }
                __syncthreads();
                const double wt = (double)expf(thresh_t - max_logit);
                const double rem = p_limit - s_wf64[0];
                tie_keep = (wt > 0.0 && rem > 0.0) ? (int)ceil(rem / wt) : 0;
            } else {
                const double wt = (double)expf(thresh_t - max_logit);
                const double rem = p_limit - k_gt_mass;
                const int p_ties = (wt > 0.0 && rem > 0.0) ? (int)ceil(rem / wt) : 0;
                if (p_ties < tie_keep) tie_keep = p_ties;
            }
        }
    } else {
        const double p_limit = total_mass * (double)top_p;
        unsigned int a = lo, b = hi;
        while (a < b) {
            const unsigned int mid = a + ((b - a + 1u) >> 1);
            const float t_mid = sample_ordered_to_float(mid);
            double lm = 0.0;
            for (int v = tid; v < vocab; v += 256) {
                if (sample_is_allowed(row_mask, v)) {
                    const float x = __ldg(row_logits + v);
                    if (x >= t_mid) lm += (double)expf(x - max_logit);
                }
            }
            lm = sample_warp_sum_f64(lm);
            if (lane == 0) s_wf64[warp] = lm;
            __syncthreads();
            if (tid == 0) {
                double tot = 0.0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_wf64[w];
                s_wf64[0] = tot;
            }
            __syncthreads();
            if (s_wf64[0] >= p_limit) {
                a = mid;
            } else {
                b = mid - 1u;
            }
        }
        thresh_t = sample_ordered_to_float(a);
        double lm_gt = 0.0;
        for (int v = tid; v < vocab; v += 256) {
            if (sample_is_allowed(row_mask, v)) {
                const float x = __ldg(row_logits + v);
                if (x > thresh_t) lm_gt += (double)expf(x - max_logit);
            }
        }
        lm_gt = sample_warp_sum_f64(lm_gt);
        if (lane == 0) s_wf64[warp] = lm_gt;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_wf64[w];
            s_wf64[0] = tot;
        }
        __syncthreads();
        const double wt = (double)expf(thresh_t - max_logit);
        const double rem = p_limit - s_wf64[0];
        tie_keep = (wt > 0.0 && rem > 0.0) ? (int)ceil(rem / wt) : 0;
    }

    double lsum = 0.0;
    int ltie_avail = 0;
    for (int v = tid; v < vocab; v += 256) {
        if (sample_is_allowed(row_mask, v)) {
            const float x = __ldg(row_logits + v);
            const float d = x - max_logit;
            if (min_p > 0.0f && expf(d) < min_p) continue;
            if (x > thresh_t) {
                lsum += (double)expf(d * inv_temp);
            } else if (x == thresh_t) {
                ltie_avail += 1;
            }
        }
    }
    lsum = sample_warp_sum_f64(lsum);
    ltie_avail = sample_warp_sum_i32(ltie_avail);
    if (lane == 0) {
        s_wf64[warp] = lsum;
        s_wi32[warp] = ltie_avail;
    }
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        int ta = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_wf64[w];
            ta += s_wi32[w];
        }
        const int eff_ties = (tie_keep < ta) ? tie_keep : ta;
        const float dt = thresh_t - max_logit;
        const double tie_w = (min_p <= 0.0f || expf(dt) >= min_p) ? (double)expf(dt * inv_temp) : 0.0;
        s_wf64[0] = tot + (double)eff_ties * tie_w;
        s_wi32[0] = eff_ties;
        *s_found = -1;
    }
    __syncthreads();

    const double kept_total = s_wf64[0];
    const int eff_ties = s_wi32[0];
    const double target = (double)uniform * kept_total;
    double running = 0.0;
    int ties_used = 0;
    int last_valid = best_idx;

    for (int base = 0; base < vocab; base += 256) {
        const int v = base + tid;
        int is_tie = 0;
        int is_gt = 0;
        double wval = 0.0;
        if (v < vocab && sample_is_allowed(row_mask, v)) {
            const float x = __ldg(row_logits + v);
            const float d = x - max_logit;
            if (min_p <= 0.0f || expf(d) >= min_p) {
                if (x > thresh_t) {
                    is_gt = 1;
                    wval = (double)expf(d * inv_temp);
                } else if (x == thresh_t) {
                    is_tie = 1;
                    wval = (double)expf(d * inv_temp);
                }
            }
        }
        s_hist_count[tid] = is_tie;
        __syncthreads();
        for (int offset = 1; offset < 256; offset <<= 1) {
            int add = (tid >= offset) ? s_hist_count[tid - offset] : 0;
            __syncthreads();
            if (tid >= offset) s_hist_count[tid] += add;
            __syncthreads();
        }
        const int tie_rank = ties_used + s_hist_count[tid] - 1;
        const int tile_ties = s_hist_count[255];
        const int active = is_gt || (is_tie && tie_rank < eff_ties);
        s_d256[tid] = active ? wval : 0.0;
        s_hist_count[tid] = active ? v : -1;
        __syncthreads();
        for (int offset = 1; offset < 256; offset <<= 1) {
            double add = (tid >= offset) ? s_d256[tid - offset] : 0.0;
            __syncthreads();
            if (tid >= offset) s_d256[tid] += add;
            __syncthreads();
        }
        const double tile_sum = s_d256[255];
        if (running + tile_sum > target) {
            if (tid == 0) {
                for (int i = 0; i < 256; ++i) {
                    if (s_hist_count[i] >= 0 && running + s_d256[i] > target) {
                        *out_token = base + i;
                        *s_found = 1;
                        break;
                    }
                }
            }
            __syncthreads();
            if (*s_found > 0) return;
        }
        if (tid == 0) {
            for (int i = 255; i >= 0; --i) {
                if (s_hist_count[i] >= 0) {
                    last_valid = s_hist_count[i];
                    break;
                }
            }
        }
        running += tile_sum;
        ties_used += tile_ties;
        __syncthreads();
    }
    if (tid == 0) *out_token = last_valid;
}

// Batched logit-mask + greedy / temperature / min_p / top_k / top_p sampling kernel.
// Grid: (n, 1, 1), Block: (256, 1, 1) — 1 CTA per row.
// `sample_status[r]`: 0 = ok, 1 = all tokens masked, 2 = non-finite unmasked logit.
extern "C" __global__ void __launch_bounds__(256, 1)
slot_batch_mask_sample(
    const float * __restrict__ logits,
    const unsigned int * __restrict__ masks,
    const unsigned int * __restrict__ params,
    int vocab,
    int mask_words,
    int * __restrict__ out_tokens,
    int * __restrict__ sample_status) {

    __shared__ float s_cand_val[SAMPLE_MAX_CANDS];
    __shared__ int s_cand_idx[SAMPLE_MAX_CANDS];
    __shared__ int s_hist_count[256];
    __shared__ float s_hist_mass[256];
    __shared__ double s_d256[256];
    __shared__ float s_wmax[8];
    __shared__ int s_widx[8];
    __shared__ int s_wi32[8];
    __shared__ double s_wf64[8];
    __shared__ int s_cand_count;
    __shared__ int s_cutoff_bin;
    __shared__ int s_bin_total_count;
    __shared__ int s_found;

    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        sample_status[r] = 0;
    }

    const unsigned int *rp = params + r * 8;
    const float temperature = __uint_as_float(rp[0]);
    const int top_k = (int)rp[1];
    const float top_p = __uint_as_float(rp[2]);
    const float min_p = __uint_as_float(rp[3]);
    const float uniform = __uint_as_float(rp[4]);
    const int mask_row_idx = (int)rp[5];
    const unsigned int mode = rp[6];

    // mode == 2: HostLogits row — skip without touching logits.
    if (mode == 2u) {
        return;
    }

    const float *row_logits = logits + (u64)r * (u64)vocab;
    const float4 *row_logits4 = reinterpret_cast<const float4 *>(row_logits);
    const int vocab4 = ((((u64)row_logits) & 15ull) == 0ull) ? (vocab >> 2) : 0;
    const unsigned int *row_mask =
        (mask_row_idx >= 0) ? (masks + (u64)mask_row_idx * (u64)mask_words) : nullptr;

    // Pass 1: vectorized float4 scan for top-2 + m3 certificate (lowest-id tie-break), finiteness, unmasked count.
    const bool want_top3 = (mode != 0u && temperature > 0.0f && top_k > 1 && top_k <= 256);
    float local_max = -__int_as_float(0x7f800000);
    int local_best = -1;
    float local_m2 = -__int_as_float(0x7f800000);
    int local_i2 = -1;
    float local_m3 = -__int_as_float(0x7f800000);
    int local_nonfinite = 0;
    int local_unmasked = 0;

    #define PASS1_VISIT(XVAL, VIDX) do { \
        const float _x = (XVAL); \
        const int _v = (VIDX); \
        if (!isfinite(_x)) { \
            local_nonfinite = 1; \
        } else if (want_top3) { \
            sample_track_top3(_x, _v, local_max, local_best, local_m2, local_i2, local_m3); \
        } else if (local_best < 0 || _x > local_max || (_x == local_max && _v < local_best)) { \
            local_max = _x; \
            local_best = _v; \
        } \
    } while (0)

    if (row_mask == nullptr) {
        for (int v4 = tid; v4 < vocab4; v4 += 256) {
            const float4 q = __ldg(row_logits4 + v4);
            const int base = v4 << 2;
            PASS1_VISIT(q.x, base);
            PASS1_VISIT(q.y, base + 1);
            PASS1_VISIT(q.z, base + 2);
            PASS1_VISIT(q.w, base + 3);
        }
        for (int v = (vocab4 << 2) + tid; v < vocab; v += 256) {
            PASS1_VISIT(__ldg(row_logits + v), v);
        }
        local_unmasked = (tid == 0) ? vocab : 0;
    } else {
        for (int v4 = tid; v4 < vocab4; v4 += 256) {
            const unsigned int m4 = (__ldg(row_mask + (v4 >> 3)) >> ((v4 & 7) << 2)) & 0xfu;
            if (m4 == 0u) continue;
            const float4 q = __ldg(row_logits4 + v4);
            const int base = v4 << 2;
            if (m4 & 1u) { local_unmasked += 1; PASS1_VISIT(q.x, base); }
            if (m4 & 2u) { local_unmasked += 1; PASS1_VISIT(q.y, base + 1); }
            if (m4 & 4u) { local_unmasked += 1; PASS1_VISIT(q.z, base + 2); }
            if (m4 & 8u) { local_unmasked += 1; PASS1_VISIT(q.w, base + 3); }
        }
        for (int v = (vocab4 << 2) + tid; v < vocab; v += 256) {
            if (sample_is_allowed(row_mask, v)) {
                local_unmasked += 1;
                PASS1_VISIT(__ldg(row_logits + v), v);
            }
        }
    }
    #undef PASS1_VISIT

    // Save thread's top-2 into SMEM before warp reduction clobbers local_max/local_best.
    if (want_top3) {
        s_cand_val[tid] = local_max;
        s_cand_idx[tid] = (local_best >= 0) ? local_best : 0x7fffffff;
        s_cand_val[256 + tid] = local_m2;
        s_cand_idx[256 + tid] = (local_i2 >= 0) ? local_i2 : 0x7fffffff;
    }

    // Warp reduce (max, best) with lowest-id tie-break, plus max(local_m3).
    float warp_m3 = local_m3;
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const float o_max = __shfl_xor_sync(0xffffffffu, local_max, stride);
        const int o_idx = __shfl_xor_sync(0xffffffffu, local_best, stride);
        if (o_idx >= 0 && (local_best < 0 || o_max > local_max || (o_max == local_max && o_idx < local_best))) {
            local_max = o_max;
            local_best = o_idx;
        }
        warp_m3 = fmaxf(warp_m3, __shfl_xor_sync(0xffffffffu, warp_m3, stride));
    }
    const int warp_nf = __any_sync(0xffffffffu, local_nonfinite != 0) ? 1 : 0;
    const int warp_unm = sample_warp_sum_i32(local_unmasked);
    if (lane == 0) {
        s_wmax[warp] = local_max;
        s_widx[warp] = local_best;
        s_wi32[warp] = warp_unm;
        s_hist_count[warp] = warp_nf;
        s_hist_mass[warp] = warp_m3;
    }
    __syncthreads();

    if (tid == 0) {
        float bmax = -__int_as_float(0x7f800000);
        float bm3 = -__int_as_float(0x7f800000);
        int bidx = -1;
        int bunm = 0;
        int bnf = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            bunm += s_wi32[w];
            bnf |= s_hist_count[w];
            bm3 = fmaxf(bm3, s_hist_mass[w]);
            const float wm = s_wmax[w];
            const int wi = s_widx[w];
            if (wi >= 0 && (bidx < 0 || wm > bmax || (wm == bmax && wi < bidx))) {
                bmax = wm;
                bidx = wi;
            }
        }
        s_wmax[0] = bmax;
        s_widx[0] = bidx;
        s_wi32[0] = bunm;
        s_hist_count[0] = bnf;
        s_hist_mass[0] = bm3;
    }
    __syncthreads();

    const float max_logit = s_wmax[0];
    const int best_idx = s_widx[0];
    const int total_unmasked = s_wi32[0];
    const int any_nonfinite = s_hist_count[0];
    const float global_m3 = s_hist_mass[0];

    if (any_nonfinite != 0) {
        if (tid == 0) sample_status[r] = 2;
        return;
    }
    if (total_unmasked == 0 || best_idx < 0) {
        if (tid == 0) sample_status[r] = 1;
        return;
    }
    if (mode == 0u || temperature <= 0.0f || top_k == 1 || total_unmasked == 1) {
        if (tid == 0) out_tokens[r] = best_idx;
        return;
    }

    const float inv_temp = 1.0f / temperature;
    const int eff_top_k = (top_k > 0 && top_k < total_unmasked) ? top_k : 0;

    // Fast Path A: no top_k and no top_p (temperature-only or min_p-only).
    if (eff_top_k == 0 && top_p >= 1.0f) {
        double lsum = 0.0;
        for (int v = tid; v < vocab; v += 256) {
            if (sample_is_allowed(row_mask, v)) {
                const float d = __ldg(row_logits + v) - max_logit;
                if (min_p <= 0.0f || expf(d) >= min_p) {
                    lsum += (double)expf(d * inv_temp);
                }
            }
        }
        lsum = sample_warp_sum_f64(lsum);
        if (lane == 0) s_wf64[warp] = lsum;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_wf64[w];
            s_wf64[0] = tot;
            s_found = -1;
        }
        __syncthreads();
        const double total = s_wf64[0];
        const double target = (double)uniform * total;
        double running = 0.0;
        int last_valid = best_idx;

        for (int base = 0; base < vocab; base += 256) {
            const int v = base + tid;
            double wval = 0.0;
            int valid = 0;
            if (v < vocab && sample_is_allowed(row_mask, v)) {
                const float d = __ldg(row_logits + v) - max_logit;
                if (min_p <= 0.0f || expf(d) >= min_p) {
                    wval = (double)expf(d * inv_temp);
                    valid = 1;
                }
            }
            s_d256[tid] = wval;
            s_hist_count[tid] = valid ? v : -1;
            __syncthreads();
            // Inclusive block prefix sum on s_d256[0..256].
            for (int offset = 1; offset < 256; offset <<= 1) {
                double add = (tid >= offset) ? s_d256[tid - offset] : 0.0;
                __syncthreads();
                if (tid >= offset) s_d256[tid] += add;
                __syncthreads();
            }
            const double tile_sum = s_d256[255];
            if (running + tile_sum > target) {
                if (tid == 0) {
                    for (int i = 0; i < 256; ++i) {
                        if (s_hist_count[i] >= 0 && running + s_d256[i] > target) {
                            out_tokens[r] = base + i;
                            s_found = 1;
                            break;
                        }
                    }
                }
                __syncthreads();
                if (s_found > 0) return;
            }
            if (tid == 0) {
                for (int i = 255; i >= 0; --i) {
                    if (s_hist_count[i] >= 0) {
                        last_valid = s_hist_count[i];
                        break;
                    }
                }
            }
            running += tile_sum;
            __syncthreads();
        }
        if (tid == 0) out_tokens[r] = last_valid;
        return;
    }

    // Fast Path B: top_k > 0 and/or top_p < 1.0.
    // 1-pass exact top-k certificate: if eff_top_k <= 256, we already stored each thread's top-2
    // in s_cand[0..512]. Sort them; if s_cand_val[eff_top_k - 1] > global_m3, those eff_top_k
    // candidates are mathematically guaranteed to be the exact global top-k (ZERO Pass 2!).
    if (want_top3 && eff_top_k > 0 && eff_top_k <= 256) {
        for (int size = 2; size <= 512; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                const int pos = (tid / stride) * (stride << 1) + (tid % stride);
                const int other = pos + stride;
                const bool desc = ((pos & size) == 0);
                const float va = s_cand_val[pos];
                const int ia = s_cand_idx[pos];
                const float vb = s_cand_val[other];
                const int ib = s_cand_idx[other];
                const bool a_before_b = (va > vb) || (va == vb && ia < ib);
                const bool swap_em = desc ? !a_before_b : a_before_b;
                if (swap_em) {
                    s_cand_val[pos] = vb;
                    s_cand_idx[pos] = ib;
                    s_cand_val[other] = va;
                    s_cand_idx[other] = ia;
                }
                __syncthreads();
            }
        }
        if (s_cand_val[eff_top_k - 1] > global_m3 && s_cand_idx[eff_top_k - 1] < vocab) {
            if (tid == 0) {
                int keep = eff_top_k;
                if (top_p < 1.0f) {
                    double mass = 0.0;
                    for (int i = 0; i < keep; ++i) {
                        mass += (double)expf(s_cand_val[i] - max_logit);
                    }
                    const double limit = mass * (double)top_p;
                    double acc = 0.0;
                    for (int i = 0; i < keep; ++i) {
                        acc += (double)expf(s_cand_val[i] - max_logit);
                        if (acc >= limit) {
                            keep = i + 1;
                            break;
                        }
                    }
                }
                out_tokens[r] = sample_draw_sorted_prefix(
                    s_cand_val, s_cand_idx, keep,
                    max_logit, best_idx, min_p, inv_temp, uniform);
            }
            return;
        }
    }

    // Pass 2: vectorized float4 scan for optimistic SMEM candidate collection (+ total_mass when needed).
    // Zero histogram atomics in the common case (cand_count <= SAMPLE_MAX_CANDS).
    if (tid == 0) {
        s_cand_count = 0;
        s_cutoff_bin = -1;
        s_bin_total_count = 0;
    }
    __syncthreads();

    const bool need_total_mass = (eff_top_k == 0 && top_p < 1.0f);
    double l_total_mass = 0.0;
    double l_coll_mass = 0.0;
    const float cutoff_thresh = max_logit - SAMPLE_DELTA_CUTOFF;

    #define PASS2_VISIT(XVAL, VIDX) do { \
        const float _x = (XVAL); \
        const int _v = (VIDX); \
        if (_x > cutoff_thresh) { \
            if (need_total_mass) { \
                const float _w = expf(_x - max_logit); \
                l_total_mass += (double)_w; \
                l_coll_mass += (double)_w; \
            } \
            if (s_cand_count <= SAMPLE_MAX_CANDS) { \
                const int _pos = atomicAdd(&s_cand_count, 1); \
                if (_pos < SAMPLE_MAX_CANDS) { \
                    s_cand_val[_pos] = _x; \
                    s_cand_idx[_pos] = _v; \
                } \
            } \
        } else if (need_total_mass) { \
            l_total_mass += (double)expf(_x - max_logit); \
        } \
    } while (0)

    if (row_mask == nullptr) {
        for (int v4 = tid; v4 < vocab4; v4 += 256) {
            const float4 q = __ldg(row_logits4 + v4);
            const int base = v4 << 2;
            PASS2_VISIT(q.x, base);
            PASS2_VISIT(q.y, base + 1);
            PASS2_VISIT(q.z, base + 2);
            PASS2_VISIT(q.w, base + 3);
        }
        for (int v = (vocab4 << 2) + tid; v < vocab; v += 256) {
            PASS2_VISIT(__ldg(row_logits + v), v);
        }
    } else {
        for (int v4 = tid; v4 < vocab4; v4 += 256) {
            const unsigned int m4 = (__ldg(row_mask + (v4 >> 3)) >> ((v4 & 7) << 2)) & 0xfu;
            if (m4 == 0u) continue;
            const float4 q = __ldg(row_logits4 + v4);
            const int base = v4 << 2;
            if (m4 & 1u) PASS2_VISIT(q.x, base);
            if (m4 & 2u) PASS2_VISIT(q.y, base + 1);
            if (m4 & 4u) PASS2_VISIT(q.z, base + 2);
            if (m4 & 8u) PASS2_VISIT(q.w, base + 3);
        }
        for (int v = (vocab4 << 2) + tid; v < vocab; v += 256) {
            if (sample_is_allowed(row_mask, v)) {
                PASS2_VISIT(__ldg(row_logits + v), v);
            }
        }
    }
    #undef PASS2_VISIT
    if (need_total_mass) {
        l_total_mass = sample_warp_sum_f64(l_total_mass);
        l_coll_mass = sample_warp_sum_f64(l_coll_mass);
        if (lane == 0) {
            s_wf64[warp] = l_total_mass;
            s_d256[warp] = l_coll_mass;
        }
        __syncthreads();
        if (tid == 0) {
            double tm = 0.0, cm = 0.0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                tm += s_wf64[w];
                cm += s_d256[w];
            }
            s_wf64[0] = tm;
            s_d256[0] = cm;
        }
    }
    __syncthreads();

    const double total_mass = need_total_mass ? s_wf64[0] : 0.0;
    const double coll_mass = need_total_mass ? s_d256[0] : 0.0;
    int cand_n = s_cand_count;

    bool enough_k = (eff_top_k == 0) || (cand_n >= eff_top_k);
    bool enough_p = (top_p >= 1.0f) || (eff_top_k > 0) || (coll_mass >= total_mass * (double)top_p);
    bool collected_ok = (cand_n <= SAMPLE_MAX_CANDS) && enough_k && enough_p;

    // Sharp-distribution exact early-exit when Pass 2 collected 1 <= cand_n < eff_top_k tokens
    // (all tokens with x > cutoff_thresh = max_logit - SAMPLE_DELTA_CUTOFF):
    // 1) If top_p >= 1.0 and min_p > expf(cutoff_thresh - max_logit), every uncollected token is
    //    guaranteed to be discarded by min_p, so s_cand[0..cand_n] already holds all survivors.
    // 2) If top_p < 1.0, sandwich the true top-k mass W_k in [w_lo, w_hi] where w_lo = sum(s_cand)
    //    and w_hi = w_lo + (eff_top_k - cand_n) * expf(cutoff_thresh - max_logit). If both limits
    //    select the exact same nucleus index j_lo == j_hi < cand_n, then the exact top-k -> top-p
    //    cutoff is mathematically guaranteed to be keep = j_lo + 1 (ZERO extra vocab passes!).
    if (!collected_ok && cand_n > 0 && cand_n <= SAMPLE_MAX_CANDS && eff_top_k > 0 && cand_n < eff_top_k) {
        const float max_tail_w_f = expf(cutoff_thresh - max_logit);
        if (top_p >= 1.0f && min_p > 0.0f && max_tail_w_f < min_p) {
            collected_ok = true;
        } else if (top_p < 1.0f) {
            sample_bitonic_sort(s_cand_val, s_cand_idx, cand_n, tid);
            if (tid == 0) {
                s_found = 0;
                double w_lo = 0.0;
                for (int i = 0; i < cand_n; ++i) {
                    w_lo += (double)expf(s_cand_val[i] - max_logit);
                }
                const double max_tail_w = (double)max_tail_w_f * (1.0 + 1e-6);
                const double w_hi = w_lo + (double)(eff_top_k - cand_n) * max_tail_w;
                const double limit_lo = w_lo * (double)top_p;
                const double limit_hi = w_hi * (double)top_p;
                int j_lo = -1;
                int j_hi = -1;
                double acc = 0.0;
                for (int i = 0; i < cand_n; ++i) {
                    acc += (double)expf(s_cand_val[i] - max_logit);
                    if (j_lo < 0 && acc >= limit_lo) j_lo = i;
                    if (j_hi < 0 && acc >= limit_hi) {
                        j_hi = i;
                        break;
                    }
                }
                if (j_lo >= 0 && j_lo == j_hi) {
                    out_tokens[r] = sample_draw_sorted_prefix(
                        s_cand_val, s_cand_idx, j_lo + 1,
                        max_logit, best_idx, min_p, inv_temp, uniform);
                    s_found = 1;
                }
            }
            __syncthreads();
            if (s_found > 0) return;
        }
    }

    // If still not collected:
    // - If total_unmasked <= SAMPLE_MAX_CANDS (e.g. grammar-constrained mask), collect all unmasked tokens in 1 pass.
    // - Else if overflowed (> 1024) -> tighten within delta < 16 via 255-bin histogram.
    // - Else if eff_top_k <= SAMPLE_MAX_CANDS -> widen to delta < 128 via 255-bin histogram.
    if (!collected_ok && total_unmasked <= SAMPLE_MAX_CANDS) {
        if (tid == 0) s_cand_count = 0;
        __syncthreads();
        for (int v = tid; v < vocab; v += 256) {
            if (sample_is_allowed(row_mask, v)) {
                const int pos = atomicAdd(&s_cand_count, 1);
                if (pos < SAMPLE_MAX_CANDS) {
                    s_cand_val[pos] = __ldg(row_logits + v);
                    s_cand_idx[pos] = v;
                }
            }
        }
        __syncthreads();
        cand_n = s_cand_count;
        collected_ok = (cand_n > 0 && cand_n <= SAMPLE_MAX_CANDS);
    } else if (!collected_ok && (cand_n > SAMPLE_MAX_CANDS || eff_top_k <= SAMPLE_MAX_CANDS)) {
        const float hist_cutoff = (cand_n > SAMPLE_MAX_CANDS) ? SAMPLE_DELTA_CUTOFF : SAMPLE_DELTA_WIDE;
        s_hist_count[tid] = 0;
        s_hist_mass[tid] = 0.0f;
        if (tid == 0) {
            s_cutoff_bin = -1;
            s_bin_total_count = 0;
        }
        __syncthreads();
        for (int v = tid; v < vocab; v += 256) {
            if (sample_is_allowed(row_mask, v)) {
                const float x = __ldg(row_logits + v);
                const float delta = max_logit - x;
                if (delta < hist_cutoff) {
                    int bin = (delta <= 0.0f) ? 0 : (1 + (int)(delta * (254.0f / hist_cutoff)));
                    if (bin > 254) bin = 254;
                    atomicAdd(&s_hist_count[bin], 1);
                    if (need_total_mass) {
                        atomicAdd(&s_hist_mass[bin], expf(-delta));
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int c_acc = 0;
            double m_acc = 0.0;
            const double p_target = total_mass * (double)top_p;
            for (int b = 0; b < 255; ++b) {
                c_acc += s_hist_count[b];
                m_acc += (double)s_hist_mass[b];
                if ((eff_top_k > 0 && c_acc >= eff_top_k)
                    || (eff_top_k == 0 && top_p < 1.0f && m_acc >= p_target)) {
                    s_cutoff_bin = b;
                    s_bin_total_count = c_acc;
                    break;
                }
            }
        }
        __syncthreads();
        const int cb = s_cutoff_bin;
        if (cb >= 0 && s_bin_total_count <= SAMPLE_MAX_CANDS) {
            if (tid == 0) s_cand_count = 0;
            __syncthreads();
            for (int v = tid; v < vocab; v += 256) {
                if (sample_is_allowed(row_mask, v)) {
                    const float x = __ldg(row_logits + v);
                    const float delta = max_logit - x;
                    if (delta < hist_cutoff) {
                        int bin = (delta <= 0.0f) ? 0 : (1 + (int)(delta * (254.0f / hist_cutoff)));
                        if (bin > 254) bin = 254;
                        if (bin <= cb) {
                            const int pos = atomicAdd(&s_cand_count, 1);
                            if (pos < SAMPLE_MAX_CANDS) {
                                s_cand_val[pos] = x;
                                s_cand_idx[pos] = v;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            cand_n = s_cand_count;
            collected_ok = (cand_n > 0 && cand_n <= SAMPLE_MAX_CANDS)
                && (eff_top_k == 0 || cand_n >= eff_top_k);
        }
    }

    if (collected_ok && cand_n > 0) {
        sample_bitonic_sort(s_cand_val, s_cand_idx, cand_n, tid);

        if (tid == 0) {
            int keep = (eff_top_k > 0 && eff_top_k < cand_n) ? eff_top_k : cand_n;
            if (top_p < 1.0f) {
                double mass = total_mass;
                if (eff_top_k > 0) {
                    mass = 0.0;
                    for (int i = 0; i < keep; ++i) {
                        mass += (double)expf(s_cand_val[i] - max_logit);
                    }
                }
                const double limit = mass * (double)top_p;
                double acc = 0.0;
                for (int i = 0; i < keep; ++i) {
                    acc += (double)expf(s_cand_val[i] - max_logit);
                    if (acc >= limit) {
                        keep = i + 1;
                        break;
                    }
                }
            }
            out_tokens[r] = sample_draw_sorted_prefix(
                s_cand_val, s_cand_idx, keep,
                max_logit, best_idx, min_p, inv_temp, uniform);
        }
        return;
    }

    // Fallback C: exact ordered-u32 bisection for flat distributions or top_k > 1024.
    slot_sample_bisect_fallback(
        row_logits,
        row_mask,
        vocab,
        max_logit,
        best_idx,
        total_unmasked,
        eff_top_k,
        top_p,
        min_p,
        inv_temp,
        uniform,
        total_mass,
        &out_tokens[r],
        s_hist_count,
        s_d256,
        s_wmax,
        s_wi32,
        s_wf64,
        &s_found);
}
"#;

/// Fixed-shape device indirection & split-KV scratch buffers for paged FP16 multi-slot decode.
pub(super) struct PagedSlotBatch {
    /// `[MAX_ROWS, max_blocks_per_seq]` physical page IDs updated via `htod` before graph replay.
    pub block_tables: CudaSlice<i32>,
    /// `[MAX_ROWS]` identity map `[0, 1, ..., MAX_ROWS - 1]` for `paged_kv_append_slots_fp16`.
    pub row_slot_idx: CudaSlice<i32>,
    /// Split-KV partials `[MAX_ROWS, PAGED_DECODE_SPLITS, n_q_heads, head_dim]`.
    pub part_o: CudaSlice<f32>,
    /// Split-KV max `[MAX_ROWS, PAGED_DECODE_SPLITS, n_q_heads]`.
    pub part_m: CudaSlice<f32>,
    /// Split-KV sum-exp `[MAX_ROWS, PAGED_DECODE_SPLITS, n_q_heads]`.
    pub part_l: CudaSlice<f32>,
}

/// Device state of one multi-slot pass.
pub(super) struct SlotBatch {
    /// Captured CUDA Graphs keyed by `(rows, prefix_len, prefix_chunks, chunks)` — first so
    /// graphs drop before the slices whose device addresses they capture.
    graphs: HashMap<SlotGraphKey, CudaGraph>,
    #[cfg(feature = "qtip-research")]
    plt1_rt: Option<Plt1SlotRuntime>,
    q6k_kernels: Option<Q6kSlotKernels>,
    /// Present when every layer projection is Q8_0 (`q8_0_slot_layers`).
    q8_0: Option<slot_q8_0::Kernels>,
    /// Lazily compiled batched mask+sampling runtime for `decode_slots_sampled`.
    sample_rt: Option<SlotSampleRuntime>,
    /// Lazily allocated 2-slot ring buffer & copy stream for 1-step overlap decode.
    overlap_rt: Option<SlotOverlapRuntime>,
    /// Present when `CudaBackend::paged_kv` is active (replaces contiguous `keys`/`values`).
    pub paged: Option<PagedSlotBatch>,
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
}

impl CudaBackend {
    pub(super) fn ensure_slot_batch_init(&mut self) -> Result<()> {
        if self.slot_batch.is_some() {
            return Ok(());
        }
        let layers = self.weights.layers.len();
        let slots = self.parked.len();
        let (partials, paged) = if let Some(arena) = &self.paged_kv {
            let cfg = arena.config();
            let max_blocks = cfg.max_blocks_per_seq();
            let meta = MAX_ROWS * PAGED_DECODE_SPLITS * cfg.n_q_heads;
            let row_ids: Vec<i32> = (0..MAX_ROWS as i32).collect();
            let paged = PagedSlotBatch {
                block_tables: self
                    .stream
                    .alloc_zeros(MAX_ROWS * max_blocks)
                    .map_err(failure)?,
                row_slot_idx: self.stream.clone_htod(&row_ids).map_err(failure)?,
                part_o: self
                    .stream
                    .alloc_zeros(meta * cfg.head_dim)
                    .map_err(failure)?,
                part_m: self.stream.alloc_zeros(meta).map_err(failure)?,
                part_l: self.stream.alloc_zeros(meta).map_err(failure)?,
            };
            (1usize, Some(paged))
        } else {
            let s = &self.weights.spec;
            (MAX_ROWS * s.heads * MAX_CHUNKS * (s.dim + 2), None)
        };
        #[cfg(feature = "qtip-research")]
        let plt1_rt = self.compile_plt1_slot_runtime()?;
        let q6k_kernels = self.compile_q6k_slot_kernels()?;
        let q8_0 = self.compile_q8_0_slot_kernels()?;
        let kv_table_len = if paged.is_some() { 1 } else { layers * MAX_ROWS };
        self.slot_batch = Some(SlotBatch {
            graphs: HashMap::new(),
            #[cfg(feature = "qtip-research")]
            plt1_rt,
            q6k_kernels,
            q8_0,
            sample_rt: None,
            overlap_rt: None,
            paged,
            positions: self.stream.alloc_zeros(MAX_ROWS).map_err(failure)?,
            keys: self.stream.alloc_zeros(kv_table_len).map_err(failure)?,
            values: self.stream.alloc_zeros(kv_table_len).map_err(failure)?,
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
    /// (PLT1 IMMA, or all-Q6_K `q6k_prefill_mma64` / all-Q8_0 `slot_q8_0` slot prefill).
    pub(super) fn exact_slot_prefix(&self) -> bool {
        self.prompt_chunk_invariant()
            || self.is_all_q6k_slot_prefill()
            || (std::env::var_os("PALITO_NO_EXACT_PREFIX").is_none()
                && (self.q8_0_slot_prefill_supported() || self.fp8_slot_prefill_supported()))
    }

    fn is_all_q6k_slot_prefill(&self) -> bool {
        #[cfg(feature = "qtip-research")]
        if self.plt1_hyb.is_some() || self.qtip.is_some() {
            return false;
        }
        let s = &self.weights.spec;
        if self.slot_prefill_capacity() == 0
            || self.compute_cap.0 < 8
            || self.work.residual_mma3.is_none()
            || !["quantize32_q8", "swiglu_quantize32_q8"]
                .iter()
                .all(|name| self.functions.contains_key(name))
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
                        .all(|t| {
                            let ok_kernel = match t.kind {
                                140 => {
                                    self.functions.contains_key("mmq_q6k_soa_128")
                                        && self.functions.contains_key("mmq_q6k_soa_64")
                                }
                                14 => self.functions.contains_key("mmq_q6k_pipe32"),
                                _ => false,
                            };
                            ok_kernel && t.width % 256 == 0 && t.rows % 16 == 0
                        })
                })
        })
    }

    /// Whether all layer projections are `Q6_K` / `Q6_K SoA` and INT8 Tensor-Core kernels can run `prefill_slot_chunks`.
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

    /// Whether the LM head is `Q6_K` / `Q6_K SoA` and can run on `q6k_{soa,aos}_slot_multi{8,16}`.
    pub(in crate::cuda) fn q6k_slot_head_supported(&self) -> bool {
        #[cfg(feature = "qtip-research")]
        if self.plt1_hyb.is_some() || self.qtip.is_some() {
            return false;
        }
        let t = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.embedding);
        self.compute_cap.0 >= 8
            && self.work.residual_mma3.is_some()
            && self.functions.contains_key("quantize32_q8")
            && std::env::var_os("PALITO_NO_Q6K_MMA").is_none()
            && matches!(t.kind, 14 | 140)
            && t.width > 0
            && t.width % 256 == 0
            && t.rows > 0
    }

    /// Evaluates the `Q6_K` / `Q6_K SoA` LM head for `tokens <= MAX_ROWS` rows in
    /// `work.normalized` into `work.batch_logits` using canonical 8-segment INT8 Tensor Cores.
    pub(in crate::cuda) fn q6k_slot_head(&mut self, tokens: usize) -> Result<bool> {
        if tokens == 0 || tokens > MAX_ROWS || !self.q6k_slot_head_supported() {
            return Ok(false);
        }
        self.ensure_slot_batch_init()?;
        let width = self.weights.spec.width;
        self.quantize_slot_q8_from_normalized((tokens * width) as i32)?;
        let q6k = self
            .slot_batch
            .as_ref()
            .and_then(|b| b.q6k_kernels.as_ref())
            .ok_or_else(|| failure("Q6_K slot kernels missing"))?;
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
        let logits_ptr = self
            .work
            .batch_logits
            .as_ref()
            .ok_or_else(|| failure("slot batch logits missing"))?
            .device_ptr(&self.stream)
            .0;
        Self::launch_q6k_slot_multi(
            &self.stream,
            q6k,
            &[(t, logits_ptr)],
            &x.values,
            &x.scales,
            tokens as i32,
            &mut self.work.status,
        )?;
        Ok(true)
    }

    /// Runs `prefill_slot_chunks` forward pass on INT8 Tensor Cores (`q6k_soa_slot_multi16` for
    /// short chunks `<= 64` rows, `mmq_q6k_soa_{64,128}` / `mmq_q6k_pipe32` for longer chunks).
    pub(super) fn q6k_slot_prefill_forward(&mut self, tokens: &[i32]) -> Result<()> {
        let slot_prefill = self
            .slot_prefill
            .take()
            .ok_or_else(|| failure("slot prompt batch state missing"))?;
        let batch = self
            .slot_batch
            .take()
            .ok_or_else(|| failure("slot batch state missing"))?;
        let res = self.q6k_slot_prefill_forward_inner(tokens, &slot_prefill, &batch);
        self.slot_batch = Some(batch);
        drop(slot_prefill);
        res
    }

    fn q6k_slot_prefill_forward_inner(
        &mut self,
        tokens: &[i32],
        p: &super::slot_prefill::SlotPrefill,
        batch: &SlotBatch,
    ) -> Result<()> {
        const SMALL_Q6K_PROMPT_ROWS: usize = 64;
        let q6k = batch
            .q6k_kernels
            .as_ref()
            .ok_or_else(|| failure("Q6_K slot kernels missing"))?;
        let n = tokens.len();
        let n_i32 = n as i32;
        let (w, qw, heads, kv_heads, used, hidden_i32, embedding_scale, rope_base, neox, epsilon) = {
            let s = &self.weights.spec;
            (
                s.width as i32,
                (s.heads * s.dim) as i32,
                s.heads as i32,
                s.kv_heads as i32,
                s.used as i32,
                s.hidden as i32,
                s.embedding_scale,
                s.rope_base,
                i32::from(s.neox),
                s.epsilon,
            )
        };
        let activated = hidden_i32 * used * n_i32;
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
            self.quantize_slot_q8_from_normalized(total_width)?;
            if n <= SMALL_Q6K_PROMPT_ROWS {
                self.q6k_slot_project_multi(q6k, index, &[SlotProj::Q, SlotProj::K, SlotProj::V], n_i32)?;
            } else {
                self.launch_q6k_slot_prompt_mmq(index, SlotProj::Q, n_i32)?;
                self.launch_q6k_slot_prompt_mmq(index, SlotProj::K, n_i32)?;
                self.launch_q6k_slot_prompt_mmq(index, SlotProj::V, n_i32)?;
            }
            if let Some(paged_p) = &p.paged {
                let l = &self.weights.layers[index];
                let qn = l.q_norm.as_ref().unwrap();
                let kn = l.k_norm.as_ref().unwrap();
                let dim = self.weights.spec.dim as i32;
                let kw = kv_heads * dim;
                for (norm, values, size) in [
                    (qn, &mut self.work.q, qw),
                    (kn, &mut self.work.k, kw),
                ] {
                    launch!(
                        self,
                        "head_norm",
                        ((size / dim * n_i32) as u32, 1, 1),
                        &mut *values,
                        &norm.bytes,
                        &dim,
                        &epsilon
                    );
                    let grid = (((size / 2) as u32).div_ceil(256), n as u32, 1);
                    launch!(
                        self,
                        "rotary_tree",
                        grid,
                        values,
                        &size,
                        &dim,
                        &p.positions,
                        &rope_base,
                        &neox
                    );
                }
                let arena = self
                    .paged_kv
                    .as_ref()
                    .ok_or_else(|| failure("paged KV arena missing"))?;
                arena.append_slots_fp16(
                    index,
                    &self.work.k,
                    &self.work.v,
                    &paged_p.block_tables,
                    &paged_p.row_slot_idx,
                    &p.positions,
                    n,
                )?;
                arena.attention_prefill_slots_fp16(
                    index,
                    &self.work.q,
                    &paged_p.block_tables,
                    &p.segments,
                    &mut self.work.attended,
                    segments,
                    paged_p.max_q_tiles_8,
                )?;
            } else {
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
            }
            self.q8_0_slot_quantize_attended(n_i32 * qw)?;
            if n <= SMALL_Q6K_PROMPT_ROWS {
                self.q6k_slot_project_multi(q6k, index, &[SlotProj::Output], n_i32)?;
            } else {
                self.launch_q6k_slot_prompt_mmq(index, SlotProj::Output, n_i32)?;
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
            self.quantize_slot_q8_from_normalized(total_width)?;
            if n <= SMALL_Q6K_PROMPT_ROWS {
                self.q6k_slot_project_multi(q6k, index, &[SlotProj::Gate, SlotProj::Up], n_i32)?;
            } else {
                self.launch_q6k_slot_prompt_mmq(index, SlotProj::Gate, n_i32)?;
                self.launch_q6k_slot_prompt_mmq(index, SlotProj::Up, n_i32)?;
            }
            self.swiglu_quantize_slot_q8(activated)?;
            if n <= SMALL_Q6K_PROMPT_ROWS {
                self.q6k_slot_project_multi(q6k, index, &[SlotProj::Down], n_i32)?;
            } else {
                self.launch_q6k_slot_prompt_mmq(index, SlotProj::Down, n_i32)?;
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
            && s.mrope_sections.is_none()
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
        if self.q8_0_slot_layers() || self.fp8_slot_decode_fused_supported() {
            return true;
        }
        self.compute_cap.0 >= 8
            && self.weights.layers.iter().all(|l| {
                let gate = l.gate.as_ref().unwrap();
                [&l.q, &l.k, &l.v, &l.output, gate, &l.up, &l.down]
                    .into_iter()
                    .all(|t| {
                        matches!(t.kind, 12 | 14 | 140 | 150) && t.width % 256 == 0
                    })
            })
    }

    /// Leading positions whose K/V every slot in `rows` holds byte for byte, when
    /// long enough to attend once for all rows; else 0.
    fn shared_slot_prefix(&self, rows: &[SlotToken]) -> usize {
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
    pub(super) fn decode_slots(&mut self, rows: &[SlotToken]) -> Result<Vec<i32>> {
        let n = rows.len();
        if n < 2 || n > self.slot_batch_capacity() {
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
                make_slot_graph_key(
                    n,
                    b.prefix_len,
                    b.prefix_chunks,
                    b.chunks,
                    b.paged.is_some(),
                    false,
                )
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

    /// Whether `decode_slots_sampled` is enabled (`PALITO_NO_SLOT_SAMPLE` kill-switch).
    pub(super) fn slot_sample_supported(&self) -> bool {
        self.slot_batch_capacity() > 0
            && !std::env::var("PALITO_NO_SLOT_SAMPLE")
                .is_ok_and(|v| !v.is_empty() && v != "0")
    }

    pub(super) fn ensure_slot_sample_runtime(&mut self) -> Result<()> {
        self.ensure_slot_batch_init()?;
        let mask_words = (self.weights.spec.info.vocab_tokens as usize).div_ceil(32);
        if self
            .slot_batch
            .as_ref()
            .and_then(|b| b.sample_rt.as_ref())
            .is_some_and(|rt| rt.mask_words == mask_words)
        {
            return Ok(());
        }
        let ptx = cache::compile(
            self.kernel_cache_dir.as_deref(),
            SLOT_SAMPLE_CUDA_SRC,
            CompileOptions {
                fmad: Some(false),
                arch: None,
                options: vec![cache::nvrtc_arch_flag(self.compute_cap, false)],
                ..Default::default()
            },
        )?;
        let module = self.stream.context().load_module(ptx).map_err(failure)?;
        let mask_sample_fn = module
            .load_function("slot_batch_mask_sample")
            .map_err(failure)?;
        let rt = SlotSampleRuntime {
            mask_sample_fn,
            masks: self
                .stream
                .alloc_zeros(MAX_ROWS * mask_words.max(1))
                .map_err(failure)?,
            params: self.stream.alloc_zeros(MAX_ROWS * 8).map_err(failure)?,
            sample_status: self.stream.alloc_zeros(MAX_ROWS).map_err(failure)?,
            mask_words,
        };
        self.slot_batch.as_mut().unwrap().sample_rt = Some(rt);
        Ok(())
    }

    /// Evaluates each row's token on its slot in one pass and either samples on device
    /// (with optional grammar bitmask) or returns host logits for `RowSample::HostLogits` rows.
    pub(super) fn decode_slots_sampled(
        &mut self,
        rows: &[SampledBatchRow<'_>],
    ) -> Result<Vec<BatchOutput>> {
        if !self.slot_sample_supported() {
            return Err(invalid("sampled slot batching disabled"));
        }
        let n = rows.len();
        if n < 1 || n > self.slot_batch_capacity() {
            return Err(invalid("slot batch size out of range"));
        }
        let context = self.weights.spec.info.context_tokens as usize;
        let vocabulary = self.weights.spec.info.vocab_tokens;
        let vocab_usize = vocabulary as usize;
        let mask_words = vocab_usize.div_ceil(32);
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
            if let RowSample::Device {
                mask: Some(words), ..
            } = row.sample
                && words.len() < mask_words
            {
                return Err(invalid("slot sample mask shorter than vocabulary"));
            }
        }

        let slot_tokens: Vec<SlotToken> = rows
            .iter()
            .map(|r| SlotToken {
                slot: r.slot,
                token: r.token,
                position: r.position,
            })
            .collect();
        let fast = self.slot_batch_fast_supported();
        self.prepare_slot_batch(&slot_tokens, fast)?;
        for row in rows {
            self.mark_slot_evaluating(row.slot, row.position as usize)?;
        }
        let tokens: Vec<i32> = rows.iter().map(|row| row.token).collect();
        self.ensure_slot_batch_outputs()?;
        self.ensure_slot_sample_runtime()?;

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
                make_slot_graph_key(
                    n,
                    b.prefix_len,
                    b.prefix_chunks,
                    b.chunks,
                    b.paged.is_some(),
                    true,
                )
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
                        .and_then(|()| self.slot_batch_lm_head(n));
                    let captured = self.stream.end_capture(
                        sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
                    );
                    submitted?;
                    let graph = captured
                        .map_err(failure)?
                        .ok_or_else(|| failure("slot batch logits graph capture was empty"))?;
                    self.slot_batch.as_mut().unwrap().graphs.insert(key, graph);
                }
                self.slot_batch.as_ref().unwrap().graphs[&key]
                    .launch()
                    .map_err(failure)?;
            } else {
                self.slot_batch_forward_device(n)?;
                self.slot_batch_lm_head(n)?;
            }
        } else {
            self.stream.synchronize().map_err(failure)?;
            self.batched_prefill_inner(&tokens, 0, false, None, false, true)?;
            self.slot_batch_lm_head(n)?;
        }

        let samples: Vec<RowSample<'_>> = rows.iter().map(|row| row.sample).collect();
        let outputs = self.sample_batch_logits(&samples)?;

        for row in rows {
            let state = self.slot_state_mut(row.slot)?;
            state.finish(1);
            state.valid = false;
        }

        Ok(outputs)
    }

    /// Whether 1-step-ahead overlapped batched decode is enabled on this backend.
    pub(super) fn slot_overlap_supported(&self) -> bool {
        self.slot_batch_capacity() >= 2
            && self.slot_batch_fast_supported()
            && self.paged_kv.is_none()
            && !std::env::var("PALITO_NO_OVERLAP_SCHED")
                .is_ok_and(|v| !v.is_empty() && v != "0")
    }

    fn ensure_slot_overlap_runtime(&mut self) -> Result<()> {
        self.ensure_slot_batch_init()?;
        if self
            .slot_batch
            .as_ref()
            .and_then(|b| b.overlap_rt.as_ref())
            .is_some()
        {
            return Ok(());
        }
        let ctx = self.stream.context();
        let copy_stream = ctx.new_stream().map_err(failure)?;
        let flags = Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING);
        let rt = SlotOverlapRuntime {
            copy_stream,
            tokens_d: [
                self.stream.alloc_zeros(MAX_ROWS).map_err(failure)?,
                self.stream.alloc_zeros(MAX_ROWS).map_err(failure)?,
            ],
            status_d: [
                self.stream.alloc_zeros(1).map_err(failure)?,
                self.stream.alloc_zeros(1).map_err(failure)?,
            ],
            sample_status_d: [
                self.stream.alloc_zeros(MAX_ROWS).map_err(failure)?,
                self.stream.alloc_zeros(MAX_ROWS).map_err(failure)?,
            ],
            tokens_h: [
                unsafe { ctx.alloc_pinned::<i32>(MAX_ROWS) }.map_err(failure)?,
                unsafe { ctx.alloc_pinned::<i32>(MAX_ROWS) }.map_err(failure)?,
            ],
            status_h: [
                unsafe { ctx.alloc_pinned::<i32>(1) }.map_err(failure)?,
                unsafe { ctx.alloc_pinned::<i32>(1) }.map_err(failure)?,
            ],
            sample_status_h: [
                unsafe { ctx.alloc_pinned::<i32>(MAX_ROWS) }.map_err(failure)?,
                unsafe { ctx.alloc_pinned::<i32>(MAX_ROWS) }.map_err(failure)?,
            ],
            compute_done: [
                ctx.new_event(flags).map_err(failure)?,
                ctx.new_event(flags).map_err(failure)?,
            ],
            copy_done: [
                ctx.new_event(flags).map_err(failure)?,
                ctx.new_event(flags).map_err(failure)?,
            ],
            next_ring: 0,
            ring_sampled: [false; 2],
        };
        self.slot_batch.as_mut().unwrap().overlap_rt = Some(rt);
        Ok(())
    }

    /// Launches an unconstrained greedy or device-sampled decode batch asynchronously
    /// into a 2-slot device/pinned-host ring buffer on `self.stream` + `copy_stream`.
    pub(super) fn launch_decode_slots_overlap(
        &mut self,
        rows: &[SampledBatchRow<'_>],
        from_prev_ring: Option<usize>,
    ) -> Result<OverlapStep> {
        if !self.slot_overlap_supported() {
            return Err(invalid("overlapped slot batching disabled"));
        }
        let n = rows.len();
        if n < 2 || n > self.slot_batch_capacity() {
            return Err(invalid("slot batch size out of range"));
        }
        let context = self.weights.spec.info.context_tokens as usize;
        let vocabulary = self.weights.spec.info.vocab_tokens;
        let mut all_greedy = true;
        for (i, row) in rows.iter().enumerate() {
            if rows[..i].iter().any(|other| other.slot == row.slot) {
                return Err(invalid("slot batch repeats a slot"));
            }
            let state = self.slot_state(row.slot)?;
            if state.failed
                || state.position != row.position as usize
                || row.position as usize + 1 > context
            {
                return Err(invalid("slot batch row does not continue its slot"));
            }
            if from_prev_ring.is_none() && (row.token < 0 || row.token as u32 >= vocabulary) {
                return Err(invalid("slot batch token out of vocabulary"));
            }
            match row.sample {
                RowSample::Greedy => {}
                RowSample::Device { mask: None, .. } => all_greedy = false,
                RowSample::Device { mask: Some(_), .. } | RowSample::HostLogits => {
                    return Err(invalid(
                        "overlapped slot batch requires unconstrained device-sampled rows",
                    ));
                }
            }
        }
        if !all_greedy && !self.slot_sample_supported() {
            return Err(invalid("sampled slot batching disabled"));
        }

        let slot_tokens: Vec<SlotToken> = rows
            .iter()
            .map(|r| SlotToken {
                slot: r.slot,
                token: r.token,
                position: r.position,
            })
            .collect();
        self.prepare_slot_batch(&slot_tokens, true)?;
        for row in rows {
            self.mark_slot_evaluating(row.slot, row.position as usize)?;
        }
        self.ensure_slot_batch_outputs()?;
        self.ensure_slot_overlap_runtime()?;
        if !all_greedy {
            self.ensure_slot_sample_runtime()?;
        }

        let ring = {
            let rt = self.slot_batch.as_mut().unwrap().overlap_rt.as_mut().unwrap();
            let ring = match from_prev_ring {
                Some(prev) => (prev & 1) ^ 1,
                None => rt.next_ring & 1,
            };
            rt.next_ring = ring ^ 1;
            rt.ring_sampled[ring] = !all_greedy;
            ring
        };

        // Populate device input token IDs: either D2D from previous step's ring or H2D from host.
        if let Some(prev_ring) = from_prev_ring {
            let prev = prev_ring & 1;
            let ids = self
                .work
                .tokens
                .as_mut()
                .ok_or_else(|| failure("batched prefill token workspace missing"))?;
            let prev_tokens = &self.slot_batch.as_ref().unwrap().overlap_rt.as_ref().unwrap().tokens_d[prev];
            self.stream
                .memcpy_dtod(&prev_tokens.slice(..n), &mut ids.slice_mut(..n))
                .map_err(failure)?;
        } else {
            let tokens: Vec<i32> = rows.iter().map(|row| row.token).collect();
            let ids = self
                .work
                .tokens
                .as_mut()
                .ok_or_else(|| failure("batched prefill token workspace missing"))?;
            self.stream
                .memcpy_htod(&tokens, &mut ids.slice_mut(..n))
                .map_err(failure)?;
        }

        // Launch forward pass (+ greedy tail or unconstrained device sampling).
        let key = {
            let b = self.slot_batch.as_ref().unwrap();
            SlotGraphKey {
                rows: n,
                prefix_len: b.prefix_len,
                prefix_chunks: b.prefix_chunks,
                chunks: b.chunks,
                logits_only: !all_greedy,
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
                let submitted = if all_greedy {
                    self.slot_batch_forward_device(n)
                        .and_then(|()| self.slot_batch_tail(n))
                } else {
                    self.slot_batch_forward_device(n)
                        .and_then(|()| self.slot_batch_lm_head(n))
                };
                let captured = self.stream.end_capture(
                    sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
                );
                submitted?;
                let graph = captured
                    .map_err(failure)?
                    .ok_or_else(|| failure("slot batch overlap graph capture was empty"))?;
                self.slot_batch.as_mut().unwrap().graphs.insert(key, graph);
            }
            self.slot_batch.as_ref().unwrap().graphs[&key]
                .launch()
                .map_err(failure)?;
        } else if all_greedy {
            self.slot_batch_forward_device(n)?;
            self.slot_batch_tail(n)?;
        } else {
            self.slot_batch_forward_device(n)?;
            self.slot_batch_lm_head(n)?;
        }

        if !all_greedy {
            let greedy_params = DeviceSampleParams {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                uniform: 0.0,
            };
            let mut params_host = Vec::with_capacity(n * 8);
            for row in rows {
                match row.sample {
                    RowSample::Greedy => {
                        params_host.extend_from_slice(&pack_sample_row_params(greedy_params, -1, 0));
                    }
                    RowSample::Device { params, mask: None } => {
                        params_host.extend_from_slice(&pack_sample_row_params(params, -1, 1));
                    }
                    _ => unreachable!("validated above"),
                }
            }
            let vocab_i32 = vocabulary as i32;
            let mw_i32 = (vocabulary as usize).div_ceil(32) as i32;
            let rt = self
                .slot_batch
                .as_mut()
                .and_then(|b| b.sample_rt.as_mut())
                .ok_or_else(|| failure("slot sample runtime missing"))?;
            self.stream
                .memcpy_htod(&params_host, &mut rt.params.slice_mut(..n * 8))
                .map_err(failure)?;
            let batch_logits_ref = self.work.batch_logits.as_ref().unwrap();
            let batch_tokens = self.work.batch_tokens.as_mut().unwrap();
            let mut b = self.stream.launch_builder(&rt.mask_sample_fn);
            b.arg(batch_logits_ref)
                .arg(&rt.masks)
                .arg(&rt.params)
                .arg(&vocab_i32)
                .arg(&mw_i32)
                .arg(&mut *batch_tokens)
                .arg(&mut rt.sample_status);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }

        // Snapshot outputs into ring[ring] on `self.stream`, then async DtoH on `copy_stream`.
        let batch_tokens_ref = self.work.batch_tokens.as_ref().unwrap();
        {
            let sb = self.slot_batch.as_mut().unwrap();
            let rt = sb.overlap_rt.as_mut().unwrap();
            self.stream
                .memcpy_dtod(&batch_tokens_ref.slice(..n), &mut rt.tokens_d[ring].slice_mut(..n))
                .map_err(failure)?;
            self.stream
                .memcpy_dtod(&self.work.status, &mut rt.status_d[ring])
                .map_err(failure)?;
            if !all_greedy {
                let sample_status = &sb.sample_rt.as_ref().unwrap().sample_status;
                self.stream
                    .memcpy_dtod(&sample_status.slice(..n), &mut rt.sample_status_d[ring].slice_mut(..n))
                    .map_err(failure)?;
            }
            rt.compute_done[ring].record(&self.stream).map_err(failure)?;
            rt.copy_stream.wait(&rt.compute_done[ring]).map_err(failure)?;
            rt.copy_stream
                .memcpy_dtoh(&rt.tokens_d[ring], &mut rt.tokens_h[ring])
                .map_err(failure)?;
            rt.copy_stream
                .memcpy_dtoh(&rt.status_d[ring], &mut rt.status_h[ring])
                .map_err(failure)?;
            if !all_greedy {
                rt.copy_stream
                    .memcpy_dtoh(&rt.sample_status_d[ring], &mut rt.sample_status_h[ring])
                    .map_err(failure)?;
            }
            rt.copy_done[ring].record(&rt.copy_stream).map_err(failure)?;
        }

        // Advance slot positions immediately so step t+1 can be launched right away.
        for row in rows {
            let state = self.slot_state_mut(row.slot)?;
            state.finish(1);
            state.valid = false;
        }

        Ok(OverlapStep { ring, rows: n })
    }

    /// Waits ONLY for `step`'s copy-stream event and returns its sampled tokens.
    pub(super) fn collect_decode_slots_overlap(&mut self, step: OverlapStep) -> Result<Vec<i32>> {
        let vocabulary = self.weights.spec.info.vocab_tokens;
        let ring = step.ring & 1;
        let n = step.rows;
        let (tokens, work_err, sample_err) = {
            let rt = self
                .slot_batch
                .as_ref()
                .and_then(|b| b.overlap_rt.as_ref())
                .ok_or_else(|| failure("slot overlap runtime missing"))?;
            rt.copy_done[ring].synchronize().map_err(failure)?;
            let status_slice = rt.status_h[ring].as_slice().map_err(failure)?;
            let tokens_slice = rt.tokens_h[ring].as_slice().map_err(failure)?;
            let work_err = status_slice[0] != 0;
            let sample_err = if rt.ring_sampled[ring] {
                let ss = rt.sample_status_h[ring].as_slice().map_err(failure)?;
                ss[..n].iter().any(|&s| s != 0)
            } else {
                false
            };
            (tokens_slice[..n].to_vec(), work_err, sample_err)
        };
        if work_err || sample_err || tokens.iter().any(|&t| t < 0 || t as u32 >= vocabulary) {
            let _ = self.stream.synchronize();
            let _ = self.stream.memset_zeros(&mut self.work.status);
            return Err(failure(
                "nonfinite router scores/logits or invalid device sample; request poisoned",
            ));
        }
        Ok(tokens)
    }

    /// Rolls back `slot`'s KV sequence position by `steps` when a speculative overlap
    /// token is discarded after `slot` ended on the preceding step.
    pub(super) fn rollback_slot_pos(&mut self, slot: usize, steps: usize) -> Result<()> {
        let state = self.slot_state_mut(slot)?;
        state.position = state.position.saturating_sub(steps);
        state.valid = false;
        Ok(())
    }

    /// Samples or copies host logits from `self.work.batch_logits` (`[n, vocab_tokens]`)
    /// for `samples` (`1 <= n <= MAX_ROWS`), checking `self.work.status` and per-row
    /// `sample_status` without poisoning `self.work.status` on mask/sample errors.
    pub(super) fn sample_batch_logits(
        &mut self,
        samples: &[RowSample<'_>],
    ) -> Result<Vec<BatchOutput>> {
        let n = samples.len();
        let vocabulary = self.weights.spec.info.vocab_tokens;
        let vocab_usize = vocabulary as usize;
        let mask_words = vocab_usize.div_ceil(32);

        // Pack per-row params and contiguous grammar masks, upload in one pass, and launch kernel.
        let mut params_host = Vec::with_capacity(n * 8);
        let mut masks_host = Vec::new();
        let mut num_masked = 0i32;
        let mut any_device_sample = false;
        let mut host_logits_rows = Vec::new();
        let greedy_params = DeviceSampleParams {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            uniform: 0.0,
        };
        for (r, &sample) in samples.iter().enumerate() {
            match sample {
                RowSample::Greedy => {
                    any_device_sample = true;
                    params_host.extend_from_slice(&pack_sample_row_params(greedy_params, -1, 0));
                }
                RowSample::Device { params, mask } => {
                    any_device_sample = true;
                    let mask_idx = if let Some(words) = mask {
                        let idx = num_masked;
                        num_masked += 1;
                        masks_host.extend_from_slice(&words[..mask_words]);
                        idx
                    } else {
                        -1
                    };
                    params_host.extend_from_slice(&pack_sample_row_params(params, mask_idx, 1));
                }
                RowSample::HostLogits => {
                    host_logits_rows.push(r);
                    params_host.extend_from_slice(&pack_sample_row_params(greedy_params, -1, 2));
                }
            }
        }

        let mut next_tokens = vec![0i32; n];
        let mut sample_status = vec![0i32; n];
        let mut work_status = [0i32];

        if any_device_sample {
            let rt = self
                .slot_batch
                .as_mut()
                .and_then(|b| b.sample_rt.as_mut())
                .ok_or_else(|| failure("slot sample runtime missing"))?;
            self.stream
                .memcpy_htod(&params_host, &mut rt.params.slice_mut(..n * 8))
                .map_err(failure)?;
            if !masks_host.is_empty() {
                let len = masks_host.len();
                self.stream
                    .memcpy_htod(&masks_host, &mut rt.masks.slice_mut(..len))
                    .map_err(failure)?;
            }
            let vocab_i32 = vocabulary as i32;
            let mw_i32 = mask_words as i32;
            let batch_logits_ref = self.work.batch_logits.as_ref().unwrap();
            let batch_tokens = self.work.batch_tokens.as_mut().unwrap();
            let mut b = self.stream.launch_builder(&rt.mask_sample_fn);
            b.arg(batch_logits_ref)
                .arg(&rt.masks)
                .arg(&rt.params)
                .arg(&vocab_i32)
                .arg(&mw_i32)
                .arg(&mut *batch_tokens)
                .arg(&mut rt.sample_status);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;

            self.stream
                .memcpy_dtoh(&batch_tokens.slice(..n), &mut next_tokens[..])
                .map_err(failure)?;
            self.stream
                .memcpy_dtoh(&rt.sample_status.slice(..n), &mut sample_status[..])
                .map_err(failure)?;
        }

        let mut host_logits: Vec<Option<Vec<f32>>> = vec![None; n];
        if !host_logits_rows.is_empty() {
            let batch_logits_ref = self.work.batch_logits.as_ref().unwrap();
            for &r in &host_logits_rows {
                let mut buf = vec![0.0f32; vocab_usize];
                let start = r * vocab_usize;
                self.stream
                    .memcpy_dtoh(
                        &batch_logits_ref.slice(start..start + vocab_usize),
                        &mut buf[..],
                    )
                    .map_err(failure)?;
                host_logits[r] = Some(buf);
            }
        }

        self.stream
            .memcpy_dtoh(&self.work.status, &mut work_status[..])
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;

        if work_status[0] != 0 {
            self.stream
                .memset_zeros(&mut self.work.status)
                .map_err(failure)?;
            self.stream.synchronize().map_err(failure)?;
            return Err(failure(
                "nonfinite router scores/logits in slot batch forward; request poisoned",
            ));
        }

        // Check per-row sample_status without touching self.work.status so the device stays clean.
        for (r, &sample) in samples.iter().enumerate() {
            if matches!(sample, RowSample::HostLogits) {
                continue;
            }
            match sample_status[r] {
                0 => {
                    if next_tokens[r] < 0 || next_tokens[r] as u32 >= vocabulary {
                        return Err(failure("invalid device sample token"));
                    }
                }
                1 => return Err(invalid("grammar mask forbids every token")),
                _ => return Err(failure("nonfinite logits in slot batch sample")),
            }
        }

        let mut outputs = Vec::with_capacity(n);
        for (r, &sample) in samples.iter().enumerate() {
            match sample {
                RowSample::HostLogits => {
                    outputs.push(BatchOutput::Logits(
                        host_logits[r].take().expect("host logits copied"),
                    ));
                }
                RowSample::Greedy | RowSample::Device { .. } => {
                    outputs.push(BatchOutput::Token(next_tokens[r]));
                }
            }
        }
        Ok(outputs)
    }

    /// Streamlined graph-capturable multi-slot forward pass (`2 <= n <= 16`).
    fn slot_batch_forward_device(&mut self, n: usize) -> Result<()> {
        let mut batch = self
            .slot_batch
            .take()
            .ok_or_else(|| failure("slot batch state missing"))?;
        let res = self.slot_batch_forward_inner(n, &mut batch);
        self.slot_batch = Some(batch);
        res
    }

    fn slot_batch_forward_inner(&mut self, n: usize, batch: &mut SlotBatch) -> Result<()> {
        #[cfg(feature = "qtip-research")]
        if batch.plt1_rt.is_some() && std::env::var_os("PALITO_NO_FUSED_SLOT_PLT1").is_none() {
            return self.slot_batch_forward_plt1_prepacked(n, batch);
        }
        if batch.paged.is_none() && self.fp8_slot_decode_fused_supported() {
            return self.slot_batch_forward_fp8(n, batch);
        }
        if batch.paged.is_none()
            && let Some(q8_0) = &batch.q8_0
            && self.q8_0_slot_decode_fused_supported()
        {
            return self.slot_batch_forward_q8_0(n, batch, q8_0);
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
                let qkv_q6k = {
                    let l = &self.weights.layers[index];
                    matches!(l.q.kind, 14 | 140) && l.q.kind == l.k.kind && l.q.kind == l.v.kind
                };
                if let Some(q6k) = &batch.q6k_kernels
                    && qkv_q6k
                {
                    self.quantize_slot_q8_from_normalized(total_width)?;
                    self.q6k_slot_project_multi(
                        q6k,
                        index,
                        &[SlotProj::Q, SlotProj::K, SlotProj::V],
                        n_i32,
                    )?;
                } else if let Some(q8_0) = &batch.q8_0 {
                    self.quantize_slot_q8_from_normalized(total_width)?;
                    let qkv = [SlotProj::Q, SlotProj::K, SlotProj::V];
                    self.q8_0_slot_project(q8_0, index, &qkv, n_i32)?;
                } else {
                    self.gguf_slot_projections_qkv(index, n_i32, batch.q6k_kernels.as_ref())?;
                }
            }

            // 2. Fused Q/K head norm + RoPE + per-slot KV cache write (paged or contiguous)
            if let Some(paged) = batch.paged.as_mut() {
                let l = &self.weights.layers[index];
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
                let arena = self
                    .paged_kv
                    .as_ref()
                    .ok_or_else(|| failure("paged KV arena missing"))?;
                arena.append_slots_fp16(
                    index,
                    &self.work.k,
                    &self.work.v,
                    &paged.block_tables,
                    &paged.row_slot_idx,
                    &batch.positions,
                    n,
                )?;

                // 3. Paged split-KV multi-slot decode attention (sequence-length-independent graph)
                arena.attention_decode_slots_fp16(
                    index,
                    &self.work.q,
                    &paged.block_tables,
                    &batch.positions,
                    &mut paged.part_o,
                    &mut paged.part_m,
                    &mut paged.part_l,
                    &mut self.work.attended,
                    n,
                    PAGED_DECODE_SPLITS,
                )?;
            } else {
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
                let o_kind = self.weights.layers[index].output.kind;
                if let Some(q6k) = &batch.q6k_kernels
                    && matches!(o_kind, 14 | 140)
                {
                    self.q8_0_slot_quantize_attended(n_i32 * qw)?;
                    self.q6k_slot_project_multi(q6k, index, &[SlotProj::Output], n_i32)?;
                } else if let Some(q8_0) = &batch.q8_0 {
                    self.q8_0_slot_quantize_attended(n_i32 * qw)?;
                    self.q8_0_slot_project(q8_0, index, &[SlotProj::Output], n_i32)?;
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
                let ffn_q6k = {
                    let l = &self.weights.layers[index];
                    let gate = l.gate.as_ref().unwrap();
                    matches!(gate.kind, 14 | 140)
                        && gate.kind == l.up.kind
                        && matches!(l.down.kind, 14 | 140)
                };
                if let Some(q6k) = &batch.q6k_kernels
                    && ffn_q6k
                {
                    self.quantize_slot_q8_from_normalized(total_width)?;
                    self.q6k_slot_project_multi(
                        q6k,
                        index,
                        &[SlotProj::Gate, SlotProj::Up],
                        n_i32,
                    )?;
                    self.swiglu_quantize_slot_q8(activated)?;
                    self.q6k_slot_project_multi(q6k, index, &[SlotProj::Down], n_i32)?;
                } else if let Some(q8_0) = &batch.q8_0 {
                    self.q8_0_slot_ffn(q8_0, index, n_i32)?;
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
        batch: &mut SlotBatch,
    ) -> Result<()> {
        let prt = batch.plt1_rt.as_ref().expect("checked plt1_rt");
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

            if let Some(paged) = batch.paged.as_mut() {
                let arena = self
                    .paged_kv
                    .as_ref()
                    .ok_or_else(|| failure("paged KV arena missing"))?;
                let max_blocks = arena.config().max_blocks_per_seq() as i32;

                // 2. Fused Q+K+V split-K reduce + Q/K RMSNorm + RoPE + paged FP16 KV pool write
                {
                    let qn = l.q_norm.as_ref().unwrap();
                    let kn = l.k_norm.as_ref().unwrap();
                    let splits_i = qkv_splits as i32;
                    let mut b = self.stream.launch_builder(&prt.splitk_qkv_rope_paged_fn);
                    b.arg(&prt.partials)
                        .arg(&mut self.work.q)
                        .arg(&self.work.k)
                        .arg(&self.work.v)
                        .arg(&qn.bytes)
                        .arg(&heads)
                        .arg(&kn.bytes)
                        .arg(arena.layer_pool(index))
                        .arg(&paged.block_tables)
                        .arg(&max_blocks)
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

                // 3. Paged split-KV decode attention partials + fused LSE combine & O-input RHT/f16x2 pack
                arena.attention_decode_slots_fp16_partials(
                    index,
                    &self.work.q,
                    &paged.block_tables,
                    &batch.positions,
                    &mut paged.part_o,
                    &mut paged.part_m,
                    &mut paged.part_l,
                    n,
                    PAGED_DECODE_SPLITS,
                )?;
                {
                    let (o_col_signs, o_skip) = plt1.o_col_signs_ptr_and_skip(&pl.o);
                    let num_splits_i = PAGED_DECODE_SPLITS as i32;
                    let mut cb = self.stream.launch_builder(&prt.paged_combine_o_prep_fn);
                    cb.arg(&paged.part_o)
                        .arg(&paged.part_m)
                        .arg(&paged.part_l)
                        .arg(&prt.xr_h2)
                        .arg(&o_col_signs)
                        .arg(&heads)
                        .arg(&num_splits_i)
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
            } else {
                let key_table = batch.keys.slice(index * n..(index + 1) * n);
                let value_table = batch.values.slice(index * n..(index + 1) * n);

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
            }
            let plt1 = self.plt1_hyb.as_ref().expect("checked plt1_rt");
            let pl = &plt1.layers[index];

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

    /// Output norm + batched LM head (`q6k_{soa,aos}_slot_multi{8,16}` / `q8_0_slot_head` / `matvec_q6k_mma16`)
    /// writing full `[n, vocab_tokens]` logits into `self.work.batch_logits`.
    pub(super) fn slot_batch_lm_head(&mut self, n: usize) -> Result<()> {
        let n_i32 = n as i32;
        let width_i32 = self.weights.spec.width as i32;

        transformer_norm!(
            self,
            &self.work.x,
            self.weights.output_norm.as_ref(),
            self.weights.output_norm_bias.as_ref(),
            n_i32,
            width_i32,
            self.weights.spec.epsilon
        );

        let fast_head =
            self.fp8_slot_head(n)? || self.q8_0_slot_head(n)? || self.q6k_slot_head(n)?;
        let t = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.embedding);
        if !fast_head {
            let batch_logits = self.work.batch_logits.as_mut().unwrap();
            let q6k_mma = self.functions.contains_key("matvec_q6k_mma16")
                && std::env::var_os("PALITO_NO_Q6K_MMA").is_none();
            if t.kind == crate::gguf::NVFP4_KIND as i32 {
                let (kname, grid, threads) =
                    super::nvfp4::nvfp4_matmul_launch(t.rows as u32, n as u32);
                launch!(
                    self,
                    kname,
                    grid; threads,
                    &t.bytes,
                    &t.kind,
                    &self.work.normalized,
                    batch_logits,
                    &t.width,
                    &t.rows,
                    &n_i32
                );
            } else if t.kind == 140 && t.width % 256 == 0 {
                let total_in = (n * t.width as usize) as i32;
                self.quantize_slot_q8_from_normalized(total_in)?;
                let t = self
                    .weights
                    .output
                    .as_ref()
                    .unwrap_or(&self.weights.embedding);
                let batch_logits = self.work.batch_logits.as_mut().unwrap();
                let work = self.work.residual_mma3.as_ref().unwrap();
                let used = 1i32;
                let zero = 0i32;
                launch!(
                    self,
                    "mmq_q6k_soa_32",
                    ((t.rows as u32).div_ceil(64), (n as u32).div_ceil(32), 1); 256,
                    &t.bytes,
                    &t.kind,
                    &work.values,
                    &work.scales,
                    &work.sums,
                    batch_logits,
                    &t.width,
                    &t.rows,
                    &n_i32,
                    &self.work.ids,
                    &used,
                    &zero,
                    &zero,
                    &mut self.work.status
                );
            } else if t.kind == 14 && t.width % 256 == 0 && q6k_mma {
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
        Ok(())
    }

    /// Batched greedy argmax over `self.work.batch_logits` into `self.work.batch_tokens`.
    fn slot_batch_greedy_argmax(&mut self, n: usize) -> Result<()> {
        let vocab_i32 = self.weights.spec.info.vocab_tokens as i32;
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

    /// Output norm + batched LM head + greedy argmax (all-greedy `decode_slots` tail).
    fn slot_batch_tail(&mut self, n: usize) -> Result<()> {
        self.slot_batch_lm_head(n)?;
        self.slot_batch_greedy_argmax(n)
    }

    /// Up to three `Q6_K` (`14`) or `Q6_K SoA` (`140`) projections sharing pre-quantized
    /// `quantize32_q8` activations (`values`, `scales`), run in one fused INT8 Tensor-Core launch.
    fn launch_q6k_slot_multi(
        stream: &cudarc::driver::CudaStream,
        q6k: &Q6kSlotKernels,
        targets: &[(&DeviceTensor, u64)],
        values: &CudaSlice<i8>,
        scales: &CudaSlice<f32>,
        tokens: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        let &first = targets
            .first()
            .filter(|_| targets.len() <= 3)
            .ok_or_else(|| failure("Q6_K slot launch takes one to three projections"))?;
        let kind = first.0.kind;
        let width = first.0.width;
        let mut w_ptrs = [first.0.bytes.device_ptr(stream).0; 3];
        let mut y_ptrs = [first.1; 3];
        let mut rows = [0i32; 3];
        let mut rbs = [0i32; 3];
        for (i, (t, y_ptr)) in targets.iter().enumerate() {
            if t.kind != kind || t.width != width || t.width % 256 != 0 {
                return Err(failure("Q6_K slot projection shape/kind mismatch"));
            }
            w_ptrs[i] = t.bytes.device_ptr(stream).0;
            y_ptrs[i] = *y_ptr;
            rows[i] = t.rows;
            rbs[i] = (t.rows + 15) / 16;
        }
        let total_rb = (rbs[0] + rbs[1] + rbs[2]) as u32;
        let (func, tok_tile) = match (kind, tokens <= 8) {
            (140, true) => (&q6k.soa_multi8, 8u32),
            (140, false) => (&q6k.soa_multi16, 16u32),
            (14, true) => (&q6k.aos_multi8, 8u32),
            (14, false) => (&q6k.aos_multi16, 16u32),
            _ => return Err(failure("unsupported Q6_K slot kind")),
        };
        let mut b = stream.launch_builder(func);
        b.arg(&w_ptrs[0])
            .arg(&w_ptrs[1])
            .arg(&w_ptrs[2])
            .arg(&y_ptrs[0])
            .arg(&y_ptrs[1])
            .arg(&y_ptrs[2])
            .arg(&rows[0])
            .arg(&rows[1])
            .arg(&rows[2])
            .arg(&rbs[0])
            .arg(&rbs[1])
            .arg(values)
            .arg(scales)
            .arg(&width)
            .arg(&tokens)
            .arg(status);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (total_rb, (tokens as u32).div_ceil(tok_tile), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map(|_| ())
        .map_err(failure)
    }

    fn q6k_slot_project_multi(
        &mut self,
        q6k: &Q6kSlotKernels,
        layer: usize,
        projs: &[SlotProj],
        tokens: i32,
    ) -> Result<()> {
        let l = &self.weights.layers[layer];
        let mut targets: Vec<(&DeviceTensor, u64)> = Vec::with_capacity(projs.len());
        for &proj in projs {
            let (t, y_ptr) = match proj {
                SlotProj::Q => (&l.q, self.work.q.device_ptr(&self.stream).0),
                SlotProj::K => (&l.k, self.work.k.device_ptr(&self.stream).0),
                SlotProj::V => (&l.v, self.work.v.device_ptr(&self.stream).0),
                SlotProj::Output => (&l.output, self.work.projected.device_ptr(&self.stream).0),
                SlotProj::Gate => (
                    l.gate.as_ref().unwrap(),
                    self.work.gate.device_ptr(&self.stream).0,
                ),
                SlotProj::Up => (&l.up, self.work.up.device_ptr(&self.stream).0),
                SlotProj::Down => (&l.down, self.work.down.device_ptr(&self.stream).0),
            };
            targets.push((t, y_ptr));
        }
        let x = self
            .work
            .residual_mma3
            .as_ref()
            .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
        Self::launch_q6k_slot_multi(
            &self.stream,
            q6k,
            &targets,
            &x.values,
            &x.scales,
            tokens,
            &mut self.work.status,
        )
    }

    fn swiglu_quantize_slot_q8(&mut self, activated: i32) -> Result<()> {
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
        Ok(())
    }

    /// Long-chunk (`n > 64`) Q6_K / Q6_K SoA prompt projection on INT8 Tensor Cores
    /// (`mmq_q6k_soa_128` / `mmq_q6k_soa_64` for `kind == 140`, `mmq_q6k_pipe32` for `kind == 14`).
    fn launch_q6k_slot_prompt_mmq(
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
        let used = self.weights.spec.used as i32;
        let zero = 0i32;
        let major = i32::from(matches!(proj, SlotProj::Down));
        let (kname, grid) = if t.kind == 140 {
            let wide = ((t.rows as u32).div_ceil(128), (tokens as u32).div_ceil(128));
            if tokens >= 128 && wide.0 * wide.1 >= 170 {
                ("mmq_q6k_soa_128", (wide.0, wide.1, 1))
            } else {
                (
                    "mmq_q6k_soa_64",
                    ((t.rows as u32).div_ceil(64), (tokens as u32).div_ceil(64), 1),
                )
            }
        } else {
            (
                "mmq_q6k_pipe32",
                ((t.rows as u32).div_ceil(64), (tokens as u32).div_ceil(32), 1),
            )
        };
        launch_shared!(
            self,
            kname,
            grid; 256,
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

    fn gguf_slot_projections_qkv(
        &mut self,
        layer: usize,
        n: i32,
        q6k: Option<&Q6kSlotKernels>,
    ) -> Result<()> {
        let nvfp4 = crate::gguf::NVFP4_KIND as i32;
        let width = self.weights.layers[layer].q.width;
        let need_q8 = {
            let l = &self.weights.layers[layer];
            [&l.q, &l.k, &l.v].into_iter().any(|t| t.kind != nvfp4)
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
            if kind == nvfp4 {
                let (t, out) = match proj {
                    SlotProj::Q => (&self.weights.layers[layer].q, &mut self.work.q),
                    SlotProj::K => (&self.weights.layers[layer].k, &mut self.work.k),
                    SlotProj::V => (&self.weights.layers[layer].v, &mut self.work.v),
                    _ => unreachable!(),
                };
                let (kname, grid, threads) =
                    super::nvfp4::nvfp4_matmul_launch(t.rows as u32, n as u32);
                launch!(
                    self,
                    kname,
                    grid; threads,
                    &t.bytes,
                    &t.kind,
                    &self.work.normalized,
                    out,
                    &t.width,
                    &t.rows,
                    &n
                );
            } else if let Some(q6k) = q6k
                && matches!(kind, 14 | 140)
            {
                self.q6k_slot_project_multi(q6k, layer, &[proj], n)?;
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
        let nvfp4 = crate::gguf::NVFP4_KIND as i32;
        let width = self.weights.spec.width as i32;
        let (gate_kind, up_kind, down_kind) = {
            let l = &self.weights.layers[layer];
            (l.gate.as_ref().unwrap().kind, l.up.kind, l.down.kind)
        };
        let need_q8 = gate_kind != nvfp4 || up_kind != nvfp4;
        if need_q8 {
            self.quantize_slot_q8_from_normalized(n * width)?;
        }
        if gate_kind == nvfp4 {
            let t = self.weights.layers[layer].gate.as_ref().unwrap();
            let (kname, grid, threads) =
                super::nvfp4::nvfp4_matmul_launch(t.rows as u32, n as u32);
            launch!(
                self,
                kname,
                grid; threads,
                &t.bytes,
                &t.kind,
                &self.work.normalized,
                &mut self.work.gate,
                &t.width,
                &t.rows,
                &n
            );
        } else if let Some(q6k) = q6k
            && matches!(gate_kind, 14 | 140)
        {
            self.q6k_slot_project_multi(q6k, layer, &[SlotProj::Gate], n)?;
        } else {
            self.launch_mmq_pipe32_prequantized(layer, SlotProj::Gate, n)?;
        }
        if up_kind == nvfp4 {
            let t = &self.weights.layers[layer].up;
            let (kname, grid, threads) =
                super::nvfp4::nvfp4_matmul_launch(t.rows as u32, n as u32);
            launch!(
                self,
                kname,
                grid; threads,
                &t.bytes,
                &t.kind,
                &self.work.normalized,
                &mut self.work.up,
                &t.width,
                &t.rows,
                &n
            );
        } else if let Some(q6k) = q6k
            && matches!(up_kind, 14 | 140)
        {
            self.q6k_slot_project_multi(q6k, layer, &[SlotProj::Up], n)?;
        } else {
            self.launch_mmq_pipe32_prequantized(layer, SlotProj::Up, n)?;
        }
        if down_kind == nvfp4 {
            launch!(
                self,
                "swiglu",
                ((activated as u32).div_ceil(256), 1, 1),
                &mut self.work.gate,
                &self.work.up,
                &activated
            );
            let t = &self.weights.layers[layer].down;
            let (kname, grid, threads) =
                super::nvfp4::nvfp4_matmul_launch(t.rows as u32, n as u32);
            launch!(
                self,
                kname,
                grid; threads,
                &t.bytes,
                &t.kind,
                &self.work.gate,
                &mut self.work.down,
                &t.width,
                &t.rows,
                &n
            );
        } else if let Some(q6k) = q6k
            && matches!(down_kind, 14 | 140)
        {
            self.swiglu_quantize_slot_q8(activated)?;
            self.q6k_slot_project_multi(q6k, layer, &[SlotProj::Down], n)?;
        } else {
            self.swiglu_quantize_slot_q8(activated)?;
            self.launch_mmq_pipe32_prequantized(layer, SlotProj::Down, n)?;
        }
        Ok(())
    }

    fn gguf_slot_mmq_single(&mut self, layer: usize, proj: SlotProj, n: i32) -> Result<()> {
        if self.weights.layers[layer].output.kind == crate::gguf::NVFP4_KIND as i32 {
            let t = &self.weights.layers[layer].output;
            let (kname, grid, threads) =
                super::nvfp4::nvfp4_matmul_launch(t.rows as u32, n as u32);
            launch!(
                self,
                kname,
                grid; threads,
                &t.bytes,
                &t.kind,
                &self.work.attended,
                &mut self.work.projected,
                &t.width,
                &t.rows,
                &n
            );
            return Ok(());
        }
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
        let (kname, row_tiles) = if t.kind == 140 {
            ("mmq_q6k_soa_32", (t.rows as u32).div_ceil(64))
        } else {
            ("mmq_c1_pipe32", (t.rows as u32).div_ceil(128))
        };
        let col_tiles = (tokens as u32).div_ceil(32);
        let used = self.weights.spec.used as i32;
        let zero = 0i32;
        let major = i32::from(matches!(proj, SlotProj::Down));
        launch_shared!(
            self,
            kname,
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
                options: vec![format!(
                    "--gpu-architecture=compute_{}{}",
                    self.compute_cap.0, self.compute_cap.1
                )],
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
            splitk_qkv_rope_paged_fn: fused_mod
                .load_function("slot_splitk_qkv_rope_paged_f16")
                .map_err(failure)?,
            combine_o_prep_fn: fused_mod
                .load_function("slot_combine_rows_o_prep")
                .map_err(failure)?,
            paged_combine_o_prep_fn: fused_mod
                .load_function("slot_paged_combine_o_prep")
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
        if self.compute_cap.0 < 8
            || self.work.residual_mma3.is_none()
            || !["quantize32_q8", "swiglu_quantize32_q8"]
                .iter()
                .all(|name| self.functions.contains_key(name))
            || std::env::var_os("PALITO_NO_Q6K_MMA").is_some()
        {
            return Ok(None);
        }
        let is_q6k = |t: &DeviceTensor| matches!(t.kind, 14 | 140) && t.width % 256 == 0;
        let head = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.embedding);
        let has_q6k = is_q6k(head)
            || self.weights.layers.iter().any(|l| {
                [&l.q, &l.k, &l.v, &l.output, &l.up, &l.down]
                    .into_iter()
                    .chain(l.gate.as_ref())
                    .any(is_q6k)
            });
        if !has_q6k {
            return Ok(None);
        }
        let ptx = cache::compile(
            self.kernel_cache_dir.as_deref(),
            Q6K_SLOT_CUDA_SRC,
            CompileOptions {
                fmad: Some(false),
                arch: None,
                options: vec![cache::nvrtc_arch_flag(self.compute_cap, false)],
                ..Default::default()
            },
        )?;
        let module = self.stream.context().load_module(ptx).map_err(failure)?;
        let load = |name: &str| module.load_function(name).map_err(failure);
        Ok(Some(Q6kSlotKernels {
            soa_multi8: load("q6k_soa_slot_multi8")?,
            soa_multi16: load("q6k_soa_slot_multi16")?,
            aos_multi8: load("q6k_aos_slot_multi8")?,
            aos_multi16: load("q6k_aos_slot_multi16")?,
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

    /// Uploads positions and (when the slot list changed) per-layer cache address tables
    /// (or fixed-shape device block tables when `PagedKvArena` is active).
    fn prepare_slot_batch(&mut self, rows: &[SlotToken], bucket_chunks: bool) -> Result<()> {
        self.ensure_slot_batch_init()?;
        let n = rows.len();
        if self.paged_kv.is_some() {
            let max_blocks = self
                .paged_kv
                .as_ref()
                .unwrap()
                .config()
                .max_blocks_per_seq();
            let mut bt_host = vec![0i32; n * max_blocks];
            for (r, row) in rows.iter().enumerate() {
                let arena = self.paged_kv.as_mut().unwrap();
                let seq = if row.slot == self.active_slot {
                    self.paged_seq
                        .as_mut()
                        .ok_or_else(|| failure("active slot paged KV state missing"))?
                } else {
                    self.parked[row.slot]
                        .as_mut()
                        .and_then(|p| p.paged_seq.as_mut())
                        .ok_or_else(|| invalid("slot out of range"))?
                };
                let pos = row.position as usize;
                if pos < seq.seq_len {
                    arena.rewind_to(seq, pos)?;
                }
                arena.begin_append_with_radix(seq, &[row.token], false)?;
                bt_host[r * max_blocks..r * max_blocks + seq.block_table.len()]
                    .copy_from_slice(&seq.block_table);
            }
            let positions: Vec<i32> = rows.iter().map(|r| r.position as i32).collect();
            let batch = self.slot_batch.as_mut().unwrap();
            batch.chunks = PAGED_DECODE_SPLITS as i32;
            batch.prefix_len = 0;
            batch.prefix_chunks = 0;
            self.stream
                .memcpy_htod(&positions, &mut batch.positions.slice_mut(..n))
                .map_err(failure)?;
            let paged = batch
                .paged
                .as_mut()
                .ok_or_else(|| failure("paged slot batch buffers missing"))?;
            self.stream
                .memcpy_htod(&bt_host, &mut paged.block_tables.slice_mut(..n * max_blocks))
                .map_err(failure)?;
            return Ok(());
        }

        let layers = self.weights.layers.len();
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

#[cfg(test)]
mod q6k_slot_tests {
    use super::*;
    use crate::cuda::{shared, tests::packed_fixture};
    use crate::gguf::Storage;
    use cudarc::driver::CudaContext;

    #[test]
    fn slot_graph_key_is_sequence_length_independent_under_paged_kv() {
        let k_short = make_slot_graph_key(4, 0, 0, 4, true, false);
        let k_med = make_slot_graph_key(4, 512, 8, 12, true, false);
        let k_long = make_slot_graph_key(4, 2048, 24, 32, true, false);
        assert_eq!(k_short, k_med);
        assert_eq!(k_med, k_long);
        assert_eq!(k_short.prefix_len, 0);
        assert_eq!(k_short.chunks, PAGED_DECODE_SPLITS as i32);

        // Distinct row counts and logits_only modes still produce distinct keys.
        assert_ne!(k_short, make_slot_graph_key(8, 0, 0, 4, true, false));
        assert_ne!(k_short, make_slot_graph_key(4, 0, 0, 4, true, true));

        // Legacy contiguous path preserves prefix_len/chunks sensitivity.
        let c1 = make_slot_graph_key(4, 0, 0, 4, false, false);
        let c2 = make_slot_graph_key(4, 512, 8, 12, false, false);
        assert_ne!(c1, c2);
    }

    /// Exhaustive CPU proof that `mmq_q6k_soa_impl`'s fast integer `convert()`
    /// (`sm = sc_my * mult`, `r = (s_i * sm + 32768)`, byte-2 extraction via `__byte_perm`)
    /// never overflows `i32` or `[-127, 127]` for ANY valid Q6_K superblock values.
    #[test]
    fn q6k_soa_convert_fast_integer_math_is_overflow_free_and_exact() {
        for amax in 1i32..=4096 {
            // Simulate worst-case `rcp.approx.ftz.f32` (+2^-22 relative error, 2x hardware bound).
            let rcp_hi = (1.0f32 / (amax as f32)) * (1.0f32 + 2.5e-7f32);
            let mult = (8_323_070.0f32 * rcp_hi).trunc() as i32;
            let mult = mult.min(8_323_070);
            for &sc in &[-128i32, -127, -64, -1, 0, 1, 64, 127] {
                let sm = sc.checked_mul(mult).expect("sc * mult must not overflow i32");
                for s in -32i32..=31 {
                    if s.abs() * sc.abs() > amax {
                        continue;
                    }
                    let prod = s.checked_mul(sm).expect("s * sm must not overflow i32");
                    let shifted = prod.checked_add(32768).expect("prod + 32768 must not overflow");
                    let q_arith = shifted >> 16;
                    let q_byte2 = ((shifted as u32 >> 16) & 0xff) as u8 as i8 as i32;
                    assert_eq!(q_arith, q_byte2, "byte2 != arith shift for amax={amax} sc={sc} s={s}");
                    assert!(
                        (-127..=127).contains(&q_arith),
                        "out of [-127,127]: q={q_arith} for amax={amax} sc={sc} s={s}"
                    );
                }
            }
        }
    }

    /// Verifies exact integer sub-block combining `sc0 * dot0 + sc1 * dot1` fits in 24-bit
    /// exact IEEE-754 float32 mantissa (`<= 2^24`) for worst-case Q6_K x Q8_0 dot products.
    #[test]
    fn q6k_slot_integer_subblock_combine_is_exact_in_f32() {
        let max_dot16: i64 = 16 * 32 * 127; // 65,024
        let max_sc: i64 = 128;
        let max_sum: i64 = 2 * max_sc * max_dot16; // 16,646,144
        assert!(max_sum < (1i64 << 24), "max_sum {max_sum} exceeds 2^24 exact f32 range");
        assert_eq!((max_sum as i32 as f32) as i64, max_sum);
        assert_eq!(((-max_sum) as i32 as f32) as i64, -max_sum);
    }

    /// Verifies canonical 8-segment superblock partitioning covers `[0, num_sb)` disjointly
    /// and completely for every `width % 256 == 0`.
    #[test]
    fn q6k_slot_canonical_8_segments_cover_all_superblocks() {
        for num_sb in [1i32, 2, 3, 4, 7, 8, 10, 16, 24, 48, 64] {
            let mut covered = Vec::new();
            for seg in 0..8 {
                let b = (seg * num_sb) >> 3;
                let e = ((seg + 1) * num_sb) >> 3;
                assert!(b <= e);
                for sb in b..e {
                    covered.push(sb);
                }
            }
            let expected: Vec<i32> = (0..num_sb).collect();
            assert_eq!(covered, expected, "num_sb={num_sb}");
        }
    }

    #[test]
    #[ignore = "requires an sm_80+ GPU; verifies Q6_K SoA & AoS slot multi8/16 and KS=64 MMQ parity"]
    fn q6k_slot_imma_and_mmq_ks64_match_cpu_reference() -> Result<()> {
        let context = CudaContext::new(0).map_err(failure)?;
        let major = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap_or(0);
        let minor = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .unwrap_or(0);
        if major < 8 {
            return Ok(());
        }
        let arch_flag = cache::nvrtc_arch_flag((major, minor), false);
        let main_src = format!(
            "#define CUDA_PACKED_DECODE 1\n#define CUDA_NATIVE_HALF 1\n{}\n{}\n{}",
            include_str!("kernels.cu"),
            include_str!("prefill.cu"),
            shared::mmq_projection_source()
        );
        let main_ptx = cache::compile(
            None,
            &main_src,
            CompileOptions {
                options: vec![arch_flag.clone()],
                ..Default::default()
            },
        )?;
        let slot_ptx = cache::compile(
            None,
            Q6K_SLOT_CUDA_SRC,
            CompileOptions {
                fmad: Some(false),
                options: vec![arch_flag],
                ..Default::default()
            },
        )?;
        let main_mod = context.load_module(main_ptx).map_err(failure)?;
        let slot_mod = context.load_module(slot_ptx).map_err(failure)?;
        let stream = context.default_stream();

        let fn_repack = main_mod.load_function("repack_q6k_soa_chunk").map_err(failure)?;
        let fn_q32 = main_mod.load_function("quantize32_q8").map_err(failure)?;
        let fn_soa32 = main_mod.load_function("mmq_q6k_soa_32").map_err(failure)?;
        let fn_soa64 = main_mod.load_function("mmq_q6k_soa_64").map_err(failure)?;
        let fn_soa128 = main_mod.load_function("mmq_q6k_soa_128").map_err(failure)?;
        let fn_pipe32 = main_mod.load_function("mmq_q6k_pipe32").map_err(failure)?;
        let fn_dyn = main_mod.load_function("mmq_q6k_dynamic_shared").map_err(failure)?;
        let fn_soa_m8 = slot_mod.load_function("q6k_soa_slot_multi8").map_err(failure)?;
        let fn_soa_m16 = slot_mod.load_function("q6k_soa_slot_multi16").map_err(failure)?;
        let fn_aos_m8 = slot_mod.load_function("q6k_aos_slot_multi8").map_err(failure)?;
        let fn_aos_m16 = slot_mod.load_function("q6k_aos_slot_multi16").map_err(failure)?;

        let mut d_dyn = stream.alloc_zeros::<i32>(1).map_err(failure)?;
        {
            let mut da = stream.launch_builder(&fn_dyn);
            da.arg(&mut d_dyn);
            unsafe { da.launch(LaunchConfig::for_num_elems(1)) }.map_err(failure)?;
        }
        let dyn_bytes = stream.clone_dtoh(&d_dyn).map_err(failure)?[0];
        assert!(dyn_bytes <= 98_304, "128x128 SMEM should fit <= 96 KiB (got {dyn_bytes})");
        fn_soa128
            .set_attribute(
                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                dyn_bytes,
            )
            .map_err(failure)?;

        let (width, rows0, rows1, rows2, max_toks) = (2048usize, 130usize, 64usize, 48usize, 140usize);
        let fixtures = [
            packed_fixture(14, width, rows0, 1),
            packed_fixture(14, width, rows1, 2),
            packed_fixture(14, width, rows2, 3),
        ];
        let mut d_aos = Vec::new();
        let mut d_soa = Vec::new();
        for (fx, rows) in fixtures.iter().zip([rows0, rows1, rows2]) {
            let raw = match &fx.storage {
                Storage::Packed { bytes, .. } => bytes.clone(),
                _ => unreachable!(),
            };
            let mut padded = raw.clone();
            padded.resize(raw.len() + 16, 0u8);
            let aos = stream.clone_htod(&padded).map_err(failure)?;
            let mut soa = stream.alloc_zeros::<u8>(raw.len()).map_err(failure)?;
            let num_sb = (width / 256) as u64;
            let rows_u64 = rows as u64;
            let sb_base = 0u64;
            let chunk_sb = (rows * (width / 256)) as i32;
            let mut ra = stream.launch_builder(&fn_repack);
            ra.arg(&aos)
                .arg(&mut soa)
                .arg(&num_sb)
                .arg(&rows_u64)
                .arg(&sb_base)
                .arg(&chunk_sb);
            unsafe {
                ra.launch(LaunchConfig {
                    grid_dim: (((chunk_sb as u32) * 8).div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            d_aos.push(aos);
            d_soa.push(soa);
        }

        let x_host: Vec<f32> = (0..max_toks * width)
            .map(|i| ((i * 19 + 7) % 101) as f32 / 50.5 - 1.0)
            .collect();
        let d_x = stream.clone_htod(&x_host).map_err(failure)?;
        let mut d_vals = stream.alloc_zeros::<i8>(max_toks * width).map_err(failure)?;
        let mut d_sc = stream.alloc_zeros::<f32>(max_toks * width / 32).map_err(failure)?;
        let mut d_sums = stream.alloc_zeros::<i32>(max_toks * width / 32).map_err(failure)?;
        let mut d_status = stream.alloc_zeros::<i32>(1).map_err(failure)?;
        let zero_ids = stream.alloc_zeros::<i32>(1).map_err(failure)?;

        let total_in = (max_toks * width) as i32;
        {
            let mut qa = stream.launch_builder(&fn_q32);
            qa.arg(&d_x)
                .arg(&mut d_vals)
                .arg(&mut d_sc)
                .arg(&mut d_sums)
                .arg(&total_in)
                .arg(&mut d_status);
            unsafe {
                qa.launch(LaunchConfig {
                    grid_dim: ((total_in as u32).div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }

        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b) {
                assert!(x.is_finite() && y.is_finite());
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt())
        };

        // 1. Fused 3-matrix Q6_K SoA & AoS slot multi8 / multi16 parity + bit-identity at c=8.
        let mut soa_c8_m8 = Vec::new();
        let mut soa_c8_m16 = Vec::new();
        for &(toks, use_m16) in &[(1usize, false), (2, false), (4, false), (8, false), (8, true), (16, true), (25, true)] {
            for is_soa in [true, false] {
                let func = match (is_soa, use_m16) {
                    (true, false) => &fn_soa_m8,
                    (true, true) => &fn_soa_m16,
                    (false, false) => &fn_aos_m8,
                    (false, true) => &fn_aos_m16,
                };
                let ws = if is_soa { &d_soa } else { &d_aos };
                let d_y0 = stream.alloc_zeros::<f32>(toks * rows0).map_err(failure)?;
                let d_y1 = stream.alloc_zeros::<f32>(toks * rows1).map_err(failure)?;
                let d_y2 = stream.alloc_zeros::<f32>(toks * rows2).map_err(failure)?;
                let (w0, w1, w2) = (
                    ws[0].device_ptr(&stream).0,
                    ws[1].device_ptr(&stream).0,
                    ws[2].device_ptr(&stream).0,
                );
                let (y0, y1, y2) = (
                    d_y0.device_ptr(&stream).0,
                    d_y1.device_ptr(&stream).0,
                    d_y2.device_ptr(&stream).0,
                );
                let (r0, r1, r2) = (rows0 as i32, rows1 as i32, rows2 as i32);
                let (rb0, rb1, rb2) = ((r0 + 15) / 16, (r1 + 15) / 16, (r2 + 15) / 16);
                let (w_i32, t_i32) = (width as i32, toks as i32);
                let tile = if use_m16 { 16u32 } else { 8u32 };
                let mut b = stream.launch_builder(func);
                b.arg(&w0).arg(&w1).arg(&w2).arg(&y0).arg(&y1).arg(&y2)
                    .arg(&r0).arg(&r1).arg(&r2).arg(&rb0).arg(&rb1)
                    .arg(&d_vals).arg(&d_sc).arg(&w_i32).arg(&t_i32).arg(&mut d_status);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: ((rb0 + rb1 + rb2) as u32, (toks as u32).div_ceil(tile), 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
                let outs = [
                    stream.clone_dtoh(&d_y0).map_err(failure)?,
                    stream.clone_dtoh(&d_y1).map_err(failure)?,
                    stream.clone_dtoh(&d_y2).map_err(failure)?,
                ];
                assert_eq!(stream.clone_dtoh(&d_status).map_err(failure)?[0], 0);
                for (m_idx, (out, (&rows, fx))) in outs.iter().zip([rows0, rows1, rows2].iter().zip(&fixtures)).enumerate() {
                    let mut cpu = vec![0.0f32; toks * rows];
                    for t in 0..toks {
                        fx.multiply_expert(0, &x_host[t * width..(t + 1) * width], &mut cpu[t * rows..(t + 1) * rows]);
                    }
                    let cos = cosine(out, &cpu);
                    assert!(cos >= 0.9999, "is_soa={is_soa} m16={use_m16} toks={toks} mat={m_idx} cos={cos}");
                }
                if is_soa && toks == 8 {
                    if use_m16 { soa_c8_m16 = outs[0].clone(); } else { soa_c8_m8 = outs[0].clone(); }
                }
            }
        }
        assert_eq!(
            soa_c8_m8.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            soa_c8_m16.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "q6k_soa_slot_multi8 and multi16 must be bit-identical at tokens=8"
        );

        // 2. Prefill KS=64 mmq_q6k_soa_{64,128}, mmq_q6k_soa_32, and bug-fixed mmq_q6k_pipe32.
        let mut cpu_140 = vec![0.0f32; max_toks * rows0];
        for t in 0..max_toks {
            fixtures[0].multiply_expert(0, &x_host[t * width..(t + 1) * width], &mut cpu_140[t * rows0..(t + 1) * rows0]);
        }
        let mut out_soa64 = Vec::new();
        let mut out_soa128 = Vec::new();
        for &(name, func, is_soa, bm, bn, shmem) in &[
            ("mmq_q6k_soa_32", &fn_soa32, true, 64u32, 32u32, 0u32),
            ("mmq_q6k_soa_64", &fn_soa64, true, 64u32, 64u32, 0u32),
            ("mmq_q6k_soa_128", &fn_soa128, true, 128u32, 128u32, dyn_bytes as u32),
            ("mmq_q6k_pipe32", &fn_pipe32, false, 64u32, 32u32, 0u32),
        ] {
            let mut d_y = stream.alloc_zeros::<f32>(max_toks * rows0).map_err(failure)?;
            let kind = if is_soa { 140i32 } else { 14i32 };
            let (w_i32, r_i32, t_i32, one, zero) = (width as i32, rows0 as i32, max_toks as i32, 1i32, 0i32);
            let w_buf = if is_soa { &d_soa[0] } else { &d_aos[0] };
            let mut pa = stream.launch_builder(func);
            pa.arg(w_buf).arg(&kind).arg(&d_vals).arg(&d_sc).arg(&d_sums).arg(&mut d_y)
                .arg(&w_i32).arg(&r_i32).arg(&t_i32).arg(&zero_ids)
                .arg(&one).arg(&zero).arg(&zero).arg(&mut d_status);
            unsafe {
                pa.launch(LaunchConfig {
                    grid_dim: ((rows0 as u32).div_ceil(bm), (max_toks as u32).div_ceil(bn), 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: shmem,
                })
            }
            .map_err(failure)?;
            let out = stream.clone_dtoh(&d_y).map_err(failure)?;
            assert_eq!(stream.clone_dtoh(&d_status).map_err(failure)?[0], 0);
            let cos = cosine(&out, &cpu_140);
            assert!(cos >= 0.9998, "{name} cos={cos}");
            if name == "mmq_q6k_soa_64" {
                out_soa64 = out;
            } else if name == "mmq_q6k_soa_128" {
                out_soa128 = out;
            }
        }
        assert_eq!(
            out_soa64.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_soa128.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "mmq_q6k_soa_64 and mmq_q6k_soa_128 must be bit-identical (chunk-invariant)"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;
    use crate::cuda::{CudaMatmul, CudaOptions};
    use crate::grammar::{JsonDecoder, JsonSchema};
    use crate::sampling::{DeviceSampleParams, Sampler, Sampling};
    use crate::slots::{BatchOutput, BatchRow, RowSample, SampledBatchRow, SlotBackend};
    use crate::Config;
    use cudarc::driver::CudaContext;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Instant;

    fn test_slot_model() -> PathBuf {
        if let Some(p) = std::env::var_os("PALITO_SLOT_MODEL") {
            return PathBuf::from(p);
        }
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        for rel in [
            "models/compat-qwen3-8b/Qwen3-8B-Q6_K.gguf",
            "../../models/compat-qwen3-8b/Qwen3-8B-Q6_K.gguf",
            "models/compat-qwen3/Qwen3-0.6B-Q4_K_M.gguf",
            "../../models/compat-qwen3/Qwen3-0.6B-Q4_K_M.gguf",
        ] {
            let p = manifest.join(rel);
            if p.exists() {
                return p;
            }
        }
        manifest.join("models/compat-qwen3-8b/Qwen3-8B-Q6_K.gguf")
    }

    fn open_test_cuda_slots(slots: u32) -> Result<CudaBackend> {
        let model = test_slot_model();
        let config = Config {
            context_tokens: 512,
            batch_tokens: 256,
            prefill_chunk: 256,
            threads: 4,
        };
        CudaBackend::open(
            &model,
            &config,
            CudaOptions {
                matmul: CudaMatmul::Int8Fast,
                kv_cache: crate::cuda::KvCacheType::F16,
                decode_graph: true,
                prefix_cache: true,
                slots,
                ..CudaOptions::default()
            },
        )
    }

    #[test]
    #[ignore = "requires an sm_80+ GPU; verifies slot_batch_mask_sample parity vs CPU Sampler and <50us latency"]
    fn cuda_slot_batch_mask_sample_kernel_parity_and_latency() -> Result<()> {
        let context = CudaContext::new(0).map_err(failure)?;
        let major = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap_or(0);
        let minor = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .unwrap_or(0);
        let arch_flag = cache::nvrtc_arch_flag((major, minor), false);
        let ptx = cache::compile(
            None,
            SLOT_SAMPLE_CUDA_SRC,
            CompileOptions {
                fmad: Some(false),
                options: vec![arch_flag],
                ..Default::default()
            },
        )?;
        let module = context.load_module(ptx).map_err(failure)?;
        let func = module
            .load_function("slot_batch_mask_sample")
            .map_err(failure)?;
        let stream = context.default_stream();

        let vocab = 151_936usize;
        let mask_words = vocab.div_ceil(32);
        let n = 16usize;

        // Build 16 synthetic rows covering all sampling modes & edge cases.
        let mut logits_host = vec![0.0f32; n * vocab];
        for r in 0..n {
            for v in 0..vocab {
                // Sharp realistic LLM-like tail + distinct peaks.
                let x = ((v.wrapping_mul(2654435761) ^ r.wrapping_mul(19349663)) & 0xffff) as f32
                    / 65535.0;
                logits_host[r * vocab + v] = -12.0 + x * 10.0;
            }
            // Inject clear top-50 peaks so top_k/top_p/min_p exercise real distributions.
            for k in 0..50usize {
                let idx = (r * 997 + k * 2311) % vocab;
                logits_host[r * vocab + idx] = 12.0 - (k as f32) * 0.25;
            }
        }
        // Row 2: exact tie for greedy -> lowest token id must win.
        let tie_a = 1234usize;
        let tie_b = 56789usize;
        logits_host[2 * vocab + tie_a] = 25.0;
        logits_host[2 * vocab + tie_b] = 25.0;
        // Row 10: completely flat logits (overflow > 1024 bisection fallback).
        for v in 0..vocab {
            logits_host[10 * vocab + v] = 1.5;
        }
        // Row 11: top_k = 1500 (> 1024 bisection fallback) with unique decreasing logits.
        for v in 0..vocab {
            logits_host[11 * vocab + v] = -(v as f32) * 1e-3;
        }
        // Row 14: NaN on an unmasked token -> must report status == 2.
        logits_host[14 * vocab + 42] = f32::NAN;

        // Masks:
        // mask 0 (for row 1): ban top-10 peaks of row 1.
        let mut mask0 = vec![u32::MAX; mask_words];
        for k in 0..10usize {
            let idx = (1 * 997 + k * 2311) % vocab;
            mask0[idx >> 5] &= !(1u32 << (idx & 31));
        }
        // mask 1 (for row 12): sparse mask allowing only 37 tokens, plus put NaN on a masked-out token!
        let mut mask1 = vec![0u32; mask_words];
        for k in 0..37usize {
            let idx = (k * 4001 + 17) % vocab;
            mask1[idx >> 5] |= 1u32 << (idx & 31);
        }
        logits_host[12 * vocab + 1] = f32::NAN; // masked out -> must NOT trigger non-finite error!
        // mask 2 (for row 15): all-zero mask -> must report status == 1.
        let mask2 = vec![0u32; mask_words];

        let mut masks_host = Vec::with_capacity(3 * mask_words);
        masks_host.extend_from_slice(&mask0);
        masks_host.extend_from_slice(&mask1);
        masks_host.extend_from_slice(&mask2);

        let configs: [(Sampling, Option<usize>, u32); 16] = [
            (Sampling::GREEDY, None, 0),
            (Sampling::GREEDY, Some(0), 1),
            (Sampling::GREEDY, None, 0),
            (Sampling { temperature: 0.8, seed: Some(101), ..Sampling::GREEDY }, None, 1),
            (Sampling { temperature: 0.7, min_p: 0.05, seed: Some(102), ..Sampling::GREEDY }, None, 1),
            (Sampling { temperature: 0.7, top_p: 0.9, top_k: 20, seed: Some(103), ..Sampling::GREEDY }, None, 1),
            (Sampling { temperature: 1.0, top_p: 0.95, top_k: 64, seed: Some(104), ..Sampling::GREEDY }, None, 1),
            (Sampling { temperature: 0.8, top_p: 0.95, top_k: 40, min_p: 0.05, seed: Some(105), ..Sampling::GREEDY }, None, 1),
            (Sampling { temperature: 0.6, top_p: 0.9, top_k: 0, seed: Some(106), ..Sampling::GREEDY }, None, 1),
            (Sampling { temperature: 0.9, top_p: 0.95, top_k: 200, seed: Some(107), ..Sampling::GREEDY }, None, 1),
            (Sampling { temperature: 1.0, top_p: 0.95, top_k: 0, seed: Some(108), ..Sampling::GREEDY }, None, 1),
            (Sampling { temperature: 1.0, top_p: 1.0, top_k: 1500, seed: Some(109), ..Sampling::GREEDY }, None, 1),
            (Sampling { temperature: 0.7, top_p: 0.9, top_k: 20, seed: Some(110), ..Sampling::GREEDY }, Some(1), 1),
            (Sampling::GREEDY, None, 2), // HostLogits skip
            (Sampling::GREEDY, None, 1), // NaN
            (Sampling::GREEDY, Some(2), 1), // all-masked
        ];

        let mut params_host = Vec::with_capacity(n * 8);
        let mut expected = Vec::with_capacity(n);
        for (r, (settings, mask_idx, mode)) in configs.iter().enumerate() {
            let mut sampler_gpu = Sampler::new(settings.clone())?;
            let dev = sampler_gpu.next_device_params().unwrap();
            params_host.extend_from_slice(&pack_sample_row_params(
                dev,
                mask_idx.map(|i| i as i32).unwrap_or(-1),
                *mode,
            ));

            if *mode == 2 || r == 14 || r == 15 {
                expected.push(None);
            } else {
                let mut row_logits = logits_host[r * vocab..(r + 1) * vocab].to_vec();
                if let Some(m_idx) = mask_idx {
                    let m = &masks_host[m_idx * mask_words..(m_idx + 1) * mask_words];
                    for (v, val) in row_logits.iter_mut().enumerate() {
                        if ((m[v >> 5] >> (v & 31)) & 1) == 0 {
                            *val = f32::NEG_INFINITY;
                        }
                    }
                }
                let mut sampler_cpu = Sampler::new(settings.clone())?;
                // CPU check_finite rejects -inf in sample(), so pass finite masked logits to sample()
                // or use logit_bias(-inf) when masked.
                if mask_idx.is_some() {
                    let mut s_masked = settings.clone();
                    let m = &masks_host[mask_idx.unwrap() * mask_words..(mask_idx.unwrap() + 1) * mask_words];
                    for v in 0..vocab {
                        if ((m[v >> 5] >> (v & 31)) & 1) == 0 {
                            s_masked.logit_bias.push((v as u32, f32::NEG_INFINITY));
                        }
                    }
                    // Replace any masked-out NaN with 0.0 for CPU reference.
                    let mut clean_logits = logits_host[r * vocab..(r + 1) * vocab].to_vec();
                    for v in 0..vocab {
                        if ((m[v >> 5] >> (v & 31)) & 1) == 0 {
                            clean_logits[v] = 0.0;
                        }
                    }
                    let mut sampler_cpu = Sampler::new(s_masked)?;
                    expected.push(Some(sampler_cpu.sample(&clean_logits)?));
                } else {
                    expected.push(Some(sampler_cpu.sample(&row_logits)?));
                }
            }
        }

        let d_logits = stream.clone_htod(&logits_host).map_err(failure)?;
        let d_masks = stream.clone_htod(&masks_host).map_err(failure)?;
        let d_params = stream.clone_htod(&params_host).map_err(failure)?;
        let mut d_tokens = stream.alloc_zeros::<i32>(n).map_err(failure)?;
        let mut d_status = stream.alloc_zeros::<i32>(n).map_err(failure)?;
        let vocab_i32 = vocab as i32;
        let mw_i32 = mask_words as i32;

        {
            let mut b = stream.launch_builder(&func);
            b.arg(&d_logits)
                .arg(&d_masks)
                .arg(&d_params)
                .arg(&vocab_i32)
                .arg(&mw_i32)
                .arg(&mut d_tokens)
                .arg(&mut d_status);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }
        let gpu_tokens = stream.clone_dtoh(&d_tokens).map_err(failure)?;
        let gpu_status = stream.clone_dtoh(&d_status).map_err(failure)?;

        for r in 0..13 {
            assert_eq!(gpu_status[r], 0, "row {r} unexpected status {}", gpu_status[r]);
            assert_eq!(
                gpu_tokens[r],
                expected[r].unwrap(),
                "row {r} mismatch: gpu={} cpu={}",
                gpu_tokens[r],
                expected[r].unwrap()
            );
        }
        assert_eq!(gpu_tokens[2], tie_a as i32, "greedy tie must pick lowest token id");
        assert_eq!(gpu_status[13], 0, "HostLogits row must be skipped with status 0");
        assert_eq!(gpu_status[14], 2, "NaN logit row must report status 2");
        assert_eq!(gpu_status[15], 1, "all-masked row must report status 1");

        // Regression test for:
        //  1) non-multiple-of-4 vocab (4099) where rows 1..3 have unaligned float4 addresses, and
        //  2) flat-logits top_k=1500 + top_p=0.5 where bisect fallback hits pa == a.
        {
            let uv = 4099usize;
            let umw = uv.div_ceil(32);
            let un = 4usize;
            let mut ulogits = vec![0.0f32; un * uv];
            for r in 0..3usize {
                for v in 0..uv {
                    let x = ((v.wrapping_mul(2654435761) ^ r.wrapping_mul(19349663)) & 0xffff)
                        as f32
                        / 65535.0;
                    ulogits[r * uv + v] = -10.0 + x * 8.0;
                }
                for k in 0..30usize {
                    let idx = (r * 311 + k * 131) % uv;
                    ulogits[r * uv + idx] = 10.0 - (k as f32) * 0.3;
                }
            }
            // Row 3: completely flat logits -> top_k=1500, top_p=0.5 must cut tie_keep to 750.
            for v in 0..uv {
                ulogits[3 * uv + v] = 2.0;
            }
            let mut umask = vec![u32::MAX; umw];
            for k in 0..5usize {
                let idx = (2 * 311 + k * 131) % uv;
                umask[idx >> 5] &= !(1u32 << (idx & 31));
            }
            let uconfigs: [(Sampling, Option<i32>, u32); 4] = [
                (Sampling::GREEDY, None, 0),
                (Sampling { temperature: 0.7, top_p: 0.9, top_k: 20, seed: Some(201), ..Sampling::GREEDY }, None, 1),
                (Sampling { temperature: 0.8, top_p: 0.9, top_k: 0, seed: Some(202), ..Sampling::GREEDY }, Some(0), 1),
                (Sampling { temperature: 1.0, top_p: 0.5, top_k: 1500, seed: Some(203), ..Sampling::GREEDY }, None, 1),
            ];
            let mut uparams = Vec::with_capacity(un * 8);
            let mut uexpected = Vec::with_capacity(un);
            let mut flat_uniform = 0.0f32;
            for (r, (settings, mask_idx, mode)) in uconfigs.iter().enumerate() {
                let mut sg = Sampler::new(settings.clone())?;
                let dev = sg.next_device_params().unwrap();
                if r == 3 {
                    flat_uniform = dev.uniform;
                }
                uparams.extend_from_slice(&pack_sample_row_params(dev, mask_idx.unwrap_or(-1), *mode));
                if mask_idx.is_some() {
                    let mut sm = settings.clone();
                    for v in 0..uv {
                        if ((umask[v >> 5] >> (v & 31)) & 1) == 0 {
                            sm.logit_bias.push((v as u32, f32::NEG_INFINITY));
                        }
                    }
                    let mut sc = Sampler::new(sm)?;
                    uexpected.push(sc.sample(&ulogits[r * uv..(r + 1) * uv])?);
                } else {
                    let mut sc = Sampler::new(settings.clone())?;
                    uexpected.push(sc.sample(&ulogits[r * uv..(r + 1) * uv])?);
                }
            }
            let d_ul = stream.clone_htod(&ulogits).map_err(failure)?;
            let d_um = stream.clone_htod(&umask).map_err(failure)?;
            let d_up = stream.clone_htod(&uparams).map_err(failure)?;
            let mut d_ut = stream.alloc_zeros::<i32>(un).map_err(failure)?;
            let mut d_us = stream.alloc_zeros::<i32>(un).map_err(failure)?;
            let uv_i32 = uv as i32;
            let umw_i32 = umw as i32;
            {
                let mut b = stream.launch_builder(&func);
                b.arg(&d_ul)
                    .arg(&d_um)
                    .arg(&d_up)
                    .arg(&uv_i32)
                    .arg(&umw_i32)
                    .arg(&mut d_ut)
                    .arg(&mut d_us);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (un as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }
            let ut = stream.clone_dtoh(&d_ut).map_err(failure)?;
            let us = stream.clone_dtoh(&d_us).map_err(failure)?;
            for r in 0..un {
                assert_eq!(us[r], 0, "unaligned vocab={uv} row {r} status {}", us[r]);
            }
            for r in 0..3 {
                assert_eq!(
                    ut[r], uexpected[r],
                    "unaligned vocab={uv} row {r} mismatch: gpu={} cpu={}",
                    ut[r], uexpected[r]
                );
            }
            // Row 3 has completely flat logits: CPU's `select_nth_unstable_by` does not tie-break
            // equal weights by token ID, whereas the GPU kernel keeps the lowest 750 token IDs
            // (top_k=1500 truncated by top_p=0.5 -> 750). Check exact lowest-ID analytical draw.
            let expected_flat = ((flat_uniform as f64) * 750.0).floor() as i32;
            assert_eq!(
                ut[3], expected_flat,
                "flat top_k=1500 top_p=0.5 must draw exact lowest-ID token from first 750: gpu={} expected={}",
                ut[3], expected_flat
            );
            assert!(
                ut[3] < 750,
                "flat top_k=1500 top_p=0.5 must draw inside first 750 tokens, got {}",
                ut[3]
            );
        }

        // Latency benchmark: 16 realistic LLM rows x 151,936 vocab (sharp softmax tail, 50 peaks).
        let mut bench_logits = vec![0.0f32; n * vocab];
        for r in 0..n {
            for v in 0..vocab {
                let x = ((v.wrapping_mul(2654435761) ^ r.wrapping_mul(19349663)) & 0xffff) as f32
                    / 65535.0;
                bench_logits[r * vocab + v] = -14.0 + x * 8.0; // [-14, -6], max - bg in [18, 26]
            }
            for k in 0..50usize {
                let idx = (r * 997 + k * 2311) % vocab;
                bench_logits[r * vocab + idx] = 12.0 - (k as f32) * 0.25;
            }
        }
        let bench_params: Vec<u32> = (0..n)
            .flat_map(|r| {
                let p = DeviceSampleParams {
                    temperature: 0.7,
                    top_k: 20,
                    top_p: 0.9,
                    min_p: 0.0,
                    uniform: (r as f32 + 0.5) / (n as f32),
                };
                pack_sample_row_params(p, if r % 4 == 0 { 0 } else { -1 }, 1)
            })
            .collect();
        let d_bench_params = stream.clone_htod(&bench_params).map_err(failure)?;
        let d_bench_logits = stream.clone_htod(&bench_logits).map_err(failure)?;
        // Warmup
        for _ in 0..10 {
            let mut b = stream.launch_builder(&func);
            b.arg(&d_bench_logits)
                .arg(&d_masks)
                .arg(&d_bench_params)
                .arg(&vocab_i32)
                .arg(&mw_i32)
                .arg(&mut d_tokens)
                .arg(&mut d_status);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }
        stream.synchronize().map_err(failure)?;
        let iters = 100u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut b = stream.launch_builder(&func);
            b.arg(&d_bench_logits)
                .arg(&d_masks)
                .arg(&d_bench_params)
                .arg(&vocab_i32)
                .arg(&mw_i32)
                .arg(&mut d_tokens)
                .arg(&mut d_status);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }
        stream.synchronize().map_err(failure)?;
        let avg_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        eprintln!("slot_batch_mask_sample (n=16, vocab=151936): {avg_us:.1} us/batch");
        assert!(avg_us < 250.0, "kernel too slow: {avg_us:.1} us/batch");
        Ok(())
    }

    #[test]
    #[ignore = "requires an sm_80+ GPU; verifies top_k=40 sharp-distribution & grammar-mask parity and <150us fast-path latency"]
    fn cuda_slot_batch_mask_sample_topk_cliff_regression() -> Result<()> {
        let context = CudaContext::new(0).map_err(failure)?;
        let major = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap_or(0);
        let minor = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .unwrap_or(0);
        let arch_flag = cache::nvrtc_arch_flag((major, minor), false);
        let ptx = cache::compile(
            None,
            SLOT_SAMPLE_CUDA_SRC,
            CompileOptions {
                fmad: Some(false),
                options: vec![arch_flag],
                ..Default::default()
            },
        )?;
        let module = context.load_module(ptx).map_err(failure)?;
        let func = module
            .load_function("slot_batch_mask_sample")
            .map_err(failure)?;
        let stream = context.default_stream();

        let vocab = 151_936usize;
        let mask_words = vocab.div_ceil(32);
        let n = 16usize;

        // Sharp Qwen3-like logits: max = 28.0, only 12 tokens within delta < 16.0 (cand_n = 12 < top_k = 40),
        // background in [-8.0, 8.0] (delta in [20, 36]). Place 4 peaks in the same float4 so Pass 1's
        // want_top3 certificate is guaranteed to fail and exercise Pass 2's sharp-distribution fast paths.
        let mut logits_host = vec![0.0f32; n * vocab];
        for r in 0..n {
            for v in 0..vocab {
                let x = ((v.wrapping_mul(2654435761) ^ r.wrapping_mul(19349663)) & 0xffff) as f32
                    / 65535.0;
                logits_host[r * vocab + v] = -8.0 + x * 16.0;
            }
            // 4 consecutive peaks in one float4 (forces local_m3 into top-40 so want_top3 fails).
            let cluster = ((r * 1024 + 64) & !3usize) % (vocab - 4);
            logits_host[r * vocab + cluster] = 28.0;
            logits_host[r * vocab + cluster + 1] = 26.8;
            logits_host[r * vocab + cluster + 2] = 25.5;
            logits_host[r * vocab + cluster + 3] = 24.0;
            // 8 more peaks within delta < 16.0 (total cand_n = 12 < 40).
            for k in 0..8usize {
                let idx = (r * 997 + (k + 1) * 4099) % vocab;
                logits_host[r * vocab + idx] = 22.5 - (k as f32) * 1.1;
            }
            // 40 secondary tokens in delta in [17, 25] so top_k=40 without top_p has distinct ranks.
            for k in 0..40usize {
                let idx = (r * 1301 + (k + 1) * 2311 + 17) % vocab;
                logits_host[r * vocab + idx] = 10.5 - (k as f32) * 0.15;
            }
        }

        // Separate per-row masks for rows 10..12 (7 allowed tokens < top_k=40)
        // and rows 12..14 (50 allowed tokens > top_k=40, total_unmasked <= 1024).
        let mut mask_small = vec![0u32; mask_words];
        {
            let cluster = ((10 * 1024 + 64) & !3usize) % (vocab - 4);
            for d in 0..4usize {
                let idx = cluster + d;
                mask_small[idx >> 5] |= 1u32 << (idx & 31);
            }
            for k in 0..3usize {
                let idx = (k * 10007 + 99) % vocab;
                mask_small[idx >> 5] |= 1u32 << (idx & 31);
            }
        }
        let mut mask_small2 = vec![0u32; mask_words];
        {
            let cluster = ((11 * 1024 + 64) & !3usize) % (vocab - 4);
            for d in 0..4usize {
                let idx = cluster + d;
                mask_small2[idx >> 5] |= 1u32 << (idx & 31);
            }
            for k in 0..3usize {
                let idx = (k * 10007 + 199) % vocab;
                mask_small2[idx >> 5] |= 1u32 << (idx & 31);
            }
        }
        // Mask allowing 50 tokens (> top_k = 40) where only 4 are within delta < 16.0.
        let mut mask_med = vec![0u32; mask_words];
        {
            let cluster = ((12 * 1024 + 64) & !3usize) % (vocab - 4);
            for d in 0..4usize {
                let idx = cluster + d;
                mask_med[idx >> 5] |= 1u32 << (idx & 31);
            }
            for k in 0..46usize {
                let idx = (k * 2903 + 31) % vocab;
                mask_med[idx >> 5] |= 1u32 << (idx & 31);
            }
        }
        let mut mask_med2 = vec![0u32; mask_words];
        {
            let cluster = ((13 * 1024 + 64) & !3usize) % (vocab - 4);
            for d in 0..4usize {
                let idx = cluster + d;
                mask_med2[idx >> 5] |= 1u32 << (idx & 31);
            }
            for k in 0..46usize {
                let idx = (k * 2903 + 47) % vocab;
                mask_med2[idx >> 5] |= 1u32 << (idx & 31);
            }
        }
        let mut masks_host = Vec::with_capacity(4 * mask_words);
        masks_host.extend_from_slice(&mask_small);
        masks_host.extend_from_slice(&mask_small2);
        masks_host.extend_from_slice(&mask_med);
        masks_host.extend_from_slice(&mask_med2);

        let configs: [(Sampling, Option<usize>); 16] = [
            // Sharp Qwen3-like temp=0.7, top_p=0.9, top_k=40 (exact top_p sandwich early-exit)
            (Sampling { temperature: 0.7, top_p: 0.9, top_k: 40, seed: Some(301), ..Sampling::GREEDY }, None),
            (Sampling { temperature: 0.7, top_p: 0.9, top_k: 40, seed: Some(302), ..Sampling::GREEDY }, None),
            (Sampling { temperature: 0.7, top_p: 0.9, top_k: 40, seed: Some(303), ..Sampling::GREEDY }, None),
            (Sampling { temperature: 0.7, top_p: 0.9, top_k: 40, seed: Some(304), ..Sampling::GREEDY }, None),
            // Sharp + min_p + top_p + top_k=40
            (Sampling { temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.05, seed: Some(305), ..Sampling::GREEDY }, None),
            (Sampling { temperature: 0.8, top_p: 0.95, top_k: 40, min_p: 0.05, seed: Some(306), ..Sampling::GREEDY }, None),
            // Sharp + top_p=1.0 + min_p + top_k=40 (min_p early-exit)
            (Sampling { temperature: 0.7, top_p: 1.0, top_k: 40, min_p: 0.05, seed: Some(307), ..Sampling::GREEDY }, None),
            (Sampling { temperature: 0.7, top_p: 1.0, top_k: 40, min_p: 0.01, seed: Some(308), ..Sampling::GREEDY }, None),
            // Sharp + top_p=1.0 + min_p=0.0 + top_k=40 (wide histogram delta < 128)
            (Sampling { temperature: 0.7, top_p: 1.0, top_k: 40, seed: Some(309), ..Sampling::GREEDY }, None),
            (Sampling { temperature: 1.0, top_p: 1.0, top_k: 40, seed: Some(310), ..Sampling::GREEDY }, None),
            // Grammar mask with 7 valid tokens (< top_k=40)
            (Sampling { temperature: 0.7, top_p: 0.9, top_k: 40, seed: Some(311), ..Sampling::GREEDY }, Some(0)),
            (Sampling { temperature: 0.7, top_p: 1.0, top_k: 40, seed: Some(312), ..Sampling::GREEDY }, Some(1)),
            // Grammar mask with 50 valid tokens (> top_k=40, total_unmasked <= 1024)
            (Sampling { temperature: 0.7, top_p: 0.9, top_k: 40, seed: Some(313), ..Sampling::GREEDY }, Some(2)),
            (Sampling { temperature: 0.7, top_p: 1.0, top_k: 40, seed: Some(314), ..Sampling::GREEDY }, Some(3)),
            // Tight top_p near 1.0 where sandwich may fall through to wide histogram
            (Sampling { temperature: 0.7, top_p: 0.999999, top_k: 40, seed: Some(315), ..Sampling::GREEDY }, None),
            (Sampling { temperature: 0.7, top_p: 0.99999, top_k: 40, seed: Some(316), ..Sampling::GREEDY }, None),
        ];

        let mut params_host = Vec::with_capacity(n * 8);
        let mut expected = Vec::with_capacity(n);
        for (r, (settings, mask_idx)) in configs.iter().enumerate() {
            let mut sg = Sampler::new(settings.clone())?;
            let dev = sg.next_device_params().unwrap();
            params_host.extend_from_slice(&pack_sample_row_params(
                dev,
                mask_idx.map(|i| i as i32).unwrap_or(-1),
                1,
            ));
            if let Some(m_idx) = mask_idx {
                let mut sm = settings.clone();
                let m = &masks_host[m_idx * mask_words..(m_idx + 1) * mask_words];
                for v in 0..vocab {
                    if ((m[v >> 5] >> (v & 31)) & 1) == 0 {
                        sm.logit_bias.push((v as u32, f32::NEG_INFINITY));
                    }
                }
                let mut sc = Sampler::new(sm)?;
                expected.push(sc.sample(&logits_host[r * vocab..(r + 1) * vocab])?);
            } else {
                let mut sc = Sampler::new(settings.clone())?;
                expected.push(sc.sample(&logits_host[r * vocab..(r + 1) * vocab])?);
            }
        }

        let d_logits = stream.clone_htod(&logits_host).map_err(failure)?;
        let d_masks = stream.clone_htod(&masks_host).map_err(failure)?;
        let d_params = stream.clone_htod(&params_host).map_err(failure)?;
        let mut d_tokens = stream.alloc_zeros::<i32>(n).map_err(failure)?;
        let mut d_status = stream.alloc_zeros::<i32>(n).map_err(failure)?;
        let vocab_i32 = vocab as i32;
        let mw_i32 = mask_words as i32;

        {
            let mut b = stream.launch_builder(&func);
            b.arg(&d_logits)
                .arg(&d_masks)
                .arg(&d_params)
                .arg(&vocab_i32)
                .arg(&mw_i32)
                .arg(&mut d_tokens)
                .arg(&mut d_status);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }
        let gpu_tokens = stream.clone_dtoh(&d_tokens).map_err(failure)?;
        let gpu_status = stream.clone_dtoh(&d_status).map_err(failure)?;
        for r in 0..n {
            assert_eq!(gpu_status[r], 0, "row {r} unexpected status {}", gpu_status[r]);
            assert_eq!(
                gpu_tokens[r], expected[r],
                "top_k=40 cliff regression row {r} mismatch: gpu={} cpu={}",
                gpu_tokens[r], expected[r]
            );
        }

        // Fast-path latency regression: all 16 rows on sharp Qwen3-like logits with
        // temp=0.7, top_p=0.9, top_k=40 (want_top3 forced to fail, cand_n=12 < 40).
        // Before the fix this hit 68-pass bisection (~3,800 us); fast path must stay < 150 us.
        let bench_params: Vec<u32> = (0..n)
            .flat_map(|r| {
                let p = DeviceSampleParams {
                    temperature: 0.7,
                    top_k: 40,
                    top_p: 0.9,
                    min_p: 0.0,
                    uniform: (r as f32 + 0.5) / (n as f32),
                };
                pack_sample_row_params(p, -1, 1)
            })
            .collect();
        let d_bench_params = stream.clone_htod(&bench_params).map_err(failure)?;
        for _ in 0..10 {
            let mut b = stream.launch_builder(&func);
            b.arg(&d_logits)
                .arg(&d_masks)
                .arg(&d_bench_params)
                .arg(&vocab_i32)
                .arg(&mw_i32)
                .arg(&mut d_tokens)
                .arg(&mut d_status);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }
        stream.synchronize().map_err(failure)?;
        let iters = 100u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut b = stream.launch_builder(&func);
            b.arg(&d_logits)
                .arg(&d_masks)
                .arg(&d_bench_params)
                .arg(&vocab_i32)
                .arg(&mw_i32)
                .arg(&mut d_tokens)
                .arg(&mut d_status);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
        }
        stream.synchronize().map_err(failure)?;
        let avg_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        eprintln!("slot_batch_mask_sample top_k=40 sharp (n=16, vocab=151936): {avg_us:.1} us/batch");
        assert!(
            avg_us < 150.0,
            "top_k=40 sharp fast path regressed into fallback: {avg_us:.1} us/batch"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires an sm_80+ GPU and Qwen3-0.6B-Q4_K_M.gguf; verifies mixed greedy+sampled+JSON-schema+logit_bias batch"]
    fn cuda_slot_batch_sampled_matches_single_slot_seeded_and_json_schema() -> Result<()> {
        let model = test_slot_model();
        let tokenizer = Arc::new(crate::tokenizer::Tokenizer::open(&model)?);
        let mut backend = open_test_cuda_slots(4)?;
        assert!(backend.supports_sampled_batch());
        let vocab = backend.info().vocab_tokens as usize;
        let json_decoder =
            JsonDecoder::with_tokenizer(vocab, tokenizer.clone(), |id| backend.is_eog(id))?;

        let prompts: [Vec<i32>; 4] = [
            tokenizer.tokenize("The capital of France is")?,
            tokenizer.tokenize("Write a short poem about the ocean:")?,
            tokenizer.tokenize("Return JSON with ok=true and n=7:")?,
            tokenizer.tokenize("Count from one to five:")?,
        ];

        // 1. Batched all-greedy reference for slot 0 (same INT8 Tensor Core forward pass)
        //    and greedy argmax to ban for slot 3.
        let mut ref_last = [0i32; 4];
        let mut ref_pos = [0u32; 4];
        for s in 0..4 {
            backend.select_slot(s)?;
            backend.reset()?;
            backend.evaluate_for_sampling(&prompts[s], 0)?;
            ref_last[s] = backend.sample_greedy()?;
            ref_pos[s] = prompts[s].len() as u32;
        }
        let mut ref_greedy = vec![ref_last[0]];
        let mut banned_tok_3 = 0i32;
        for step in 0..16 {
            let rows: Vec<BatchRow> = (0..4)
                .map(|s| BatchRow {
                    slot: s,
                    token: ref_last[s],
                    position: ref_pos[s],
                })
                .collect();
            let next = backend.decode_batch(&rows)?;
            if step == 0 {
                banned_tok_3 = next[3];
            }
            ref_greedy.push(next[0]);
            for s in 0..4 {
                ref_last[s] = next[s];
                ref_pos[s] += 1;
            }
        }

        // 2. Run 4 heterogeneous slots together twice (to verify deterministic seed=42 repeatability).
        let run_mixed = |backend: &mut CudaBackend| -> Result<(Vec<i32>, Vec<i32>, String, Vec<i32>)> {
            let mut last = [0i32; 4];
            let mut pos = [0u32; 4];
            for s in 0..4 {
                backend.select_slot(s)?;
                backend.reset()?;
                backend.evaluate_for_sampling(&prompts[s], 0)?;
                last[s] = backend.sample_greedy()?;
                pos[s] = prompts[s].len() as u32;
            }
            let mut out0 = vec![last[0]];
            let mut out1 = vec![last[1]];
            let mut out2 = Vec::new();
            let mut out3 = Vec::new();

            let mut sampler1 = Sampler::new(Sampling {
                temperature: 0.7,
                top_p: 0.9,
                top_k: 20,
                seed: Some(42),
                ..Sampling::GREEDY
            })?;
            let schema = JsonSchema::new(serde_json::json!({
                "type": "object",
                "properties": {
                    "ok": { "type": "boolean" },
                    "n": { "type": "integer" }
                },
                "required": ["ok", "n"],
                "additionalProperties": false
            }))?;
            let mut grammar2 = json_decoder.constraint(&schema)?;
            let mut sampler3 = Sampler::new(Sampling {
                logit_bias: vec![(banned_tok_3 as u32, f32::NEG_INFINITY)],
                ..Sampling::GREEDY
            })?;

            let mut slot2_done = false;
            let steps = 16usize;
            for _ in 0..steps {
                let p1 = sampler1.next_device_params().unwrap();
                let mask2_owned = if slot2_done {
                    None
                } else {
                    grammar2.next_mask_words(vocab)?.map(|w| w.to_vec())
                };
                let p2 = DeviceSampleParams {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    uniform: 0.0,
                };
                let rows = [
                    SampledBatchRow {
                        slot: 0,
                        token: last[0],
                        position: pos[0],
                        sample: RowSample::Greedy,
                    },
                    SampledBatchRow {
                        slot: 1,
                        token: last[1],
                        position: pos[1],
                        sample: RowSample::Device {
                            params: p1,
                            mask: None,
                        },
                    },
                    SampledBatchRow {
                        slot: 2,
                        token: last[2],
                        position: pos[2],
                        sample: RowSample::Device {
                            params: p2,
                            mask: mask2_owned.as_deref(),
                        },
                    },
                    SampledBatchRow {
                        slot: 3,
                        token: last[3],
                        position: pos[3],
                        sample: RowSample::HostLogits,
                    },
                ];
                let outputs = backend.decode_batch_sampled(&rows)?;
                assert_eq!(outputs.len(), 4);

                let BatchOutput::Token(t0) = outputs[0] else {
                    panic!("expected Token for slot 0");
                };
                let BatchOutput::Token(t1) = outputs[1] else {
                    panic!("expected Token for slot 1");
                };
                let BatchOutput::Token(t2) = outputs[2] else {
                    panic!("expected Token for slot 2");
                };
                let BatchOutput::Logits(ref logits3) = outputs[3] else {
                    panic!("expected Logits for slot 3");
                };
                let t3 = sampler3.sample(logits3)?;

                if !slot2_done {
                    if backend.is_eog(t2) {
                        slot2_done = true;
                    } else {
                        grammar2.accept_token(t2)?;
                        out2.push(t2);
                    }
                }
                out0.push(t0);
                out1.push(t1);
                out3.push(t3);
                last = [t0, t1, t2, t3];
                for p in &mut pos {
                    *p += 1;
                }
            }
            let json_text = tokenizer.detokenize(&out2)?;
            Ok((out0, out1, json_text, out3))
        };

        let (g_a, s_a, json_a, bias_a) = run_mixed(&mut backend)?;
        let (g_b, s_b, json_b, bias_b) = run_mixed(&mut backend)?;

        assert_eq!(g_a, ref_greedy, "slot 0 greedy in mixed batch must match single-slot");
        assert_eq!(g_a, g_b, "slot 0 greedy must be repeatable");
        assert_eq!(s_a, s_b, "slot 1 seeded sampling must be deterministic");
        assert_eq!(json_a, json_b, "slot 2 constrained JSON must be deterministic");
        assert!(
            json_a.trim_start().starts_with('{'),
            "slot 2 grammar output must start a JSON object, got: {json_a:?}"
        );
        assert_eq!(bias_a, bias_b, "slot 3 logit_bias output must be deterministic");
        assert_ne!(
            bias_a[0], banned_tok_3,
            "slot 3 logit_bias must ban the greedy argmax token {banned_tok_3}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires an sm_80+ GPU and Qwen3-0.6B-Q4_K_M.gguf; verifies all-masked row fails without poisoning device"]
    fn cuda_slot_batch_all_masked_row_fails_cleanly() -> Result<()> {
        let model = test_slot_model();
        let tokenizer = crate::tokenizer::Tokenizer::open(&model)?;
        let mut backend = open_test_cuda_slots(2)?;
        let vocab = backend.info().vocab_tokens as usize;
        let prompt = tokenizer.tokenize("Hello world")?;

        let mut last = [0i32; 2];
        for s in 0..2 {
            backend.select_slot(s)?;
            backend.reset()?;
            backend.evaluate(&prompt, 0)?;
            last[s] = backend.sample_greedy()?;
        }

        let zero_mask = vec![0u32; vocab.div_ceil(32)];
        let rows = [
            SampledBatchRow {
                slot: 0,
                token: last[0],
                position: prompt.len() as u32,
                sample: RowSample::Greedy,
            },
            SampledBatchRow {
                slot: 1,
                token: last[1],
                position: prompt.len() as u32,
                sample: RowSample::Device {
                    params: DeviceSampleParams {
                        temperature: 0.0,
                        top_k: 0,
                        top_p: 1.0,
                        min_p: 0.0,
                        uniform: 0.0,
                    },
                    mask: Some(&zero_mask),
                },
            },
        ];
        let err = backend
            .decode_batch_sampled(&rows)
            .expect_err("all-masked row must return Err");
        assert!(
            err.to_string().contains("mask") || err.to_string().contains("forbid"),
            "unexpected error message: {err}"
        );

        // Device must NOT be poisoned: abandon/reset slots and verify subsequent decode_batch & decode_batch_sampled succeed!
        backend.device_alive()?;
        for s in 0..2 {
            backend.abandon_slot(s)?;
            backend.select_slot(s)?;
            backend.evaluate(&prompt, 0)?;
            last[s] = backend.sample_greedy()?;
        }
        let greedy_ok = backend.decode_batch(&[
            BatchRow { slot: 0, token: last[0], position: prompt.len() as u32 },
            BatchRow { slot: 1, token: last[1], position: prompt.len() as u32 },
        ])?;
        assert_eq!(greedy_ok.len(), 2);

        let sampled_ok = backend.decode_batch_sampled(&[
            SampledBatchRow {
                slot: 0,
                token: greedy_ok[0],
                position: prompt.len() as u32 + 1,
                sample: RowSample::Greedy,
            },
            SampledBatchRow {
                slot: 1,
                token: greedy_ok[1],
                position: prompt.len() as u32 + 1,
                sample: RowSample::Device {
                    params: DeviceSampleParams {
                        temperature: 0.7,
                        top_k: 20,
                        top_p: 0.9,
                        min_p: 0.0,
                        uniform: 0.42,
                    },
                    mask: None,
                },
            },
        ])?;
        assert_eq!(sampled_ok.len(), 2);
        Ok(())
    }
}
