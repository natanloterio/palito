// DualStateArena Pool A: 16-token Paged Hadamard-Rotated K4V4 & FP8 E4M3 KV Cache Kernels
// Target: Blackwell sm_120 (RTX 5090) & SM 8.0+ via zero-header NVRTC PTX.
//
// Physical Page Strides (PAGE_TOKENS = 16, per (page_id, kv_head)):
//   1) K4V4Hadamard:
//      - k_packed: 16 * (head_dim / 2) bytes  (1024 B @ d=128; 2 symmetric INT4 nibbles/byte, +8 biased)
//      - v_packed: 16 * (head_dim / 2) bytes  (1024 B @ d=128; unrotated symmetric INT4, +8 biased)
//      - k_scale:  64 bytes                   (16 x FP16 absmax/7.0 scales in [0..32B), 32B pad)
//      - v_scale:  64 bytes                   (16 x FP16 absmax/7.0 scales in [0..32B), 32B pad)
//      Total @ (4KV, d=128): 2176 B / (page, kv_head) = 544 B/tok/layer (3.76x compression vs FP16).
//
//   2) Fp8E4M3Hadamard:
//      - k_fp8:    16 * head_dim bytes        (2048 B @ d=128; FWHT-rotated E4M3)
//      - v_fp8:    16 * head_dim bytes        (2048 B @ d=128; unrotated E4M3)
//      - k_scale:  128 bytes                  (16 x FP16 absmax/448.0 scales in [0..32B), 96B pad)
//      - v_scale:  128 bytes                  (16 x FP16 absmax/448.0 scales in [0..32B), 96B pad)
//      Total @ (4KV, d=128): 4352 B / (page, kv_head) = 1088 B/tok/layer (1.88x compression vs FP16).

typedef unsigned char pkv_u8;
typedef unsigned short pkv_u16;
typedef unsigned int pkv_u32;
typedef unsigned long long pkv_u64;

#define PKV_PAGE_SIZE 16
#define PKV_HOT_TAIL_CAP 64
#define PKV_NEG_INF (-1.0e30f)

// -----------------------------------------------------------------------------
// Low-level FP16, FP8 E4M3, and Marlin Zero-I2F Signed INT4 Helpers
// -----------------------------------------------------------------------------

__device__ __forceinline__ pkv_u16 pkv_f32_to_f16(float v) {
    pkv_u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

__device__ __forceinline__ float pkv_f16_to_f32(pkv_u16 h) {
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h));
    return v;
}

__device__ __forceinline__ float2 pkv_f16x2_to_f32x2(pkv_u32 packed) {
    float lo, hi;
    asm("{.reg .f16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h;}"
        : "=f"(lo), "=f"(hi) : "r"(packed));
    return make_float2(lo, hi);
}

__device__ __forceinline__ pkv_u32 pkv_f32x2_to_f16x2(float lo, float hi) {
    pkv_u32 out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

// Unpacks 4 consecutive +8-biased INT4 nibbles (packed in a uint16_t:
//   bits  0.. 3 -> ch0, bits  4.. 7 -> ch1,
//   bits  8..11 -> ch2, bits 12..15 -> ch3)
// into two exact signed float2 pairs in [-8.0f .. +7.0f] using the IEEE-754
// FP16 1024.0h (0x6400) mantissa trick + f16x2 subtraction of 1032.0h (0x6408).
// Zero integer-to-float (I2F) instructions!
__device__ __forceinline__ void pkv_unpack_4int4_to_f32(
    pkv_u16 packed4,
    float2 &f01,
    float2 &f23
) {
    pkv_u32 p = (pkv_u32)packed4;
    const pkv_u32 magic = 0x64006400u;     // {1024.0h, 1024.0h}
    const pkv_u32 bias1032 = 0x64086408u;  // {1032.0h, 1032.0h} = 1024.0 + 8.0
    pkv_u32 lo = ((p & 0x000Fu) | ((p & 0x00F0u) << 12)) | magic;
    pkv_u32 hi = (((p >> 8) & 0x000Fu) | ((p & 0xF000u) << 4)) | magic;
    pkv_u32 h01, h23;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(h01) : "r"(lo), "r"(bias1032));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(h23) : "r"(hi), "r"(bias1032));
    f01 = pkv_f16x2_to_f32x2(h01);
    f23 = pkv_f16x2_to_f32x2(h23);
}

__device__ __forceinline__ pkv_u8 pkv_quant_sym_int4_pair(float v0, float v1, float inv_scale) {
    int q0 = (int)rintf(v0 * inv_scale);
    int q1 = (int)rintf(v1 * inv_scale);
    q0 = q0 < -7 ? -7 : (q0 > 7 ? 7 : q0);
    q1 = q1 < -7 ? -7 : (q1 > 7 ? 7 : q1);
    pkv_u32 u0 = (pkv_u32)(q0 + 8) & 0x0Fu;
    pkv_u32 u1 = (pkv_u32)(q1 + 8) & 0x0Fu;
    return (pkv_u8)(u0 | (u1 << 4));
}

__device__ __forceinline__ pkv_u16 pkv_f32x2_to_e4m3x2(float lo, float hi) {
#if __CUDA_ARCH__ >= 890
    pkv_u16 out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
#else
    auto conv1 = [](float x) -> pkv_u8 {
        if (!(x == x)) return 0x7Fu;
        pkv_u32 sign = (x < 0.0f) ? 0x80u : 0x00u;
        float ax = fabsf(x);
        if (ax > 448.0f) ax = 448.0f;
        if (ax < (1.0f / 512.0f)) return (pkv_u8)sign;
        if (ax < (1.0f / 64.0f)) {
            int m = (int)rintf(ax * 512.0f);
            if (m > 7) return (pkv_u8)(sign | 0x08u);
            return (pkv_u8)(sign | (pkv_u32)m);
        }
        pkv_u32 bits = __float_as_uint(ax);
        int exp_f32 = (int)((bits >> 23) & 0xFFu) - 127;
        int exp_e4 = exp_f32 + 7;
        pkv_u32 mant = (bits >> 20) & 0x7u;
        pkv_u32 round_bit = (bits >> 19) & 1u;
        pkv_u32 sticky = (bits & 0x7FFFFu) != 0u ? 1u : 0u;
        if (round_bit && (sticky || (mant & 1u))) {
            mant += 1u;
            if (mant == 8u) { mant = 0u; exp_e4 += 1; }
        }
        if (exp_e4 > 15 || (exp_e4 == 15 && mant == 7u)) {
            return (pkv_u8)(sign | 0x7Eu);
        }
        return (pkv_u8)(sign | ((pkv_u32)exp_e4 << 3) | mant);
    };
    pkv_u16 b0 = (pkv_u16)conv1(lo);
    pkv_u16 b1 = (pkv_u16)conv1(hi);
    return (pkv_u16)(b0 | (b1 << 8));
#endif
}

__device__ __forceinline__ float2 pkv_e4m3x2_to_f32x2(pkv_u16 packed) {
#if __CUDA_ARCH__ >= 890
    pkv_u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
    return pkv_f16x2_to_f32x2(h2);
#else
    auto dec1 = [](pkv_u8 b) -> float {
        float s = (b & 0x80u) ? -1.0f : 1.0f;
        pkv_u32 e = (b >> 3) & 0x0Fu;
        pkv_u32 m = b & 0x07u;
        if (e == 0u) return s * ((float)m * (1.0f / 512.0f));
        if (e == 15u && m == 7u) return 0.0f;
        float val = (1.0f + (float)m * 0.125f);
        int shift = (int)e - 7;
        return s * ldexpf(val, shift);
    };
    return make_float2(dec1((pkv_u8)(packed & 0xFFu)), dec1((pkv_u8)(packed >> 8)));
#endif
}

// -----------------------------------------------------------------------------
// Warp Reductions & Online Normalized Walsh-Hadamard Transforms (64 / 128 / 256)
// -----------------------------------------------------------------------------

__device__ __forceinline__ float pkv_warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float pkv_warp_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
    }
    return v;
}

// 128-point normalized FWHT in warp registers (32 lanes x 4 contiguous floats).
__device__ __forceinline__ void pkv_fwht128_warp(float (&x)[4]) {
    float a0 = x[0] + x[1], a1 = x[0] - x[1];
    float a2 = x[2] + x[3], a3 = x[2] - x[3];
    x[0] = a0 + a2;
    x[2] = a0 - a2;
    x[1] = a1 + a3;
    x[3] = a1 - a3;

    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float peer = __shfl_xor_sync(0xffffffffu, x[k], mask);
            x[k] = (lane & mask) ? (peer - x[k]) : (x[k] + peer);
        }
    }
    const float inv_sqrt128 = 0.08838834764831844f; // 1 / sqrt(128)
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        x[k] *= inv_sqrt128;
    }
}

// 64-point normalized FWHT in warp registers (32 lanes x 2 contiguous floats).
__device__ __forceinline__ void pkv_fwht64_warp(float (&x)[2]) {
    float a0 = x[0] + x[1];
    float a1 = x[0] - x[1];
    x[0] = a0;
    x[1] = a1;

    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float peer = __shfl_xor_sync(0xffffffffu, x[k], mask);
            x[k] = (lane & mask) ? (peer - x[k]) : (x[k] + peer);
        }
    }
    const float inv_sqrt64 = 0.125f; // 1 / sqrt(64)
    x[0] *= inv_sqrt64;
    x[1] *= inv_sqrt64;
}

__device__ __forceinline__ float pkv_load_elem(const void *buf, pkv_u64 idx, int is_f16) {
    if (is_f16) {
        return pkv_f16_to_f32(((const pkv_u16 *)buf)[idx]);
    }
    return ((const float *)buf)[idx];
}

__device__ __forceinline__ bool pkv_token_visible(
    int abs_t,
    int seq_len,
    int m_row,
    int m_count,
    int use_tree_mask,
    const pkv_u64 *tree_attn_mask_d
) {
    if (abs_t >= seq_len) return false;
    if (m_count <= 1 && !use_tree_mask) return true;
    int tree_base = seq_len - m_count;
    if (abs_t < tree_base) return true;
    int col = abs_t - tree_base;
    if (use_tree_mask) {
        if (col >= 64) return false;
        return ((tree_attn_mask_d[m_row] >> col) & 1ULL) != 0ULL;
    }
    return col <= m_row;
}

// -----------------------------------------------------------------------------
// 1. Append & Hot-Tail Seal Kernels (K4V4, FP8 E4M3, FP16 Hot-Tail Ring)
// -----------------------------------------------------------------------------

// Grid: (ceil(num_new_tokens / 4), n_kv_heads, 1), Block: (128, 1, 1) [4 warps]
extern "C" __global__ void __launch_bounds__(128)
paged_kv_append_k4v4(
    const void *__restrict__ k_new,
    const void *__restrict__ v_new,
    pkv_u8 *__restrict__ pool,
    const int *__restrict__ block_table_d,
    const int *__restrict__ start_pos_d,
    int start_pos_offset,
    int use_device_pos,
    int num_new_tokens,
    int n_kv_heads,
    int head_dim,
    int input_is_f16
) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok_idx = (int)blockIdx.x * 4 + warp_in_blk;
    const int kv_h = (int)blockIdx.y;
    if (tok_idx >= num_new_tokens || kv_h >= n_kv_heads) return;

    const int base_pos = (use_device_pos ? (*start_pos_d) : 0) + start_pos_offset;
    const int abs_pos = base_pos + tok_idx;
    const int logical_page = abs_pos >> 4;
    const int slot = abs_pos & 15;
    const int phys_page = block_table_d[logical_page];

    const pkv_u64 half_dim = (pkv_u64)(head_dim >> 1);
    const pkv_u64 k_bytes = 16ULL * half_dim;
    const pkv_u64 v_bytes = 16ULL * half_dim;
    const pkv_u64 stride_bytes = k_bytes + v_bytes + 128ULL;

    pkv_u8 *blk_ptr = pool + ((pkv_u64)phys_page * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes;
    pkv_u8 *k_dst = blk_ptr + (pkv_u64)slot * half_dim;
    pkv_u8 *v_dst = blk_ptr + k_bytes + (pkv_u64)slot * half_dim;
    pkv_u16 *ks_dst = (pkv_u16 *)(blk_ptr + k_bytes + v_bytes);
    pkv_u16 *vs_dst = (pkv_u16 *)(blk_ptr + k_bytes + v_bytes + 64ULL);

    const pkv_u64 src_base = ((pkv_u64)tok_idx * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * (pkv_u64)head_dim;

    if (head_dim == 128) {
        float kr[4], vr[4];
        pkv_u64 off = src_base + (pkv_u64)(lane * 4);
        if (!input_is_f16) {
            float4 k4 = *(const float4 *)((const float *)k_new + off);
            float4 v4 = *(const float4 *)((const float *)v_new + off);
            kr[0] = k4.x; kr[1] = k4.y; kr[2] = k4.z; kr[3] = k4.w;
            vr[0] = v4.x; vr[1] = v4.y; vr[2] = v4.z; vr[3] = v4.w;
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                kr[c] = pkv_f16_to_f32(((const pkv_u16 *)k_new)[off + c]);
                vr[c] = pkv_f16_to_f32(((const pkv_u16 *)v_new)[off + c]);
            }
        }
        pkv_fwht128_warp(kr);

        float k_amax = fmaxf(fmaxf(fabsf(kr[0]), fabsf(kr[1])), fmaxf(fabsf(kr[2]), fabsf(kr[3])));
        k_amax = pkv_warp_max(k_amax);
        pkv_u16 ks_h = pkv_f32_to_f16(k_amax * (1.0f / 7.0f));
        float ks = pkv_f16_to_f32(ks_h);
        float inv_ks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;

        pkv_u8 kb0 = pkv_quant_sym_int4_pair(kr[0], kr[1], inv_ks);
        pkv_u8 kb1 = pkv_quant_sym_int4_pair(kr[2], kr[3], inv_ks);
        ((pkv_u16 *)k_dst)[lane] = (pkv_u16)((pkv_u16)kb0 | ((pkv_u16)kb1 << 8));

        float v_amax = fmaxf(fmaxf(fabsf(vr[0]), fabsf(vr[1])), fmaxf(fabsf(vr[2]), fabsf(vr[3])));
        v_amax = pkv_warp_max(v_amax);
        pkv_u16 vs_h = pkv_f32_to_f16(v_amax * (1.0f / 7.0f));
        float vs = pkv_f16_to_f32(vs_h);
        float inv_vs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;

        pkv_u8 vb0 = pkv_quant_sym_int4_pair(vr[0], vr[1], inv_vs);
        pkv_u8 vb1 = pkv_quant_sym_int4_pair(vr[2], vr[3], inv_vs);
        ((pkv_u16 *)v_dst)[lane] = (pkv_u16)((pkv_u16)vb0 | ((pkv_u16)vb1 << 8));

        if (lane == 0) {
            ks_dst[slot] = ks_h;
            vs_dst[slot] = vs_h;
        }
    } else if (head_dim == 64) {
        float kr[2], vr[2];
        pkv_u64 off = src_base + (pkv_u64)(lane * 2);
        kr[0] = pkv_load_elem(k_new, off + 0, input_is_f16);
        kr[1] = pkv_load_elem(k_new, off + 1, input_is_f16);
        vr[0] = pkv_load_elem(v_new, off + 0, input_is_f16);
        vr[1] = pkv_load_elem(v_new, off + 1, input_is_f16);
        pkv_fwht64_warp(kr);

        float k_amax = pkv_warp_max(fmaxf(fabsf(kr[0]), fabsf(kr[1])));
        pkv_u16 ks_h = pkv_f32_to_f16(k_amax * (1.0f / 7.0f));
        float ks = pkv_f16_to_f32(ks_h);
        float inv_ks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
        k_dst[lane] = pkv_quant_sym_int4_pair(kr[0], kr[1], inv_ks);

        float v_amax = pkv_warp_max(fmaxf(fabsf(vr[0]), fabsf(vr[1])));
        pkv_u16 vs_h = pkv_f32_to_f16(v_amax * (1.0f / 7.0f));
        float vs = pkv_f16_to_f32(vs_h);
        float inv_vs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
        v_dst[lane] = pkv_quant_sym_int4_pair(vr[0], vr[1], inv_vs);

        if (lane == 0) {
            ks_dst[slot] = ks_h;
            vs_dst[slot] = vs_h;
        }
    } else if (head_dim == 256) {
        float kr0[4], kr1[4], vr0[4], vr1[4];
        pkv_u64 off0 = src_base + (pkv_u64)(lane * 4);
        pkv_u64 off1 = src_base + 128ULL + (pkv_u64)(lane * 4);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            kr0[c] = pkv_load_elem(k_new, off0 + c, input_is_f16);
            kr1[c] = pkv_load_elem(k_new, off1 + c, input_is_f16);
            vr0[c] = pkv_load_elem(v_new, off0 + c, input_is_f16);
            vr1[c] = pkv_load_elem(v_new, off1 + c, input_is_f16);
        }
        pkv_fwht128_warp(kr0);
        pkv_fwht128_warp(kr1);

        float k_amax = 0.0f, v_amax = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            k_amax = fmaxf(k_amax, fmaxf(fabsf(kr0[c]), fabsf(kr1[c])));
            v_amax = fmaxf(v_amax, fmaxf(fabsf(vr0[c]), fabsf(vr1[c])));
        }
        k_amax = pkv_warp_max(k_amax);
        v_amax = pkv_warp_max(v_amax);

        pkv_u16 ks_h = pkv_f32_to_f16(k_amax * (1.0f / 7.0f));
        float ks = pkv_f16_to_f32(ks_h);
        float inv_ks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;

        pkv_u16 vs_h = pkv_f32_to_f16(v_amax * (1.0f / 7.0f));
        float vs = pkv_f16_to_f32(vs_h);
        float inv_vs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;

        pkv_u8 kb0 = pkv_quant_sym_int4_pair(kr0[0], kr0[1], inv_ks);
        pkv_u8 kb1 = pkv_quant_sym_int4_pair(kr0[2], kr0[3], inv_ks);
        pkv_u8 kb2 = pkv_quant_sym_int4_pair(kr1[0], kr1[1], inv_ks);
        pkv_u8 kb3 = pkv_quant_sym_int4_pair(kr1[2], kr1[3], inv_ks);
        ((pkv_u16 *)k_dst)[lane] = (pkv_u16)((pkv_u16)kb0 | ((pkv_u16)kb1 << 8));
        ((pkv_u16 *)k_dst)[32 + lane] = (pkv_u16)((pkv_u16)kb2 | ((pkv_u16)kb3 << 8));

        pkv_u8 vb0 = pkv_quant_sym_int4_pair(vr0[0], vr0[1], inv_vs);
        pkv_u8 vb1 = pkv_quant_sym_int4_pair(vr0[2], vr0[3], inv_vs);
        pkv_u8 vb2 = pkv_quant_sym_int4_pair(vr1[0], vr1[1], inv_vs);
        pkv_u8 vb3 = pkv_quant_sym_int4_pair(vr1[2], vr1[3], inv_vs);
        ((pkv_u16 *)v_dst)[lane] = (pkv_u16)((pkv_u16)vb0 | ((pkv_u16)vb1 << 8));
        ((pkv_u16 *)v_dst)[32 + lane] = (pkv_u16)((pkv_u16)vb2 | ((pkv_u16)vb3 << 8));

        if (lane == 0) {
            ks_dst[slot] = ks_h;
            vs_dst[slot] = vs_h;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
paged_kv_append_fp8(
    const void *__restrict__ k_new,
    const void *__restrict__ v_new,
    pkv_u8 *__restrict__ pool,
    const int *__restrict__ block_table_d,
    const int *__restrict__ start_pos_d,
    int start_pos_offset,
    int use_device_pos,
    int num_new_tokens,
    int n_kv_heads,
    int head_dim,
    int input_is_f16
) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok_idx = (int)blockIdx.x * 4 + warp_in_blk;
    const int kv_h = (int)blockIdx.y;
    if (tok_idx >= num_new_tokens || kv_h >= n_kv_heads) return;

    const int base_pos = (use_device_pos ? (*start_pos_d) : 0) + start_pos_offset;
    const int abs_pos = base_pos + tok_idx;
    const int logical_page = abs_pos >> 4;
    const int slot = abs_pos & 15;
    const int phys_page = block_table_d[logical_page];

    const pkv_u64 k_bytes = 16ULL * (pkv_u64)head_dim;
    const pkv_u64 v_bytes = 16ULL * (pkv_u64)head_dim;
    const pkv_u64 stride_bytes = k_bytes + v_bytes + 256ULL;

    pkv_u8 *blk_ptr = pool + ((pkv_u64)phys_page * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes;
    pkv_u8 *k_dst = blk_ptr + (pkv_u64)slot * (pkv_u64)head_dim;
    pkv_u8 *v_dst = blk_ptr + k_bytes + (pkv_u64)slot * (pkv_u64)head_dim;
    pkv_u16 *ks_dst = (pkv_u16 *)(blk_ptr + k_bytes + v_bytes);
    pkv_u16 *vs_dst = (pkv_u16 *)(blk_ptr + k_bytes + v_bytes + 128ULL);

    const pkv_u64 src_base = ((pkv_u64)tok_idx * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * (pkv_u64)head_dim;

    if (head_dim == 128) {
        float kr[4], vr[4];
        pkv_u64 off = src_base + (pkv_u64)(lane * 4);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            kr[c] = pkv_load_elem(k_new, off + c, input_is_f16);
            vr[c] = pkv_load_elem(v_new, off + c, input_is_f16);
        }
        pkv_fwht128_warp(kr);

        float k_amax = pkv_warp_max(fmaxf(fmaxf(fabsf(kr[0]), fabsf(kr[1])), fmaxf(fabsf(kr[2]), fabsf(kr[3]))));
        float v_amax = pkv_warp_max(fmaxf(fmaxf(fabsf(vr[0]), fabsf(vr[1])), fmaxf(fabsf(vr[2]), fabsf(vr[3]))));

        pkv_u16 ks_h = pkv_f32_to_f16(k_amax * (1.0f / 448.0f));
        float ks = pkv_f16_to_f32(ks_h);
        float inv_ks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;

        pkv_u16 vs_h = pkv_f32_to_f16(v_amax * (1.0f / 448.0f));
        float vs = pkv_f16_to_f32(vs_h);
        float inv_vs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;

        pkv_u16 kp0 = pkv_f32x2_to_e4m3x2(kr[0] * inv_ks, kr[1] * inv_ks);
        pkv_u16 kp1 = pkv_f32x2_to_e4m3x2(kr[2] * inv_ks, kr[3] * inv_ks);
        ((pkv_u32 *)k_dst)[lane] = (pkv_u32)kp0 | ((pkv_u32)kp1 << 16);

        pkv_u16 vp0 = pkv_f32x2_to_e4m3x2(vr[0] * inv_vs, vr[1] * inv_vs);
        pkv_u16 vp1 = pkv_f32x2_to_e4m3x2(vr[2] * inv_vs, vr[3] * inv_vs);
        ((pkv_u32 *)v_dst)[lane] = (pkv_u32)vp0 | ((pkv_u32)vp1 << 16);

        if (lane == 0) {
            ks_dst[slot] = ks_h;
            vs_dst[slot] = vs_h;
        }
    } else if (head_dim == 64) {
        float kr[2], vr[2];
        pkv_u64 off = src_base + (pkv_u64)(lane * 2);
        kr[0] = pkv_load_elem(k_new, off + 0, input_is_f16);
        kr[1] = pkv_load_elem(k_new, off + 1, input_is_f16);
        vr[0] = pkv_load_elem(v_new, off + 0, input_is_f16);
        vr[1] = pkv_load_elem(v_new, off + 1, input_is_f16);
        pkv_fwht64_warp(kr);

        float k_amax = pkv_warp_max(fmaxf(fabsf(kr[0]), fabsf(kr[1])));
        float v_amax = pkv_warp_max(fmaxf(fabsf(vr[0]), fabsf(vr[1])));

        pkv_u16 ks_h = pkv_f32_to_f16(k_amax * (1.0f / 448.0f));
        float ks = pkv_f16_to_f32(ks_h);
        float inv_ks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;

        pkv_u16 vs_h = pkv_f32_to_f16(v_amax * (1.0f / 448.0f));
        float vs = pkv_f16_to_f32(vs_h);
        float inv_vs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;

        ((pkv_u16 *)k_dst)[lane] = pkv_f32x2_to_e4m3x2(kr[0] * inv_ks, kr[1] * inv_ks);
        ((pkv_u16 *)v_dst)[lane] = pkv_f32x2_to_e4m3x2(vr[0] * inv_vs, vr[1] * inv_vs);

        if (lane == 0) {
            ks_dst[slot] = ks_h;
            vs_dst[slot] = vs_h;
        }
    } else if (head_dim == 256) {
        float kr0[4], kr1[4], vr0[4], vr1[4];
        pkv_u64 off0 = src_base + (pkv_u64)(lane * 4);
        pkv_u64 off1 = src_base + 128ULL + (pkv_u64)(lane * 4);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            kr0[c] = pkv_load_elem(k_new, off0 + c, input_is_f16);
            kr1[c] = pkv_load_elem(k_new, off1 + c, input_is_f16);
            vr0[c] = pkv_load_elem(v_new, off0 + c, input_is_f16);
            vr1[c] = pkv_load_elem(v_new, off1 + c, input_is_f16);
        }
        pkv_fwht128_warp(kr0);
        pkv_fwht128_warp(kr1);

        float k_amax = 0.0f, v_amax = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            k_amax = fmaxf(k_amax, fmaxf(fabsf(kr0[c]), fabsf(kr1[c])));
            v_amax = fmaxf(v_amax, fmaxf(fabsf(vr0[c]), fabsf(vr1[c])));
        }
        k_amax = pkv_warp_max(k_amax);
        v_amax = pkv_warp_max(v_amax);

        pkv_u16 ks_h = pkv_f32_to_f16(k_amax * (1.0f / 448.0f));
        float ks = pkv_f16_to_f32(ks_h);
        float inv_ks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;

        pkv_u16 vs_h = pkv_f32_to_f16(v_amax * (1.0f / 448.0f));
        float vs = pkv_f16_to_f32(vs_h);
        float inv_vs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;

        pkv_u16 kp0 = pkv_f32x2_to_e4m3x2(kr0[0] * inv_ks, kr0[1] * inv_ks);
        pkv_u16 kp1 = pkv_f32x2_to_e4m3x2(kr0[2] * inv_ks, kr0[3] * inv_ks);
        pkv_u16 kp2 = pkv_f32x2_to_e4m3x2(kr1[0] * inv_ks, kr1[1] * inv_ks);
        pkv_u16 kp3 = pkv_f32x2_to_e4m3x2(kr1[2] * inv_ks, kr1[3] * inv_ks);
        ((pkv_u32 *)k_dst)[lane] = (pkv_u32)kp0 | ((pkv_u32)kp1 << 16);
        ((pkv_u32 *)k_dst)[32 + lane] = (pkv_u32)kp2 | ((pkv_u32)kp3 << 16);

        pkv_u16 vp0 = pkv_f32x2_to_e4m3x2(vr0[0] * inv_vs, vr0[1] * inv_vs);
        pkv_u16 vp1 = pkv_f32x2_to_e4m3x2(vr0[2] * inv_vs, vr0[3] * inv_vs);
        pkv_u16 vp2 = pkv_f32x2_to_e4m3x2(vr1[0] * inv_vs, vr1[1] * inv_vs);
        pkv_u16 vp3 = pkv_f32x2_to_e4m3x2(vr1[2] * inv_vs, vr1[3] * inv_vs);
        ((pkv_u32 *)v_dst)[lane] = (pkv_u32)vp0 | ((pkv_u32)vp1 << 16);
        ((pkv_u32 *)v_dst)[32 + lane] = (pkv_u32)vp2 | ((pkv_u32)vp3 << 16);

        if (lane == 0) {
            ks_dst[slot] = ks_h;
            vs_dst[slot] = vs_h;
        }
    }
}

// Writes [num_new_tokens, n_kv_heads, head_dim] into exact FP16 64-token hot-tail ring buffer.
// Grid: (num_new_tokens, n_kv_heads, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128)
paged_kv_append_hot_f16(
    const void *__restrict__ k_new,
    const void *__restrict__ v_new,
    pkv_u16 *__restrict__ hot_k_f16,
    pkv_u16 *__restrict__ hot_v_f16,
    const int *__restrict__ start_pos_d,
    int start_pos_offset,
    int use_device_pos,
    int num_new_tokens,
    int n_kv_heads,
    int head_dim,
    int input_is_f16
) {
    const int tok_idx = (int)blockIdx.x;
    const int kv_h = (int)blockIdx.y;
    if (tok_idx >= num_new_tokens || kv_h >= n_kv_heads) return;

    const int base_pos = (use_device_pos ? (*start_pos_d) : 0) + start_pos_offset;
    const int ring_slot = (base_pos + tok_idx) & (PKV_HOT_TAIL_CAP - 1);

    const pkv_u64 src_off = ((pkv_u64)tok_idx * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * (pkv_u64)head_dim;
    const pkv_u64 dst_off = ((pkv_u64)ring_slot * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * (pkv_u64)head_dim;

    for (int d = threadIdx.x; d < head_dim; d += 128) {
        if (input_is_f16) {
            hot_k_f16[dst_off + d] = ((const pkv_u16 *)k_new)[src_off + d];
            hot_v_f16[dst_off + d] = ((const pkv_u16 *)v_new)[src_off + d];
        } else {
            hot_k_f16[dst_off + d] = pkv_f32_to_f16(((const float *)k_new)[src_off + d]);
            hot_v_f16[dst_off + d] = pkv_f32_to_f16(((const float *)v_new)[src_off + d]);
        }
    }
}

// Seals [seal_start_pos .. seal_start_pos + num_seal_tokens) from the 64-token FP16 ring buffer
// into compressed K4V4 or FP8 physical pages via block_table_d.
// Grid: (ceil(num_seal_tokens / 4), n_kv_heads, 1), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128)
paged_kv_seal_hot_ring(
    const pkv_u16 *__restrict__ hot_k_f16,
    const pkv_u16 *__restrict__ hot_v_f16,
    pkv_u8 *__restrict__ pool,
    const int *__restrict__ block_table_d,
    int seal_start_pos,
    int num_seal_tokens,
    int n_kv_heads,
    int head_dim,
    int is_fp8
) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok_idx = (int)blockIdx.x * 4 + warp_in_blk;
    const int kv_h = (int)blockIdx.y;
    if (tok_idx >= num_seal_tokens || kv_h >= n_kv_heads) return;

    const int abs_pos = seal_start_pos + tok_idx;
    const int ring_slot = abs_pos & (PKV_HOT_TAIL_CAP - 1);
    const int logical_page = abs_pos >> 4;
    const int slot = abs_pos & 15;
    const int phys_page = block_table_d[logical_page];
    const pkv_u64 src_base = ((pkv_u64)ring_slot * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * (pkv_u64)head_dim;

    if (!is_fp8) {
        const pkv_u64 half_dim = (pkv_u64)(head_dim >> 1);
        const pkv_u64 k_bytes = 16ULL * half_dim;
        const pkv_u64 v_bytes = 16ULL * half_dim;
        const pkv_u64 stride_bytes = k_bytes + v_bytes + 128ULL;
        pkv_u8 *blk_ptr = pool + ((pkv_u64)phys_page * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes;
        pkv_u8 *k_dst = blk_ptr + (pkv_u64)slot * half_dim;
        pkv_u8 *v_dst = blk_ptr + k_bytes + (pkv_u64)slot * half_dim;
        pkv_u16 *ks_dst = (pkv_u16 *)(blk_ptr + k_bytes + v_bytes);
        pkv_u16 *vs_dst = (pkv_u16 *)(blk_ptr + k_bytes + v_bytes + 64ULL);

        if (head_dim == 128) {
            float kr[4], vr[4];
            pkv_u64 off = src_base + (pkv_u64)(lane * 4);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                kr[c] = pkv_f16_to_f32(hot_k_f16[off + c]);
                vr[c] = pkv_f16_to_f32(hot_v_f16[off + c]);
            }
            pkv_fwht128_warp(kr);
            float k_amax = pkv_warp_max(fmaxf(fmaxf(fabsf(kr[0]), fabsf(kr[1])), fmaxf(fabsf(kr[2]), fabsf(kr[3]))));
            float v_amax = pkv_warp_max(fmaxf(fmaxf(fabsf(vr[0]), fabsf(vr[1])), fmaxf(fabsf(vr[2]), fabsf(vr[3]))));
            pkv_u16 ks_h = pkv_f32_to_f16(k_amax * (1.0f / 7.0f));
            pkv_u16 vs_h = pkv_f32_to_f16(v_amax * (1.0f / 7.0f));
            float ks = pkv_f16_to_f32(ks_h), vs = pkv_f16_to_f32(vs_h);
            float inv_ks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
            float inv_vs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
            pkv_u8 kb0 = pkv_quant_sym_int4_pair(kr[0], kr[1], inv_ks);
            pkv_u8 kb1 = pkv_quant_sym_int4_pair(kr[2], kr[3], inv_ks);
            pkv_u8 vb0 = pkv_quant_sym_int4_pair(vr[0], vr[1], inv_vs);
            pkv_u8 vb1 = pkv_quant_sym_int4_pair(vr[2], vr[3], inv_vs);
            ((pkv_u16 *)k_dst)[lane] = (pkv_u16)((pkv_u16)kb0 | ((pkv_u16)kb1 << 8));
            ((pkv_u16 *)v_dst)[lane] = (pkv_u16)((pkv_u16)vb0 | ((pkv_u16)vb1 << 8));
            if (lane == 0) { ks_dst[slot] = ks_h; vs_dst[slot] = vs_h; }
        } else if (head_dim == 64) {
            float kr[2], vr[2];
            pkv_u64 off = src_base + (pkv_u64)(lane * 2);
            kr[0] = pkv_f16_to_f32(hot_k_f16[off + 0]); kr[1] = pkv_f16_to_f32(hot_k_f16[off + 1]);
            vr[0] = pkv_f16_to_f32(hot_v_f16[off + 0]); vr[1] = pkv_f16_to_f32(hot_v_f16[off + 1]);
            pkv_fwht64_warp(kr);
            float k_amax = pkv_warp_max(fmaxf(fabsf(kr[0]), fabsf(kr[1])));
            float v_amax = pkv_warp_max(fmaxf(fabsf(vr[0]), fabsf(vr[1])));
            pkv_u16 ks_h = pkv_f32_to_f16(k_amax * (1.0f / 7.0f));
            pkv_u16 vs_h = pkv_f32_to_f16(v_amax * (1.0f / 7.0f));
            float ks = pkv_f16_to_f32(ks_h), vs = pkv_f16_to_f32(vs_h);
            k_dst[lane] = pkv_quant_sym_int4_pair(kr[0], kr[1], (ks > 0.0f) ? (1.0f / ks) : 0.0f);
            v_dst[lane] = pkv_quant_sym_int4_pair(vr[0], vr[1], (vs > 0.0f) ? (1.0f / vs) : 0.0f);
            if (lane == 0) { ks_dst[slot] = ks_h; vs_dst[slot] = vs_h; }
        } else if (head_dim == 256) {
            float kr0[4], kr1[4], vr0[4], vr1[4];
            pkv_u64 off0 = src_base + (pkv_u64)(lane * 4), off1 = src_base + 128ULL + (pkv_u64)(lane * 4);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                kr0[c] = pkv_f16_to_f32(hot_k_f16[off0 + c]); kr1[c] = pkv_f16_to_f32(hot_k_f16[off1 + c]);
                vr0[c] = pkv_f16_to_f32(hot_v_f16[off0 + c]); vr1[c] = pkv_f16_to_f32(hot_v_f16[off1 + c]);
            }
            pkv_fwht128_warp(kr0); pkv_fwht128_warp(kr1);
            float k_amax = 0.0f, v_amax = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                k_amax = fmaxf(k_amax, fmaxf(fabsf(kr0[c]), fabsf(kr1[c])));
                v_amax = fmaxf(v_amax, fmaxf(fabsf(vr0[c]), fabsf(vr1[c])));
            }
            pkv_u16 ks_h = pkv_f32_to_f16(pkv_warp_max(k_amax) * (1.0f / 7.0f));
            pkv_u16 vs_h = pkv_f32_to_f16(pkv_warp_max(v_amax) * (1.0f / 7.0f));
            float ks = pkv_f16_to_f32(ks_h), vs = pkv_f16_to_f32(vs_h);
            float inv_ks = (ks > 0.0f) ? (1.0f / ks) : 0.0f, inv_vs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
            ((pkv_u16 *)k_dst)[lane] = (pkv_u16)((pkv_u16)pkv_quant_sym_int4_pair(kr0[0], kr0[1], inv_ks) | ((pkv_u16)pkv_quant_sym_int4_pair(kr0[2], kr0[3], inv_ks) << 8));
            ((pkv_u16 *)k_dst)[32 + lane] = (pkv_u16)((pkv_u16)pkv_quant_sym_int4_pair(kr1[0], kr1[1], inv_ks) | ((pkv_u16)pkv_quant_sym_int4_pair(kr1[2], kr1[3], inv_ks) << 8));
            ((pkv_u16 *)v_dst)[lane] = (pkv_u16)((pkv_u16)pkv_quant_sym_int4_pair(vr0[0], vr0[1], inv_vs) | ((pkv_u16)pkv_quant_sym_int4_pair(vr0[2], vr0[3], inv_vs) << 8));
            ((pkv_u16 *)v_dst)[32 + lane] = (pkv_u16)((pkv_u16)pkv_quant_sym_int4_pair(vr1[0], vr1[1], inv_vs) | ((pkv_u16)pkv_quant_sym_int4_pair(vr1[2], vr1[3], inv_vs) << 8));
            if (lane == 0) { ks_dst[slot] = ks_h; vs_dst[slot] = vs_h; }
        }
    } else {
        const pkv_u64 k_bytes = 16ULL * (pkv_u64)head_dim;
        const pkv_u64 v_bytes = 16ULL * (pkv_u64)head_dim;
        const pkv_u64 stride_bytes = k_bytes + v_bytes + 256ULL;
        pkv_u8 *blk_ptr = pool + ((pkv_u64)phys_page * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes;
        pkv_u8 *k_dst = blk_ptr + (pkv_u64)slot * (pkv_u64)head_dim;
        pkv_u8 *v_dst = blk_ptr + k_bytes + (pkv_u64)slot * (pkv_u64)head_dim;
        pkv_u16 *ks_dst = (pkv_u16 *)(blk_ptr + k_bytes + v_bytes);
        pkv_u16 *vs_dst = (pkv_u16 *)(blk_ptr + k_bytes + v_bytes + 128ULL);

        if (head_dim == 128) {
            float kr[4], vr[4];
            pkv_u64 off = src_base + (pkv_u64)(lane * 4);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                kr[c] = pkv_f16_to_f32(hot_k_f16[off + c]);
                vr[c] = pkv_f16_to_f32(hot_v_f16[off + c]);
            }
            pkv_fwht128_warp(kr);
            pkv_u16 ks_h = pkv_f32_to_f16(pkv_warp_max(fmaxf(fmaxf(fabsf(kr[0]), fabsf(kr[1])), fmaxf(fabsf(kr[2]), fabsf(kr[3])))) * (1.0f / 448.0f));
            pkv_u16 vs_h = pkv_f32_to_f16(pkv_warp_max(fmaxf(fmaxf(fabsf(vr[0]), fabsf(vr[1])), fmaxf(fabsf(vr[2]), fabsf(vr[3])))) * (1.0f / 448.0f));
            float ks = pkv_f16_to_f32(ks_h), vs = pkv_f16_to_f32(vs_h);
            float inv_ks = (ks > 0.0f) ? (1.0f / ks) : 0.0f, inv_vs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
            ((pkv_u32 *)k_dst)[lane] = (pkv_u32)pkv_f32x2_to_e4m3x2(kr[0] * inv_ks, kr[1] * inv_ks) | ((pkv_u32)pkv_f32x2_to_e4m3x2(kr[2] * inv_ks, kr[3] * inv_ks) << 16);
            ((pkv_u32 *)v_dst)[lane] = (pkv_u32)pkv_f32x2_to_e4m3x2(vr[0] * inv_vs, vr[1] * inv_vs) | ((pkv_u32)pkv_f32x2_to_e4m3x2(vr[2] * inv_vs, vr[3] * inv_vs) << 16);
            if (lane == 0) { ks_dst[slot] = ks_h; vs_dst[slot] = vs_h; }
        } else if (head_dim == 64) {
            float kr[2], vr[2];
            pkv_u64 off = src_base + (pkv_u64)(lane * 2);
            kr[0] = pkv_f16_to_f32(hot_k_f16[off + 0]); kr[1] = pkv_f16_to_f32(hot_k_f16[off + 1]);
            vr[0] = pkv_f16_to_f32(hot_v_f16[off + 0]); vr[1] = pkv_f16_to_f32(hot_v_f16[off + 1]);
            pkv_fwht64_warp(kr);
            pkv_u16 ks_h = pkv_f32_to_f16(pkv_warp_max(fmaxf(fabsf(kr[0]), fabsf(kr[1]))) * (1.0f / 448.0f));
            pkv_u16 vs_h = pkv_f32_to_f16(pkv_warp_max(fmaxf(fabsf(vr[0]), fabsf(vr[1]))) * (1.0f / 448.0f));
            float ks = pkv_f16_to_f32(ks_h), vs = pkv_f16_to_f32(vs_h);
            ((pkv_u16 *)k_dst)[lane] = pkv_f32x2_to_e4m3x2(kr[0] * ((ks > 0.0f) ? (1.0f / ks) : 0.0f), kr[1] * ((ks > 0.0f) ? (1.0f / ks) : 0.0f));
            ((pkv_u16 *)v_dst)[lane] = pkv_f32x2_to_e4m3x2(vr[0] * ((vs > 0.0f) ? (1.0f / vs) : 0.0f), vr[1] * ((vs > 0.0f) ? (1.0f / vs) : 0.0f));
            if (lane == 0) { ks_dst[slot] = ks_h; vs_dst[slot] = vs_h; }
        } else if (head_dim == 256) {
            float kr0[4], kr1[4], vr0[4], vr1[4];
            pkv_u64 off0 = src_base + (pkv_u64)(lane * 4), off1 = src_base + 128ULL + (pkv_u64)(lane * 4);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                kr0[c] = pkv_f16_to_f32(hot_k_f16[off0 + c]); kr1[c] = pkv_f16_to_f32(hot_k_f16[off1 + c]);
                vr0[c] = pkv_f16_to_f32(hot_v_f16[off0 + c]); vr1[c] = pkv_f16_to_f32(hot_v_f16[off1 + c]);
            }
            pkv_fwht128_warp(kr0); pkv_fwht128_warp(kr1);
            float k_amax = 0.0f, v_amax = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                k_amax = fmaxf(k_amax, fmaxf(fabsf(kr0[c]), fabsf(kr1[c])));
                v_amax = fmaxf(v_amax, fmaxf(fabsf(vr0[c]), fabsf(vr1[c])));
            }
            pkv_u16 ks_h = pkv_f32_to_f16(pkv_warp_max(k_amax) * (1.0f / 448.0f));
            pkv_u16 vs_h = pkv_f32_to_f16(pkv_warp_max(v_amax) * (1.0f / 448.0f));
            float ks = pkv_f16_to_f32(ks_h), vs = pkv_f16_to_f32(vs_h);
            float inv_ks = (ks > 0.0f) ? (1.0f / ks) : 0.0f, inv_vs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
            ((pkv_u32 *)k_dst)[lane] = (pkv_u32)pkv_f32x2_to_e4m3x2(kr0[0] * inv_ks, kr0[1] * inv_ks) | ((pkv_u32)pkv_f32x2_to_e4m3x2(kr0[2] * inv_ks, kr0[3] * inv_ks) << 16);
            ((pkv_u32 *)k_dst)[32 + lane] = (pkv_u32)pkv_f32x2_to_e4m3x2(kr1[0] * inv_ks, kr1[1] * inv_ks) | ((pkv_u32)pkv_f32x2_to_e4m3x2(kr1[2] * inv_ks, kr1[3] * inv_ks) << 16);
            ((pkv_u32 *)v_dst)[lane] = (pkv_u32)pkv_f32x2_to_e4m3x2(vr0[0] * inv_vs, vr0[1] * inv_vs) | ((pkv_u32)pkv_f32x2_to_e4m3x2(vr0[2] * inv_vs, vr0[3] * inv_vs) << 16);
            ((pkv_u32 *)v_dst)[32 + lane] = (pkv_u32)pkv_f32x2_to_e4m3x2(vr1[0] * inv_vs, vr1[1] * inv_vs) | ((pkv_u32)pkv_f32x2_to_e4m3x2(vr1[2] * inv_vs, vr1[3] * inv_vs) << 16);
            if (lane == 0) { ks_dst[slot] = ks_h; vs_dst[slot] = vs_h; }
        }
    }
}

// -----------------------------------------------------------------------------
// 2A. Primary Fast Path: Paged K4V4 Flash-Decoding (head_dim == 128, sm_120)
//   - Sub-warp 4-threads-per-token (8 parallel tokens/warp)
//   - 4-page (64-token) SMEM batching with coalesced 128-bit uint4 loads
//   - Device-indirect seq_len_d + block_table_d (100% CUDA-Graph capturable)
//   - Supports BOTH M=1 single-token decode AND M<=64 speculative tree mask
//   - Supports optional 64-token exact FP16 hot-tail ring buffer on final split
//
// Grid:  (num_splits, n_kv_heads * q_tiles_per_kv, M)
// Block: (256, 1, 1) [8 warps]
// -----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256)
paged_k4v4_flash_decode(
    const float *__restrict__ q_in,          // [M, n_q_heads, 128]
    const pkv_u8 *__restrict__ pool,         // [max_pages, n_kv_heads, 2176]
    const int *__restrict__ block_table_d,   // [max_blocks_per_seq]
    const int *__restrict__ seq_len_d,       // [1] total active KV tokens S
    const int *__restrict__ paged_len_d,     // [1] tokens in compressed pages (ignored if !use_hot_tail)
    const pkv_u16 *__restrict__ hot_k_f16,   // [64, n_kv_heads, 128] (ignored if !use_hot_tail)
    const pkv_u16 *__restrict__ hot_v_f16,   // [64, n_kv_heads, 128] (ignored if !use_hot_tail)
    const pkv_u64 *__restrict__ tree_mask_d, // [64] bitmask over trailing M tokens (ignored if !use_tree_mask)
    float *__restrict__ part_o,              // [M, num_splits, n_q_heads, 128]
    float *__restrict__ part_m,              // [M, num_splits, n_q_heads]
    float *__restrict__ part_l,              // [M, num_splits, n_q_heads]
    int n_q_heads,
    int n_kv_heads,
    int num_splits,
    int m_count,
    int use_tree_mask,
    int use_hot_tail
) {
    const int split_id = (int)blockIdx.x;
    const int gqa_group = n_q_heads / n_kv_heads;
    const int q_tiles_per_kv = (gqa_group + 7) >> 3;
    const int kv_h = (int)blockIdx.y / q_tiles_per_kv;
    const int q_tile = (int)blockIdx.y % q_tiles_per_kv;
    const int m_row = (int)blockIdx.z;

    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int q_local = q_tile * 8 + warp_id;
    const bool active_q = (q_local < gqa_group);
    const int q_h = kv_h * gqa_group + q_local;

    const int S = *seq_len_d;
    const int P = use_hot_tail ? (*paged_len_d) : S;
    const float inv_sqrt_d = 0.08838834764831844f; // 1 / sqrt(128)

    const pkv_u64 meta_idx = ((pkv_u64)m_row * (pkv_u64)num_splits + (pkv_u64)split_id) * (pkv_u64)n_q_heads + (pkv_u64)q_h;

    // Dedicated final split for exact FP16 hot-tail ring buffer [P .. S)
    if (use_hot_tail && split_id == num_splits - 1) {
        if (P >= S || S <= 0) {
            if (active_q && lane == 0) {
                part_m[meta_idx] = PKV_NEG_INF;
                part_l[meta_idx] = 0.0f;
            }
            return;
        }
        float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (active_q) {
            float4 q4 = *(const float4 *)(q_in + ((pkv_u64)m_row * (pkv_u64)n_q_heads + (pkv_u64)q_h) * 128ULL + (pkv_u64)(lane * 4));
            q_reg[0] = q4.x * inv_sqrt_d;
            q_reg[1] = q4.y * inv_sqrt_d;
            q_reg[2] = q4.z * inv_sqrt_d;
            q_reg[3] = q4.w * inv_sqrt_d;
        }
        float m_i = PKV_NEG_INF;
        float l_i = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        if (active_q) {
            for (int abs_t = P; abs_t < S; ++abs_t) {
                if (!pkv_token_visible(abs_t, S, m_row, m_count, use_tree_mask, tree_mask_d)) {
                    continue;
                }
                int rslot = abs_t & (PKV_HOT_TAIL_CAP - 1);
                pkv_u64 hoff = ((pkv_u64)rslot * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * 128ULL + (pkv_u64)(lane * 4);
                uint2 kbits = *(const uint2 *)(hot_k_f16 + hoff);
                float2 k01 = pkv_f16x2_to_f32x2(kbits.x);
                float2 k23 = pkv_f16x2_to_f32x2(kbits.y);
                float score = pkv_warp_sum(q_reg[0] * k01.x + q_reg[1] * k01.y + q_reg[2] * k23.x + q_reg[3] * k23.y);

                float m_new = fmaxf(m_i, score);
                float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                float p = expf(score - m_new);
                o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
                l_i = l_i * alpha + p;
                m_i = m_new;

                uint2 vbits = *(const uint2 *)(hot_v_f16 + hoff);
                float2 v01 = pkv_f16x2_to_f32x2(vbits.x);
                float2 v23 = pkv_f16x2_to_f32x2(vbits.y);
                o0 += p * v01.x; o1 += p * v01.y; o2 += p * v23.x; o3 += p * v23.y;
            }
            *(float4 *)(part_o + meta_idx * 128ULL + (pkv_u64)(lane * 4)) = make_float4(o0, o1, o2, o3);
            if (lane == 0) {
                part_m[meta_idx] = m_i;
                part_l[meta_idx] = l_i;
            }
        }
        return;
    }

    const int paged_splits = use_hot_tail ? (num_splits - 1) : num_splits;
    const int num_blocks = (P > 0) ? ((P + PKV_PAGE_SIZE - 1) >> 4) : 0;
    const int blocks_per_split = (paged_splits > 0) ? ((num_blocks + paged_splits - 1) / paged_splits) : 0;
    const int b_start = split_id * blocks_per_split;
    const int b_end = (b_start + blocks_per_split < num_blocks) ? (b_start + blocks_per_split) : num_blocks;

    if (b_start >= b_end) {
        if (active_q && lane == 0) {
            part_m[meta_idx] = PKV_NEG_INF;
            part_l[meta_idx] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) float smem_q[8][128];
    __shared__ __align__(16) pkv_u8 smem_k[4 * PKV_PAGE_SIZE * 64]; // 4 KiB
    __shared__ __align__(16) pkv_u8 smem_v[4 * PKV_PAGE_SIZE * 64]; // 4 KiB
    __shared__ float smem_ks[4 * PKV_PAGE_SIZE];
    __shared__ float smem_vs[4 * PKV_PAGE_SIZE];

    // Rotate Q inline in warp registers once per split!
    {
        float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (active_q) {
            float4 q4 = *(const float4 *)(q_in + ((pkv_u64)m_row * (pkv_u64)n_q_heads + (pkv_u64)q_h) * 128ULL + (pkv_u64)(lane * 4));
            q_reg[0] = q4.x; q_reg[1] = q4.y; q_reg[2] = q4.z; q_reg[3] = q4.w;
            pkv_fwht128_warp(q_reg);
            #pragma unroll
            for (int k = 0; k < 4; ++k) q_reg[k] *= inv_sqrt_d;
        }
        *(float4 *)(&smem_q[warp_id][lane * 4]) = make_float4(q_reg[0], q_reg[1], q_reg[2], q_reg[3]);
    }
    __syncthreads();

    // Sub-warp 4-threads-per-token layout: 8 parallel tokens/warp, 32 dims/thread!
    const int sub_tok = lane >> 2;  // 0..7
    const int sub_lane = lane & 3;  // 0..3 -> dims [sub_lane*32 .. sub_lane*32 + 31]

    float qf[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        qf[i] = smem_q[warp_id][sub_lane * 32 + i];
    }

    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;
    float m_i = PKV_NEG_INF;
    float l_i = 0.0f;

    const pkv_u64 stride_bytes = 2176ULL; // 1024 K + 1024 V + 64 ks + 64 vs

    for (int lb0 = b_start; lb0 < b_end; lb0 += 4) {
        const int nb = (b_end - lb0 < 4) ? (b_end - lb0) : 4;
        const int b_idx = tid >> 6; // 0..3
        const int v_idx = tid & 63; // 0..63 (uint4 index inside 1024B slab)

        if (b_idx < nb) {
            const int pb = block_table_d[lb0 + b_idx];
            const pkv_u8 *blk_ptr = pool + ((pkv_u64)pb * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes;
            ((uint4 *)smem_k)[b_idx * 64 + v_idx] = ((const uint4 *)blk_ptr)[v_idx];
            ((uint4 *)smem_v)[b_idx * 64 + v_idx] = ((const uint4 *)(blk_ptr + 1024ULL))[v_idx];
            if (v_idx < PKV_PAGE_SIZE) {
                const pkv_u16 *ks_ptr = (const pkv_u16 *)(blk_ptr + 2048ULL);
                const pkv_u16 *vs_ptr = (const pkv_u16 *)(blk_ptr + 2112ULL);
                smem_ks[b_idx * PKV_PAGE_SIZE + v_idx] = pkv_f16_to_f32(ks_ptr[v_idx]);
                smem_vs[b_idx * PKV_PAGE_SIZE + v_idx] = pkv_f16_to_f32(vs_ptr[v_idx]);
            }
        }
        __syncthreads();

        if (active_q) {
            const int rem_toks = P - (lb0 << 4);
            const int total_toks = (nb * PKV_PAGE_SIZE < rem_toks) ? (nb * PKV_PAGE_SIZE) : rem_toks;
            const int n_steps = (total_toks + 7) >> 3;

            for (int step = 0; step < n_steps; ++step) {
                const int j = (step << 3) + sub_tok;
                const int abs_t = (lb0 << 4) + j;
                const bool visible = (j < total_toks) &&
                    pkv_token_visible(abs_t, S, m_row, m_count, use_tree_mask, tree_mask_d);

                float dot = 0.0f;
                if (visible) {
                    uint4 k16 = *(const uint4 *)(smem_k + j * 64 + sub_lane * 16);
                    const pkv_u16 *kw = (const pkv_u16 *)(&k16);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float2 f01, f23;
                        pkv_unpack_4int4_to_f32(kw[c], f01, f23);
                        dot += qf[c * 4 + 0] * f01.x + qf[c * 4 + 1] * f01.y +
                               qf[c * 4 + 2] * f23.x + qf[c * 4 + 3] * f23.y;
                    }
                }
                // 4-thread sub-warp sum (lanes xor 2, 1) across all 32 warp lanes uniformly
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                float score = visible ? (smem_ks[j] * dot) : PKV_NEG_INF;

                // Max across the 8 parallel tokens in the warp (lanes xor 4, 8, 16)
                float m_step = score;
                m_step = fmaxf(m_step, __shfl_xor_sync(0xffffffffu, m_step, 4));
                m_step = fmaxf(m_step, __shfl_xor_sync(0xffffffffu, m_step, 8));
                m_step = fmaxf(m_step, __shfl_xor_sync(0xffffffffu, m_step, 16));

                if (m_step > -1.0e29f) {
                    float m_new = fmaxf(m_i, m_step);
                    float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 32; ++i) acc[i] *= alpha;
                    l_i *= alpha;
                    m_i = m_new;

                    float p = visible ? expf(score - m_new) : 0.0f;
                    float p_sum = p;
                    p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 4);
                    p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 8);
                    p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 16);
                    l_i += p_sum;

                    if (visible) {
                        float p_vs = p * smem_vs[j];
                        uint4 v16 = *(const uint4 *)(smem_v + j * 64 + sub_lane * 16);
                        const pkv_u16 *vw = (const pkv_u16 *)(&v16);
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            float2 f01, f23;
                            pkv_unpack_4int4_to_f32(vw[c], f01, f23);
                            acc[c * 4 + 0] += p_vs * f01.x;
                            acc[c * 4 + 1] += p_vs * f01.y;
                            acc[c * 4 + 2] += p_vs * f23.x;
                            acc[c * 4 + 3] += p_vs * f23.y;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (active_q) {
        // Reduce acc[32] across the 8 sub_tok groups in the warp (lanes xor 4, 8, 16)
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 16);
        }
        if (sub_tok == 0) {
            float *dst = part_o + meta_idx * 128ULL + (pkv_u64)(sub_lane * 32);
            #pragma unroll
            for (int i = 0; i < 32; ++i) dst[i] = acc[i];
            if (sub_lane == 0) {
                part_m[meta_idx] = m_i;
                part_l[meta_idx] = l_i;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 2B. General Head-Dim (64 / 256) & FP8 E4M3 Paged Flash-Decoding
//   - Supports head_dim in {64, 128, 256} and both K4V4 (is_fp8=0) & FP8 (is_fp8=1)
//   - Uses uint4 global loads for FP8 d=128 and warp-parallel register reductions
//
// Grid:  (num_splits, n_q_heads, M)
// Block: (32, 1, 1) [1 warp per (split, q_head, m_row)]
// -----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(32)
paged_kv_flash_decode_general(
    const float *__restrict__ q_in,
    const pkv_u8 *__restrict__ pool,
    const int *__restrict__ block_table_d,
    const int *__restrict__ seq_len_d,
    const int *__restrict__ paged_len_d,
    const pkv_u16 *__restrict__ hot_k_f16,
    const pkv_u16 *__restrict__ hot_v_f16,
    const pkv_u64 *__restrict__ tree_mask_d,
    float *__restrict__ part_o,
    float *__restrict__ part_m,
    float *__restrict__ part_l,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int num_splits,
    int m_count,
    int use_tree_mask,
    int use_hot_tail,
    int is_fp8
) {
    const int split_id = (int)blockIdx.x;
    const int q_h = (int)blockIdx.y;
    const int m_row = (int)blockIdx.z;
    const int lane = (int)threadIdx.x & 31;
    const int gqa_group = n_q_heads / n_kv_heads;
    const int kv_h = q_h / gqa_group;

    const int S = *seq_len_d;
    const int P = use_hot_tail ? (*paged_len_d) : S;
    const float inv_sqrt_d = 1.0f / sqrtf((float)head_dim);
    const pkv_u64 meta_idx = ((pkv_u64)m_row * (pkv_u64)num_splits + (pkv_u64)split_id) * (pkv_u64)n_q_heads + (pkv_u64)q_h;
    const float *q_row = q_in + ((pkv_u64)m_row * (pkv_u64)n_q_heads + (pkv_u64)q_h) * (pkv_u64)head_dim;

    // Hot-tail FP16 split
    if (use_hot_tail && split_id == num_splits - 1) {
        if (P >= S || S <= 0) {
            if (lane == 0) { part_m[meta_idx] = PKV_NEG_INF; part_l[meta_idx] = 0.0f; }
            return;
        }
        float qv[8] = {0};
        const int elems = head_dim >> 5; // 2, 4, or 8
        for (int c = 0; c < elems; ++c) qv[c] = q_row[lane * elems + c] * inv_sqrt_d;

        float acc[8] = {0};
        float m_i = PKV_NEG_INF, l_i = 0.0f;
        for (int abs_t = P; abs_t < S; ++abs_t) {
            if (!pkv_token_visible(abs_t, S, m_row, m_count, use_tree_mask, tree_mask_d)) continue;
            int rslot = abs_t & (PKV_HOT_TAIL_CAP - 1);
            pkv_u64 hoff = ((pkv_u64)rslot * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * (pkv_u64)head_dim + (pkv_u64)(lane * elems);
            float dot = 0.0f;
            for (int c = 0; c < elems; ++c) dot += qv[c] * pkv_f16_to_f32(hot_k_f16[hoff + c]);
            float score = pkv_warp_sum(dot);
            float m_new = fmaxf(m_i, score);
            float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
            float p = expf(score - m_new);
            for (int c = 0; c < elems; ++c) acc[c] = acc[c] * alpha + p * pkv_f16_to_f32(hot_v_f16[hoff + c]);
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
        float *dst = part_o + meta_idx * (pkv_u64)head_dim + (pkv_u64)(lane * elems);
        for (int c = 0; c < elems; ++c) dst[c] = acc[c];
        if (lane == 0) { part_m[meta_idx] = m_i; part_l[meta_idx] = l_i; }
        return;
    }

    const int paged_splits = use_hot_tail ? (num_splits - 1) : num_splits;
    const int num_blocks = (P > 0) ? ((P + PKV_PAGE_SIZE - 1) >> 4) : 0;
    const int blocks_per_split = (paged_splits > 0) ? ((num_blocks + paged_splits - 1) / paged_splits) : 0;
    const int b_start = split_id * blocks_per_split;
    const int b_end = (b_start + blocks_per_split < num_blocks) ? (b_start + blocks_per_split) : num_blocks;

    if (b_start >= b_end) {
        if (lane == 0) { part_m[meta_idx] = PKV_NEG_INF; part_l[meta_idx] = 0.0f; }
        return;
    }

    float q0[4] = {0}, q1[4] = {0};
    if (head_dim == 64) {
        float qr[2] = { q_row[lane * 2 + 0], q_row[lane * 2 + 1] };
        pkv_fwht64_warp(qr);
        q0[0] = qr[0] * inv_sqrt_d;
        q0[1] = qr[1] * inv_sqrt_d;
    } else if (head_dim == 128) {
        float qr[4] = { q_row[lane * 4 + 0], q_row[lane * 4 + 1], q_row[lane * 4 + 2], q_row[lane * 4 + 3] };
        pkv_fwht128_warp(qr);
        for (int c = 0; c < 4; ++c) q0[c] = qr[c] * inv_sqrt_d;
    } else {
        float qr0[4] = { q_row[lane * 4 + 0], q_row[lane * 4 + 1], q_row[lane * 4 + 2], q_row[lane * 4 + 3] };
        float qr1[4] = { q_row[128 + lane * 4 + 0], q_row[128 + lane * 4 + 1], q_row[128 + lane * 4 + 2], q_row[128 + lane * 4 + 3] };
        pkv_fwht128_warp(qr0);
        pkv_fwht128_warp(qr1);
        for (int c = 0; c < 4; ++c) { q0[c] = qr0[c] * inv_sqrt_d; q1[c] = qr1[c] * inv_sqrt_d; }
    }

    float acc0[4] = {0}, acc1[4] = {0};
    float m_i = PKV_NEG_INF, l_i = 0.0f;

    const pkv_u64 half_dim = (pkv_u64)(head_dim >> 1);
    const pkv_u64 k_bytes = is_fp8 ? (16ULL * (pkv_u64)head_dim) : (16ULL * half_dim);
    const pkv_u64 v_bytes = k_bytes;
    const pkv_u64 stride_bytes = k_bytes + v_bytes + (is_fp8 ? 256ULL : 128ULL);
    const pkv_u64 vs_meta_off = is_fp8 ? 128ULL : 64ULL;

    for (int lb = b_start; lb < b_end; ++lb) {
        const int pb = block_table_d[lb];
        const pkv_u8 *blk_ptr = pool + ((pkv_u64)pb * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes;
        const pkv_u16 *ks_ptr = (const pkv_u16 *)(blk_ptr + k_bytes + v_bytes);
        const pkv_u16 *vs_ptr = (const pkv_u16 *)(blk_ptr + k_bytes + v_bytes + vs_meta_off);

        const int tile_len = (P - (lb << 4) < PKV_PAGE_SIZE) ? (P - (lb << 4)) : PKV_PAGE_SIZE;
        for (int j = 0; j < tile_len; ++j) {
            const int abs_t = (lb << 4) + j;
            if (!pkv_token_visible(abs_t, S, m_row, m_count, use_tree_mask, tree_mask_d)) continue;

            float ks = pkv_f16_to_f32(ks_ptr[j]);
            float vs = pkv_f16_to_f32(vs_ptr[j]);
            float dot = 0.0f;

            if (!is_fp8) {
                const pkv_u8 *k_tok = blk_ptr + (pkv_u64)j * half_dim;
                const pkv_u8 *v_tok = blk_ptr + k_bytes + (pkv_u64)j * half_dim;
                if (head_dim == 64) {
                    pkv_u8 kb = k_tok[lane];
                    float k0 = (float)((int)(kb & 0x0Fu) - 8);
                    float k1 = (float)((int)(kb >> 4) - 8);
                    dot = (q0[0] * k0 + q0[1] * k1) * ks;
                    float score = pkv_warp_sum(dot);
                    float m_new = fmaxf(m_i, score);
                    float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                    float p = expf(score - m_new);
                    pkv_u8 vb = v_tok[lane];
                    acc0[0] = acc0[0] * alpha + p * vs * (float)((int)(vb & 0x0Fu) - 8);
                    acc0[1] = acc0[1] * alpha + p * vs * (float)((int)(vb >> 4) - 8);
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                } else if (head_dim == 128) {
                    float2 kf01, kf23, vf01, vf23;
                    pkv_unpack_4int4_to_f32(((const pkv_u16 *)k_tok)[lane], kf01, kf23);
                    dot = (q0[0] * kf01.x + q0[1] * kf01.y + q0[2] * kf23.x + q0[3] * kf23.y) * ks;
                    float score = pkv_warp_sum(dot);
                    float m_new = fmaxf(m_i, score);
                    float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                    float p = expf(score - m_new);
                    pkv_unpack_4int4_to_f32(((const pkv_u16 *)v_tok)[lane], vf01, vf23);
                    float pvs = p * vs;
                    acc0[0] = acc0[0] * alpha + pvs * vf01.x;
                    acc0[1] = acc0[1] * alpha + pvs * vf01.y;
                    acc0[2] = acc0[2] * alpha + pvs * vf23.x;
                    acc0[3] = acc0[3] * alpha + pvs * vf23.y;
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                } else {
                    float2 kf01, kf23, kf45, kf67;
                    pkv_unpack_4int4_to_f32(((const pkv_u16 *)k_tok)[lane], kf01, kf23);
                    pkv_unpack_4int4_to_f32(((const pkv_u16 *)k_tok)[32 + lane], kf45, kf67);
                    dot = (q0[0] * kf01.x + q0[1] * kf01.y + q0[2] * kf23.x + q0[3] * kf23.y +
                           q1[0] * kf45.x + q1[1] * kf45.y + q1[2] * kf67.x + q1[3] * kf67.y) * ks;
                    float score = pkv_warp_sum(dot);
                    float m_new = fmaxf(m_i, score);
                    float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                    float p = expf(score - m_new);
                    float2 vf01, vf23, vf45, vf67;
                    pkv_unpack_4int4_to_f32(((const pkv_u16 *)v_tok)[lane], vf01, vf23);
                    pkv_unpack_4int4_to_f32(((const pkv_u16 *)v_tok)[32 + lane], vf45, vf67);
                    float pvs = p * vs;
                    acc0[0] = acc0[0] * alpha + pvs * vf01.x;
                    acc0[1] = acc0[1] * alpha + pvs * vf01.y;
                    acc0[2] = acc0[2] * alpha + pvs * vf23.x;
                    acc0[3] = acc0[3] * alpha + pvs * vf23.y;
                    acc1[0] = acc1[0] * alpha + pvs * vf45.x;
                    acc1[1] = acc1[1] * alpha + pvs * vf45.y;
                    acc1[2] = acc1[2] * alpha + pvs * vf67.x;
                    acc1[3] = acc1[3] * alpha + pvs * vf67.y;
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                }
            } else {
                const pkv_u8 *k_tok = blk_ptr + (pkv_u64)j * (pkv_u64)head_dim;
                const pkv_u8 *v_tok = blk_ptr + k_bytes + (pkv_u64)j * (pkv_u64)head_dim;
                if (head_dim == 64) {
                    float2 kf = pkv_e4m3x2_to_f32x2(((const pkv_u16 *)k_tok)[lane]);
                    dot = (q0[0] * kf.x + q0[1] * kf.y) * ks;
                    float score = pkv_warp_sum(dot);
                    float m_new = fmaxf(m_i, score);
                    float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                    float p = expf(score - m_new);
                    float2 vf = pkv_e4m3x2_to_f32x2(((const pkv_u16 *)v_tok)[lane]);
                    acc0[0] = acc0[0] * alpha + p * vs * vf.x;
                    acc0[1] = acc0[1] * alpha + p * vs * vf.y;
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                } else if (head_dim == 128) {
                    pkv_u32 kw = ((const pkv_u32 *)k_tok)[lane];
                    float2 kf01 = pkv_e4m3x2_to_f32x2((pkv_u16)(kw & 0xFFFFu));
                    float2 kf23 = pkv_e4m3x2_to_f32x2((pkv_u16)(kw >> 16));
                    dot = (q0[0] * kf01.x + q0[1] * kf01.y + q0[2] * kf23.x + q0[3] * kf23.y) * ks;
                    float score = pkv_warp_sum(dot);
                    float m_new = fmaxf(m_i, score);
                    float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                    float p = expf(score - m_new);
                    pkv_u32 vw = ((const pkv_u32 *)v_tok)[lane];
                    float2 vf01 = pkv_e4m3x2_to_f32x2((pkv_u16)(vw & 0xFFFFu));
                    float2 vf23 = pkv_e4m3x2_to_f32x2((pkv_u16)(vw >> 16));
                    float pvs = p * vs;
                    acc0[0] = acc0[0] * alpha + pvs * vf01.x;
                    acc0[1] = acc0[1] * alpha + pvs * vf01.y;
                    acc0[2] = acc0[2] * alpha + pvs * vf23.x;
                    acc0[3] = acc0[3] * alpha + pvs * vf23.y;
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                } else {
                    pkv_u32 kw0 = ((const pkv_u32 *)k_tok)[lane], kw1 = ((const pkv_u32 *)k_tok)[32 + lane];
                    float2 kf01 = pkv_e4m3x2_to_f32x2((pkv_u16)(kw0 & 0xFFFFu)), kf23 = pkv_e4m3x2_to_f32x2((pkv_u16)(kw0 >> 16));
                    float2 kf45 = pkv_e4m3x2_to_f32x2((pkv_u16)(kw1 & 0xFFFFu)), kf67 = pkv_e4m3x2_to_f32x2((pkv_u16)(kw1 >> 16));
                    dot = (q0[0] * kf01.x + q0[1] * kf01.y + q0[2] * kf23.x + q0[3] * kf23.y +
                           q1[0] * kf45.x + q1[1] * kf45.y + q1[2] * kf67.x + q1[3] * kf67.y) * ks;
                    float score = pkv_warp_sum(dot);
                    float m_new = fmaxf(m_i, score);
                    float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                    float p = expf(score - m_new);
                    pkv_u32 vw0 = ((const pkv_u32 *)v_tok)[lane], vw1 = ((const pkv_u32 *)v_tok)[32 + lane];
                    float2 vf01 = pkv_e4m3x2_to_f32x2((pkv_u16)(vw0 & 0xFFFFu)), vf23 = pkv_e4m3x2_to_f32x2((pkv_u16)(vw0 >> 16));
                    float2 vf45 = pkv_e4m3x2_to_f32x2((pkv_u16)(vw1 & 0xFFFFu)), vf67 = pkv_e4m3x2_to_f32x2((pkv_u16)(vw1 >> 16));
                    float pvs = p * vs;
                    acc0[0] = acc0[0] * alpha + pvs * vf01.x;
                    acc0[1] = acc0[1] * alpha + pvs * vf01.y;
                    acc0[2] = acc0[2] * alpha + pvs * vf23.x;
                    acc0[3] = acc0[3] * alpha + pvs * vf23.y;
                    acc1[0] = acc1[0] * alpha + pvs * vf45.x;
                    acc1[1] = acc1[1] * alpha + pvs * vf45.y;
                    acc1[2] = acc1[2] * alpha + pvs * vf67.x;
                    acc1[3] = acc1[3] * alpha + pvs * vf67.y;
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                }
            }
        }
    }

    float *dst = part_o + meta_idx * (pkv_u64)head_dim;
    if (head_dim == 64) {
        dst[lane * 2 + 0] = acc0[0];
        dst[lane * 2 + 1] = acc0[1];
    } else if (head_dim == 128) {
        *(float4 *)(dst + lane * 4) = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
    } else {
        *(float4 *)(dst + lane * 4) = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
        *(float4 *)(dst + 128 + lane * 4) = make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
    }
    if (lane == 0) {
        part_m[meta_idx] = m_i;
        part_l[meta_idx] = l_i;
    }
}

// -----------------------------------------------------------------------------
// 2C. Dedicated Fast Path for Paged FP8 E4M3 (head_dim == 128, sm_120)
//   - Sub-warp 8-threads-per-token (4 parallel tokens/warp)
//   - Coalesced 128-bit uint4 SMEM loads + cvt.rn.f16x2.e4m3x2
//
// Grid:  (num_splits, n_kv_heads * q_tiles_per_kv, M)
// Block: (256, 1, 1) [8 warps]
// -----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256)
paged_fp8_flash_decode(
    const float *__restrict__ q_in,
    const pkv_u8 *__restrict__ pool,
    const int *__restrict__ block_table_d,
    const int *__restrict__ seq_len_d,
    const int *__restrict__ paged_len_d,
    const pkv_u16 *__restrict__ hot_k_f16,
    const pkv_u16 *__restrict__ hot_v_f16,
    const pkv_u64 *__restrict__ tree_mask_d,
    float *__restrict__ part_o,
    float *__restrict__ part_m,
    float *__restrict__ part_l,
    int n_q_heads,
    int n_kv_heads,
    int num_splits,
    int m_count,
    int use_tree_mask,
    int use_hot_tail
) {
    const int split_id = (int)blockIdx.x;
    const int gqa_group = n_q_heads / n_kv_heads;
    const int q_tiles_per_kv = (gqa_group + 7) >> 3;
    const int kv_h = (int)blockIdx.y / q_tiles_per_kv;
    const int q_tile = (int)blockIdx.y % q_tiles_per_kv;
    const int m_row = (int)blockIdx.z;

    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int q_local = q_tile * 8 + warp_id;
    const bool active_q = (q_local < gqa_group);
    const int q_h = kv_h * gqa_group + q_local;

    const int S = *seq_len_d;
    const int P = use_hot_tail ? (*paged_len_d) : S;
    const float inv_sqrt_d = 0.08838834764831844f;
    const pkv_u64 meta_idx = ((pkv_u64)m_row * (pkv_u64)num_splits + (pkv_u64)split_id) * (pkv_u64)n_q_heads + (pkv_u64)q_h;

    if (use_hot_tail && split_id == num_splits - 1) {
        if (P >= S || S <= 0) {
            if (active_q && lane == 0) { part_m[meta_idx] = PKV_NEG_INF; part_l[meta_idx] = 0.0f; }
            return;
        }
        if (active_q) {
            float4 q4 = *(const float4 *)(q_in + ((pkv_u64)m_row * (pkv_u64)n_q_heads + (pkv_u64)q_h) * 128ULL + (pkv_u64)(lane * 4));
            float q0 = q4.x * inv_sqrt_d, q1 = q4.y * inv_sqrt_d, q2 = q4.z * inv_sqrt_d, q3 = q4.w * inv_sqrt_d;
            float m_i = PKV_NEG_INF, l_i = 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            for (int abs_t = P; abs_t < S; ++abs_t) {
                if (!pkv_token_visible(abs_t, S, m_row, m_count, use_tree_mask, tree_mask_d)) continue;
                int rslot = abs_t & (PKV_HOT_TAIL_CAP - 1);
                pkv_u64 hoff = ((pkv_u64)rslot * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * 128ULL + (pkv_u64)(lane * 4);
                uint2 kb = *(const uint2 *)(hot_k_f16 + hoff);
                float2 k01 = pkv_f16x2_to_f32x2(kb.x), k23 = pkv_f16x2_to_f32x2(kb.y);
                float score = pkv_warp_sum(q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y);
                float m_new = fmaxf(m_i, score);
                float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                float p = expf(score - m_new);
                uint2 vb = *(const uint2 *)(hot_v_f16 + hoff);
                float2 v01 = pkv_f16x2_to_f32x2(vb.x), v23 = pkv_f16x2_to_f32x2(vb.y);
                o0 = o0 * alpha + p * v01.x; o1 = o1 * alpha + p * v01.y;
                o2 = o2 * alpha + p * v23.x; o3 = o3 * alpha + p * v23.y;
                l_i = l_i * alpha + p;
                m_i = m_new;
            }
            *(float4 *)(part_o + meta_idx * 128ULL + (pkv_u64)(lane * 4)) = make_float4(o0, o1, o2, o3);
            if (lane == 0) { part_m[meta_idx] = m_i; part_l[meta_idx] = l_i; }
        }
        return;
    }

    const int paged_splits = use_hot_tail ? (num_splits - 1) : num_splits;
    const int num_blocks = (P > 0) ? ((P + PKV_PAGE_SIZE - 1) >> 4) : 0;
    const int blocks_per_split = (paged_splits > 0) ? ((num_blocks + paged_splits - 1) / paged_splits) : 0;
    const int b_start = split_id * blocks_per_split;
    const int b_end = (b_start + blocks_per_split < num_blocks) ? (b_start + blocks_per_split) : num_blocks;

    if (b_start >= b_end) {
        if (active_q && lane == 0) { part_m[meta_idx] = PKV_NEG_INF; part_l[meta_idx] = 0.0f; }
        return;
    }

    __shared__ __align__(16) float smem_q[8][128];
    __shared__ __align__(16) pkv_u8 smem_k[PKV_PAGE_SIZE * 128];
    __shared__ __align__(16) pkv_u8 smem_v[PKV_PAGE_SIZE * 128];
    __shared__ float smem_ks[PKV_PAGE_SIZE];
    __shared__ float smem_vs[PKV_PAGE_SIZE];

    {
        float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (active_q) {
            float4 q4 = *(const float4 *)(q_in + ((pkv_u64)m_row * (pkv_u64)n_q_heads + (pkv_u64)q_h) * 128ULL + (pkv_u64)(lane * 4));
            q_reg[0] = q4.x; q_reg[1] = q4.y; q_reg[2] = q4.z; q_reg[3] = q4.w;
            pkv_fwht128_warp(q_reg);
            for (int k = 0; k < 4; ++k) q_reg[k] *= inv_sqrt_d;
        }
        *(float4 *)(&smem_q[warp_id][lane * 4]) = make_float4(q_reg[0], q_reg[1], q_reg[2], q_reg[3]);
    }
    __syncthreads();

    const int sub_tok = lane >> 3; // 0..3 (4 parallel tokens/warp)
    const int sub_lane = lane & 7; // 0..7 (16 dims/thread)
    float q_sub[16], acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        q_sub[i] = smem_q[warp_id][sub_lane * 16 + i];
        acc[i] = 0.0f;
    }
    float m_i = PKV_NEG_INF, l_i = 0.0f;
    const pkv_u64 stride_bytes = 4352ULL;

    for (int lb = b_start; lb < b_end; ++lb) {
        const int pb = block_table_d[lb];
        const pkv_u8 *blk_ptr = pool + ((pkv_u64)pb * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes;
        if (tid < 128) {
            ((uint4 *)smem_k)[tid] = ((const uint4 *)blk_ptr)[tid];
            if (tid < PKV_PAGE_SIZE) smem_ks[tid] = pkv_f16_to_f32(((const pkv_u16 *)(blk_ptr + 4096ULL))[tid]);
        } else {
            int idx = tid - 128;
            ((uint4 *)smem_v)[idx] = ((const uint4 *)(blk_ptr + 2048ULL))[idx];
            if (idx < PKV_PAGE_SIZE) smem_vs[idx] = pkv_f16_to_f32(((const pkv_u16 *)(blk_ptr + 4224ULL))[idx]);
        }
        __syncthreads();

        if (active_q) {
            const int tile_len = (P - (lb << 4) < PKV_PAGE_SIZE) ? (P - (lb << 4)) : PKV_PAGE_SIZE;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const int j = (step << 2) + sub_tok;
                const int abs_t = (lb << 4) + j;
                const bool visible = (j < tile_len) &&
                    pkv_token_visible(abs_t, S, m_row, m_count, use_tree_mask, tree_mask_d);

                float dot = 0.0f;
                if (visible) {
                    uint4 k16 = *(const uint4 *)(smem_k + j * 128 + sub_lane * 16);
                    const pkv_u16 *kh = (const pkv_u16 *)(&k16);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float2 kf = pkv_e4m3x2_to_f32x2(kh[c]);
                        dot += q_sub[c * 2 + 0] * kf.x + q_sub[c * 2 + 1] * kf.y;
                    }
                }
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                float score = visible ? (dot * smem_ks[j]) : PKV_NEG_INF;

                float m_step = score;
                m_step = fmaxf(m_step, __shfl_xor_sync(0xffffffffu, m_step, 8));
                m_step = fmaxf(m_step, __shfl_xor_sync(0xffffffffu, m_step, 16));

                if (m_step > -1.0e29f) {
                    float m_new = fmaxf(m_i, m_step);
                    float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) acc[i] *= alpha;
                    l_i *= alpha;
                    m_i = m_new;

                    float p = visible ? expf(score - m_new) : 0.0f;
                    float p_sum = p;
                    p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 8);
                    p_sum += __shfl_xor_sync(0xffffffffu, p_sum, 16);
                    l_i += p_sum;

                    if (visible) {
                        float pvs = p * smem_vs[j];
                        uint4 v16 = *(const uint4 *)(smem_v + j * 128 + sub_lane * 16);
                        const pkv_u16 *vh = (const pkv_u16 *)(&v16);
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            float2 vf = pkv_e4m3x2_to_f32x2(vh[c]);
                            acc[c * 2 + 0] += pvs * vf.x;
                            acc[c * 2 + 1] += pvs * vf.y;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (active_q) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
            acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 16);
        }
        if (sub_tok == 0) {
            float *dst = part_o + meta_idx * 128ULL + (pkv_u64)(sub_lane * 16);
            #pragma unroll
            for (int i = 0; i < 16; ++i) dst[i] = acc[i];
            if (sub_lane == 0) {
                part_m[meta_idx] = m_i;
                part_l[meta_idx] = l_i;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Split-KV Online Log-Sum-Exp Reduction Kernel
// Grid:  (n_q_heads, M, 1)
// Block: (head_dim, 1, 1)  [64, 128, or 256 threads]
// -----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256)
paged_k4v4_flash_reduce(
    const float *__restrict__ part_o, // [M, num_splits, n_q_heads, head_dim]
    const float *__restrict__ part_m, // [M, num_splits, n_q_heads]
    const float *__restrict__ part_l, // [M, num_splits, n_q_heads]
    float *__restrict__ out,          // [M, n_q_heads, head_dim]
    int n_q_heads,
    int head_dim,
    int num_splits
) {
    const int q_h = (int)blockIdx.x;
    const int m_row = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    if (d >= head_dim) return;

    const pkv_u64 row_meta_base = (pkv_u64)m_row * (pkv_u64)num_splits * (pkv_u64)n_q_heads + (pkv_u64)q_h;

    float m_max = PKV_NEG_INF;
    for (int s = 0; s < num_splits; ++s) {
        pkv_u64 idx = row_meta_base + (pkv_u64)s * (pkv_u64)n_q_heads;
        if (part_l[idx] > 0.0f) {
            m_max = fmaxf(m_max, part_m[idx]);
        }
    }

    float l_sum = 0.0f;
    float acc = 0.0f;
    if (m_max > -1.0e29f) {
        for (int s = 0; s < num_splits; ++s) {
            pkv_u64 idx = row_meta_base + (pkv_u64)s * (pkv_u64)n_q_heads;
            float ls = part_l[idx];
            if (ls > 0.0f) {
                float w = expf(part_m[idx] - m_max);
                l_sum += ls * w;
                acc += part_o[idx * (pkv_u64)head_dim + (pkv_u64)d] * w;
            }
        }
    }

    out[((pkv_u64)m_row * (pkv_u64)n_q_heads + (pkv_u64)q_h) * (pkv_u64)head_dim + (pkv_u64)d] =
        (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// Device-side scalar update helper (for pure GPU stream mutation of seq_len_d).
extern "C" __global__ void __launch_bounds__(1)
paged_kv_write_i32(int *__restrict__ dst, int value) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *dst = value;
    }
}

// -----------------------------------------------------------------------------
// 4. Unrotated KvPageFormat::Fp16 Kernels (16-token pages, standard FP16 K/V)
//    Physical layout per (page_id, kv_head):
//      - k_fp16: 16 * head_dim * 2 bytes  (4096 B @ d=128)
//      - v_fp16: 16 * head_dim * 2 bytes  (4096 B @ d=128)
//    Total stride_bytes = 64 * head_dim   (8192 B @ d=128)
// -----------------------------------------------------------------------------

// Single-sequence FP16 paged KV append (F32 or F16 input).
// Grid: (ceil(num_new_tokens / 4), n_kv_heads, 1), Block: (128, 1, 1) [4 warps]
extern "C" __global__ void __launch_bounds__(128)
paged_kv_append_fp16(
    const void *__restrict__ k_new,
    const void *__restrict__ v_new,
    pkv_u8 *__restrict__ pool,
    const int *__restrict__ block_table_d,
    const int *__restrict__ start_pos_d,
    int start_pos_offset,
    int use_device_pos,
    int num_new_tokens,
    int n_kv_heads,
    int head_dim,
    int input_is_f16
) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok_idx = (int)blockIdx.x * 4 + warp_in_blk;
    const int kv_h = (int)blockIdx.y;
    if (tok_idx >= num_new_tokens || kv_h >= n_kv_heads) return;

    const int base_pos = (use_device_pos ? (*start_pos_d) : 0) + start_pos_offset;
    const int abs_pos = base_pos + tok_idx;
    const int logical_page = abs_pos >> 4;
    const int slot = abs_pos & 15;
    const int phys_page = block_table_d[logical_page];

    const pkv_u64 stride_bytes = 64ULL * (pkv_u64)head_dim;
    pkv_u16 *blk_u16 = (pkv_u16 *)(pool + ((pkv_u64)phys_page * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes);
    pkv_u16 *k_dst = blk_u16 + (pkv_u64)slot * (pkv_u64)head_dim;
    pkv_u16 *v_dst = blk_u16 + (pkv_u64)(PKV_PAGE_SIZE + slot) * (pkv_u64)head_dim;
    const pkv_u64 src_base = ((pkv_u64)tok_idx * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * (pkv_u64)head_dim;

    if (head_dim == 128) {
        const pkv_u64 off = src_base + (pkv_u64)(lane * 4);
        if (!input_is_f16) {
            float4 k4 = *(const float4 *)((const float *)k_new + off);
            float4 v4 = *(const float4 *)((const float *)v_new + off);
            ((uint2 *)k_dst)[lane] = make_uint2(pkv_f32x2_to_f16x2(k4.x, k4.y), pkv_f32x2_to_f16x2(k4.z, k4.w));
            ((uint2 *)v_dst)[lane] = make_uint2(pkv_f32x2_to_f16x2(v4.x, v4.y), pkv_f32x2_to_f16x2(v4.z, v4.w));
        } else {
            ((uint2 *)k_dst)[lane] = *(const uint2 *)((const pkv_u16 *)k_new + off);
            ((uint2 *)v_dst)[lane] = *(const uint2 *)((const pkv_u16 *)v_new + off);
        }
    } else {
        const int elems = head_dim >> 5;
        const pkv_u64 off = src_base + (pkv_u64)(lane * elems);
        for (int c = 0; c < elems; ++c) {
            if (!input_is_f16) {
                k_dst[lane * elems + c] = pkv_f32_to_f16(((const float *)k_new)[off + c]);
                v_dst[lane * elems + c] = pkv_f32_to_f16(((const float *)v_new)[off + c]);
            } else {
                k_dst[lane * elems + c] = ((const pkv_u16 *)k_new)[off + c];
                v_dst[lane * elems + c] = ((const pkv_u16 *)v_new)[off + c];
            }
        }
    }
}

// Multi-slot batched FP16 paged KV append (F32 K/V input -> paged FP16 pool).
// Works for both multi-slot decode (row_slot_idx[r] = r) and multi-slot prefill (row_slot_idx[r] = seg).
// 100% CUDA-Graph capturable via fixed-shape block_tables + positions device buffers.
// Grid: (ceil(total_rows / 4), n_kv_heads, 1), Block: (128, 1, 1) [4 warps]
extern "C" __global__ void __launch_bounds__(128)
paged_kv_append_slots_fp16(
    const float *__restrict__ k_new,
    const float *__restrict__ v_new,
    pkv_u8 *__restrict__ pool,
    const int *__restrict__ block_tables,
    const int *__restrict__ row_slot_idx,
    const int *__restrict__ positions,
    int max_blocks_per_seq,
    int total_rows,
    int n_kv_heads,
    int head_dim
) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + warp_in_blk;
    const int kv_h = (int)blockIdx.y;
    if (row >= total_rows || kv_h >= n_kv_heads) return;

    const int abs_pos = positions[row];
    const int slot_idx = row_slot_idx[row];
    const int logical_page = abs_pos >> 4;
    const int page_slot = abs_pos & 15;
    const int phys_page = block_tables[(pkv_u64)slot_idx * (pkv_u64)max_blocks_per_seq + (pkv_u64)logical_page];

    const pkv_u64 stride_bytes = 64ULL * (pkv_u64)head_dim;
    pkv_u16 *blk_u16 = (pkv_u16 *)(pool + ((pkv_u64)phys_page * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes);
    pkv_u16 *k_dst = blk_u16 + (pkv_u64)page_slot * (pkv_u64)head_dim;
    pkv_u16 *v_dst = blk_u16 + (pkv_u64)(PKV_PAGE_SIZE + page_slot) * (pkv_u64)head_dim;
    const pkv_u64 src_base = ((pkv_u64)row * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * (pkv_u64)head_dim;

    if (head_dim == 128) {
        const pkv_u64 off = src_base + (pkv_u64)(lane * 4);
        float4 k4 = *(const float4 *)(k_new + off);
        float4 v4 = *(const float4 *)(v_new + off);
        ((uint2 *)k_dst)[lane] = make_uint2(pkv_f32x2_to_f16x2(k4.x, k4.y), pkv_f32x2_to_f16x2(k4.z, k4.w));
        ((uint2 *)v_dst)[lane] = make_uint2(pkv_f32x2_to_f16x2(v4.x, v4.y), pkv_f32x2_to_f16x2(v4.z, v4.w));
    } else {
        const int elems = head_dim >> 5;
        const pkv_u64 off = src_base + (pkv_u64)(lane * elems);
        for (int c = 0; c < elems; ++c) {
            k_dst[lane * elems + c] = pkv_f32_to_f16(k_new[off + c]);
            v_dst[lane * elems + c] = pkv_f32_to_f16(v_new[off + c]);
        }
    }
}

// Single-sequence split-KV Flash-Decoding for unrotated KvPageFormat::Fp16.
// Compatible with paged_k4v4_flash_reduce.
// Grid:  (num_splits, n_q_heads, M)
// Block: (32, 1, 1) [1 warp per (split, q_head, m_row)]
extern "C" __global__ void __launch_bounds__(32)
paged_fp16_flash_decode(
    const float *__restrict__ q_in,
    const pkv_u8 *__restrict__ pool,
    const int *__restrict__ block_table_d,
    const int *__restrict__ seq_len_d,
    const pkv_u64 *__restrict__ tree_mask_d,
    float *__restrict__ part_o,
    float *__restrict__ part_m,
    float *__restrict__ part_l,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int num_splits,
    int m_count,
    int use_tree_mask
) {
    const int split_id = (int)blockIdx.x;
    const int q_h = (int)blockIdx.y;
    const int m_row = (int)blockIdx.z;
    const int lane = (int)threadIdx.x & 31;
    const int gqa_group = n_q_heads / n_kv_heads;
    const int kv_h = q_h / gqa_group;

    const int S = *seq_len_d;
    const float inv_sqrt_d = 1.0f / sqrtf((float)head_dim);
    const pkv_u64 meta_idx = ((pkv_u64)m_row * (pkv_u64)num_splits + (pkv_u64)split_id) * (pkv_u64)n_q_heads + (pkv_u64)q_h;

    const int num_blocks = (S > 0) ? ((S + PKV_PAGE_SIZE - 1) >> 4) : 0;
    const int blocks_per_split = (num_splits > 0) ? ((num_blocks + num_splits - 1) / num_splits) : 0;
    const int b_start = split_id * blocks_per_split;
    const int b_end = (b_start + blocks_per_split < num_blocks) ? (b_start + blocks_per_split) : num_blocks;

    if (b_start >= b_end) {
        if (lane == 0) {
            part_m[meta_idx] = PKV_NEG_INF;
            part_l[meta_idx] = 0.0f;
        }
        return;
    }

    const float *q_row = q_in + ((pkv_u64)m_row * (pkv_u64)n_q_heads + (pkv_u64)q_h) * (pkv_u64)head_dim;
    const pkv_u64 stride_bytes = 64ULL * (pkv_u64)head_dim;

    if (head_dim == 128) {
        float4 q4 = *(const float4 *)(q_row + lane * 4);
        const float q0 = q4.x * inv_sqrt_d;
        const float q1 = q4.y * inv_sqrt_d;
        const float q2 = q4.z * inv_sqrt_d;
        const float q3 = q4.w * inv_sqrt_d;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float m_i = PKV_NEG_INF, l_i = 0.0f;

        for (int lb = b_start; lb < b_end; ++lb) {
            const int pb = block_table_d[lb];
            const pkv_u16 *blk_u16 = (const pkv_u16 *)(pool + ((pkv_u64)pb * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes);
            const int tile_len = (S - (lb << 4) < PKV_PAGE_SIZE) ? (S - (lb << 4)) : PKV_PAGE_SIZE;
            for (int j = 0; j < tile_len; ++j) {
                const int abs_t = (lb << 4) + j;
                if (!pkv_token_visible(abs_t, S, m_row, m_count, use_tree_mask, tree_mask_d)) continue;
                const uint2 kb = ((const uint2 *)(blk_u16 + (pkv_u64)j * 128ULL))[lane];
                const float2 k01 = pkv_f16x2_to_f32x2(kb.x);
                const float2 k23 = pkv_f16x2_to_f32x2(kb.y);
                const float score = pkv_warp_sum(q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y);
                const float m_new = fmaxf(m_i, score);
                const float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                const float p = expf(score - m_new);
                const uint2 vb = ((const uint2 *)(blk_u16 + (pkv_u64)(PKV_PAGE_SIZE + j) * 128ULL))[lane];
                const float2 v01 = pkv_f16x2_to_f32x2(vb.x);
                const float2 v23 = pkv_f16x2_to_f32x2(vb.y);
                o0 = o0 * alpha + p * v01.x;
                o1 = o1 * alpha + p * v01.y;
                o2 = o2 * alpha + p * v23.x;
                o3 = o3 * alpha + p * v23.y;
                l_i = l_i * alpha + p;
                m_i = m_new;
            }
        }
        *(float4 *)(part_o + meta_idx * 128ULL + (pkv_u64)(lane * 4)) = make_float4(o0, o1, o2, o3);
        if (lane == 0) {
            part_m[meta_idx] = m_i;
            part_l[meta_idx] = l_i;
        }
    } else if (head_dim == 64) {
        const float q0 = q_row[lane * 2 + 0] * inv_sqrt_d;
        const float q1 = q_row[lane * 2 + 1] * inv_sqrt_d;
        float o0 = 0.0f, o1 = 0.0f;
        float m_i = PKV_NEG_INF, l_i = 0.0f;

        for (int lb = b_start; lb < b_end; ++lb) {
            const int pb = block_table_d[lb];
            const pkv_u16 *blk_u16 = (const pkv_u16 *)(pool + ((pkv_u64)pb * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes);
            const int tile_len = (S - (lb << 4) < PKV_PAGE_SIZE) ? (S - (lb << 4)) : PKV_PAGE_SIZE;
            for (int j = 0; j < tile_len; ++j) {
                const int abs_t = (lb << 4) + j;
                if (!pkv_token_visible(abs_t, S, m_row, m_count, use_tree_mask, tree_mask_d)) continue;
                const pkv_u32 kb = ((const pkv_u32 *)(blk_u16 + (pkv_u64)j * 64ULL))[lane];
                const float2 k01 = pkv_f16x2_to_f32x2(kb);
                const float score = pkv_warp_sum(q0 * k01.x + q1 * k01.y);
                const float m_new = fmaxf(m_i, score);
                const float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                const float p = expf(score - m_new);
                const pkv_u32 vb = ((const pkv_u32 *)(blk_u16 + (pkv_u64)(PKV_PAGE_SIZE + j) * 64ULL))[lane];
                const float2 v01 = pkv_f16x2_to_f32x2(vb);
                o0 = o0 * alpha + p * v01.x;
                o1 = o1 * alpha + p * v01.y;
                l_i = l_i * alpha + p;
                m_i = m_new;
            }
        }
        float *dst = part_o + meta_idx * 64ULL + (pkv_u64)(lane * 2);
        dst[0] = o0;
        dst[1] = o1;
        if (lane == 0) {
            part_m[meta_idx] = m_i;
            part_l[meta_idx] = l_i;
        }
    } else if (head_dim == 256) {
        float4 qa = *(const float4 *)(q_row + lane * 4);
        float4 qb = *(const float4 *)(q_row + 128 + lane * 4);
        const float q0 = qa.x * inv_sqrt_d, q1 = qa.y * inv_sqrt_d, q2 = qa.z * inv_sqrt_d, q3 = qa.w * inv_sqrt_d;
        const float q4 = qb.x * inv_sqrt_d, q5 = qb.y * inv_sqrt_d, q6 = qb.z * inv_sqrt_d, q7 = qb.w * inv_sqrt_d;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
        float m_i = PKV_NEG_INF, l_i = 0.0f;

        for (int lb = b_start; lb < b_end; ++lb) {
            const int pb = block_table_d[lb];
            const pkv_u16 *blk_u16 = (const pkv_u16 *)(pool + ((pkv_u64)pb * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes);
            const int tile_len = (S - (lb << 4) < PKV_PAGE_SIZE) ? (S - (lb << 4)) : PKV_PAGE_SIZE;
            for (int j = 0; j < tile_len; ++j) {
                const int abs_t = (lb << 4) + j;
                if (!pkv_token_visible(abs_t, S, m_row, m_count, use_tree_mask, tree_mask_d)) continue;
                const uint2 ka = ((const uint2 *)(blk_u16 + (pkv_u64)j * 256ULL))[lane];
                const uint2 kb = ((const uint2 *)(blk_u16 + (pkv_u64)j * 256ULL + 128ULL))[lane];
                const float2 k01 = pkv_f16x2_to_f32x2(ka.x), k23 = pkv_f16x2_to_f32x2(ka.y);
                const float2 k45 = pkv_f16x2_to_f32x2(kb.x), k67 = pkv_f16x2_to_f32x2(kb.y);
                const float score = pkv_warp_sum(
                    q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y +
                    q4 * k45.x + q5 * k45.y + q6 * k67.x + q7 * k67.y);
                const float m_new = fmaxf(m_i, score);
                const float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                const float p = expf(score - m_new);
                const uint2 va = ((const uint2 *)(blk_u16 + (pkv_u64)(PKV_PAGE_SIZE + j) * 256ULL))[lane];
                const uint2 vb = ((const uint2 *)(blk_u16 + (pkv_u64)(PKV_PAGE_SIZE + j) * 256ULL + 128ULL))[lane];
                const float2 v01 = pkv_f16x2_to_f32x2(va.x), v23 = pkv_f16x2_to_f32x2(va.y);
                const float2 v45 = pkv_f16x2_to_f32x2(vb.x), v67 = pkv_f16x2_to_f32x2(vb.y);
                o0 = o0 * alpha + p * v01.x; o1 = o1 * alpha + p * v01.y;
                o2 = o2 * alpha + p * v23.x; o3 = o3 * alpha + p * v23.y;
                o4 = o4 * alpha + p * v45.x; o5 = o5 * alpha + p * v45.y;
                o6 = o6 * alpha + p * v67.x; o7 = o7 * alpha + p * v67.y;
                l_i = l_i * alpha + p;
                m_i = m_new;
            }
        }
        float *dst = part_o + meta_idx * 256ULL;
        *(float4 *)(dst + lane * 4) = make_float4(o0, o1, o2, o3);
        *(float4 *)(dst + 128 + lane * 4) = make_float4(o4, o5, o6, o7);
        if (lane == 0) {
            part_m[meta_idx] = m_i;
            part_l[meta_idx] = l_i;
        }
    }
}

// Adaptive active split count for paged FP16 multi-slot decode attention.
// Enforces >= 8 pages (128 tokens) per active split so short/medium contexts avoid
// launching 16 tiny splits and reading/writing 16x split-KV partials, while keeping
// the host launch grid (`num_splits`) constant for sequence-length-independent CUDA Graphs.
__device__ __forceinline__ int pkv_fp16_active_splits(int num_blocks, int max_splits) {
    if (num_blocks <= 0 || max_splits <= 1) return (num_blocks > 0) ? 1 : 0;
    int wanted = (num_blocks + 7) >> 3;
    return (wanted < max_splits) ? wanted : max_splits;
}

// Multi-slot split-KV paged decode attention for unrotated KvPageFormat::Fp16.
// Reads per-row seq_len = positions[row] + 1 and per-row block_tables[row * max_blocks_per_seq + lb]
// from fixed-shape device buffers (100% CUDA-Graph capturable with constant num_splits!).
// Paired with paged_k4v4_flash_reduce or slot_paged_combine_o_prep.
//
// Grid:  (num_splits, n_kv_heads * ceil(gqa_group / 8), n_rows)
// Block: (256, 1, 1) [8 warps cooperatively stage 16-token FP16 K/V pages into SMEM]
extern "C" __global__ void __launch_bounds__(256)
paged_attention_decode_slots_fp16(
    const float *__restrict__ q_in,          // [n_rows, n_q_heads, head_dim]
    const pkv_u8 *__restrict__ pool,         // [max_pages, n_kv_heads, 64 * head_dim]
    const int *__restrict__ block_tables,    // [n_rows, max_blocks_per_seq]
    const int *__restrict__ positions,       // [n_rows] (seq_len = positions[row] + 1)
    float *__restrict__ part_o,              // [n_rows, num_splits, n_q_heads, head_dim]
    float *__restrict__ part_m,              // [n_rows, num_splits, n_q_heads]
    float *__restrict__ part_l,              // [n_rows, num_splits, n_q_heads]
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int max_blocks_per_seq,
    int num_splits
) {
    const int split_id = (int)blockIdx.x;
    const int gqa_group = n_q_heads / n_kv_heads;
    const int q_tiles_per_kv = (gqa_group + 7) >> 3;
    const int kv_h = (int)blockIdx.y / q_tiles_per_kv;
    const int q_tile = (int)blockIdx.y % q_tiles_per_kv;
    const int row = (int)blockIdx.z;

    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int q_local = q_tile * 8 + warp_id;
    const bool active_q = (q_local < gqa_group);
    const int q_h = kv_h * gqa_group + q_local;

    const int S = positions[row] + 1;
    const pkv_u64 meta_idx = ((pkv_u64)row * (pkv_u64)num_splits + (pkv_u64)split_id) * (pkv_u64)n_q_heads + (pkv_u64)q_h;

    const int num_blocks = (S > 0) ? ((S + PKV_PAGE_SIZE - 1) >> 4) : 0;
    const int active_splits = pkv_fp16_active_splits(num_blocks, num_splits);
    const int blocks_per_split = (active_splits > 0) ? ((num_blocks + active_splits - 1) / active_splits) : 0;
    const int b_start = split_id * blocks_per_split;
    const int b_end = (b_start + blocks_per_split < num_blocks) ? (b_start + blocks_per_split) : num_blocks;

    if (split_id >= active_splits || b_start >= b_end) {
        if (active_q && lane == 0) {
            part_m[meta_idx] = PKV_NEG_INF;
            part_l[meta_idx] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) pkv_u16 smem_k[PKV_PAGE_SIZE * 256];
    __shared__ __align__(16) pkv_u16 smem_v[PKV_PAGE_SIZE * 256];

    const int *bt_row = block_tables + (pkv_u64)row * (pkv_u64)max_blocks_per_seq;
    const pkv_u64 stride_bytes = 64ULL * (pkv_u64)head_dim;
    const float inv_sqrt_d = 1.0f / sqrtf((float)head_dim);

    if (head_dim == 128) {
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (active_q) {
            const float *q_row = q_in + ((pkv_u64)row * (pkv_u64)n_q_heads + (pkv_u64)q_h) * 128ULL;
            float4 q4 = *(const float4 *)(q_row + lane * 4);
            q0 = q4.x * inv_sqrt_d;
            q1 = q4.y * inv_sqrt_d;
            q2 = q4.z * inv_sqrt_d;
            q3 = q4.w * inv_sqrt_d;
        }
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float m_i = PKV_NEG_INF, l_i = 0.0f;

        // Stage up to 2 pages (32 tokens) per barrier into the 16 KiB SMEM slabs.
        for (int lb0 = b_start; lb0 < b_end; lb0 += 2) {
            const int nb = (lb0 + 1 < b_end) ? 2 : 1;
            const int pb0 = bt_row[lb0];
            const pkv_u8 *blk0 = pool + ((pkv_u64)pb0 * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes;
            // 256 threads * 16B = 4096B = full 16x128 FP16 K slab and V slab!
            ((uint4 *)smem_k)[tid] = ((const uint4 *)blk0)[tid];
            ((uint4 *)smem_v)[tid] = ((const uint4 *)(blk0 + 4096ULL))[tid];
            if (nb == 2) {
                const int pb1 = bt_row[lb0 + 1];
                const pkv_u8 *blk1 = pool + ((pkv_u64)pb1 * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes;
                ((uint4 *)smem_k)[tid + 256] = ((const uint4 *)blk1)[tid];
                ((uint4 *)smem_v)[tid + 256] = ((const uint4 *)(blk1 + 4096ULL))[tid];
            }
            __syncthreads();

            if (active_q) {
                for (int p_idx = 0; p_idx < nb; ++p_idx) {
                    const int lb = lb0 + p_idx;
                    const pkv_u16 *page_k = smem_k + p_idx * (PKV_PAGE_SIZE * 128);
                    const pkv_u16 *page_v = smem_v + p_idx * (PKV_PAGE_SIZE * 128);
                    const int tile_len = (S - (lb << 4) < PKV_PAGE_SIZE) ? (S - (lb << 4)) : PKV_PAGE_SIZE;
                    int j = 0;
                    for (; j + 4 <= tile_len; j += 4) {
                        const uint2 k0 = ((const uint2 *)(page_k + (j + 0) * 128))[lane];
                        const uint2 k1 = ((const uint2 *)(page_k + (j + 1) * 128))[lane];
                        const uint2 k2 = ((const uint2 *)(page_k + (j + 2) * 128))[lane];
                        const uint2 k3 = ((const uint2 *)(page_k + (j + 3) * 128))[lane];
                        const float2 k0_01 = pkv_f16x2_to_f32x2(k0.x), k0_23 = pkv_f16x2_to_f32x2(k0.y);
                        const float2 k1_01 = pkv_f16x2_to_f32x2(k1.x), k1_23 = pkv_f16x2_to_f32x2(k1.y);
                        const float2 k2_01 = pkv_f16x2_to_f32x2(k2.x), k2_23 = pkv_f16x2_to_f32x2(k2.y);
                        const float2 k3_01 = pkv_f16x2_to_f32x2(k3.x), k3_23 = pkv_f16x2_to_f32x2(k3.y);
                        const float s0 = pkv_warp_sum(q0 * k0_01.x + q1 * k0_01.y + q2 * k0_23.x + q3 * k0_23.y);
                        const float s1 = pkv_warp_sum(q0 * k1_01.x + q1 * k1_01.y + q2 * k1_23.x + q3 * k1_23.y);
                        const float s2 = pkv_warp_sum(q0 * k2_01.x + q1 * k2_01.y + q2 * k2_23.x + q3 * k2_23.y);
                        const float s3 = pkv_warp_sum(q0 * k3_01.x + q1 * k3_01.y + q2 * k3_23.x + q3 * k3_23.y);

                        const float m_step = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
                        const float m_new = fmaxf(m_i, m_step);
                        const float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                        const float p0 = expf(s0 - m_new);
                        const float p1 = expf(s1 - m_new);
                        const float p2 = expf(s2 - m_new);
                        const float p3 = expf(s3 - m_new);

                        const uint2 v0 = ((const uint2 *)(page_v + (j + 0) * 128))[lane];
                        const uint2 v1 = ((const uint2 *)(page_v + (j + 1) * 128))[lane];
                        const uint2 v2 = ((const uint2 *)(page_v + (j + 2) * 128))[lane];
                        const uint2 v3 = ((const uint2 *)(page_v + (j + 3) * 128))[lane];
                        const float2 v0_01 = pkv_f16x2_to_f32x2(v0.x), v0_23 = pkv_f16x2_to_f32x2(v0.y);
                        const float2 v1_01 = pkv_f16x2_to_f32x2(v1.x), v1_23 = pkv_f16x2_to_f32x2(v1.y);
                        const float2 v2_01 = pkv_f16x2_to_f32x2(v2.x), v2_23 = pkv_f16x2_to_f32x2(v2.y);
                        const float2 v3_01 = pkv_f16x2_to_f32x2(v3.x), v3_23 = pkv_f16x2_to_f32x2(v3.y);

                        o0 = o0 * alpha + p0 * v0_01.x + p1 * v1_01.x + p2 * v2_01.x + p3 * v3_01.x;
                        o1 = o1 * alpha + p0 * v0_01.y + p1 * v1_01.y + p2 * v2_01.y + p3 * v3_01.y;
                        o2 = o2 * alpha + p0 * v0_23.x + p1 * v1_23.x + p2 * v2_23.x + p3 * v3_23.x;
                        o3 = o3 * alpha + p0 * v0_23.y + p1 * v1_23.y + p2 * v2_23.y + p3 * v3_23.y;
                        l_i = l_i * alpha + (p0 + p1 + p2 + p3);
                        m_i = m_new;
                    }
                    for (; j < tile_len; ++j) {
                        const uint2 kb = ((const uint2 *)(page_k + j * 128))[lane];
                        const float2 k01 = pkv_f16x2_to_f32x2(kb.x);
                        const float2 k23 = pkv_f16x2_to_f32x2(kb.y);
                        const float score = pkv_warp_sum(q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y);
                        const float m_new = fmaxf(m_i, score);
                        const float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                        const float p = expf(score - m_new);
                        const uint2 vb = ((const uint2 *)(page_v + j * 128))[lane];
                        const float2 v01 = pkv_f16x2_to_f32x2(vb.x);
                        const float2 v23 = pkv_f16x2_to_f32x2(vb.y);
                        o0 = o0 * alpha + p * v01.x;
                        o1 = o1 * alpha + p * v01.y;
                        o2 = o2 * alpha + p * v23.x;
                        o3 = o3 * alpha + p * v23.y;
                        l_i = l_i * alpha + p;
                        m_i = m_new;
                    }
                }
            }
            __syncthreads();
        }
        if (active_q) {
            *(float4 *)(part_o + meta_idx * 128ULL + (pkv_u64)(lane * 4)) = make_float4(o0, o1, o2, o3);
            if (lane == 0) {
                part_m[meta_idx] = m_i;
                part_l[meta_idx] = l_i;
            }
        }
    } else if (head_dim == 64) {
        float q0 = 0.0f, q1 = 0.0f;
        if (active_q) {
            const float *q_row = q_in + ((pkv_u64)row * (pkv_u64)n_q_heads + (pkv_u64)q_h) * 64ULL;
            q0 = q_row[lane * 2 + 0] * inv_sqrt_d;
            q1 = q_row[lane * 2 + 1] * inv_sqrt_d;
        }
        float o0 = 0.0f, o1 = 0.0f;
        float m_i = PKV_NEG_INF, l_i = 0.0f;

        for (int lb = b_start; lb < b_end; ++lb) {
            const int pb = bt_row[lb];
            const pkv_u8 *blk_ptr = pool + ((pkv_u64)pb * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes;
            if (tid < 128) {
                ((uint4 *)smem_k)[tid] = ((const uint4 *)blk_ptr)[tid];
            } else {
                const int v = tid - 128;
                ((uint4 *)smem_v)[v] = ((const uint4 *)(blk_ptr + 2048ULL))[v];
            }
            __syncthreads();

            if (active_q) {
                const int tile_len = (S - (lb << 4) < PKV_PAGE_SIZE) ? (S - (lb << 4)) : PKV_PAGE_SIZE;
                for (int j = 0; j < tile_len; ++j) {
                    const pkv_u32 kb = ((const pkv_u32 *)(smem_k + j * 64))[lane];
                    const float2 k01 = pkv_f16x2_to_f32x2(kb);
                    const float score = pkv_warp_sum(q0 * k01.x + q1 * k01.y);
                    const float m_new = fmaxf(m_i, score);
                    const float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                    const float p = expf(score - m_new);
                    const pkv_u32 vb = ((const pkv_u32 *)(smem_v + j * 64))[lane];
                    const float2 v01 = pkv_f16x2_to_f32x2(vb);
                    o0 = o0 * alpha + p * v01.x;
                    o1 = o1 * alpha + p * v01.y;
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                }
            }
            __syncthreads();
        }
        if (active_q) {
            float *dst = part_o + meta_idx * 64ULL + (pkv_u64)(lane * 2);
            dst[0] = o0;
            dst[1] = o1;
            if (lane == 0) {
                part_m[meta_idx] = m_i;
                part_l[meta_idx] = l_i;
            }
        }
    } else if (head_dim == 256) {
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        float q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;
        if (active_q) {
            const float *q_row = q_in + ((pkv_u64)row * (pkv_u64)n_q_heads + (pkv_u64)q_h) * 256ULL;
            float4 qa = *(const float4 *)(q_row + lane * 4);
            float4 qb = *(const float4 *)(q_row + 128 + lane * 4);
            q0 = qa.x * inv_sqrt_d; q1 = qa.y * inv_sqrt_d; q2 = qa.z * inv_sqrt_d; q3 = qa.w * inv_sqrt_d;
            q4 = qb.x * inv_sqrt_d; q5 = qb.y * inv_sqrt_d; q6 = qb.z * inv_sqrt_d; q7 = qb.w * inv_sqrt_d;
        }
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
        float m_i = PKV_NEG_INF, l_i = 0.0f;

        for (int lb = b_start; lb < b_end; ++lb) {
            const int pb = bt_row[lb];
            const pkv_u8 *blk_ptr = pool + ((pkv_u64)pb * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes;
            ((uint4 *)smem_k)[tid] = ((const uint4 *)blk_ptr)[tid];
            ((uint4 *)smem_k)[tid + 256] = ((const uint4 *)blk_ptr)[tid + 256];
            ((uint4 *)smem_v)[tid] = ((const uint4 *)(blk_ptr + 8192ULL))[tid];
            ((uint4 *)smem_v)[tid + 256] = ((const uint4 *)(blk_ptr + 8192ULL))[tid + 256];
            __syncthreads();

            if (active_q) {
                const int tile_len = (S - (lb << 4) < PKV_PAGE_SIZE) ? (S - (lb << 4)) : PKV_PAGE_SIZE;
                for (int j = 0; j < tile_len; ++j) {
                    const uint2 ka = ((const uint2 *)(smem_k + j * 256))[lane];
                    const uint2 kb = ((const uint2 *)(smem_k + j * 256 + 128))[lane];
                    const float2 k01 = pkv_f16x2_to_f32x2(ka.x), k23 = pkv_f16x2_to_f32x2(ka.y);
                    const float2 k45 = pkv_f16x2_to_f32x2(kb.x), k67 = pkv_f16x2_to_f32x2(kb.y);
                    const float score = pkv_warp_sum(
                        q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y +
                        q4 * k45.x + q5 * k45.y + q6 * k67.x + q7 * k67.y);
                    const float m_new = fmaxf(m_i, score);
                    const float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                    const float p = expf(score - m_new);
                    const uint2 va = ((const uint2 *)(smem_v + j * 256))[lane];
                    const uint2 vb = ((const uint2 *)(smem_v + j * 256 + 128))[lane];
                    const float2 v01 = pkv_f16x2_to_f32x2(va.x), v23 = pkv_f16x2_to_f32x2(va.y);
                    const float2 v45 = pkv_f16x2_to_f32x2(vb.x), v67 = pkv_f16x2_to_f32x2(vb.y);
                    o0 = o0 * alpha + p * v01.x; o1 = o1 * alpha + p * v01.y;
                    o2 = o2 * alpha + p * v23.x; o3 = o3 * alpha + p * v23.y;
                    o4 = o4 * alpha + p * v45.x; o5 = o5 * alpha + p * v45.y;
                    o6 = o6 * alpha + p * v67.x; o7 = o7 * alpha + p * v67.y;
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                }
            }
            __syncthreads();
        }
        if (active_q) {
            float *dst = part_o + meta_idx * 256ULL;
            *(float4 *)(dst + lane * 4) = make_float4(o0, o1, o2, o3);
            *(float4 *)(dst + 128 + lane * 4) = make_float4(o4, o5, o6, o7);
            if (lane == 0) {
                part_m[meta_idx] = m_i;
                part_l[meta_idx] = l_i;
            }
        }
    }
}

// Multi-slot (and single-slot) causal prefill attention for unrotated KvPageFormat::Fp16.
// segments[s*4 + 0] = first_row, segments[s*4 + 1] = seg_tokens, segments[s*4 + 2] = start_count (start_pos + 1).
//
// Grid:  (n_q_heads, max_q_tiles_8, num_segments)
// Block: (256, 1, 1) [8 warps = 8 query tokens per CTA; cooperatively stage each 16-token K/V page]
extern "C" __global__ void __launch_bounds__(256, 4)
paged_attention_prefill_slots_fp16(
    const float *__restrict__ q_in,          // [total_rows, n_q_heads, head_dim]
    const pkv_u8 *__restrict__ pool,         // [max_pages, n_kv_heads, 64 * head_dim]
    const int *__restrict__ block_tables,    // [num_segments, max_blocks_per_seq]
    const int *__restrict__ segments,        // [num_segments * 4]
    float *__restrict__ out,                 // [total_rows, n_q_heads, head_dim]
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int max_blocks_per_seq
) {
    const int q_h = (int)blockIdx.x;
    const int q_tile = (int)blockIdx.y;
    const int seg = (int)blockIdx.z;

    const int first_row = segments[seg * 4 + 0];
    const int seg_tokens = segments[seg * 4 + 1];
    const int start_pos = segments[seg * 4 + 2] - 1;

    const int tile_base = q_tile * 8;
    if (tile_base >= seg_tokens) return;

    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int q_local = tile_base + warp_id;
    const bool active_q = (q_local < seg_tokens);
    const int abs_q_pos = start_pos + q_local;
    const int tile_max_q = (tile_base + 7 < seg_tokens - 1) ? (tile_base + 7) : (seg_tokens - 1);
    const int max_key_len = start_pos + tile_max_q + 1;
    const int num_blocks = (max_key_len + PKV_PAGE_SIZE - 1) >> 4;

    const int gqa_group = n_q_heads / n_kv_heads;
    const int kv_h = q_h / gqa_group;
    const int *bt_seg = block_tables + (pkv_u64)seg * (pkv_u64)max_blocks_per_seq;
    const pkv_u64 stride_bytes = 64ULL * (pkv_u64)head_dim;
    const float inv_sqrt_d = 1.0f / sqrtf((float)head_dim);

    __shared__ __align__(16) pkv_u16 smem_k[PKV_PAGE_SIZE * 256];
    __shared__ __align__(16) pkv_u16 smem_v[PKV_PAGE_SIZE * 256];

    if (head_dim == 128) {
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (active_q) {
            const pkv_u64 q_off = ((pkv_u64)(first_row + q_local) * (pkv_u64)n_q_heads + (pkv_u64)q_h) * 128ULL + (pkv_u64)(lane * 4);
            float4 q4 = *(const float4 *)(q_in + q_off);
            q0 = q4.x * inv_sqrt_d;
            q1 = q4.y * inv_sqrt_d;
            q2 = q4.z * inv_sqrt_d;
            q3 = q4.w * inv_sqrt_d;
        }
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float m_i = PKV_NEG_INF, l_i = 0.0f;

        for (int lb = 0; lb < num_blocks; ++lb) {
            const int pb = bt_seg[lb];
            const pkv_u8 *blk_ptr = pool + ((pkv_u64)pb * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes;
            ((uint4 *)smem_k)[tid] = ((const uint4 *)blk_ptr)[tid];
            ((uint4 *)smem_v)[tid] = ((const uint4 *)(blk_ptr + 4096ULL))[tid];
            __syncthreads();

            if (active_q) {
                const int blk_start = lb << 4;
                const int avail = abs_q_pos - blk_start + 1;
                const int tile_len = (avail < PKV_PAGE_SIZE) ? avail : PKV_PAGE_SIZE;
                for (int j = 0; j < tile_len; ++j) {
                    const uint2 kb = ((const uint2 *)(smem_k + j * 128))[lane];
                    const float2 k01 = pkv_f16x2_to_f32x2(kb.x);
                    const float2 k23 = pkv_f16x2_to_f32x2(kb.y);
                    const float score = pkv_warp_sum(q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y);
                    const float m_new = fmaxf(m_i, score);
                    const float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                    const float p = expf(score - m_new);
                    const uint2 vb = ((const uint2 *)(smem_v + j * 128))[lane];
                    const float2 v01 = pkv_f16x2_to_f32x2(vb.x);
                    const float2 v23 = pkv_f16x2_to_f32x2(vb.y);
                    o0 = o0 * alpha + p * v01.x;
                    o1 = o1 * alpha + p * v01.y;
                    o2 = o2 * alpha + p * v23.x;
                    o3 = o3 * alpha + p * v23.y;
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                }
            }
            __syncthreads();
        }
        if (active_q) {
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            const pkv_u64 o_off = ((pkv_u64)(first_row + q_local) * (pkv_u64)n_q_heads + (pkv_u64)q_h) * 128ULL + (pkv_u64)(lane * 4);
            *(float4 *)(out + o_off) = make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
        }
    } else if (head_dim == 64) {
        float q0 = 0.0f, q1 = 0.0f;
        if (active_q) {
            const pkv_u64 q_off = ((pkv_u64)(first_row + q_local) * (pkv_u64)n_q_heads + (pkv_u64)q_h) * 64ULL + (pkv_u64)(lane * 2);
            q0 = q_in[q_off + 0] * inv_sqrt_d;
            q1 = q_in[q_off + 1] * inv_sqrt_d;
        }
        float o0 = 0.0f, o1 = 0.0f;
        float m_i = PKV_NEG_INF, l_i = 0.0f;

        for (int lb = 0; lb < num_blocks; ++lb) {
            const int pb = bt_seg[lb];
            const pkv_u8 *blk_ptr = pool + ((pkv_u64)pb * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes;
            if (tid < 128) {
                ((uint4 *)smem_k)[tid] = ((const uint4 *)blk_ptr)[tid];
            } else {
                const int v = tid - 128;
                ((uint4 *)smem_v)[v] = ((const uint4 *)(blk_ptr + 2048ULL))[v];
            }
            __syncthreads();

            if (active_q) {
                const int blk_start = lb << 4;
                const int avail = abs_q_pos - blk_start + 1;
                const int tile_len = (avail < PKV_PAGE_SIZE) ? avail : PKV_PAGE_SIZE;
                for (int j = 0; j < tile_len; ++j) {
                    const pkv_u32 kb = ((const pkv_u32 *)(smem_k + j * 64))[lane];
                    const float2 k01 = pkv_f16x2_to_f32x2(kb);
                    const float score = pkv_warp_sum(q0 * k01.x + q1 * k01.y);
                    const float m_new = fmaxf(m_i, score);
                    const float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                    const float p = expf(score - m_new);
                    const pkv_u32 vb = ((const pkv_u32 *)(smem_v + j * 64))[lane];
                    const float2 v01 = pkv_f16x2_to_f32x2(vb);
                    o0 = o0 * alpha + p * v01.x;
                    o1 = o1 * alpha + p * v01.y;
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                }
            }
            __syncthreads();
        }
        if (active_q) {
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            const pkv_u64 o_off = ((pkv_u64)(first_row + q_local) * (pkv_u64)n_q_heads + (pkv_u64)q_h) * 64ULL + (pkv_u64)(lane * 2);
            out[o_off + 0] = o0 * inv_l;
            out[o_off + 1] = o1 * inv_l;
        }
    } else if (head_dim == 256) {
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        float q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;
        if (active_q) {
            const pkv_u64 q_base = ((pkv_u64)(first_row + q_local) * (pkv_u64)n_q_heads + (pkv_u64)q_h) * 256ULL;
            float4 qa = *(const float4 *)(q_in + q_base + (pkv_u64)(lane * 4));
            float4 qb = *(const float4 *)(q_in + q_base + 128ULL + (pkv_u64)(lane * 4));
            q0 = qa.x * inv_sqrt_d; q1 = qa.y * inv_sqrt_d; q2 = qa.z * inv_sqrt_d; q3 = qa.w * inv_sqrt_d;
            q4 = qb.x * inv_sqrt_d; q5 = qb.y * inv_sqrt_d; q6 = qb.z * inv_sqrt_d; q7 = qb.w * inv_sqrt_d;
        }
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
        float m_i = PKV_NEG_INF, l_i = 0.0f;

        for (int lb = 0; lb < num_blocks; ++lb) {
            const int pb = bt_seg[lb];
            const pkv_u8 *blk_ptr = pool + ((pkv_u64)pb * (pkv_u64)n_kv_heads + (pkv_u64)kv_h) * stride_bytes;
            ((uint4 *)smem_k)[tid] = ((const uint4 *)blk_ptr)[tid];
            ((uint4 *)smem_k)[tid + 256] = ((const uint4 *)blk_ptr)[tid + 256];
            ((uint4 *)smem_v)[tid] = ((const uint4 *)(blk_ptr + 8192ULL))[tid];
            ((uint4 *)smem_v)[tid + 256] = ((const uint4 *)(blk_ptr + 8192ULL))[tid + 256];
            __syncthreads();

            if (active_q) {
                const int blk_start = lb << 4;
                const int avail = abs_q_pos - blk_start + 1;
                const int tile_len = (avail < PKV_PAGE_SIZE) ? avail : PKV_PAGE_SIZE;
                for (int j = 0; j < tile_len; ++j) {
                    const uint2 ka = ((const uint2 *)(smem_k + j * 256))[lane];
                    const uint2 kb = ((const uint2 *)(smem_k + j * 256 + 128))[lane];
                    const float2 k01 = pkv_f16x2_to_f32x2(ka.x), k23 = pkv_f16x2_to_f32x2(ka.y);
                    const float2 k45 = pkv_f16x2_to_f32x2(kb.x), k67 = pkv_f16x2_to_f32x2(kb.y);
                    const float score = pkv_warp_sum(
                        q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y +
                        q4 * k45.x + q5 * k45.y + q6 * k67.x + q7 * k67.y);
                    const float m_new = fmaxf(m_i, score);
                    const float alpha = (m_i > -1.0e29f) ? expf(m_i - m_new) : 0.0f;
                    const float p = expf(score - m_new);
                    const uint2 va = ((const uint2 *)(smem_v + j * 256))[lane];
                    const uint2 vb = ((const uint2 *)(smem_v + j * 256 + 128))[lane];
                    const float2 v01 = pkv_f16x2_to_f32x2(va.x), v23 = pkv_f16x2_to_f32x2(va.y);
                    const float2 v45 = pkv_f16x2_to_f32x2(vb.x), v67 = pkv_f16x2_to_f32x2(vb.y);
                    o0 = o0 * alpha + p * v01.x; o1 = o1 * alpha + p * v01.y;
                    o2 = o2 * alpha + p * v23.x; o3 = o3 * alpha + p * v23.y;
                    o4 = o4 * alpha + p * v45.x; o5 = o5 * alpha + p * v45.y;
                    o6 = o6 * alpha + p * v67.x; o7 = o7 * alpha + p * v67.y;
                    l_i = l_i * alpha + p;
                    m_i = m_new;
                }
            }
            __syncthreads();
        }
        if (active_q) {
            const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            const pkv_u64 o_base = ((pkv_u64)(first_row + q_local) * (pkv_u64)n_q_heads + (pkv_u64)q_h) * 256ULL;
            *(float4 *)(out + o_base + (pkv_u64)(lane * 4)) = make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
            *(float4 *)(out + o_base + 128ULL + (pkv_u64)(lane * 4)) = make_float4(o4 * inv_l, o5 * inv_l, o6 * inv_l, o7 * inv_l);
        }
    }
}
