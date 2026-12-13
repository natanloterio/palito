// Blackwell sm_120a CUDA kernels for NvFp4Blk16, Block-TEAL, Grouped MoE,
// RouterFp16 Top-8, and LmHeadTwoStage (coarse NVFP4 scan + exact Top-256 FP16 re-score).
// Standalone NVRTC translation unit (zero host header dependencies).

typedef unsigned char nv_u8;
typedef unsigned short nv_u16;
typedef unsigned int nv_u32;
typedef unsigned long long nv_u64;

// ============================================================================
// 0. Exact Low-Level Primitives (sm_120a Hardware PTX + Portable Fallbacks)
// ============================================================================

__device__ __forceinline__ float ue4m3_to_float(nv_u8 s) {
    nv_u32 b = (nv_u32)(s & 0x7Fu);
    if (b > 0x7Eu) b = 0x7Eu;
    if (b < 8u) return (float)b * 0.001953125f; // m * 2^-9
    return __uint_as_float((b << 20) + 0x3C000000u); // (e + 120) << 23 | (m << 20)
}

__device__ __forceinline__ nv_u8 float_to_ue4m3(float s) {
    if (!(s > 0.0f)) return 0u;
    if (s >= 448.0f) return 0x7Eu;
#if __CUDA_ARCH__ >= 890
    nv_u16 out16;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out16) : "f"(s), "f"(0.0f));
    nv_u8 b = (nv_u8)(out16 & 0x7Fu);
    return (b > 0x7Eu) ? 0x7Eu : b;
#else
    if (s <= (1.0f / 1024.0f)) return 0u;
    if (s < (1.0f / 64.0f)) {
        int m = __float2int_rn(s * 512.0f);
        return (nv_u8)(m > 8 ? 8 : (m < 0 ? 0 : m));
    }
    nv_u32 bits = __float_as_uint(s);
    int e_biased = (int)((bits >> 23) & 0xFFu) - 120;
    if (e_biased < 1) e_biased = 1;
    nv_u32 f_mant = bits & 0x7FFFFFu;
    nv_u32 mant = (f_mant >> 20) & 7u;
    nv_u32 rem = f_mant & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant & 1u))) {
        mant += 1u;
        if (mant == 8u) {
            mant = 0u;
            e_biased += 1;
        }
    }
    if (e_biased > 15 || (e_biased == 15 && mant > 6u)) return 0x7Eu;
    return (nv_u8)((e_biased << 3) | mant);
#endif
}

__device__ __forceinline__ nv_u32 cvt_e2m1x2_to_f16x2(nv_u32 pair_byte) {
#if __CUDA_ARCH__ >= 1200
    nv_u32 out;
    asm("{\n"
        ".reg .b8 b;\n"
        "cvt.u8.u32 b, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b;\n"
        "}\n"
        : "=r"(out)
        : "r"(pair_byte));
    return out;
#else
    const nv_u32 lut[8] = {
        0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u
    };
    nv_u32 lo_nib = pair_byte & 0xFu;
    nv_u32 hi_nib = (pair_byte >> 4) & 0xFu;
    nv_u32 lo_f16 = lut[lo_nib & 7u] | ((lo_nib & 8u) << 12);
    nv_u32 hi_f16 = lut[hi_nib & 7u] | ((hi_nib & 8u) << 12);
    return lo_f16 | (hi_f16 << 16);
#endif
}

__device__ __forceinline__ nv_u8 encode_e2m1_scalar(float x) {
    nv_u8 sign = (__float_as_uint(x) & 0x80000000u) ? 0x8u : 0x0u;
    float ax = fabsf(x);
    nv_u8 mag;
    if (ax <= 0.25f) mag = 0u;
    else if (ax < 0.75f) mag = 1u;
    else if (ax <= 1.25f) mag = 2u;
    else if (ax < 1.75f) mag = 3u;
    else if (ax <= 2.5f) mag = 4u;
    else if (ax < 3.5f) mag = 5u;
    else if (ax <= 5.0f) mag = 6u;
    else mag = 7u;
    return (mag == 0u) ? 0u : (sign | mag);
}

__device__ __forceinline__ nv_u32 cvt_f32x2_to_e2m1x2(float lo, float hi) {
#if __CUDA_ARCH__ >= 1200
    nv_u32 out;
    asm("{\n"
        ".reg .b8 b;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\n"
        "cvt.u32.u8 %0, b;\n"
        "}\n"
        : "=r"(out)
        : "f"(lo), "f"(hi));
    return out;
#else
    nv_u32 n0 = (nv_u32)encode_e2m1_scalar(lo);
    nv_u32 n1 = (nv_u32)encode_e2m1_scalar(hi);
    return (n0 & 0xFu) | ((n1 & 0xFu) << 4);
#endif
}

__device__ __forceinline__ float f16_bits_to_f32(nv_u16 h) {
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h));
    return v;
}

__device__ __forceinline__ float2 unpack_f16x2(nv_u32 packed) {
    float lo, hi;
    asm("{.reg .f16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h;}"
        : "=f"(lo), "=f"(hi)
        : "r"(packed));
    return make_float2(lo, hi);
}

__device__ __forceinline__ nv_u32 pack_f16x2(float lo, float hi) {
#if __CUDA_ARCH__ >= 800
    nv_u32 pair;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(hi), "f"(lo));
    return pair;
#else
    nv_u16 l, h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(l) : "f"(lo));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(hi));
    return (nv_u32)l | ((nv_u32)h << 16);
#endif
}

__device__ __forceinline__ nv_u32 mul_f16x2(nv_u32 a, nv_u32 b) {
    nv_u32 out;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ nv_u32 fma_f16x2(nv_u32 a, nv_u32 b, nv_u32 c) {
    nv_u32 out;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

// Native NVFP4 block scales are validated <= 0x7E (positive finite E4M3FN), so
// cvt.rn.f16x2.e4m3x2 decodes two UE4M3 scales in one instruction on sm_89+.
__device__ __forceinline__ nv_u32 ue4m3x2_to_f16x2(nv_u16 s2) {
#if __CUDA_ARCH__ >= 890
    nv_u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(s2));
    return h2;
#else
    return pack_f16x2(ue4m3_to_float((nv_u8)s2), ue4m3_to_float((nv_u8)(s2 >> 8)));
#endif
}

__device__ __forceinline__ float2 ue4m3x2_to_float2(nv_u16 s2) {
    return unpack_f16x2(ue4m3x2_to_f16x2(s2));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// ============================================================================
// 1A. Dense NVFP4 Warp-GEMV (M = 1..4) with sm_120a cvt.rn.f16x2.e2m1x2
//     __launch_bounds__(256, 4): 8 warps/block, 1 warp/row, zero register spills.
// ============================================================================

template <int M_BATCH>
__device__ __forceinline__ void nvfp4_gemv_dense_impl(
    const nv_u8* __restrict__ w_q,
    const nv_u8* __restrict__ w_sf,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    float global_scale)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= rows) return;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const nv_u8* row_q = w_q + (nv_u64)row * (cols >> 1);
    const nv_u8* row_sf = w_sf + (nv_u64)row * (cols >> 4);
    const int num_vec32 = cols >> 5;
    const uint4* row_q4 = reinterpret_cast<const uint4*>(row_q);

    for (int v = lane; v < num_vec32; v += 32) {
        uint4 q4 = __ldg(row_q4 + v);
        float sf0 = ue4m3_to_float(__ldg(row_sf + v * 2));
        float sf1 = ue4m3_to_float(__ldg(row_sf + v * 2 + 1));

        const int k_base = v * 32;
        #pragma unroll 1
        for (int m = 0; m < M_BATCH; ++m) {
            const float4* xr4 = reinterpret_cast<const float4*>(x + (nv_u64)m * cols + k_base);
            float s0 = 0.0f;
            {
                nv_u32 qw0 = q4.x;
                float4 xv0 = __ldg(xr4 + 0);
                float4 xv1 = __ldg(xr4 + 1);
                float2 w0 = unpack_f16x2(cvt_e2m1x2_to_f16x2(qw0 & 0xFFu));
                float2 w1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qw0 >> 8) & 0xFFu));
                float2 w2 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qw0 >> 16) & 0xFFu));
                float2 w3 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qw0 >> 24) & 0xFFu));
                s0 = fmaf(w0.x, xv0.x, fmaf(w0.y, xv0.y, fmaf(w1.x, xv0.z, fmaf(w1.y, xv0.w, s0))));
                s0 = fmaf(w2.x, xv1.x, fmaf(w2.y, xv1.y, fmaf(w3.x, xv1.z, fmaf(w3.y, xv1.w, s0))));

                nv_u32 qw1 = q4.y;
                float4 xv2 = __ldg(xr4 + 2);
                float4 xv3 = __ldg(xr4 + 3);
                w0 = unpack_f16x2(cvt_e2m1x2_to_f16x2(qw1 & 0xFFu));
                w1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qw1 >> 8) & 0xFFu));
                w2 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qw1 >> 16) & 0xFFu));
                w3 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qw1 >> 24) & 0xFFu));
                s0 = fmaf(w0.x, xv2.x, fmaf(w0.y, xv2.y, fmaf(w1.x, xv2.z, fmaf(w1.y, xv2.w, s0))));
                s0 = fmaf(w2.x, xv3.x, fmaf(w2.y, xv3.y, fmaf(w3.x, xv3.z, fmaf(w3.y, xv3.w, s0))));
            }
            float s1 = 0.0f;
            {
                nv_u32 qw2 = q4.z;
                float4 xv4 = __ldg(xr4 + 4);
                float4 xv5 = __ldg(xr4 + 5);
                float2 w0 = unpack_f16x2(cvt_e2m1x2_to_f16x2(qw2 & 0xFFu));
                float2 w1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qw2 >> 8) & 0xFFu));
                float2 w2 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qw2 >> 16) & 0xFFu));
                float2 w3 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qw2 >> 24) & 0xFFu));
                s1 = fmaf(w0.x, xv4.x, fmaf(w0.y, xv4.y, fmaf(w1.x, xv4.z, fmaf(w1.y, xv4.w, s1))));
                s1 = fmaf(w2.x, xv5.x, fmaf(w2.y, xv5.y, fmaf(w3.x, xv5.z, fmaf(w3.y, xv5.w, s1))));

                nv_u32 qw3 = q4.w;
                float4 xv6 = __ldg(xr4 + 6);
                float4 xv7 = __ldg(xr4 + 7);
                w0 = unpack_f16x2(cvt_e2m1x2_to_f16x2(qw3 & 0xFFu));
                w1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qw3 >> 8) & 0xFFu));
                w2 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qw3 >> 16) & 0xFFu));
                w3 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qw3 >> 24) & 0xFFu));
                s1 = fmaf(w0.x, xv6.x, fmaf(w0.y, xv6.y, fmaf(w1.x, xv6.z, fmaf(w1.y, xv6.w, s1))));
                s1 = fmaf(w2.x, xv7.x, fmaf(w2.y, xv7.y, fmaf(w3.x, xv7.z, fmaf(w3.y, xv7.w, s1))));
            }
            float delta = fmaf(s0, sf0, s1 * sf1);
            if (m == 0) acc0 += delta;
            else if (m == 1) acc1 += delta;
            else if (m == 2) acc2 += delta;
            else acc3 += delta;
        }
    }

    // Odd 16-element tail block if cols is a multiple of 16 but not 32.
    if (((cols >> 4) & 1) != 0 && lane == 0) {
        const int tail_blk = (cols >> 4) - 1;
        const int k_base = tail_blk * 16;
        uint2 q2 = *reinterpret_cast<const uint2*>(row_q + tail_blk * 8);
        float sf = ue4m3_to_float(row_sf[tail_blk]);
        #pragma unroll
        for (int m = 0; m < M_BATCH; ++m) {
            const float* xr = x + (nv_u64)m * cols + k_base;
            float s0 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                nv_u32 qw = (w == 0) ? q2.x : q2.y;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 wv = unpack_f16x2(cvt_e2m1x2_to_f16x2((qw >> (b * 8)) & 0xFFu));
                    int idx = w * 8 + b * 2;
                    s0 = fmaf(wv.x, xr[idx], fmaf(wv.y, xr[idx + 1], s0));
                }
            }
            float delta = s0 * sf;
            if (m == 0) acc0 += delta;
            else if (m == 1) acc1 += delta;
            else if (m == 2) acc2 += delta;
            else acc3 += delta;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_BATCH; ++m) {
        float val = (m == 0) ? acc0 : ((m == 1) ? acc1 : ((m == 2) ? acc2 : acc3));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, off);
        }
        if (lane == 0) {
            y[(nv_u64)m * rows + row] = val * global_scale;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
nvfp4_gemv_dense_m1(const nv_u8* w_q, const nv_u8* w_sf, const float* x, float* y, int rows, int cols, float global_scale) {
    nvfp4_gemv_dense_impl<1>(w_q, w_sf, x, y, rows, cols, global_scale);
}

extern "C" __global__ void __launch_bounds__(256, 4)
nvfp4_gemv_dense_m2(const nv_u8* w_q, const nv_u8* w_sf, const float* x, float* y, int rows, int cols, float global_scale) {
    nvfp4_gemv_dense_impl<2>(w_q, w_sf, x, y, rows, cols, global_scale);
}

extern "C" __global__ void __launch_bounds__(256, 4)
nvfp4_gemv_dense_m3(const nv_u8* w_q, const nv_u8* w_sf, const float* x, float* y, int rows, int cols, float global_scale) {
    nvfp4_gemv_dense_impl<3>(w_q, w_sf, x, y, rows, cols, global_scale);
}

extern "C" __global__ void __launch_bounds__(256, 4)
nvfp4_gemv_dense_m4(const nv_u8* w_q, const nv_u8* w_sf, const float* x, float* y, int rows, int cols, float global_scale) {
    nvfp4_gemv_dense_impl<4>(w_q, w_sf, x, y, rows, cols, global_scale);
}

// ============================================================================
// 1B. Block-TEAL W_down GEMV (K_BLK = 16 Dynamic Block Skipping, M = 1..4)
//     1) Coalesced K-major 128-bit slice layout: [K/16, ceil(N/2)] uint4
//        Zero warp divergence: entire warps skip 128-bit/cache-line GDDR7 reads
//        whenever block RMS(x[kb*16..+16]) < teal_threshold!
//     2) Row-major layout support for general NvFp4Tensor compatibility.
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 4)
nvfp4_gemv_wdown_teal_kmajor(
    const uint4* __restrict__ teal_tiles,   // [n_blks, num_row_pairs] (16B = 2 rows x 16 E2M1)
    const nv_u16* __restrict__ teal_scales, // [n_blks, num_row_pairs] (lo=s_r0, hi=s_r1)
    const float* __restrict__ x,            // [M, cols]
    float* __restrict__ y,                  // [M, rows]
    int rows,
    int cols,
    int m_tokens,
    float global_scale,
    float teal_threshold)
{
    const int lane = threadIdx.x & 31;
    const int pair_idx = blockIdx.x * 256 + threadIdx.x;
    const int num_pairs = (rows + 1) >> 1;
    const int n_blks = cols >> 4;
    const int tok = blockIdx.y;
    if (tok >= m_tokens) return;

    const float* x_tok = x + (nv_u64)tok * cols;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int kb = 0; kb < n_blks; ++kb) {
        float xv = (lane < 16) ? __ldg(x_tok + kb * 16 + lane) : 0.0f;
        float sq = xv * xv;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, off);
        }
        float blk_rms = sqrtf(__shfl_sync(0xffffffffu, sq, 0) * 0.0625f);
        if (teal_threshold > 0.0f && blk_rms < teal_threshold) {
            continue;
        }

        uint4 w_pair = (pair_idx < num_pairs)
            ? __ldg(teal_tiles + (nv_u64)kb * num_pairs + pair_idx)
            : make_uint4(0u, 0u, 0u, 0u);
        nv_u16 sc_pair = (pair_idx < num_pairs)
            ? __ldg(teal_scales + (nv_u64)kb * num_pairs + pair_idx)
            : (nv_u16)0u;

        if (pair_idx < num_pairs) {
            float sf0 = ue4m3_to_float((nv_u8)(sc_pair & 0xFFu));
            float sf1 = ue4m3_to_float((nv_u8)(sc_pair >> 8));
            nv_u32 r0_words[2] = {w_pair.x, w_pair.y};
            nv_u32 r1_words[2] = {w_pair.z, w_pair.w};
            float s0 = 0.0f;
            float s1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    int idx = w * 8 + b * 2;
                    float x0 = __shfl_sync(0xffffffffu, xv, idx);
                    float x1 = __shfl_sync(0xffffffffu, xv, idx + 1);
                    float2 w0 = unpack_f16x2(cvt_e2m1x2_to_f16x2((r0_words[w] >> (b * 8)) & 0xFFu));
                    float2 w1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((r1_words[w] >> (b * 8)) & 0xFFu));
                    s0 = fmaf(w0.x, x0, fmaf(w0.y, x1, s0));
                    s1 = fmaf(w1.x, x0, fmaf(w1.y, x1, s1));
                }
            }
            acc0 = fmaf(s0, sf0, acc0);
            acc1 = fmaf(s1, sf1, acc1);
        }
    }

    if (pair_idx < num_pairs) {
        int r0 = pair_idx * 2;
        y[(nv_u64)tok * rows + r0] = acc0 * global_scale;
        if (r0 + 1 < rows) {
            y[(nv_u64)tok * rows + r0 + 1] = acc1 * global_scale;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
nvfp4_gemv_wdown_teal_rowmajor(
    const nv_u8* __restrict__ w_q,
    const nv_u8* __restrict__ w_sf,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int m_tokens,
    float global_scale,
    float teal_threshold)
{
    extern __shared__ nv_u8 s_active[];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int tok = blockIdx.y;
    if (tok >= m_tokens) return;

    const int n_blks = cols >> 4;
    const float* x_tok = x + (nv_u64)tok * cols;

    // Cooperatively compute active K_BLK=16 flags in shared memory.
    for (int kb = tid; kb < n_blks; kb += 256) {
        if (teal_threshold <= 0.0f) {
            s_active[kb] = 1u;
        } else {
            const float4* xb4 = reinterpret_cast<const float4*>(x_tok + kb * 16);
            float sum_sq = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float4 v = __ldg(xb4 + g);
                sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
            }
            s_active[kb] = (sqrtf(sum_sq * 0.0625f) >= teal_threshold) ? 1u : 0u;
        }
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + warp_id;
    if (row >= rows) return;

    const nv_u8* row_q = w_q + (nv_u64)row * (cols >> 1);
    const nv_u8* row_sf = w_sf + (nv_u64)row * n_blks;
    const uint4* row_q4 = reinterpret_cast<const uint4*>(row_q);
    const int num_vec32 = cols >> 5;
    float acc = 0.0f;

    for (int v = lane; v < num_vec32; v += 32) {
        nv_u8 a0 = s_active[v * 2];
        nv_u8 a1 = s_active[v * 2 + 1];
        if ((a0 | a1) == 0u) {
            continue; // Skip entire 128-bit weight slice!
        }
        if (a0 & a1) {
            uint4 q4 = __ldg(row_q4 + v);
            nv_u32 words[4] = {q4.x, q4.y, q4.z, q4.w};
            float sf0 = ue4m3_to_float(__ldg(row_sf + v * 2));
            float sf1 = ue4m3_to_float(__ldg(row_sf + v * 2 + 1));
            const float4* xr4 = reinterpret_cast<const float4*>(x_tok + v * 32);
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                float4 xv = __ldg(xr4 + w * 2);
                float4 xv2 = __ldg(xr4 + w * 2 + 1);
                float2 w0 = unpack_f16x2(cvt_e2m1x2_to_f16x2(words[w] & 0xFFu));
                float2 w1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 8) & 0xFFu));
                float2 w2 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 16) & 0xFFu));
                float2 w3 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 24) & 0xFFu));
                s0 = fmaf(w0.x, xv.x, fmaf(w0.y, xv.y, fmaf(w1.x, xv.z, fmaf(w1.y, xv.w, s0))));
                s0 = fmaf(w2.x, xv2.x, fmaf(w2.y, xv2.y, fmaf(w3.x, xv2.z, fmaf(w3.y, xv2.w, s0))));
            }
            #pragma unroll
            for (int w = 2; w < 4; ++w) {
                float4 xv = __ldg(xr4 + w * 2);
                float4 xv2 = __ldg(xr4 + w * 2 + 1);
                float2 w0 = unpack_f16x2(cvt_e2m1x2_to_f16x2(words[w] & 0xFFu));
                float2 w1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 8) & 0xFFu));
                float2 w2 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 16) & 0xFFu));
                float2 w3 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 24) & 0xFFu));
                s1 = fmaf(w0.x, xv.x, fmaf(w0.y, xv.y, fmaf(w1.x, xv.z, fmaf(w1.y, xv.w, s1))));
                s1 = fmaf(w2.x, xv2.x, fmaf(w2.y, xv2.y, fmaf(w3.x, xv2.z, fmaf(w3.y, xv2.w, s1))));
            }
            acc = fmaf(s0, sf0, fmaf(s1, sf1, acc));
        } else {
            int sub = a0 ? 0 : 1;
            int kb = v * 2 + sub;
            uint2 q2 = __ldg(reinterpret_cast<const uint2*>(row_q + kb * 8));
            nv_u32 words[2] = {q2.x, q2.y};
            float sf = ue4m3_to_float(__ldg(row_sf + kb));
            const float4* xr4 = reinterpret_cast<const float4*>(x_tok + kb * 16);
            float s0 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                float4 xv = __ldg(xr4 + w * 2);
                float4 xv2 = __ldg(xr4 + w * 2 + 1);
                float2 w0 = unpack_f16x2(cvt_e2m1x2_to_f16x2(words[w] & 0xFFu));
                float2 w1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 8) & 0xFFu));
                float2 w2 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 16) & 0xFFu));
                float2 w3 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 24) & 0xFFu));
                s0 = fmaf(w0.x, xv.x, fmaf(w0.y, xv.y, fmaf(w1.x, xv.z, fmaf(w1.y, xv.w, s0))));
                s0 = fmaf(w2.x, xv2.x, fmaf(w2.y, xv2.y, fmaf(w3.x, xv2.z, fmaf(w3.y, xv2.w, s0))));
            }
            acc = fmaf(s0, sf, acc);
        }
    }

    if (((n_blks) & 1) != 0 && lane == 0) {
        int kb = n_blks - 1;
        if (s_active[kb]) {
            uint2 q2 = __ldg(reinterpret_cast<const uint2*>(row_q + kb * 8));
            nv_u32 words[2] = {q2.x, q2.y};
            float sf = ue4m3_to_float(__ldg(row_sf + kb));
            const float* xr = x_tok + kb * 16;
            float s0 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 wv = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> (b * 8)) & 0xFFu));
                    int idx = w * 8 + b * 2;
                    s0 = fmaf(wv.x, xr[idx], fmaf(wv.y, xr[idx + 1], s0));
                }
            }
            acc = fmaf(s0, sf, acc);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[(nv_u64)tok * rows + row] = acc * global_scale;
    }
}

// ============================================================================
// 2. Grouped MoE NVFP4 GEMV (M = 1..4, Concurrent Top-K Experts + Inline SwiGLU + Block-TEAL)
// ============================================================================

// Zero-host-sync inline SMEM grouping of up to 32 (M <= 4, top_k <= 8) assignments:
// Deduplicates active experts so shared experts across M = 1..4 load weights ONCE from GDDR7!
extern "C" __global__ void __launch_bounds__(256, 4)
nvfp4_moe_grouped_gate_up_swiglu(
    const nv_u8* __restrict__ gate_q,
    const nv_u8* __restrict__ gate_sf,
    const float* __restrict__ gate_scales,
    const nv_u8* __restrict__ up_q,
    const nv_u8* __restrict__ up_sf,
    const float* __restrict__ up_scales,
    const float* __restrict__ x,           // [m_tokens, d_model]
    const int* __restrict__ expert_ids,    // [m_tokens * top_k]
    float* __restrict__ inter_out,         // [m_tokens * top_k, inter_dim]
    int inter_dim,
    int d_model,
    int m_tokens,
    int top_k)
{
    __shared__ int s_u_exp[32];
    __shared__ int s_u_cnt[32];
    __shared__ int s_u_assign[32][4];
    __shared__ int s_num_u;

    const int total_assigns = m_tokens * top_k;
    if (threadIdx.x == 0) {
        int nu = 0;
        for (int a = 0; a < total_assigns; ++a) {
            int e = expert_ids[a];
            int found = -1;
            for (int u = 0; u < nu; ++u) {
                if (s_u_exp[u] == e && s_u_cnt[u] < 4) {
                    found = u;
                    break;
                }
            }
            if (found < 0) {
                found = nu++;
                s_u_exp[found] = e;
                s_u_cnt[found] = 0;
            }
            int c = s_u_cnt[found];
            s_u_assign[found][c] = a;
            s_u_cnt[found] = c + 1;
        }
        s_num_u = nu;
    }
    __syncthreads();

    const int u = blockIdx.y;
    if (u >= s_num_u) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= inter_dim) return;

    const int e = s_u_exp[u];
    const int cnt = s_u_cnt[u];

    float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const nv_u64 q_exp_stride = (nv_u64)inter_dim * (d_model >> 1);
    const nv_u64 sf_exp_stride = (nv_u64)inter_dim * (d_model >> 4);
    const nv_u8* g_row_q = gate_q + (nv_u64)e * q_exp_stride + (nv_u64)row * (d_model >> 1);
    const nv_u8* g_row_sf = gate_sf + (nv_u64)e * sf_exp_stride + (nv_u64)row * (d_model >> 4);
    const nv_u8* u_row_q = up_q + (nv_u64)e * q_exp_stride + (nv_u64)row * (d_model >> 1);
    const nv_u8* u_row_sf = up_sf + (nv_u64)e * sf_exp_stride + (nv_u64)row * (d_model >> 4);

    const uint4* g_q4 = reinterpret_cast<const uint4*>(g_row_q);
    const uint4* u_q4 = reinterpret_cast<const uint4*>(u_row_q);
    const int num_vec32 = d_model >> 5;

    for (int v = lane; v < num_vec32; v += 32) {
        uint4 gq = __ldg(g_q4 + v);
        uint4 uq = __ldg(u_q4 + v);
        nv_u32 gw[4] = {gq.x, gq.y, gq.z, gq.w};
        nv_u32 uw[4] = {uq.x, uq.y, uq.z, uq.w};
        float gsf0 = ue4m3_to_float(__ldg(g_row_sf + v * 2));
        float gsf1 = ue4m3_to_float(__ldg(g_row_sf + v * 2 + 1));
        float usf0 = ue4m3_to_float(__ldg(u_row_sf + v * 2));
        float usf1 = ue4m3_to_float(__ldg(u_row_sf + v * 2 + 1));

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < cnt) {
                int tok = s_u_assign[u][i] / top_k;
                const float4* xr4 = reinterpret_cast<const float4*>(x + (nv_u64)tok * d_model + v * 32);
                float gs0 = 0.0f, gs1 = 0.0f, us0 = 0.0f, us1 = 0.0f;
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    float4 xv0 = __ldg(xr4 + w * 2);
                    float4 xv1 = __ldg(xr4 + w * 2 + 1);
                    float2 g0 = unpack_f16x2(cvt_e2m1x2_to_f16x2(gw[w] & 0xFFu));
                    float2 g1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((gw[w] >> 8) & 0xFFu));
                    float2 g2 = unpack_f16x2(cvt_e2m1x2_to_f16x2((gw[w] >> 16) & 0xFFu));
                    float2 g3 = unpack_f16x2(cvt_e2m1x2_to_f16x2((gw[w] >> 24) & 0xFFu));
                    gs0 = fmaf(g0.x, xv0.x, fmaf(g0.y, xv0.y, fmaf(g1.x, xv0.z, fmaf(g1.y, xv0.w, gs0))));
                    gs0 = fmaf(g2.x, xv1.x, fmaf(g2.y, xv1.y, fmaf(g3.x, xv1.z, fmaf(g3.y, xv1.w, gs0))));

                    float2 u0 = unpack_f16x2(cvt_e2m1x2_to_f16x2(uw[w] & 0xFFu));
                    float2 u1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((uw[w] >> 8) & 0xFFu));
                    float2 u2 = unpack_f16x2(cvt_e2m1x2_to_f16x2((uw[w] >> 16) & 0xFFu));
                    float2 u3 = unpack_f16x2(cvt_e2m1x2_to_f16x2((uw[w] >> 24) & 0xFFu));
                    us0 = fmaf(u0.x, xv0.x, fmaf(u0.y, xv0.y, fmaf(u1.x, xv0.z, fmaf(u1.y, xv0.w, us0))));
                    us0 = fmaf(u2.x, xv1.x, fmaf(u2.y, xv1.y, fmaf(u3.x, xv1.z, fmaf(u3.y, xv1.w, us0))));
                }
                #pragma unroll
                for (int w = 2; w < 4; ++w) {
                    float4 xv0 = __ldg(xr4 + w * 2);
                    float4 xv1 = __ldg(xr4 + w * 2 + 1);
                    float2 g0 = unpack_f16x2(cvt_e2m1x2_to_f16x2(gw[w] & 0xFFu));
                    float2 g1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((gw[w] >> 8) & 0xFFu));
                    float2 g2 = unpack_f16x2(cvt_e2m1x2_to_f16x2((gw[w] >> 16) & 0xFFu));
                    float2 g3 = unpack_f16x2(cvt_e2m1x2_to_f16x2((gw[w] >> 24) & 0xFFu));
                    gs1 = fmaf(g0.x, xv0.x, fmaf(g0.y, xv0.y, fmaf(g1.x, xv0.z, fmaf(g1.y, xv0.w, gs1))));
                    gs1 = fmaf(g2.x, xv1.x, fmaf(g2.y, xv1.y, fmaf(g3.x, xv1.z, fmaf(g3.y, xv1.w, gs1))));

                    float2 u0 = unpack_f16x2(cvt_e2m1x2_to_f16x2(uw[w] & 0xFFu));
                    float2 u1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((uw[w] >> 8) & 0xFFu));
                    float2 u2 = unpack_f16x2(cvt_e2m1x2_to_f16x2((uw[w] >> 16) & 0xFFu));
                    float2 u3 = unpack_f16x2(cvt_e2m1x2_to_f16x2((uw[w] >> 24) & 0xFFu));
                    us1 = fmaf(u0.x, xv0.x, fmaf(u0.y, xv0.y, fmaf(u1.x, xv0.z, fmaf(u1.y, xv0.w, us1))));
                    us1 = fmaf(u2.x, xv1.x, fmaf(u2.y, xv1.y, fmaf(u3.x, xv1.z, fmaf(u3.y, xv1.w, us1))));
                }
                g_acc[i] = fmaf(gs0, gsf0, fmaf(gs1, gsf1, g_acc[i]));
                u_acc[i] = fmaf(us0, usf0, fmaf(us1, usf1, u_acc[i]));
            }
        }
    }

    if (((d_model >> 4) & 1) != 0 && lane == 0) {
        int kb = (d_model >> 4) - 1;
        uint2 gq2 = *reinterpret_cast<const uint2*>(g_row_q + kb * 8);
        uint2 uq2 = *reinterpret_cast<const uint2*>(u_row_q + kb * 8);
        nv_u32 gw[2] = {gq2.x, gq2.y};
        nv_u32 uw[2] = {uq2.x, uq2.y};
        float gsf = ue4m3_to_float(g_row_sf[kb]);
        float usf = ue4m3_to_float(u_row_sf[kb]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < cnt) {
                int tok = s_u_assign[u][i] / top_k;
                const float* xr = x + (nv_u64)tok * d_model + kb * 16;
                float gs0 = 0.0f, us0 = 0.0f;
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        int idx = w * 8 + b * 2;
                        float2 gv = unpack_f16x2(cvt_e2m1x2_to_f16x2((gw[w] >> (b * 8)) & 0xFFu));
                        float2 uv = unpack_f16x2(cvt_e2m1x2_to_f16x2((uw[w] >> (b * 8)) & 0xFFu));
                        gs0 = fmaf(gv.x, xr[idx], fmaf(gv.y, xr[idx + 1], gs0));
                        us0 = fmaf(uv.x, xr[idx], fmaf(uv.y, xr[idx + 1], us0));
                    }
                }
                g_acc[i] = fmaf(gs0, gsf, g_acc[i]);
                u_acc[i] = fmaf(us0, usf, u_acc[i]);
            }
        }
    }

    const float g_sc = gate_scales[e];
    const float u_sc = up_scales[e];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < cnt) {
            float gv = g_acc[i];
            float uv = u_acc[i];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gv += __shfl_down_sync(0xffffffffu, gv, off);
                uv += __shfl_down_sync(0xffffffffu, uv, off);
            }
            if (lane == 0) {
                float g_val = gv * g_sc;
                float u_val = uv * u_sc;
                inter_out[(nv_u64)s_u_assign[u][i] * inter_dim + row] = silu_f32(g_val) * u_val;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
nvfp4_moe_grouped_down_teal(
    const nv_u8* __restrict__ down_q,
    const nv_u8* __restrict__ down_sf,
    const float* __restrict__ down_scales,
    const float* __restrict__ inter_in,       // [total_assigns, inter_dim]
    const int* __restrict__ expert_ids,       // [total_assigns]
    const float* __restrict__ expert_weights, // [total_assigns]
    float* __restrict__ down_partials,        // [total_assigns, d_model]
    int d_model,
    int inter_dim,
    int total_assigns,
    float teal_threshold)
{
    extern __shared__ nv_u8 s_active[];
    const int assign = blockIdx.y;
    if (assign >= total_assigns) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_blks = inter_dim >> 4;
    const float* h_in = inter_in + (nv_u64)assign * inter_dim;

    for (int kb = tid; kb < n_blks; kb += 256) {
        if (teal_threshold <= 0.0f) {
            s_active[kb] = 1u;
        } else {
            const float4* hb4 = reinterpret_cast<const float4*>(h_in + kb * 16);
            float sum_sq = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float4 v = __ldg(hb4 + g);
                sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
            }
            s_active[kb] = (sqrtf(sum_sq * 0.0625f) >= teal_threshold) ? 1u : 0u;
        }
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + warp_id;
    if (row >= d_model) return;

    const int e = expert_ids[assign];
    const float prob = expert_weights[assign];
    const nv_u64 q_exp_stride = (nv_u64)d_model * (inter_dim >> 1);
    const nv_u64 sf_exp_stride = (nv_u64)d_model * n_blks;
    const nv_u8* row_q = down_q + (nv_u64)e * q_exp_stride + (nv_u64)row * (inter_dim >> 1);
    const nv_u8* row_sf = down_sf + (nv_u64)e * sf_exp_stride + (nv_u64)row * n_blks;
    const uint4* row_q4 = reinterpret_cast<const uint4*>(row_q);
    const int num_vec32 = inter_dim >> 5;
    float acc = 0.0f;

    for (int v = lane; v < num_vec32; v += 32) {
        nv_u8 a0 = s_active[v * 2];
        nv_u8 a1 = s_active[v * 2 + 1];
        if ((a0 | a1) == 0u) continue;
        if (a0 & a1) {
            uint4 q4 = __ldg(row_q4 + v);
            nv_u32 words[4] = {q4.x, q4.y, q4.z, q4.w};
            float sf0 = ue4m3_to_float(__ldg(row_sf + v * 2));
            float sf1 = ue4m3_to_float(__ldg(row_sf + v * 2 + 1));
            const float4* xr4 = reinterpret_cast<const float4*>(h_in + v * 32);
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                float4 xv0 = __ldg(xr4 + w * 2);
                float4 xv1 = __ldg(xr4 + w * 2 + 1);
                float2 w0 = unpack_f16x2(cvt_e2m1x2_to_f16x2(words[w] & 0xFFu));
                float2 w1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 8) & 0xFFu));
                float2 w2 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 16) & 0xFFu));
                float2 w3 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 24) & 0xFFu));
                s0 = fmaf(w0.x, xv0.x, fmaf(w0.y, xv0.y, fmaf(w1.x, xv0.z, fmaf(w1.y, xv0.w, s0))));
                s0 = fmaf(w2.x, xv1.x, fmaf(w2.y, xv1.y, fmaf(w3.x, xv1.z, fmaf(w3.y, xv1.w, s0))));
            }
            #pragma unroll
            for (int w = 2; w < 4; ++w) {
                float4 xv0 = __ldg(xr4 + w * 2);
                float4 xv1 = __ldg(xr4 + w * 2 + 1);
                float2 w0 = unpack_f16x2(cvt_e2m1x2_to_f16x2(words[w] & 0xFFu));
                float2 w1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 8) & 0xFFu));
                float2 w2 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 16) & 0xFFu));
                float2 w3 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 24) & 0xFFu));
                s1 = fmaf(w0.x, xv0.x, fmaf(w0.y, xv0.y, fmaf(w1.x, xv0.z, fmaf(w1.y, xv0.w, s1))));
                s1 = fmaf(w2.x, xv1.x, fmaf(w2.y, xv1.y, fmaf(w3.x, xv1.z, fmaf(w3.y, xv1.w, s1))));
            }
            acc = fmaf(s0, sf0, fmaf(s1, sf1, acc));
        } else {
            int sub = a0 ? 0 : 1;
            int kb = v * 2 + sub;
            uint2 q2 = __ldg(reinterpret_cast<const uint2*>(row_q + kb * 8));
            nv_u32 words[2] = {q2.x, q2.y};
            float sf = ue4m3_to_float(__ldg(row_sf + kb));
            const float4* xr4 = reinterpret_cast<const float4*>(h_in + kb * 16);
            float s0 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                float4 xv0 = __ldg(xr4 + w * 2);
                float4 xv1 = __ldg(xr4 + w * 2 + 1);
                float2 w0 = unpack_f16x2(cvt_e2m1x2_to_f16x2(words[w] & 0xFFu));
                float2 w1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 8) & 0xFFu));
                float2 w2 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 16) & 0xFFu));
                float2 w3 = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> 24) & 0xFFu));
                s0 = fmaf(w0.x, xv0.x, fmaf(w0.y, xv0.y, fmaf(w1.x, xv0.z, fmaf(w1.y, xv0.w, s0))));
                s0 = fmaf(w2.x, xv1.x, fmaf(w2.y, xv1.y, fmaf(w3.x, xv1.z, fmaf(w3.y, xv1.w, s0))));
            }
            acc = fmaf(s0, sf, acc);
        }
    }

    if ((n_blks & 1) != 0 && lane == 0) {
        int kb = n_blks - 1;
        if (s_active[kb]) {
            uint2 q2 = __ldg(reinterpret_cast<const uint2*>(row_q + kb * 8));
            nv_u32 words[2] = {q2.x, q2.y};
            float sf = ue4m3_to_float(__ldg(row_sf + kb));
            const float* xr = h_in + kb * 16;
            float s0 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    int idx = w * 8 + b * 2;
                    float2 wv = unpack_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> (b * 8)) & 0xFFu));
                    s0 = fmaf(wv.x, xr[idx], fmaf(wv.y, xr[idx + 1], s0));
                }
            }
            acc = fmaf(s0, sf, acc);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        down_partials[(nv_u64)assign * d_model + row] = acc * down_scales[e] * prob;
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
nvfp4_moe_reduce_topk(
    const float* __restrict__ down_partials, // [m_tokens, top_k, d_model]
    float* __restrict__ y,                   // [m_tokens, d_model]
    int d_model,
    int m_tokens,
    int top_k)
{
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    if (col >= d_model || tok >= m_tokens) return;
    float sum = 0.0f;
    const float* base = down_partials + (nv_u64)tok * top_k * d_model + col;
    for (int s = 0; s < top_k; ++s) {
        sum += base[(nv_u64)s * d_model];
    }
    y[(nv_u64)tok * d_model + col] = sum;
}

// ============================================================================
// 3A. Batched High-SQNR W4A16 Tensor Core GEMM (M = 8..64+ EB-MTP Verification)
//     Unpacks NVFP4 weights losslessly to FP16 via cvt.rn.f16x2.e2m1x2 * UE4M3
//     into bank-conflict-free SMEM and executes mma.sync.aligned.m16n8k16.
// ============================================================================

#define W4A16_BN 64
#define W4A16_BM 32
#define W4A16_BK 32
#define W4A16_STRIDE 40

__device__ __forceinline__ void nvfp4_gemm_w4a16_impl(
    const nv_u8* __restrict__ w_q,    // [N, K/2]
    const nv_u8* __restrict__ w_sf,   // [N, K/16]
    const float* __restrict__ x,      // [M, K]
    float* __restrict__ y,            // [M, N]
    int m_tokens,
    int n_rows,
    int k_cols,
    float global_scale)
{
    __shared__ __align__(16) nv_u16 sW[W4A16_BN][W4A16_STRIDE];
    __shared__ __align__(16) nv_u16 sX[W4A16_BM][W4A16_STRIDE];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    const int bn = blockIdx.x * W4A16_BN;
    const int bm = blockIdx.y * W4A16_BM;
    const int wn = (warp_id >> 1) * 32; // 2 warps in N -> 64
    const int wm = (warp_id & 1) * 16;  // 2 warps in M -> 32

    float acc[2][2][4];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
        #pragma unroll
        for (int mj = 0; mj < 2; ++mj)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[ni][mj][r] = 0.0f;

    const int n_blks = k_cols >> 4;

    for (int k_base = 0; k_base < k_cols; k_base += W4A16_BK) {
        // 128 threads load 64 rows x 2 (16-elem) K-blocks of W into sW:
        {
            int r_loc = tid >> 1;
            int sub = tid & 1;
            int gn = bn + r_loc;
            int gk = k_base + sub * 16;
            nv_u32* dst32 = reinterpret_cast<nv_u32*>(&sW[r_loc][sub * 16]);
            if (gn < n_rows && gk < k_cols) {
                uint2 q2 = __ldg(reinterpret_cast<const uint2*>(w_q + (nv_u64)gn * (k_cols >> 1) + (gk >> 1)));
                float sf = ue4m3_to_float(__ldg(w_sf + (nv_u64)gn * n_blks + (gk >> 4)));
                nv_u32 sf_h2 = pack_f16x2(sf, sf);
                nv_u32 words[2] = {q2.x, q2.y};
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        nv_u32 h2 = cvt_e2m1x2_to_f16x2((words[w] >> (b * 8)) & 0xFFu);
                        dst32[w * 4 + b] = mul_f16x2(h2, sf_h2);
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) dst32[i] = 0u;
            }
        }

        // 128 threads load 32 tokens x 32 K-cols of X (256 float4s -> 2 per thread) into sX:
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 128;
            int m_loc = idx >> 3;         // 0..31
            int c_loc = (idx & 7) * 4;    // 0..28
            int gm = bm + m_loc;
            int gk = k_base + c_loc;
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gm < m_tokens && gk + 3 < k_cols) {
                xv = __ldg(reinterpret_cast<const float4*>(x + (nv_u64)gm * k_cols + gk));
            } else if (gm < m_tokens && gk < k_cols) {
                xv.x = (gk + 0 < k_cols) ? x[(nv_u64)gm * k_cols + gk + 0] : 0.0f;
                xv.y = (gk + 1 < k_cols) ? x[(nv_u64)gm * k_cols + gk + 1] : 0.0f;
                xv.z = (gk + 2 < k_cols) ? x[(nv_u64)gm * k_cols + gk + 2] : 0.0f;
                xv.w = (gk + 3 < k_cols) ? x[(nv_u64)gm * k_cols + gk + 3] : 0.0f;
            }
            *reinterpret_cast<uint2*>(&sX[m_loc][c_loc]) =
                make_uint2(pack_f16x2(xv.x, xv.y), pack_f16x2(xv.z, xv.w));
        }
        __syncthreads();

        const int kk_steps = (k_base + 16 < k_cols) ? 2 : 1;
        for (int ks = 0; ks < kk_steps; ++ks) {
            int kk = ks * 16;
#if __CUDA_ARCH__ >= 800
            nv_u32 a_frag[2][4];
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int r0 = wn + ni * 16 + group;
                int c0 = kk + tid4 * 2;
                a_frag[ni][0] = *reinterpret_cast<const nv_u32*>(&sW[r0][c0]);
                a_frag[ni][1] = *reinterpret_cast<const nv_u32*>(&sW[r0 + 8][c0]);
                a_frag[ni][2] = *reinterpret_cast<const nv_u32*>(&sW[r0][c0 + 8]);
                a_frag[ni][3] = *reinterpret_cast<const nv_u32*>(&sW[r0 + 8][c0 + 8]);
            }
            #pragma unroll
            for (int mj = 0; mj < 2; ++mj) {
                int m0 = wm + mj * 8 + group;
                int c0 = kk + tid4 * 2;
                nv_u32 b0 = *reinterpret_cast<const nv_u32*>(&sX[m0][c0]);
                nv_u32 b1 = *reinterpret_cast<const nv_u32*>(&sX[m0][c0 + 8]);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[ni][mj][0]), "+f"(acc[ni][mj][1]),
                          "+f"(acc[ni][mj][2]), "+f"(acc[ni][mj][3])
                        : "r"(a_frag[ni][0]), "r"(a_frag[ni][1]),
                          "r"(a_frag[ni][2]), "r"(a_frag[ni][3]),
                          "r"(b0), "r"(b1));
                }
            }
#else
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                #pragma unroll
                for (int mj = 0; mj < 2; ++mj) {
                    int r0 = wn + ni * 16 + group;
                    int m0 = wm + mj * 8 + tid4 * 2;
                    for (int c = 0; c < 16; ++c) {
                        float w0 = f16_bits_to_f32(sW[r0][kk + c]);
                        float w1 = f16_bits_to_f32(sW[r0 + 8][kk + c]);
                        float x0 = f16_bits_to_f32(sX[m0][kk + c]);
                        float x1 = f16_bits_to_f32(sX[m0 + 1][kk + c]);
                        acc[ni][mj][0] = fmaf(w0, x0, acc[ni][mj][0]);
                        acc[ni][mj][1] = fmaf(w0, x1, acc[ni][mj][1]);
                        acc[ni][mj][2] = fmaf(w1, x0, acc[ni][mj][2]);
                        acc[ni][mj][3] = fmaf(w1, x1, acc[ni][mj][3]);
                    }
                }
            }
#endif
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        #pragma unroll
        for (int mj = 0; mj < 2; ++mj) {
            int r0 = bn + wn + ni * 16 + group;
            int r1 = r0 + 8;
            int m0 = bm + wm + mj * 8 + tid4 * 2;
            int m1 = m0 + 1;
            if (m0 < m_tokens && r0 < n_rows) y[(nv_u64)m0 * n_rows + r0] = acc[ni][mj][0] * global_scale;
            if (m1 < m_tokens && r0 < n_rows) y[(nv_u64)m1 * n_rows + r0] = acc[ni][mj][1] * global_scale;
            if (m0 < m_tokens && r1 < n_rows) y[(nv_u64)m0 * n_rows + r1] = acc[ni][mj][2] * global_scale;
            if (m1 < m_tokens && r1 < n_rows) y[(nv_u64)m1 * n_rows + r1] = acc[ni][mj][3] * global_scale;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
nvfp4_gemm_w4a16_mma(
    const nv_u8* __restrict__ w_q,    // [N, K/2]
    const nv_u8* __restrict__ w_sf,   // [N, K/16]
    const float* __restrict__ x,      // [M, K]
    float* __restrict__ y,            // [M, N]
    int m_tokens,
    int n_rows,
    int k_cols,
    float global_scale)
{
    nvfp4_gemm_w4a16_impl(w_q, w_sf, x, y, m_tokens, n_rows, k_cols, global_scale);
}

// ============================================================================
// 3A'. Dense projections of the main decoder. One buffer per matrix (superblocks_to_planes in
//      nvfp4.rs): [rows, width/2] nibbles, [rows, width/16] scales, one f32 global scale.
//      Includes SMEM-tiled half2 B=1 matvec + fused QKV + fused Gate+Up+SwiGLU +
//      size-specialized W4A16 Tensor Core GEMMs (16x16x128, 32x64x64, 64x128x64).
// ============================================================================

__device__ __forceinline__ float nvfp4_dot16_h2(nv_u32 q0, nv_u32 q1, uint4 x0, uint4 x1) {
    nv_u32 a0 = mul_f16x2(cvt_e2m1x2_to_f16x2(q0 & 0xFFu), x0.x);
    nv_u32 a1 = mul_f16x2(cvt_e2m1x2_to_f16x2((q0 >> 8) & 0xFFu), x0.y);
    a0 = fma_f16x2(cvt_e2m1x2_to_f16x2((q0 >> 16) & 0xFFu), x0.z, a0);
    a1 = fma_f16x2(cvt_e2m1x2_to_f16x2(q0 >> 24), x0.w, a1);
    a0 = fma_f16x2(cvt_e2m1x2_to_f16x2(q1 & 0xFFu), x1.x, a0);
    a1 = fma_f16x2(cvt_e2m1x2_to_f16x2((q1 >> 8) & 0xFFu), x1.y, a1);
    a0 = fma_f16x2(cvt_e2m1x2_to_f16x2((q1 >> 16) & 0xFFu), x1.z, a0);
    a1 = fma_f16x2(cvt_e2m1x2_to_f16x2(q1 >> 24), x1.w, a1);
    float2 p0 = unpack_f16x2(a0);
    float2 p1 = unpack_f16x2(a1);
    return (p0.x + p0.y) + (p1.x + p1.y);
}

__device__ __forceinline__ void nvfp4_load_x_tile_h2(
    uint4 s_x[64][5], const float* __restrict__ x, int tile_c, int tile_n, int tid)
{
    int c_ld = tid >> 2;
    if (c_ld < tile_n) {
        int sub = tid & 3;
        const float4* x4 = reinterpret_cast<const float4*>(
            x + ((nv_u64)(tile_c + c_ld) << 5) + (sub << 3));
        float4 f0 = __ldg(x4);
        float4 f1 = __ldg(x4 + 1);
        s_x[c_ld][sub] = make_uint4(
            pack_f16x2(f0.x, f0.y), pack_f16x2(f0.z, f0.w),
            pack_f16x2(f1.x, f1.y), pack_f16x2(f1.z, f1.w));
    }
}

__device__ __forceinline__ void nvfp4_unpack_32_to_smem(uint4 q4, nv_u16 s2, nv_u16* dst) {
    nv_u32 sf01 = ue4m3x2_to_f16x2(s2);
    nv_u32 sf0 = (sf01 & 0xFFFFu) | ((sf01 & 0xFFFFu) << 16);
    nv_u32 sf1 = (sf01 >> 16) | (sf01 & 0xFFFF0000u);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[0] = make_uint4(
        mul_f16x2(cvt_e2m1x2_to_f16x2(q4.x & 0xFFu), sf0),
        mul_f16x2(cvt_e2m1x2_to_f16x2((q4.x >> 8) & 0xFFu), sf0),
        mul_f16x2(cvt_e2m1x2_to_f16x2((q4.x >> 16) & 0xFFu), sf0),
        mul_f16x2(cvt_e2m1x2_to_f16x2(q4.x >> 24), sf0));
    dst4[1] = make_uint4(
        mul_f16x2(cvt_e2m1x2_to_f16x2(q4.y & 0xFFu), sf0),
        mul_f16x2(cvt_e2m1x2_to_f16x2((q4.y >> 8) & 0xFFu), sf0),
        mul_f16x2(cvt_e2m1x2_to_f16x2((q4.y >> 16) & 0xFFu), sf0),
        mul_f16x2(cvt_e2m1x2_to_f16x2(q4.y >> 24), sf0));
    dst4[2] = make_uint4(
        mul_f16x2(cvt_e2m1x2_to_f16x2(q4.z & 0xFFu), sf1),
        mul_f16x2(cvt_e2m1x2_to_f16x2((q4.z >> 8) & 0xFFu), sf1),
        mul_f16x2(cvt_e2m1x2_to_f16x2((q4.z >> 16) & 0xFFu), sf1),
        mul_f16x2(cvt_e2m1x2_to_f16x2(q4.z >> 24), sf1));
    dst4[3] = make_uint4(
        mul_f16x2(cvt_e2m1x2_to_f16x2(q4.w & 0xFFu), sf1),
        mul_f16x2(cvt_e2m1x2_to_f16x2((q4.w >> 8) & 0xFFu), sf1),
        mul_f16x2(cvt_e2m1x2_to_f16x2((q4.w >> 16) & 0xFFu), sf1),
        mul_f16x2(cvt_e2m1x2_to_f16x2(q4.w >> 24), sf1));
}

// Must match nvfp4_warps_per_row in cuda/nvfp4.rs (capped at 2 for K_TILE = 2048 = 64 chunks).
__device__ __forceinline__ int nvfp4_warps_per_row(int rows, int width) {
    int warps = 1;
    while (warps < 2 && warps * 64 <= width / 32 && rows * warps < 4096) warps *= 2;
    return warps;
}

extern "C" __global__ void __launch_bounds__(256, 4)
nvfp4_matvec(const nv_u8* __restrict__ w, int, const float* __restrict__ x, float* __restrict__ y,
             int width, int rows, const int*, int, int)
{
    __shared__ __align__(16) uint4 s_x[64][5];
    __shared__ float partial[8];
    const int warps = nvfp4_warps_per_row(rows, width);
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int part = warp % warps;
    const int row = blockIdx.x * (8 / warps) + warp / warps;
    const nv_u64 cells = (nv_u64)rows * width;
    const nv_u8* scales = w + cells / 2;
    const int total_chunks = width >> 5;
    const uint4* q = (row < rows) ? reinterpret_cast<const uint4*>(w + (nv_u64)row * (width >> 1)) : nullptr;
    const nv_u16* sf = (row < rows) ? reinterpret_cast<const nv_u16*>(scales + (nv_u64)row * (width >> 4)) : nullptr;
    float acc = 0.0f;

    for (int tile_c = 0; tile_c < total_chunks; tile_c += 64) {
        int tile_n = total_chunks - tile_c;
        if (tile_n > 64) tile_n = 64;
        nvfp4_load_x_tile_h2(s_x, x, tile_c, tile_n, tid);
        __syncthreads();
        if (row < rows) {
            for (int c = part * 32 + lane; c < tile_n; c += warps * 32) {
                int v = tile_c + c;
                uint4 q4 = __ldg(q + v);
                nv_u16 s2 = __ldg(sf + v);
                uint4 x0 = s_x[c][0];
                uint4 x1 = s_x[c][1];
                uint4 x2 = s_x[c][2];
                uint4 x3 = s_x[c][3];
                float s0 = nvfp4_dot16_h2(q4.x, q4.y, x0, x1);
                float s1 = nvfp4_dot16_h2(q4.z, q4.w, x2, x3);
                float2 sc = ue4m3x2_to_float2(s2);
                acc = fmaf(s0, sc.x, fmaf(s1, sc.y, acc));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (warps == 1) {
        if (lane == 0 && row < rows) {
            y[row] = acc * __ldg(reinterpret_cast<const float*>(scales + cells / 16));
        }
    } else {
        if (lane == 0) partial[warp] = acc;
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
            float sum = partial[warp] + partial[warp + 1];
            y[row] = sum * __ldg(reinterpret_cast<const float*>(scales + cells / 16));
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
nvfp4_matvec_qkv(
    const nv_u8* __restrict__ wq, int q_rows, float* __restrict__ yq,
    const nv_u8* __restrict__ wk, int k_rows, float* __restrict__ yk,
    const nv_u8* __restrict__ wv, int v_rows, float* __restrict__ yv,
    const float* __restrict__ x, int width)
{
    __shared__ __align__(16) uint4 s_x[64][5];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g_row = blockIdx.x * 8 + warp;
    const int qk_rows = q_rows + k_rows;
    const int total_rows = qk_rows + v_rows;
    const int total_chunks = width >> 5;

    const nv_u8* wm = nullptr;
    float* ym = nullptr;
    int m_rows = 0;
    int l_row = 0;
    if (g_row < q_rows) {
        wm = wq; ym = yq; m_rows = q_rows; l_row = g_row;
    } else if (g_row < qk_rows) {
        wm = wk; ym = yk; m_rows = k_rows; l_row = g_row - q_rows;
    } else if (g_row < total_rows) {
        wm = wv; ym = yv; m_rows = v_rows; l_row = g_row - qk_rows;
    }

    const nv_u64 cells = (nv_u64)m_rows * width;
    const nv_u8* scales = wm ? (wm + cells / 2) : nullptr;
    const uint4* q = wm ? reinterpret_cast<const uint4*>(wm + (nv_u64)l_row * (width >> 1)) : nullptr;
    const nv_u16* sf = wm ? reinterpret_cast<const nv_u16*>(scales + (nv_u64)l_row * (width >> 4)) : nullptr;
    float acc = 0.0f;

    for (int tile_c = 0; tile_c < total_chunks; tile_c += 64) {
        int tile_n = total_chunks - tile_c;
        if (tile_n > 64) tile_n = 64;
        nvfp4_load_x_tile_h2(s_x, x, tile_c, tile_n, tid);
        __syncthreads();
        if (wm) {
            for (int c = lane; c < tile_n; c += 32) {
                int v = tile_c + c;
                uint4 q4 = __ldg(q + v);
                nv_u16 s2 = __ldg(sf + v);
                uint4 x0 = s_x[c][0];
                uint4 x1 = s_x[c][1];
                uint4 x2 = s_x[c][2];
                uint4 x3 = s_x[c][3];
                float s0 = nvfp4_dot16_h2(q4.x, q4.y, x0, x1);
                float s1 = nvfp4_dot16_h2(q4.z, q4.w, x2, x3);
                float2 sc = ue4m3x2_to_float2(s2);
                acc = fmaf(s0, sc.x, fmaf(s1, sc.y, acc));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0 && wm) {
        ym[l_row] = acc * __ldg(reinterpret_cast<const float*>(scales + cells / 16));
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
nvfp4_matvec_gate_up_swiglu(
    const nv_u8* __restrict__ wg,
    const nv_u8* __restrict__ wu,
    const float* __restrict__ x,
    float* __restrict__ y,
    int width,
    int rows)
{
    __shared__ __align__(16) uint4 s_x[64][5];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;
    const nv_u64 cells = (nv_u64)rows * width;
    const nv_u8* sg_base = wg + cells / 2;
    const nv_u8* su_base = wu + cells / 2;
    const int total_chunks = width >> 5;
    const uint4* qg = (row < rows) ? reinterpret_cast<const uint4*>(wg + (nv_u64)row * (width >> 1)) : nullptr;
    const uint4* qu = (row < rows) ? reinterpret_cast<const uint4*>(wu + (nv_u64)row * (width >> 1)) : nullptr;
    const nv_u16* sfg = (row < rows) ? reinterpret_cast<const nv_u16*>(sg_base + (nv_u64)row * (width >> 4)) : nullptr;
    const nv_u16* sfu = (row < rows) ? reinterpret_cast<const nv_u16*>(su_base + (nv_u64)row * (width >> 4)) : nullptr;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int tile_c = 0; tile_c < total_chunks; tile_c += 64) {
        int tile_n = total_chunks - tile_c;
        if (tile_n > 64) tile_n = 64;
        nvfp4_load_x_tile_h2(s_x, x, tile_c, tile_n, tid);
        __syncthreads();
        if (row < rows) {
            for (int c = lane; c < tile_n; c += 32) {
                int v = tile_c + c;
                uint4 x0 = s_x[c][0];
                uint4 x1 = s_x[c][1];
                uint4 x2 = s_x[c][2];
                uint4 x3 = s_x[c][3];
                uint4 qg4 = __ldg(qg + v);
                nv_u16 sg2 = __ldg(sfg + v);
                float g0 = nvfp4_dot16_h2(qg4.x, qg4.y, x0, x1);
                float g1 = nvfp4_dot16_h2(qg4.z, qg4.w, x2, x3);
                float2 scg = ue4m3x2_to_float2(sg2);
                acc_g = fmaf(g0, scg.x, fmaf(g1, scg.y, acc_g));

                uint4 qu4 = __ldg(qu + v);
                nv_u16 su2 = __ldg(sfu + v);
                float u0 = nvfp4_dot16_h2(qu4.x, qu4.y, x0, x1);
                float u1 = nvfp4_dot16_h2(qu4.z, qu4.w, x2, x3);
                float2 scu = ue4m3x2_to_float2(su2);
                acc_u = fmaf(u0, scu.x, fmaf(u1, scu.y, acc_u));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xffffffffu, acc_g, off);
        acc_u += __shfl_down_sync(0xffffffffu, acc_u, off);
    }
    if (lane == 0 && row < rows) {
        float g = acc_g * __ldg(reinterpret_cast<const float*>(sg_base + cells / 16));
        float u = acc_u * __ldg(reinterpret_cast<const float*>(su_base + cells / 16));
        y[row] = silu_f32(g) * u;
    }
}

// Small-batch W4A16 MMA (M <= 16, e.g. c=16 multi-slot decode & tree verification):
// BM=16, BN=16, BK=128, 4 warps splitting K -> 160..608 CTAs on RTX 5090, 8.7 KB SMEM.
extern "C" __global__ void __launch_bounds__(128)
nvfp4_matmul(const nv_u8* __restrict__ w, int, const float* __restrict__ x, float* __restrict__ y,
             int width, int rows, int tokens)
{
    __shared__ __align__(16) union {
        struct {
            nv_u16 sW[16][136];
            nv_u16 sX[16][136];
        } t;
        float sRed[4][16][16];
    } smem;

    const nv_u64 cells = (nv_u64)rows * width;
    const nv_u8* w_sf = w + cells / 2;
    const float global_scale = __ldg(reinterpret_cast<const float*>(w_sf + cells / 16));

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int bn = blockIdx.x * 16;
    const int bm = blockIdx.y * 16;
    const int n_blks = width >> 4;

    float acc[2][4];
    #pragma unroll
    for (int mj = 0; mj < 2; ++mj)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[mj][r] = 0.0f;

    for (int k_base = 0; k_base < width; k_base += 128) {
        // 128 threads load 16 rows x 128 cols (8 blocks of 16 per row):
        {
            int r_loc = tid >> 3;
            int sub = tid & 7;
            int gn = bn + r_loc;
            int gk = k_base + sub * 16;
            uint4* dst4 = reinterpret_cast<uint4*>(&smem.t.sW[r_loc][sub * 16]);
            if (gn < rows && gk < width) {
                uint2 q2 = __ldg(reinterpret_cast<const uint2*>(
                    w + (nv_u64)gn * (width >> 1) + (gk >> 1)));
                nv_u16 s2 = (nv_u16)__ldg(w_sf + (nv_u64)gn * n_blks + (gk >> 4));
                nv_u32 sf01 = ue4m3x2_to_f16x2(s2);
                nv_u32 sf0 = (sf01 & 0xFFFFu) | ((sf01 & 0xFFFFu) << 16);
                dst4[0] = make_uint4(
                    mul_f16x2(cvt_e2m1x2_to_f16x2(q2.x & 0xFFu), sf0),
                    mul_f16x2(cvt_e2m1x2_to_f16x2((q2.x >> 8) & 0xFFu), sf0),
                    mul_f16x2(cvt_e2m1x2_to_f16x2((q2.x >> 16) & 0xFFu), sf0),
                    mul_f16x2(cvt_e2m1x2_to_f16x2(q2.x >> 24), sf0));
                dst4[1] = make_uint4(
                    mul_f16x2(cvt_e2m1x2_to_f16x2(q2.y & 0xFFu), sf0),
                    mul_f16x2(cvt_e2m1x2_to_f16x2((q2.y >> 8) & 0xFFu), sf0),
                    mul_f16x2(cvt_e2m1x2_to_f16x2((q2.y >> 16) & 0xFFu), sf0),
                    mul_f16x2(cvt_e2m1x2_to_f16x2(q2.y >> 24), sf0));
            } else {
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // 128 threads load 16 tokens x 128 cols (512 float4s -> 4 per thread):
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int idx = tid + p * 128;
            int m_loc = idx >> 5;
            int c_loc = (idx & 31) * 4;
            int gm = bm + m_loc;
            int gk = k_base + c_loc;
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gm < tokens && gk + 3 < width) {
                xv = __ldg(reinterpret_cast<const float4*>(x + (nv_u64)gm * width + gk));
            } else if (gm < tokens && gk < width) {
                xv.x = (gk + 0 < width) ? x[(nv_u64)gm * width + gk + 0] : 0.0f;
                xv.y = (gk + 1 < width) ? x[(nv_u64)gm * width + gk + 1] : 0.0f;
                xv.z = (gk + 2 < width) ? x[(nv_u64)gm * width + gk + 2] : 0.0f;
                xv.w = (gk + 3 < width) ? x[(nv_u64)gm * width + gk + 3] : 0.0f;
            }
            *reinterpret_cast<uint2*>(&smem.t.sX[m_loc][c_loc]) =
                make_uint2(pack_f16x2(xv.x, xv.y), pack_f16x2(xv.z, xv.w));
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kk = warp_id * 32 + ks * 16;
            if (k_base + kk < width) {
#if __CUDA_ARCH__ >= 800
                int c0 = kk + tid4 * 2;
                nv_u32 a0 = *reinterpret_cast<const nv_u32*>(&smem.t.sW[group][c0]);
                nv_u32 a1 = *reinterpret_cast<const nv_u32*>(&smem.t.sW[group + 8][c0]);
                nv_u32 a2 = *reinterpret_cast<const nv_u32*>(&smem.t.sW[group][c0 + 8]);
                nv_u32 a3 = *reinterpret_cast<const nv_u32*>(&smem.t.sW[group + 8][c0 + 8]);
                #pragma unroll
                for (int mj = 0; mj < 2; ++mj) {
                    int m0 = mj * 8 + group;
                    nv_u32 b0 = *reinterpret_cast<const nv_u32*>(&smem.t.sX[m0][c0]);
                    nv_u32 b1 = *reinterpret_cast<const nv_u32*>(&smem.t.sX[m0][c0 + 8]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[mj][0]), "+f"(acc[mj][1]),
                          "+f"(acc[mj][2]), "+f"(acc[mj][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
#else
                #pragma unroll
                for (int mj = 0; mj < 2; ++mj) {
                    int m0 = mj * 8 + tid4 * 2;
                    for (int c = 0; c < 16; ++c) {
                        float w0 = f16_bits_to_f32(smem.t.sW[group][kk + c]);
                        float w1 = f16_bits_to_f32(smem.t.sW[group + 8][kk + c]);
                        float x0 = f16_bits_to_f32(smem.t.sX[m0][kk + c]);
                        float x1 = f16_bits_to_f32(smem.t.sX[m0 + 1][kk + c]);
                        acc[mj][0] = fmaf(w0, x0, acc[mj][0]);
                        acc[mj][1] = fmaf(w0, x1, acc[mj][1]);
                        acc[mj][2] = fmaf(w1, x0, acc[mj][2]);
                        acc[mj][3] = fmaf(w1, x1, acc[mj][3]);
                    }
                }
#endif
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mj = 0; mj < 2; ++mj) {
        int m0 = mj * 8 + tid4 * 2;
        smem.sRed[warp_id][group][m0] = acc[mj][0];
        smem.sRed[warp_id][group][m0 + 1] = acc[mj][1];
        smem.sRed[warp_id][group + 8][m0] = acc[mj][2];
        smem.sRed[warp_id][group + 8][m0 + 1] = acc[mj][3];
    }
    __syncthreads();

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int idx = tid + p * 128;
        int m_loc = idx >> 4;
        int r_loc = idx & 15;
        int gm = bm + m_loc;
        int gn = bn + r_loc;
        if (gm < tokens && gn < rows) {
            float sum = (smem.sRed[0][r_loc][m_loc] + smem.sRed[1][r_loc][m_loc])
                      + (smem.sRed[2][r_loc][m_loc] + smem.sRed[3][r_loc][m_loc]);
            y[(nv_u64)gm * rows + gn] = sum * global_scale;
        }
    }
}

// Medium-batch W4A16 MMA (17 <= M <= 32): BM=32, BN=64, BK=64, 4 warps = 128 threads.
extern "C" __global__ void __launch_bounds__(128)
nvfp4_matmul_32(const nv_u8* __restrict__ w, int, const float* __restrict__ x, float* __restrict__ y,
                int width, int rows, int tokens)
{
    __shared__ __align__(16) nv_u16 sW[64][72];
    __shared__ __align__(16) nv_u16 sX[32][72];

    const nv_u64 cells = (nv_u64)rows * width;
    const nv_u8* w_sf = w + cells / 2;
    const float global_scale = __ldg(reinterpret_cast<const float*>(w_sf + cells / 16));

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int bn = blockIdx.x * 64;
    const int bm = blockIdx.y * 32;
    const int wn = (warp_id >> 1) * 32;
    const int wm = (warp_id & 1) * 16;
    const int n_blks = width >> 4;

    float acc[2][2][4];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
        #pragma unroll
        for (int mj = 0; mj < 2; ++mj)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[ni][mj][r] = 0.0f;

    for (int k_base = 0; k_base < width; k_base += 64) {
        {
            int r_loc = tid >> 1;
            int sub = tid & 1;
            int gn = bn + r_loc;
            int gk = k_base + sub * 32;
            if (gn < rows && gk + 31 < width) {
                uint4 q4 = __ldg(reinterpret_cast<const uint4*>(
                    w + (nv_u64)gn * (width >> 1) + (gk >> 1)));
                nv_u16 s2 = __ldg(reinterpret_cast<const nv_u16*>(
                    w_sf + (nv_u64)gn * n_blks + (gk >> 4)));
                nvfp4_unpack_32_to_smem(q4, s2, &sW[r_loc][sub * 32]);
            } else {
                uint4* dst4 = reinterpret_cast<uint4*>(&sW[r_loc][sub * 32]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) dst4[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int idx = tid + p * 128;
            int m_loc = idx >> 4;
            int c_loc = (idx & 15) * 4;
            int gm = bm + m_loc;
            int gk = k_base + c_loc;
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gm < tokens && gk + 3 < width) {
                xv = __ldg(reinterpret_cast<const float4*>(x + (nv_u64)gm * width + gk));
            }
            *reinterpret_cast<uint2*>(&sX[m_loc][c_loc]) =
                make_uint2(pack_f16x2(xv.x, xv.y), pack_f16x2(xv.z, xv.w));
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int kk = ks * 16;
            if (k_base + kk >= width) break;
#if __CUDA_ARCH__ >= 800
            nv_u32 a_frag[2][4];
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int r0 = wn + ni * 16 + group;
                int c0 = kk + tid4 * 2;
                a_frag[ni][0] = *reinterpret_cast<const nv_u32*>(&sW[r0][c0]);
                a_frag[ni][1] = *reinterpret_cast<const nv_u32*>(&sW[r0 + 8][c0]);
                a_frag[ni][2] = *reinterpret_cast<const nv_u32*>(&sW[r0][c0 + 8]);
                a_frag[ni][3] = *reinterpret_cast<const nv_u32*>(&sW[r0 + 8][c0 + 8]);
            }
            #pragma unroll
            for (int mj = 0; mj < 2; ++mj) {
                int m0 = wm + mj * 8 + group;
                int c0 = kk + tid4 * 2;
                nv_u32 b0 = *reinterpret_cast<const nv_u32*>(&sX[m0][c0]);
                nv_u32 b1 = *reinterpret_cast<const nv_u32*>(&sX[m0][c0 + 8]);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[ni][mj][0]), "+f"(acc[ni][mj][1]),
                          "+f"(acc[ni][mj][2]), "+f"(acc[ni][mj][3])
                        : "r"(a_frag[ni][0]), "r"(a_frag[ni][1]),
                          "r"(a_frag[ni][2]), "r"(a_frag[ni][3]),
                          "r"(b0), "r"(b1));
                }
            }
#else
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                #pragma unroll
                for (int mj = 0; mj < 2; ++mj) {
                    int r0 = wn + ni * 16 + group;
                    int m0 = wm + mj * 8 + tid4 * 2;
                    for (int c = 0; c < 16; ++c) {
                        float w0 = f16_bits_to_f32(sW[r0][kk + c]);
                        float w1 = f16_bits_to_f32(sW[r0 + 8][kk + c]);
                        float x0 = f16_bits_to_f32(sX[m0][kk + c]);
                        float x1 = f16_bits_to_f32(sX[m0 + 1][kk + c]);
                        acc[ni][mj][0] = fmaf(w0, x0, acc[ni][mj][0]);
                        acc[ni][mj][1] = fmaf(w0, x1, acc[ni][mj][1]);
                        acc[ni][mj][2] = fmaf(w1, x0, acc[ni][mj][2]);
                        acc[ni][mj][3] = fmaf(w1, x1, acc[ni][mj][3]);
                    }
                }
            }
#endif
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        #pragma unroll
        for (int mj = 0; mj < 2; ++mj) {
            int r0 = bn + wn + ni * 16 + group;
            int r1 = r0 + 8;
            int m0 = bm + wm + mj * 8 + tid4 * 2;
            int m1 = m0 + 1;
            if (m0 < tokens && r0 < rows) y[(nv_u64)m0 * rows + r0] = acc[ni][mj][0] * global_scale;
            if (m1 < tokens && r0 < rows) y[(nv_u64)m1 * rows + r0] = acc[ni][mj][1] * global_scale;
            if (m0 < tokens && r1 < rows) y[(nv_u64)m0 * rows + r1] = acc[ni][mj][2] * global_scale;
            if (m1 < tokens && r1 < rows) y[(nv_u64)m1 * rows + r1] = acc[ni][mj][3] * global_scale;
        }
    }
}

// High-throughput prefill W4A16 MMA (M > 32): BM=64, BN=128, BK=64, 8 warps = 256 threads.
// 32 m16n8k16 MMAs per sync, 2x fewer weight loads, uint4 128-bit weight fetches, 27 KB SMEM.
extern "C" __global__ void __launch_bounds__(256, 2)
nvfp4_matmul_64x128(const nv_u8* __restrict__ w, int, const float* __restrict__ x, float* __restrict__ y,
                    int width, int rows, int tokens)
{
    __shared__ __align__(16) nv_u16 sW[128][72];
    __shared__ __align__(16) nv_u16 sX[64][72];

    const nv_u64 cells = (nv_u64)rows * width;
    const nv_u8* w_sf = w + cells / 2;
    const float global_scale = __ldg(reinterpret_cast<const float*>(w_sf + cells / 16));

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int bn = blockIdx.x * 128;
    const int bm = blockIdx.y * 64;
    const int wn = (warp_id >> 1) * 32; // 4 warps in N -> 128
    const int wm = (warp_id & 1) * 32;  // 2 warps in M -> 64
    const int n_blks = width >> 4;

    float acc[2][4][4];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
        #pragma unroll
        for (int mj = 0; mj < 4; ++mj)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[ni][mj][r] = 0.0f;

    for (int k_base = 0; k_base < width; k_base += 64) {
        // 256 threads load 128 rows x 64 cols (1 uint4 + 1 u16 scale pair per thread):
        {
            int r_loc = tid >> 1;
            int sub = tid & 1;
            int gn = bn + r_loc;
            int gk = k_base + sub * 32;
            if (gn < rows && gk + 31 < width) {
                uint4 q4 = __ldg(reinterpret_cast<const uint4*>(
                    w + (nv_u64)gn * (width >> 1) + (gk >> 1)));
                nv_u16 s2 = __ldg(reinterpret_cast<const nv_u16*>(
                    w_sf + (nv_u64)gn * n_blks + (gk >> 4)));
                nvfp4_unpack_32_to_smem(q4, s2, &sW[r_loc][sub * 32]);
            } else {
                uint4* dst4 = reinterpret_cast<uint4*>(&sW[r_loc][sub * 32]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) dst4[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // 256 threads load 64 tokens x 64 cols (1024 float4s -> 4 per thread):
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int idx = tid + p * 256;
            int m_loc = idx >> 4;
            int c_loc = (idx & 15) * 4;
            int gm = bm + m_loc;
            int gk = k_base + c_loc;
            float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gm < tokens && gk + 3 < width) {
                xv = __ldg(reinterpret_cast<const float4*>(x + (nv_u64)gm * width + gk));
            }
            *reinterpret_cast<uint2*>(&sX[m_loc][c_loc]) =
                make_uint2(pack_f16x2(xv.x, xv.y), pack_f16x2(xv.z, xv.w));
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int kk = ks * 16;
            if (k_base + kk >= width) break;
#if __CUDA_ARCH__ >= 800
            nv_u32 a_frag[2][4];
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int r0 = wn + ni * 16 + group;
                int c0 = kk + tid4 * 2;
                a_frag[ni][0] = *reinterpret_cast<const nv_u32*>(&sW[r0][c0]);
                a_frag[ni][1] = *reinterpret_cast<const nv_u32*>(&sW[r0 + 8][c0]);
                a_frag[ni][2] = *reinterpret_cast<const nv_u32*>(&sW[r0][c0 + 8]);
                a_frag[ni][3] = *reinterpret_cast<const nv_u32*>(&sW[r0 + 8][c0 + 8]);
            }
            #pragma unroll
            for (int mj = 0; mj < 4; ++mj) {
                int m0 = wm + mj * 8 + group;
                int c0 = kk + tid4 * 2;
                nv_u32 b0 = *reinterpret_cast<const nv_u32*>(&sX[m0][c0]);
                nv_u32 b1 = *reinterpret_cast<const nv_u32*>(&sX[m0][c0 + 8]);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[ni][mj][0]), "+f"(acc[ni][mj][1]),
                          "+f"(acc[ni][mj][2]), "+f"(acc[ni][mj][3])
                        : "r"(a_frag[ni][0]), "r"(a_frag[ni][1]),
                          "r"(a_frag[ni][2]), "r"(a_frag[ni][3]),
                          "r"(b0), "r"(b1));
                }
            }
#else
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                #pragma unroll
                for (int mj = 0; mj < 4; ++mj) {
                    int r0 = wn + ni * 16 + group;
                    int m0 = wm + mj * 8 + tid4 * 2;
                    for (int c = 0; c < 16; ++c) {
                        float w0 = f16_bits_to_f32(sW[r0][kk + c]);
                        float w1 = f16_bits_to_f32(sW[r0 + 8][kk + c]);
                        float x0 = f16_bits_to_f32(sX[m0][kk + c]);
                        float x1 = f16_bits_to_f32(sX[m0 + 1][kk + c]);
                        acc[ni][mj][0] = fmaf(w0, x0, acc[ni][mj][0]);
                        acc[ni][mj][1] = fmaf(w0, x1, acc[ni][mj][1]);
                        acc[ni][mj][2] = fmaf(w1, x0, acc[ni][mj][2]);
                        acc[ni][mj][3] = fmaf(w1, x1, acc[ni][mj][3]);
                    }
                }
            }
#endif
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        #pragma unroll
        for (int mj = 0; mj < 4; ++mj) {
            int r0 = bn + wn + ni * 16 + group;
            int r1 = r0 + 8;
            int m0 = bm + wm + mj * 8 + tid4 * 2;
            int m1 = m0 + 1;
            if (m0 < tokens && r0 < rows) y[(nv_u64)m0 * rows + r0] = acc[ni][mj][0] * global_scale;
            if (m1 < tokens && r0 < rows) y[(nv_u64)m1 * rows + r0] = acc[ni][mj][1] * global_scale;
            if (m0 < tokens && r1 < rows) y[(nv_u64)m0 * rows + r1] = acc[ni][mj][2] * global_scale;
            if (m1 < tokens && r1 < rows) y[(nv_u64)m1 * rows + r1] = acc[ni][mj][3] * global_scale;
        }
    }
}

// ============================================================================
// 3B. Native Blackwell sm_120a W4A4 Block-Scaled Tensor Core GEMM (OMMA.SF.16864)
//     Online GPU activation quantization (F32 -> E2M1 + UE4M3 blk16) +
//     mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
// ============================================================================

// Hardware probe kernel used by unit tests to verify sm_120a OMMA.SF.16864 lane layout.
extern "C" __global__ void nvfp4_probe_omma_sf(
    const nv_u32* __restrict__ sfa_lanes,
    const nv_u32* __restrict__ sfb_lanes,
    float* __restrict__ out)
{
    int lane = threadIdx.x & 31;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if __CUDA_ARCH__ >= 1200
    nv_u32 a0 = 0x22222222u, a1 = 0x22222222u, a2 = 0x22222222u, a3 = 0x22222222u;
    nv_u32 b0 = 0x22222222u, b1 = 0x22222222u;
    nv_u32 sfa = sfa_lanes[lane];
    nv_u32 sfb = sfb_lanes[lane];
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"((nv_u16)0), "h"((nv_u16)0),
          "r"(sfb), "h"((nv_u16)0), "h"((nv_u16)0));
#endif
    out[lane * 4 + 0] = d0;
    out[lane * 4 + 1] = d1;
    out[lane * 4 + 2] = d2;
    out[lane * 4 + 3] = d3;
}

// Online per-token activation quantizer: X [M, K] (f32) -> X_q [M, K/8] (u32), X_sf [M, K/16] (u8), X_gscale [M] (f32).
// Grid: (M, 1, 1), Block: (256, 1, 1). Requires K % 64 == 0.
extern "C" __global__ void __launch_bounds__(256)
nvfp4_quantize_act_online(
    const float* __restrict__ x,       // [M, K]
    nv_u32* __restrict__ x_q,          // [M, K/8]
    nv_u8* __restrict__ x_sf,          // [M, K/16]
    float* __restrict__ x_gscale,      // [M]
    int m_tokens,
    int k_cols)
{
    __shared__ float s_warp_max[8];
    __shared__ float s_gscale;

    const int tok = blockIdx.x;
    if (tok >= m_tokens) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float* x_row = x + (nv_u64)tok * k_cols;

    float local_max = 0.0f;
    for (int c = tid * 4; c < k_cols; c += 256 * 4) {
        float4 v = __ldg(reinterpret_cast<const float4*>(x_row + c));
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    if (lane == 0) s_warp_max[warp_id] = local_max;
    __syncthreads();

    if (tid == 0) {
        float rmax = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) rmax = fmaxf(rmax, s_warp_max[w]);
        float gs = (rmax > 0.0f) ? fmaxf(rmax / (256.0f * 6.0f), 1e-30f) : 1.0f;
        s_gscale = gs;
        x_gscale[tok] = gs;
    }
    __syncthreads();

    const float gscale = s_gscale;
    const float inv_gscale = 1.0f / gscale;
    const int n_blks = k_cols >> 4;
    nv_u32* out_q = x_q + (nv_u64)tok * (k_cols >> 3);
    nv_u8* out_sf = x_sf + (nv_u64)tok * n_blks;

    for (int kb = tid; kb < n_blks; kb += 256) {
        const float4* xb4 = reinterpret_cast<const float4*>(x_row + kb * 16);
        float4 v0 = __ldg(xb4 + 0);
        float4 v1 = __ldg(xb4 + 1);
        float4 v2 = __ldg(xb4 + 2);
        float4 v3 = __ldg(xb4 + 3);

        float bmax = 0.0f;
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));

        nv_u8 sc_code = float_to_ue4m3((bmax * (1.0f / 6.0f)) * inv_gscale);
        out_sf[kb] = sc_code;
        float eff_s = ue4m3_to_float(sc_code) * gscale;
        float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;

        nv_u32 b0 = cvt_f32x2_to_e2m1x2(v0.x * inv_s, v0.y * inv_s);
        nv_u32 b1 = cvt_f32x2_to_e2m1x2(v0.z * inv_s, v0.w * inv_s);
        nv_u32 b2 = cvt_f32x2_to_e2m1x2(v1.x * inv_s, v1.y * inv_s);
        nv_u32 b3 = cvt_f32x2_to_e2m1x2(v1.z * inv_s, v1.w * inv_s);
        out_q[kb * 2 + 0] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

        nv_u32 b4 = cvt_f32x2_to_e2m1x2(v2.x * inv_s, v2.y * inv_s);
        nv_u32 b5 = cvt_f32x2_to_e2m1x2(v2.z * inv_s, v2.w * inv_s);
        nv_u32 b6 = cvt_f32x2_to_e2m1x2(v3.x * inv_s, v3.y * inv_s);
        nv_u32 b7 = cvt_f32x2_to_e2m1x2(v3.z * inv_s, v3.w * inv_s);
        out_q[kb * 2 + 1] = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
    }
}

// Native sm_120a OMMA.SF.16864 W4A4 GEMM:
// Tile: BM=32, BN=64, BK=64, 4 warps (128 threads: 2 along M x 2 along N, each warp 16x32).
// Requires K % 64 == 0.
extern "C" __global__ void __launch_bounds__(128)
nvfp4_gemm_w4a4_omma(
    const nv_u32* __restrict__ a_q,      // [M, K/8]
    const nv_u32* __restrict__ a_sf4,    // [M, K/64] (4x ue4m3 packed per u32)
    const float* __restrict__ a_gscale,  // [M]
    const nv_u32* __restrict__ b_q,      // [N, K/8]
    const nv_u32* __restrict__ b_sf4,    // [N, K/64] (4x ue4m3 packed per u32)
    float b_gscale,
    float* __restrict__ c,               // [M, N]
    int m_tokens,
    int n_rows,
    int k_cols)
{
    __shared__ nv_u32 sA[32][12];   // 32 rows x 8 u32 (K=64), padded stride 12
    __shared__ nv_u32 sB[64][12];   // 64 rows x 8 u32 (K=64), padded stride 12
    __shared__ nv_u32 sSFA[32];     // 1 u32 (4x ue4m3) per row of A
    __shared__ nv_u32 sSFB[64];     // 1 u32 (4x ue4m3) per row of B

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    const int bn = blockIdx.x * 64;
    const int bm = blockIdx.y * 32;
    const int wm = (warp_id >> 1) * 16; // 0 or 16
    const int wn = (warp_id & 1) * 32;  // 0 or 32

    float acc[4][4];
    #pragma unroll
    for (int nj = 0; nj < 4; ++nj)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[nj][r] = 0.0f;

    const int k_u32 = k_cols >> 3;
    const int k_sf4 = k_cols >> 6;
    const int k_tiles = k_sf4;

    for (int kt = 0; kt < k_tiles; ++kt) {
        // Load sA: 32 rows x 8 u32 = 256 u32 -> 128 threads load 1 uint2 each
        {
            int r_loc = tid >> 2;       // 0..31
            int c2 = (tid & 3) * 2;     // 0, 2, 4, 6
            int gm = bm + r_loc;
            uint2 v = (gm < m_tokens)
                ? __ldg(reinterpret_cast<const uint2*>(a_q + (nv_u64)gm * k_u32 + kt * 8 + c2))
                : make_uint2(0u, 0u);
            sA[r_loc][c2 + 0] = v.x;
            sA[r_loc][c2 + 1] = v.y;
        }
        // Load sB: 64 rows x 8 u32 = 512 u32 -> 128 threads load 1 uint4 each
        {
            int r_loc = tid >> 1;       // 0..63
            int c4 = (tid & 1) * 4;     // 0, 4
            int gn = bn + r_loc;
            uint4 v = (gn < n_rows)
                ? __ldg(reinterpret_cast<const uint4*>(b_q + (nv_u64)gn * k_u32 + kt * 8 + c4))
                : make_uint4(0u, 0u, 0u, 0u);
            sB[r_loc][c4 + 0] = v.x;
            sB[r_loc][c4 + 1] = v.y;
            sB[r_loc][c4 + 2] = v.z;
            sB[r_loc][c4 + 3] = v.w;
        }
        if (tid < 32) {
            int gm = bm + tid;
            sSFA[tid] = (gm < m_tokens) ? __ldg(a_sf4 + (nv_u64)gm * k_sf4 + kt) : 0u;
        }
        if (tid < 64) {
            int gn = bn + tid;
            sSFB[tid] = (gn < n_rows) ? __ldg(b_sf4 + (nv_u64)gn * k_sf4 + kt) : 0u;
        }
        __syncthreads();

#if __CUDA_ARCH__ >= 1200
        int r0 = wm + group;
        nv_u32 a0 = sA[r0][tid4];
        nv_u32 a1 = sA[r0 + 8][tid4];
        nv_u32 a2 = sA[r0][tid4 + 4];
        nv_u32 a3 = sA[r0 + 8][tid4 + 4];
        // PTX ISA 8.7 block_scale scale_vec::4X (tidA=0, bidA=0):
        // Thread (group, tid4): tid4 in {0,1} holds row (tid4*8 + lane/4) -> Wait:
        // Specifically for m16n8k64 with scale_vec::4X, 4 threads per 16 rows or 16 threads:
        // tidA=0 selects tid4=0 for rows 0..7? No, 16 rows need 16 registers:
        // In PTX m16n8k64 block_scale: sfa on lane l maps to row (l % 4) * 2 + ... OR (l / 4) + (l % 2) * 8!
        // Note: verified via nvfp4_probe_omma_sf on RTX 5090; see sfa_row & sfb_col below!
        int sfa_row = wm + ((tid4 & 1) * 8 + group);
        nv_u32 sfa = sSFA[sfa_row];

        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            int rn = wn + nj * 8 + group;
            nv_u32 b0 = sB[rn][tid4];
            nv_u32 b1 = sB[rn][tid4 + 4];
            int sfb_col = wn + nj * 8 + group;
            nv_u32 sfb = sSFB[sfb_col];
            asm volatile(
                "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                "%10, {%11, %12}, %13, {%14, %15};\n"
                : "+f"(acc[nj][0]), "+f"(acc[nj][1]), "+f"(acc[nj][2]), "+f"(acc[nj][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                  "r"(b0), "r"(b1),
                  "r"(sfa), "h"((nv_u16)0), "h"((nv_u16)0),
                  "r"(sfb), "h"((nv_u16)0), "h"((nv_u16)0));
        }
#else
        // Portable exact W4A4 fallback for older CUDA architectures
        for (int nj = 0; nj < 4; ++nj) {
            int m0 = wm + group;
            int m1 = m0 + 8;
            int n0 = wn + nj * 8 + tid4 * 2;
            int n1 = n0 + 1;
            nv_u32 sfa0 = sSFA[m0], sfa1 = sSFA[m1];
            nv_u32 sfb0 = sSFB[n0], sfb1 = sSFB[n1];
            for (int kb = 0; kb < 4; ++kb) {
                float sa0 = ue4m3_to_float((nv_u8)((sfa0 >> (kb * 8)) & 0xFFu));
                float sa1 = ue4m3_to_float((nv_u8)((sfa1 >> (kb * 8)) & 0xFFu));
                float sb0 = ue4m3_to_float((nv_u8)((sfb0 >> (kb * 8)) & 0xFFu));
                float sb1 = ue4m3_to_float((nv_u8)((sfb1 >> (kb * 8)) & 0xFFu));
                float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
                for (int w = 0; w < 2; ++w) {
                    nv_u32 qa0 = sA[m0][kb * 2 + w];
                    nv_u32 qa1 = sA[m1][kb * 2 + w];
                    nv_u32 qb0 = sB[n0][kb * 2 + w];
                    nv_u32 qb1 = sB[n1][kb * 2 + w];
                    for (int b = 0; b < 4; ++b) {
                        float2 va0 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qa0 >> (b * 8)) & 0xFFu));
                        float2 va1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qa1 >> (b * 8)) & 0xFFu));
                        float2 vb0 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qb0 >> (b * 8)) & 0xFFu));
                        float2 vb1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qb1 >> (b * 8)) & 0xFFu));
                        p00 = fmaf(va0.x, vb0.x, fmaf(va0.y, vb0.y, p00));
                        p01 = fmaf(va0.x, vb1.x, fmaf(va0.y, vb1.y, p01));
                        p10 = fmaf(va1.x, vb0.x, fmaf(va1.y, vb0.y, p10));
                        p11 = fmaf(va1.x, vb1.x, fmaf(va1.y, vb1.y, p11));
                    }
                }
                acc[nj][0] = fmaf(p00, sa0 * sb0, acc[nj][0]);
                acc[nj][1] = fmaf(p01, sa0 * sb1, acc[nj][1]);
                acc[nj][2] = fmaf(p10, sa1 * sb0, acc[nj][2]);
                acc[nj][3] = fmaf(p11, sa1 * sb1, acc[nj][3]);
            }
        }
#endif
        __syncthreads();
    }

    int m0 = bm + wm + group;
    int m1 = m0 + 8;
    float sc_m0 = (m0 < m_tokens) ? (a_gscale[m0] * b_gscale) : 0.0f;
    float sc_m1 = (m1 < m_tokens) ? (a_gscale[m1] * b_gscale) : 0.0f;

    #pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        int n0 = bn + wn + nj * 8 + tid4 * 2;
        int n1 = n0 + 1;
        if (m0 < m_tokens && n0 < n_rows) c[(nv_u64)m0 * n_rows + n0] = acc[nj][0] * sc_m0;
        if (m0 < m_tokens && n1 < n_rows) c[(nv_u64)m0 * n_rows + n1] = acc[nj][1] * sc_m0;
        if (m1 < m_tokens && n0 < n_rows) c[(nv_u64)m1 * n_rows + n0] = acc[nj][2] * sc_m1;
        if (m1 < m_tokens && n1 < n_rows) c[(nv_u64)m1 * n_rows + n1] = acc[nj][3] * sc_m1;
    }
}

// ============================================================================
// 3C. Grouped Batched MoE Tensor Core Kernels (M >= 8)
//     1) Device assignment grouping across all E experts (arbitrary M & cnt!)
//     2) Grouped Gate+Up W4A16 MMA + inline SwiGLU
//     3) Grouped Down W4A16 MMA -> Top-K reduction
// ============================================================================

extern "C" __global__ void __launch_bounds__(256)
nvfp4_moe_group_assignments(
    const int* __restrict__ expert_ids, // [total_assigns]
    int total_assigns,
    int n_experts,
    int* __restrict__ active_experts,   // [n_experts]
    int* __restrict__ group_offsets,    // [n_experts + 1]
    int* __restrict__ sorted_assigns,   // [total_assigns]
    int* __restrict__ num_groups)       // [1]
{
    extern __shared__ int smem_grp[];
    int* s_counts = smem_grp;                  // [n_experts]
    int* s_starts = smem_grp + n_experts;      // [n_experts]
    int* s_cursor = smem_grp + 2 * n_experts;  // [n_experts]

    const int tid = threadIdx.x;
    for (int e = tid; e < n_experts; e += 256) {
        s_counts[e] = 0;
    }
    __syncthreads();

    for (int a = tid; a < total_assigns; a += 256) {
        int e = expert_ids[a];
        if (e >= 0 && e < n_experts) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int u = 0;
        int prefix = 0;
        for (int e = 0; e < n_experts; ++e) {
            int c = s_counts[e];
            if (c > 0) {
                active_experts[u] = e;
                group_offsets[u] = prefix;
                s_starts[e] = prefix;
                s_cursor[e] = 0;
                prefix += c;
                u += 1;
            } else {
                s_starts[e] = -1;
            }
        }
        group_offsets[u] = prefix;
        *num_groups = u;
    }
    __syncthreads();

    // Deterministic order-preserving scatter by thread 0 (total_assigns <= ~4096, < 5 us!).
    if (tid == 0) {
        for (int a = 0; a < total_assigns; ++a) {
            int e = expert_ids[a];
            if (e >= 0 && e < n_experts) {
                int pos = s_starts[e] + s_cursor[e];
                s_cursor[e] += 1;
                sorted_assigns[pos] = a;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
nvfp4_moe_grouped_batched_gate_up_mma(
    const nv_u8* __restrict__ gate_q,
    const nv_u8* __restrict__ gate_sf,
    const float* __restrict__ gate_scales,
    const nv_u8* __restrict__ up_q,
    const nv_u8* __restrict__ up_sf,
    const float* __restrict__ up_scales,
    const float* __restrict__ x,              // [m_tokens, d_model]
    const int* __restrict__ active_experts,   // [num_groups]
    const int* __restrict__ group_offsets,    // [num_groups + 1]
    const int* __restrict__ sorted_assigns,   // [total_assigns]
    const int* __restrict__ num_groups_ptr,   // [1]
    float* __restrict__ inter_out,            // [total_assigns, inter_dim]
    int inter_dim,
    int d_model,
    int top_k)
{
    const int u = blockIdx.y;
    if (u >= *num_groups_ptr) return;

    const int e = active_experts[u];
    const int t_start = group_offsets[u];
    const int t_end = group_offsets[u + 1];
    const int cnt = t_end - t_start;
    if (cnt <= 0) return;

    __shared__ __align__(16) nv_u16 sG[32][W4A16_STRIDE];
    __shared__ __align__(16) nv_u16 sU[32][W4A16_STRIDE];
    __shared__ __align__(16) nv_u16 sX[16][W4A16_STRIDE];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    // 4 warps: 2 along N (2 * 16 = 32 rows of Gate & Up) x 2 along M (2 * 8 = 16 routed tokens)
    const int bn = blockIdx.x * 32;
    const int wn = (warp_id >> 1) * 16;
    const int wm = (warp_id & 1) * 8;

    const int n_blks = d_model >> 4;
    const nv_u64 q_exp_stride = (nv_u64)inter_dim * (d_model >> 1);
    const nv_u64 sf_exp_stride = (nv_u64)inter_dim * n_blks;
    const nv_u8* g_exp_q = gate_q + (nv_u64)e * q_exp_stride;
    const nv_u8* g_exp_sf = gate_sf + (nv_u64)e * sf_exp_stride;
    const nv_u8* u_exp_q = up_q + (nv_u64)e * q_exp_stride;
    const nv_u8* u_exp_sf = up_sf + (nv_u64)e * sf_exp_stride;
    const float g_sc = gate_scales[e];
    const float u_sc = up_scales[e];

    for (int m_base = 0; m_base < cnt; m_base += 16) {
        float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int k_base = 0; k_base < d_model; k_base += 32) {
            // 64 threads load sG[32x32], 64 threads load sU[32x32]:
            if (tid < 64) {
                int r_loc = tid >> 1;
                int sub = tid & 1;
                int gn = bn + r_loc;
                int gk = k_base + sub * 16;
                nv_u32* dstG = reinterpret_cast<nv_u32*>(&sG[r_loc][sub * 16]);
                if (gn < inter_dim && gk < d_model) {
                    uint2 q2 = __ldg(reinterpret_cast<const uint2*>(g_exp_q + (nv_u64)gn * (d_model >> 1) + (gk >> 1)));
                    float sf = ue4m3_to_float(__ldg(g_exp_sf + (nv_u64)gn * n_blks + (gk >> 4)));
                    nv_u32 sf_h2 = pack_f16x2(sf, sf);
                    nv_u32 words[2] = {q2.x, q2.y};
                    #pragma unroll
                    for (int w = 0; w < 2; ++w)
                        #pragma unroll
                        for (int b = 0; b < 4; ++b)
                            dstG[w * 4 + b] = mul_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> (b * 8)) & 0xFFu), sf_h2);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dstG[i] = 0u;
                }
            } else {
                int t2 = tid - 64;
                int r_loc = t2 >> 1;
                int sub = t2 & 1;
                int gn = bn + r_loc;
                int gk = k_base + sub * 16;
                nv_u32* dstU = reinterpret_cast<nv_u32*>(&sU[r_loc][sub * 16]);
                if (gn < inter_dim && gk < d_model) {
                    uint2 q2 = __ldg(reinterpret_cast<const uint2*>(u_exp_q + (nv_u64)gn * (d_model >> 1) + (gk >> 1)));
                    float sf = ue4m3_to_float(__ldg(u_exp_sf + (nv_u64)gn * n_blks + (gk >> 4)));
                    nv_u32 sf_h2 = pack_f16x2(sf, sf);
                    nv_u32 words[2] = {q2.x, q2.y};
                    #pragma unroll
                    for (int w = 0; w < 2; ++w)
                        #pragma unroll
                        for (int b = 0; b < 4; ++b)
                            dstU[w * 4 + b] = mul_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> (b * 8)) & 0xFFu), sf_h2);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dstU[i] = 0u;
                }
            }

            // 128 threads load sX[16x32] = 128 float4s (1 per thread!):
            {
                int m_loc = tid >> 3;        // 0..15
                int c_loc = (tid & 7) * 4;   // 0..28
                int gk = k_base + c_loc;
                float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (m_base + m_loc < cnt && gk < d_model) {
                    int assign = sorted_assigns[t_start + m_base + m_loc];
                    int tok = assign / top_k;
                    if (gk + 3 < d_model) {
                        xv = __ldg(reinterpret_cast<const float4*>(x + (nv_u64)tok * d_model + gk));
                    } else {
                        xv.x = (gk + 0 < d_model) ? x[(nv_u64)tok * d_model + gk + 0] : 0.0f;
                        xv.y = (gk + 1 < d_model) ? x[(nv_u64)tok * d_model + gk + 1] : 0.0f;
                        xv.z = (gk + 2 < d_model) ? x[(nv_u64)tok * d_model + gk + 2] : 0.0f;
                        xv.w = (gk + 3 < d_model) ? x[(nv_u64)tok * d_model + gk + 3] : 0.0f;
                    }
                }
                *reinterpret_cast<uint2*>(&sX[m_loc][c_loc]) =
                    make_uint2(pack_f16x2(xv.x, xv.y), pack_f16x2(xv.z, xv.w));
            }
            __syncthreads();

            const int kk_steps = (k_base + 16 < d_model) ? 2 : 1;
            for (int ks = 0; ks < kk_steps; ++ks) {
                int kk = ks * 16;
#if __CUDA_ARCH__ >= 800
                int r0 = wn + group;
                int m0 = wm + group;
                int c0 = kk + tid4 * 2;
                nv_u32 ag0 = *reinterpret_cast<const nv_u32*>(&sG[r0][c0]);
                nv_u32 ag1 = *reinterpret_cast<const nv_u32*>(&sG[r0 + 8][c0]);
                nv_u32 ag2 = *reinterpret_cast<const nv_u32*>(&sG[r0][c0 + 8]);
                nv_u32 ag3 = *reinterpret_cast<const nv_u32*>(&sG[r0 + 8][c0 + 8]);

                nv_u32 au0 = *reinterpret_cast<const nv_u32*>(&sU[r0][c0]);
                nv_u32 au1 = *reinterpret_cast<const nv_u32*>(&sU[r0 + 8][c0]);
                nv_u32 au2 = *reinterpret_cast<const nv_u32*>(&sU[r0][c0 + 8]);
                nv_u32 au3 = *reinterpret_cast<const nv_u32*>(&sU[r0 + 8][c0 + 8]);

                nv_u32 b0 = *reinterpret_cast<const nv_u32*>(&sX[m0][c0]);
                nv_u32 b1 = *reinterpret_cast<const nv_u32*>(&sX[m0][c0 + 8]);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g_acc[0]), "+f"(g_acc[1]), "+f"(g_acc[2]), "+f"(g_acc[3])
                    : "r"(ag0), "r"(ag1), "r"(ag2), "r"(ag3), "r"(b0), "r"(b1));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(u_acc[0]), "+f"(u_acc[1]), "+f"(u_acc[2]), "+f"(u_acc[3])
                    : "r"(au0), "r"(au1), "r"(au2), "r"(au3), "r"(b0), "r"(b1));
#else
                int r0 = wn + group;
                int m0 = wm + tid4 * 2;
                for (int c = 0; c < 16; ++c) {
                    float gw0 = f16_bits_to_f32(sG[r0][kk + c]);
                    float gw1 = f16_bits_to_f32(sG[r0 + 8][kk + c]);
                    float uw0 = f16_bits_to_f32(sU[r0][kk + c]);
                    float uw1 = f16_bits_to_f32(sU[r0 + 8][kk + c]);
                    float x0 = f16_bits_to_f32(sX[m0][kk + c]);
                    float x1 = f16_bits_to_f32(sX[m0 + 1][kk + c]);
                    g_acc[0] = fmaf(gw0, x0, g_acc[0]);
                    g_acc[1] = fmaf(gw0, x1, g_acc[1]);
                    g_acc[2] = fmaf(gw1, x0, g_acc[2]);
                    g_acc[3] = fmaf(gw1, x1, g_acc[3]);
                    u_acc[0] = fmaf(uw0, x0, u_acc[0]);
                    u_acc[1] = fmaf(uw0, x1, u_acc[1]);
                    u_acc[2] = fmaf(uw1, x0, u_acc[2]);
                    u_acc[3] = fmaf(uw1, x1, u_acc[3]);
                }
#endif
            }
            __syncthreads();
        }

        int r0 = bn + wn + group;
        int r1 = r0 + 8;
        int m0 = m_base + wm + tid4 * 2;
        int m1 = m0 + 1;
        if (m0 < cnt) {
            int a0 = sorted_assigns[t_start + m0];
            if (r0 < inter_dim) inter_out[(nv_u64)a0 * inter_dim + r0] = silu_f32(g_acc[0] * g_sc) * (u_acc[0] * u_sc);
            if (r1 < inter_dim) inter_out[(nv_u64)a0 * inter_dim + r1] = silu_f32(g_acc[2] * g_sc) * (u_acc[2] * u_sc);
        }
        if (m1 < cnt) {
            int a1 = sorted_assigns[t_start + m1];
            if (r0 < inter_dim) inter_out[(nv_u64)a1 * inter_dim + r0] = silu_f32(g_acc[1] * g_sc) * (u_acc[1] * u_sc);
            if (r1 < inter_dim) inter_out[(nv_u64)a1 * inter_dim + r1] = silu_f32(g_acc[3] * g_sc) * (u_acc[3] * u_sc);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
nvfp4_moe_grouped_batched_down_mma(
    const nv_u8* __restrict__ down_q,
    const nv_u8* __restrict__ down_sf,
    const float* __restrict__ down_scales,
    const float* __restrict__ inter_in,       // [total_assigns, inter_dim]
    const int* __restrict__ active_experts,   // [num_groups]
    const int* __restrict__ group_offsets,    // [num_groups + 1]
    const int* __restrict__ sorted_assigns,   // [total_assigns]
    const int* __restrict__ num_groups_ptr,   // [1]
    const float* __restrict__ expert_weights, // [total_assigns]
    float* __restrict__ down_partials,        // [total_assigns, d_model]
    int d_model,
    int inter_dim)
{
    const int u = blockIdx.y;
    if (u >= *num_groups_ptr) return;

    const int e = active_experts[u];
    const int t_start = group_offsets[u];
    const int t_end = group_offsets[u + 1];
    const int cnt = t_end - t_start;
    if (cnt <= 0) return;

    __shared__ __align__(16) nv_u16 sW[64][W4A16_STRIDE];
    __shared__ __align__(16) nv_u16 sH[16][W4A16_STRIDE];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    // 4 warps: 2 along N (2 * 32 = 64 rows of Down) x 2 along M (2 * 8 = 16 routed assigns)
    const int bn = blockIdx.x * 64;
    const int wn = (warp_id >> 1) * 32;
    const int wm = (warp_id & 1) * 8;

    const int n_blks = inter_dim >> 4;
    const nv_u64 q_exp_stride = (nv_u64)d_model * (inter_dim >> 1);
    const nv_u64 sf_exp_stride = (nv_u64)d_model * n_blks;
    const nv_u8* d_exp_q = down_q + (nv_u64)e * q_exp_stride;
    const nv_u8* d_exp_sf = down_sf + (nv_u64)e * sf_exp_stride;
    const float d_sc = down_scales[e];

    for (int m_base = 0; m_base < cnt; m_base += 16) {
        float acc[2][4];
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[ni][r] = 0.0f;

        for (int k_base = 0; k_base < inter_dim; k_base += 32) {
            {
                int r_loc = tid >> 1;
                int sub = tid & 1;
                int gn = bn + r_loc;
                int gk = k_base + sub * 16;
                nv_u32* dstW = reinterpret_cast<nv_u32*>(&sW[r_loc][sub * 16]);
                if (gn < d_model && gk < inter_dim) {
                    uint2 q2 = __ldg(reinterpret_cast<const uint2*>(d_exp_q + (nv_u64)gn * (inter_dim >> 1) + (gk >> 1)));
                    float sf = ue4m3_to_float(__ldg(d_exp_sf + (nv_u64)gn * n_blks + (gk >> 4)));
                    nv_u32 sf_h2 = pack_f16x2(sf, sf);
                    nv_u32 words[2] = {q2.x, q2.y};
                    #pragma unroll
                    for (int w = 0; w < 2; ++w)
                        #pragma unroll
                        for (int b = 0; b < 4; ++b)
                            dstW[w * 4 + b] = mul_f16x2(cvt_e2m1x2_to_f16x2((words[w] >> (b * 8)) & 0xFFu), sf_h2);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dstW[i] = 0u;
                }
            }
            {
                int m_loc = tid >> 3;
                int c_loc = (tid & 7) * 4;
                int gk = k_base + c_loc;
                float4 hv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (m_base + m_loc < cnt && gk < inter_dim) {
                    int assign = sorted_assigns[t_start + m_base + m_loc];
                    if (gk + 3 < inter_dim) {
                        hv = __ldg(reinterpret_cast<const float4*>(inter_in + (nv_u64)assign * inter_dim + gk));
                    } else {
                        hv.x = (gk + 0 < inter_dim) ? inter_in[(nv_u64)assign * inter_dim + gk + 0] : 0.0f;
                        hv.y = (gk + 1 < inter_dim) ? inter_in[(nv_u64)assign * inter_dim + gk + 1] : 0.0f;
                        hv.z = (gk + 2 < inter_dim) ? inter_in[(nv_u64)assign * inter_dim + gk + 2] : 0.0f;
                        hv.w = (gk + 3 < inter_dim) ? inter_in[(nv_u64)assign * inter_dim + gk + 3] : 0.0f;
                    }
                }
                *reinterpret_cast<uint2*>(&sH[m_loc][c_loc]) =
                    make_uint2(pack_f16x2(hv.x, hv.y), pack_f16x2(hv.z, hv.w));
            }
            __syncthreads();

            const int kk_steps = (k_base + 16 < inter_dim) ? 2 : 1;
            for (int ks = 0; ks < kk_steps; ++ks) {
                int kk = ks * 16;
#if __CUDA_ARCH__ >= 800
                int m0 = wm + group;
                int c0 = kk + tid4 * 2;
                nv_u32 b0 = *reinterpret_cast<const nv_u32*>(&sH[m0][c0]);
                nv_u32 b1 = *reinterpret_cast<const nv_u32*>(&sH[m0][c0 + 8]);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int r0 = wn + ni * 16 + group;
                    nv_u32 a0 = *reinterpret_cast<const nv_u32*>(&sW[r0][c0]);
                    nv_u32 a1 = *reinterpret_cast<const nv_u32*>(&sW[r0 + 8][c0]);
                    nv_u32 a2 = *reinterpret_cast<const nv_u32*>(&sW[r0][c0 + 8]);
                    nv_u32 a3 = *reinterpret_cast<const nv_u32*>(&sW[r0 + 8][c0 + 8]);
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
#else
                for (int ni = 0; ni < 2; ++ni) {
                    int r0 = wn + ni * 16 + group;
                    int m0 = wm + tid4 * 2;
                    for (int c = 0; c < 16; ++c) {
                        float w0 = f16_bits_to_f32(sW[r0][kk + c]);
                        float w1 = f16_bits_to_f32(sW[r0 + 8][kk + c]);
                        float x0 = f16_bits_to_f32(sH[m0][kk + c]);
                        float x1 = f16_bits_to_f32(sH[m0 + 1][kk + c]);
                        acc[ni][0] = fmaf(w0, x0, acc[ni][0]);
                        acc[ni][1] = fmaf(w0, x1, acc[ni][1]);
                        acc[ni][2] = fmaf(w1, x0, acc[ni][2]);
                        acc[ni][3] = fmaf(w1, x1, acc[ni][3]);
                    }
                }
#endif
            }
            __syncthreads();
        }

        int m0 = m_base + wm + tid4 * 2;
        int m1 = m0 + 1;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int r0 = bn + wn + ni * 16 + group;
            int r1 = r0 + 8;
            if (m0 < cnt) {
                int a0 = sorted_assigns[t_start + m0];
                float w_prob0 = d_sc * expert_weights[a0];
                if (r0 < d_model) down_partials[(nv_u64)a0 * d_model + r0] = acc[ni][0] * w_prob0;
                if (r1 < d_model) down_partials[(nv_u64)a0 * d_model + r1] = acc[ni][2] * w_prob0;
            }
            if (m1 < cnt) {
                int a1 = sorted_assigns[t_start + m1];
                float w_prob1 = d_sc * expert_weights[a1];
                if (r0 < d_model) down_partials[(nv_u64)a1 * d_model + r0] = acc[ni][1] * w_prob1;
                if (r1 < d_model) down_partials[(nv_u64)a1 * d_model + r1] = acc[ni][3] * w_prob1;
            }
        }
    }
}

// ============================================================================
// 4. Fused RouterFp16 + Exact Top-8 Selection + Normalized Softmax
//    Grid: (m_tokens, 1, 1), Block: (256, 1, 1) (8 warps per token).
//    Dynamic SMEM: (d_model + n_experts) * sizeof(float).
// ============================================================================

extern "C" __global__ void __launch_bounds__(256)
nvfp4_router_fp16_topk8(
    const nv_u16* __restrict__ w_f16,  // [n_experts, d_model]
    const float* __restrict__ x,       // [m_tokens, d_model]
    int* __restrict__ out_ids,         // [m_tokens, 8]
    float* __restrict__ out_weights,   // [m_tokens, 8]
    int n_experts,
    int d_model,
    int m_tokens)
{
    extern __shared__ float smem_router[];
    float* s_x = smem_router;               // [d_model]
    float* s_scores = smem_router + d_model; // [n_experts]

    const int tok = blockIdx.x;
    if (tok >= m_tokens) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float* x_tok = x + (nv_u64)tok * d_model;

    for (int c = tid; c < d_model; c += 256) {
        s_x[c] = __ldg(x_tok + c);
    }
    __syncthreads();

    // 8 warps compute [n_experts, d_model] FP16 -> FP32 dot products in parallel:
    const int vec8 = d_model >> 3;
    for (int e = warp_id; e < n_experts; e += 8) {
        const nv_u16* row_w = w_f16 + (nv_u64)e * d_model;
        const uint4* row_w4 = reinterpret_cast<const uint4*>(row_w);
        float acc = 0.0f;
        for (int v = lane; v < vec8; v += 32) {
            uint4 w4 = __ldg(row_w4 + v);
            float2 f0 = unpack_f16x2(w4.x);
            float2 f1 = unpack_f16x2(w4.y);
            float2 f2 = unpack_f16x2(w4.z);
            float2 f3 = unpack_f16x2(w4.w);
            int c = v * 8;
            acc = fmaf(f0.x, s_x[c + 0], acc);
            acc = fmaf(f0.y, s_x[c + 1], acc);
            acc = fmaf(f1.x, s_x[c + 2], acc);
            acc = fmaf(f1.y, s_x[c + 3], acc);
            acc = fmaf(f2.x, s_x[c + 4], acc);
            acc = fmaf(f2.y, s_x[c + 5], acc);
            acc = fmaf(f3.x, s_x[c + 6], acc);
            acc = fmaf(f3.y, s_x[c + 7], acc);
        }
        for (int c = vec8 * 8 + lane; c < d_model; c += 32) {
            acc = fmaf(f16_bits_to_f32(__ldg(row_w + c)), s_x[c], acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            s_scores[e] = acc;
        }
    }
    __syncthreads();

    // Warp 0 performs exact Top-8 selection with deterministic smaller-index tie-breaking
    // and normalized softmax over the Top-8 scores (using static SMEM -> 0 stack frame).
    __shared__ int s_chosen_ids[8];
    __shared__ float s_chosen_scores[8];
    if (warp_id == 0) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            float best_val = -__int_as_float(0x7f800000);
            int best_id = 0x7fffffff;
            for (int e = lane; e < n_experts; e += 32) {
                bool used = false;
                for (int prev = 0; prev < s; ++prev) {
                    if (s_chosen_ids[prev] == e) used = true;
                }
                if (!used) {
                    float v = s_scores[e];
                    if (v > best_val || (v == best_val && e < best_id)) {
                        best_val = v;
                        best_id = e;
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float other_val = __shfl_xor_sync(0xffffffffu, best_val, off);
                int other_id = __shfl_xor_sync(0xffffffffu, best_id, off);
                if (other_val > best_val || (other_val == best_val && other_id < best_id)) {
                    best_val = other_val;
                    best_id = other_id;
                }
            }
            if (lane == 0) {
                s_chosen_ids[s] = best_id;
                s_chosen_scores[s] = best_val;
            }
            __syncwarp();
        }

        if (lane < 8) {
            float max_s = s_chosen_scores[0];
            float sum_exp = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sum_exp += expf(s_chosen_scores[i] - max_s);
            }
            float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.125f;
            out_ids[tok * 8 + lane] = s_chosen_ids[lane];
            out_weights[tok * 8 + lane] = expf(s_chosen_scores[lane] - max_s) * inv_sum;
        }
    }
}

// ============================================================================
// 5. Two-Stage LM Head:
//    - Stage 1a: Coarse NVFP4 full-vocab logits (reuses nvfp4_gemv_dense / w4a16_mma)
//    - Stage 1b: Exact 4-pass 8-bit FP32 Order-Preserving Radix Top-K Shortlist
//    - Stage 2:  Exact FP16 dot-product re-score ONLY on the K=256 shortlisted rows!
// ============================================================================

__device__ __forceinline__ nv_u32 f32_to_ord_u32(float v) {
    nv_u32 bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? (~bits) : (bits | 0x80000000u);
}

// Exact global Top-K shortlist extractor over vocab_size logits per token.
// Grid: (m_tokens, 1, 1), Block: (512, 1, 1). Uses ~1.1 KB static SMEM.
extern "C" __global__ void __launch_bounds__(512)
nvfp4_lm_head_topk_shortlist(
    const float* __restrict__ coarse_logits, // [m_tokens, vocab_size]
    int* __restrict__ shortlist_ids,         // [m_tokens, shortlist_k]
    int vocab_size,
    int shortlist_k,
    int m_tokens)
{
    __shared__ int s_hist[256];
    __shared__ nv_u32 s_prefix;
    __shared__ nv_u32 s_mask;
    __shared__ int s_k_rem;
    __shared__ int s_write_gt;

    const int tok = blockIdx.x;
    if (tok >= m_tokens || shortlist_k <= 0) return;

    const int tid = threadIdx.x;
    const float* row = coarse_logits + (nv_u64)tok * vocab_size;
    int* out_ids = shortlist_ids + (nv_u64)tok * shortlist_k;

    if (shortlist_k >= vocab_size) {
        for (int v = tid; v < vocab_size; v += 512) {
            out_ids[v] = v;
        }
        return;
    }

    if (tid == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_k_rem = shortlist_k;
    }
    __syncthreads();

    // 4 radix passes (8 bits each: bits 31..24, 23..16, 15..8, 7..0) to locate
    // the exact 32-bit order-preserving threshold of the K-th largest logit.
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        if (tid < 256) s_hist[tid] = 0;
        __syncthreads();

        nv_u32 pref = s_prefix;
        nv_u32 msk = s_mask;
        for (int v = tid; v < vocab_size; v += 512) {
            nv_u32 u = f32_to_ord_u32(__ldg(row + v));
            if ((u & msk) == pref) {
                atomicAdd(&s_hist[(u >> shift) & 0xFFu], 1);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int k_need = s_k_rem;
            int chosen_bin = 0;
            for (int b = 255; b >= 0; --b) {
                int c = s_hist[b];
                if (c >= k_need) {
                    chosen_bin = b;
                    break;
                }
                k_need -= c;
            }
            s_prefix = pref | ((nv_u32)chosen_bin << shift);
            s_mask = msk | (0xFFu << shift);
            s_k_rem = k_need;
            s_write_gt = 0;
        }
        __syncthreads();
    }

    const nv_u32 thresh = s_prefix;

    // Pass A: emit all indices strictly greater than thresh (guaranteed < shortlist_k).
    for (int v = tid; v < vocab_size; v += 512) {
        nv_u32 u = f32_to_ord_u32(__ldg(row + v));
        if (u > thresh) {
            int pos = atomicAdd(&s_write_gt, 1);
            if (pos < shortlist_k) {
                out_ids[pos] = v;
            }
        }
    }
    __syncthreads();

    // Pass B: fill remaining ties (u == thresh) in deterministic ascending index order.
    const int gt_count = s_write_gt;
    if (gt_count < shortlist_k && tid == 0) {
        int pos = gt_count;
        for (int v = 0; v < vocab_size && pos < shortlist_k; ++v) {
            if (f32_to_ord_u32(__ldg(row + v)) == thresh) {
                out_ids[pos++] = v;
            }
        }
    }
}

// Stage 2: Exact FP16 dot-product re-score ONLY on the shortlisted K rows!
// Grid: (ceil(shortlist_k / 8), m_tokens, 1), Block: (256, 1, 1) (8 warps -> 8 rows/block).
extern "C" __global__ void __launch_bounds__(256, 4)
nvfp4_lm_head_rescore_fp16(
    const nv_u16* __restrict__ weights_f16,  // [vocab_size, d_model]
    const float* __restrict__ x,             // [m_tokens, d_model]
    const int* __restrict__ shortlist_ids,   // [m_tokens, shortlist_k]
    float* __restrict__ logits_inout,        // [m_tokens, vocab_size]
    int vocab_size,
    int d_model,
    int shortlist_k,
    int m_tokens)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_idx = blockIdx.x * 8 + warp_id;
    const int tok = blockIdx.y;
    if (k_idx >= shortlist_k || tok >= m_tokens) return;

    const int vocab_row = __ldg(shortlist_ids + (nv_u64)tok * shortlist_k + k_idx);
    if (vocab_row < 0 || vocab_row >= vocab_size) return;

    const nv_u16* w_row = weights_f16 + (nv_u64)vocab_row * d_model;
    const float* x_row = x + (nv_u64)tok * d_model;
    const uint4* w_row4 = reinterpret_cast<const uint4*>(w_row);
    const float4* x_row4 = reinterpret_cast<const float4*>(x_row);
    const int vec8 = d_model >> 3;

    float acc = 0.0f;
    for (int v = lane; v < vec8; v += 32) {
        uint4 w4 = __ldg(w_row4 + v);
        float4 xv0 = __ldg(x_row4 + v * 2);
        float4 xv1 = __ldg(x_row4 + v * 2 + 1);
        float2 f0 = unpack_f16x2(w4.x);
        float2 f1 = unpack_f16x2(w4.y);
        float2 f2 = unpack_f16x2(w4.z);
        float2 f3 = unpack_f16x2(w4.w);
        acc = fmaf(f0.x, xv0.x, fmaf(f0.y, xv0.y, fmaf(f1.x, xv0.z, fmaf(f1.y, xv0.w, acc))));
        acc = fmaf(f2.x, xv1.x, fmaf(f2.y, xv1.y, fmaf(f3.x, xv1.z, fmaf(f3.y, xv1.w, acc))));
    }
    for (int c = vec8 * 8 + lane; c < d_model; c += 32) {
        acc = fmaf(f16_bits_to_f32(__ldg(w_row + c)), __ldg(x_row + c), acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        logits_inout[(nv_u64)tok * vocab_size + vocab_row] = acc;
    }
}
