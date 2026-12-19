// Native Blackwell sm_120 (and sm_89+) FP8 E4M3FN CUDA kernel library (fp8.rs).
// Standalone NVRTC translation unit (zero host header dependencies).
//
// Device tensor layout contract (`FP8_B128`, shape `(rows, width)`, `width % 128 == 0`):
//   Single device buffer `const u8 *packed`:
//   - Plane 0 (`0 .. rows * width`): contiguous row-major raw `u8` E4M3FN weight codes
//     `[rows, width]`, 16-byte aligned at offset 0.
//   - Plane 1 (`scales_offset = ((u64)rows * width + 15ull) & ~15ull`): contiguous row-major
//     `float` `weight_scale_inv` `[ceil(rows / 128), width / 128]`.
//   - Element `(row, k)` = `e4m3(codes[(u64)row * width + k]) * scales[(row >> 7) * (width >> 7) + (k >> 7)]`.
//
// Kernel families:
//   1. Dynamic 1x128 online FP8 activation quantizers:
//      - fp8_quantize_128
//      - fp8_rms_norm_quant_128
//      - fp8_add_rms_norm_quant_128
//      - fp8_swiglu_quant_128
//   2. High-throughput sm_120 FP8 Tensor Core prefill GEMMs (838-TFLOPS f16 inner accum, 128-K rescale):
//      - fp8_prompt_multi128 (BM=128, BN=128, BK=64, 256 threads, 33.0 KB SMEM, 2 CTAs/SM, 0 spills)
//      - fp8_prompt_multi64  (BM=64,  BN=64,  BK=64, 128 threads, 16.5 KB SMEM, 4 CTAs/SM, 0 spills)
//   3. High-bandwidth B=1 single-stream decode kernels (6 CTAs/SM, 0 spills):
//      - fp8_matvec
//      - fp8_matvec_qkv
//      - fp8_matvec_gate_up_swiglu
//   4. CUDA-graphed multi-slot batched decode (N=2..16) + fused epilogues + BF16 LM-head:
//      - fp8_slot_splitk4_4, fp8_slot_splitk4_8, fp8_slot_splitk4_16
//      - fp8_slot_splitk4_reduce_add_norm_quant
//      - fp8_slot_splitk4_gate_up_swiglu_quant
//      - fp8_slot_splitk4_qkv_rope_cache_f16
//      - bf16_slot_lmhead

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define FP8_SPLITK_SPLITS 4
#define FP8_BK 64
// Activation quantization max-range constant (`|x_q| <= 1.0` in E4M3FN):
// Guarantees 0% overflow in `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` over an entire
// 128-K block (`4` consecutive k=32 MMAs): `128 * 448.0 * 1.0 = 57,344 < 65,504 = FP16_MAX`,
// while preserving 512x dynamic range in E4M3FN (7 normal exponent bins + 3 subnormal bits = 4x INT8).
#define FP8_ACT_MAX 1.0f

// ============================================================================
// 0. Low-Level Hardware Primitives (sm_89 / sm_120 PTX + Portable Fallbacks)
// ============================================================================

__device__ __forceinline__ const float *fp8_weight_scales(const u8 *packed, int rows, int width) {
    const u64 off = ((u64)rows * (u64)width + 15ull) & ~15ull;
    return reinterpret_cast<const float *>(packed + off);
}

__device__ __forceinline__ u8 fp8_encode_e4m3_scalar(float x) {
    const u32 bits = __float_as_uint(x);
    const u8 sign = (bits & 0x80000000u) ? 0x80u : 0x00u;
    const float ax = fabsf(x);
    if (!(ax > 0.0f)) return sign;
    if (ax >= 448.0f) return sign | 0x7Eu;
    if (ax <= (1.0f / 1024.0f)) return sign;
    if (ax < (1.0f / 64.0f)) {
        int m = __float2int_rn(ax * 512.0f);
        return sign | (u8)(m > 8 ? 8 : (m < 0 ? 0 : m));
    }
    int e_biased = (int)((bits >> 23) & 0xFFu) - 120;
    if (e_biased < 1) e_biased = 1;
    const u32 f_mant = bits & 0x7FFFFFu;
    u32 mant = (f_mant >> 20) & 7u;
    const u32 rem = f_mant & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant & 1u))) {
        mant += 1u;
        if (mant == 8u) {
            mant = 0u;
            e_biased += 1;
        }
    }
    if (e_biased > 15 || (e_biased == 15 && mant > 6u)) return sign | 0x7Eu;
    return sign | (u8)((e_biased << 3) | mant);
}

__device__ __forceinline__ float fp8_decode_e4m3_scalar(u8 code) {
    const u32 sign = (u32)(code & 0x80u) << 24;
    const u32 b = (u32)(code & 0x7Fu);
    if (b == 0x7Fu) return __uint_as_float(sign | 0x7FC00000u);
    if (b < 8u) {
        const float v = (float)b * 0.001953125f;
        return sign ? -v : v;
    }
    return __uint_as_float(sign | ((b << 20) + 0x3C000000u));
}

__device__ __forceinline__ u32 fp8_pack4_e4m3(float f0, float f1, float f2, float f3) {
#if __CUDA_ARCH__ >= 890
    u16 lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(f2), "f"(f3));
    return (u32)lo | ((u32)hi << 16);
#else
    return (u32)fp8_encode_e4m3_scalar(f0)
         | ((u32)fp8_encode_e4m3_scalar(f1) << 8)
         | ((u32)fp8_encode_e4m3_scalar(f2) << 16)
         | ((u32)fp8_encode_e4m3_scalar(f3) << 24);
#endif
}

__device__ __forceinline__ float2 fp8_e4m3x2_to_f32x2(u16 pair) {
#if __CUDA_ARCH__ >= 890
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    float lo, hi;
    asm("{.reg .f16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b;}"
        : "=f"(lo), "=f"(hi) : "r"(h2));
    return make_float2(lo, hi);
#else
    return make_float2(fp8_decode_e4m3_scalar((u8)(pair & 0xFFu)),
                       fp8_decode_e4m3_scalar((u8)(pair >> 8)));
#endif
}

__device__ __forceinline__ u16 fp8_f32_to_f16(float x) {
    u16 out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ u32 fp8_pack2_bf16(float lo, float hi) {
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

// 128-bit evict-first streaming global load (bypasses L1 so activations stay hot).
__device__ __forceinline__ uint4 fp8_ld_cs_v4(const void *ptr) {
    uint4 out;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr));
    return out;
}

__device__ __forceinline__ void fp8_cp_async16(void *dst, const void *src, bool valid) {
    const u32 d = (u32)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ void fp8_ldmatrix_x4(u32 (&r)[4], const void *src) {
    const u32 addr = (u32)__cvta_generic_to_shared(src);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ float2 fp8_f16x2_to_f32x2(u32 h2) {
    float lo, hi;
    asm("{.reg .f16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b;}"
        : "=f"(lo), "=f"(hi) : "r"(h2));
    return make_float2(lo, hi);
}

__device__ __forceinline__ void fp8_mma_m16n8k32(
    float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
#if __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

// 838-TFLOPS Blackwell sm_120 (2x f32-acc rate) FP8 MMA with packed f16x2 accumulator (init C=0).
__device__ __forceinline__ void fp8_mma_m16n8k32_f16_init(
    u32 (&d)[2], const u32 (&a)[4], u32 b0, u32 b1) {
#if __CUDA_ARCH__ >= 890
    const u32 zero = 0u;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(zero), "r"(zero));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

// 838-TFLOPS Blackwell sm_120 FP8 MMA with packed f16x2 accumulator (accumulate C=D).
__device__ __forceinline__ void fp8_mma_m16n8k32_f16(
    u32 (&d)[2], const u32 (&a)[4], u32 b0, u32 b1) {
#if __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void bf16_mma_m16n8k16(
    float (&d)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float fp8_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float fp8_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float fp8_sum_block_var(float v) {
    __shared__ float smem[32];
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, nwarps = (int)blockDim.x >> 5;
    v = fp8_warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = (tid < nwarps) ? smem[tid] : 0.0f;
    if (warp == 0) {
        total = fp8_warp_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

// Quantizes 128 floats across one warp (4 floats/lane) into 128 E4M3FN codes + 1 float scale.
__device__ __forceinline__ void fp8_quantize_warp128(
    float f0, float f1, float f2, float f3,
    u32 *q4_dst, float *scale_dst, int *status) {
    const int lane = (int)threadIdx.x & 31;
    const bool bad = !isfinite(f0) || !isfinite(f1) || !isfinite(f2) || !isfinite(f3);
    if (__any_sync(0xffffffffu, bad)) {
        if (lane == 0) atomicOr(status, 1);
    }
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    amax = fp8_warp_max(amax);
    const float scale = (amax > 0.0f) ? fmaxf(amax * (1.0f / FP8_ACT_MAX), 1e-12f) : 0.0f;
    const float inv = (scale > 0.0f) ? __fdividef(1.0f, scale) : 0.0f;
    *q4_dst = fp8_pack4_e4m3(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
    if (lane == 0) *scale_dst = scale;
}

// ============================================================================
// 1. Dynamic 1x128 Online FP8 Activation Quantizers
// ============================================================================

// Grid: (ceil(count / 512), 1, 1), block: 128 (4 warps = 4 blocks of 128).
// Requires count % 128 == 0.
extern "C" __global__ void __launch_bounds__(128, 6)
fp8_quantize_128(const float *x, u8 *q, float *scales, int count, int *status) {
    const int i4 = (int)blockIdx.x * 128 + (int)threadIdx.x;
    if (i4 * 4 >= count) return;
    const float4 v = __ldg(reinterpret_cast<const float4 *>(x) + i4);
    const int blk = i4 >> 5;
    fp8_quantize_warp128(v.x, v.y, v.z, v.w,
                         reinterpret_cast<u32 *>(q) + i4, scales + blk, status);
}

// Single-pass float4 RMSNorm + 1x128 FP8 quantize when width <= 4096 && width % 128 == 0.
// Grid: (rows, 1, 1), block: width / 4 (when width <= 4096) else 256.
extern "C" __global__ void __launch_bounds__(1024)
fp8_rms_norm_quant_128(
    const float *x, const float *weight, float eps,
    u8 *q, float *scales, int rows, int width, int *status) {
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const int tid = (int)threadIdx.x;
    const float *xr = x + (u64)row * width;
    u32 *qr4 = reinterpret_cast<u32 *>(q + (u64)row * width);
    float *sr = scales + (u64)row * (width >> 7);

    if ((int)blockDim.x * 4 == width) {
        const float4 v = __ldg(reinterpret_cast<const float4 *>(xr) + tid);
        const float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        const float inv_rms = rsqrtf(fp8_sum_block_var(sq) / (float)width + eps);
        const float4 w4 = __ldg(reinterpret_cast<const float4 *>(weight) + tid);
        fp8_quantize_warp128(
            v.x * inv_rms * w4.x, v.y * inv_rms * w4.y,
            v.z * inv_rms * w4.z, v.w * inv_rms * w4.w,
            qr4 + tid, sr + (tid >> 5), status);
        return;
    }

    const int n4 = width >> 2;
    float sq = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += (int)blockDim.x) {
        const float4 v = __ldg(reinterpret_cast<const float4 *>(xr) + i4);
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv_rms = rsqrtf(fp8_sum_block_var(sq) / (float)width + eps);
    for (int base4 = 0; base4 < n4; base4 += (int)blockDim.x) {
        const int i4 = base4 + tid;
        if (i4 < n4) {
            const float4 v = __ldg(reinterpret_cast<const float4 *>(xr) + i4);
            const float4 w4 = __ldg(reinterpret_cast<const float4 *>(weight) + i4);
            fp8_quantize_warp128(
                v.x * inv_rms * w4.x, v.y * inv_rms * w4.y,
                v.z * inv_rms * w4.z, v.w * inv_rms * w4.w,
                qr4 + i4, sr + (i4 >> 5), status);
        }
    }
}

// Fused residual += x + RMSNorm + 1x128 FP8 quantize.
// Grid: (rows, 1, 1), block: width / 4 (when width <= 4096) else 256.
extern "C" __global__ void __launch_bounds__(1024)
fp8_add_rms_norm_quant_128(
    float *residual, const float *x, const float *weight, float eps,
    u8 *q, float *scales, int rows, int width, int *status) {
    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const int tid = (int)threadIdx.x;
    float4 *rr4 = reinterpret_cast<float4 *>(residual + (u64)row * width);
    const float4 *xr4 = reinterpret_cast<const float4 *>(x + (u64)row * width);
    const float4 *wr4 = reinterpret_cast<const float4 *>(weight);
    u32 *qr4 = reinterpret_cast<u32 *>(q + (u64)row * width);
    float *sr = scales + (u64)row * (width >> 7);

    if ((int)blockDim.x * 4 == width) {
        const float4 rv = rr4[tid];
        const float4 xv = __ldg(xr4 + tid);
        const float4 v = make_float4(rv.x + xv.x, rv.y + xv.y, rv.z + xv.z, rv.w + xv.w);
        rr4[tid] = v;
        const float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        const float inv_rms = rsqrtf(fp8_sum_block_var(sq) / (float)width + eps);
        const float4 w4 = __ldg(wr4 + tid);
        fp8_quantize_warp128(
            v.x * inv_rms * w4.x, v.y * inv_rms * w4.y,
            v.z * inv_rms * w4.z, v.w * inv_rms * w4.w,
            qr4 + tid, sr + (tid >> 5), status);
        return;
    }

    const int n4 = width >> 2;
    float sq = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += (int)blockDim.x) {
        const float4 rv = rr4[i4];
        const float4 xv = __ldg(xr4 + i4);
        const float4 v = make_float4(rv.x + xv.x, rv.y + xv.y, rv.z + xv.z, rv.w + xv.w);
        rr4[i4] = v;
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv_rms = rsqrtf(fp8_sum_block_var(sq) / (float)width + eps);
    for (int base4 = 0; base4 < n4; base4 += (int)blockDim.x) {
        const int i4 = base4 + tid;
        if (i4 < n4) {
            const float4 v = rr4[i4];
            const float4 w4 = __ldg(wr4 + i4);
            fp8_quantize_warp128(
                v.x * inv_rms * w4.x, v.y * inv_rms * w4.y,
                v.z * inv_rms * w4.z, v.w * inv_rms * w4.w,
                qr4 + i4, sr + (i4 >> 5), status);
        }
    }
}

// Grid: (ceil(count / 512), 1, 1), block: 128 (4 warps = 4 blocks of 128).
// Requires count % 128 == 0.
extern "C" __global__ void __launch_bounds__(128, 6)
fp8_swiglu_quant_128(
    const float *gate, const float *up, u8 *q, float *scales, int count, int *status) {
    const int i4 = (int)blockIdx.x * 128 + (int)threadIdx.x;
    if (i4 * 4 >= count) return;
    const float4 gv = __ldg(reinterpret_cast<const float4 *>(gate) + i4);
    const float4 uv = __ldg(reinterpret_cast<const float4 *>(up) + i4);
    const float f0 = __fdividef(gv.x, 1.0f + __expf(-gv.x)) * uv.x;
    const float f1 = __fdividef(gv.y, 1.0f + __expf(-gv.y)) * uv.y;
    const float f2 = __fdividef(gv.z, 1.0f + __expf(-gv.z)) * uv.z;
    const float f3 = __fdividef(gv.w, 1.0f + __expf(-gv.w)) * uv.w;
    const int blk = i4 >> 5;
    fp8_quantize_warp128(f0, f1, f2, f3,
                         reinterpret_cast<u32 *>(q) + i4, scales + blk, status);
}

// ============================================================================
// 2. High-Throughput sm_120 FP8 Tensor Core Prefill GEMMs (128-K Rescale)
// ============================================================================

template<int BM, int BN>
struct __align__(16) Fp8PromptShared {
    u32 w[2][BM][16];
    u32 x[2][BN][16];
    float xs[2][BN];
};

static_assert(sizeof(Fp8PromptShared<128, 128>) == 33792, "Fp8PromptShared<128,128> = 33 KB");
static_assert(sizeof(Fp8PromptShared<64, 64>) == 16896, "Fp8PromptShared<64,64> = 16.5 KB");

template<int BM, int BN, int THREADS>
__device__ __forceinline__ void fp8_prompt_multi_impl(
    const u8 *w0, const u8 *w1, const u8 *w2,
    float *y0, float *y1, float *y2,
    int rows0, int rows1, int rows2,
    const u8 *values, const float *scales,
    int width, int tokens, int *status,
    Fp8PromptShared<BM, BN> &sh) {
    static_assert((BM == 128 && BN == 128 && THREADS == 256)
               || (BM == 64 && BN == 64 && THREADS == 128), "supported FP8 prompt tile");
    constexpr int WARPS = THREADS / 32;
    constexpr int ROW_GROUPS = BM / 32;
    constexpr int TOKEN_GROUPS = WARPS / ROW_GROUPS;
    constexpr int NT = BN / TOKEN_GROUPS / 8;

    // 8-wide M-group L2 CTA swizzling.
    const int m_tiles = (int)gridDim.x, n_tiles = (int)gridDim.y;
    const int bid = (int)blockIdx.y * m_tiles + (int)blockIdx.x;
    const int group_blocks = 8 * n_tiles;
    const int group_id = bid / group_blocks;
    const int first_m = group_id * 8;
    const int gs = min(m_tiles - first_m, 8);
    const int rem = bid - group_id * group_blocks;
    const int tile_m = first_m + (rem % gs);
    const int tile_n = rem / gs;

    const int t0 = (rows0 + BM - 1) / BM;
    const int t1 = (rows1 + BM - 1) / BM;
    const u8 *weights = w0;
    float *y = y0;
    int rows = rows0, local_m = tile_m;
    if (tile_m >= t0 + t1) {
        weights = w2; y = y2; rows = rows2; local_m = tile_m - t0 - t1;
    } else if (tile_m >= t0) {
        weights = w1; y = y1; rows = rows1; local_m = tile_m - t0;
    }

    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int first_row = local_m * BM;
    const int first_token = tile_n * BN;
    const int warp_row = (warp / TOKEN_GROUPS) * 32;
    const int warp_token = (warp % TOKEN_GROUPS) * NT * 8;
    const int num_k128 = width >> 7;
    const float *w_scales = fp8_weight_scales(weights, rows, width);
    const int w_scale_row = first_row >> 7;

    auto issue = [&](int stage, int step) {
        const u64 k_off = (u64)step * FP8_BK;
        #pragma unroll
        for (int i = tid; i < BM * 4; i += THREADS) {
            const int row = i >> 2, c = i & 3;
            const int sw_c = c ^ ((row >> 1) & 3);
            const bool valid = first_row + row < rows;
            const u8 *src = weights + (u64)(valid ? first_row + row : 0) * width + k_off + c * 16;
            fp8_cp_async16(&sh.w[stage][row][sw_c * 4], src, valid);
        }
        #pragma unroll
        for (int i = tid; i < BN * 4; i += THREADS) {
            const int tok = i >> 2, c = i & 3;
            const int sw_c = c ^ ((tok >> 1) & 3);
            const bool valid = first_token + tok < tokens;
            const u8 *src = values + (u64)(valid ? first_token + tok : 0) * width + k_off + c * 16;
            fp8_cp_async16(&sh.x[stage][tok][sw_c * 4], src, valid);
        }
        // Only update xs on even steps (start of each 128-K block); double-buffered by (k128 & 1).
        if ((step & 1) == 0 && tid < BN) {
            const int k128 = step >> 1;
            const bool valid = first_token + tid < tokens;
            sh.xs[k128 & 1][tid] = valid
                ? __ldg(scales + (u64)(first_token + tid) * num_k128 + k128)
                : 0.0f;
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[2][NT][4];
    #pragma unroll
    for (int m = 0; m < 2; m++)
        #pragma unroll
        for (int n = 0; n < NT; n++)
            #pragma unroll
            for (int i = 0; i < 4; i++) acc[m][n][i] = 0.0f;

    const int ldm_a_row_off = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ldm_a_half = (lane >> 4) & 1;
    const int ldm_b_tok_off = (lane >> 4) * 8 + (lane & 7);
    const int ldm_b_half = (lane >> 3) & 1;

    const int steps = width / FP8_BK; // always even since width % 128 == 0
    issue(0, 0);

    for (int k128 = 0; k128 < num_k128; k128++) {
        // Packed f16x2 inner accumulator over the full 128-K block (4 consecutive k=32 MMAs):
        // |sum| <= 128 * 448.0 * 1.0 = 57,344 < 65,504 = FP16_MAX (0% overflow).
        u32 sub_h2[2][NT][2];

        // Stage 0 (first 64 K of the 128-K block):
        {
            const int step = k128 * 2;
            issue(1, step + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();

            #pragma unroll
            for (int b = 0; b < 2; b++) {
                u32 a[2][4];
                #pragma unroll
                for (int m = 0; m < 2; m++) {
                    const int r = warp_row + m * 16 + ldm_a_row_off;
                    const int c = b * 2 + ldm_a_half;
                    const int sw_c = c ^ ((r >> 1) & 3);
                    fp8_ldmatrix_x4(a[m], &sh.w[0][r][sw_c * 4]);
                }
                #pragma unroll
                for (int n2 = 0; n2 < NT / 2; n2++) {
                    const int tok = warp_token + n2 * 16 + ldm_b_tok_off;
                    const int c = b * 2 + ldm_b_half;
                    const int sw_c = c ^ ((tok >> 1) & 3);
                    u32 bx[4];
                    fp8_ldmatrix_x4(bx, &sh.x[0][tok][sw_c * 4]);
                    #pragma unroll
                    for (int k2 = 0; k2 < 2; k2++) {
                        const int n = n2 * 2 + k2;
                        const u32 b0 = bx[k2 * 2], b1 = bx[k2 * 2 + 1];
                        #pragma unroll
                        for (int m = 0; m < 2; m++) {
                            if (b == 0) {
                                fp8_mma_m16n8k32_f16_init(sub_h2[m][n], a[m], b0, b1);
                            } else {
                                fp8_mma_m16n8k32_f16(sub_h2[m][n], a[m], b0, b1);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        // Stage 1 (second 64 K of the 128-K block) + single f32 rescale flush:
        {
            const int step = k128 * 2 + 1;
            if (step + 1 < steps) {
                issue(0, step + 1);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();

            #pragma unroll
            for (int b = 0; b < 2; b++) {
                u32 a[2][4];
                #pragma unroll
                for (int m = 0; m < 2; m++) {
                    const int r = warp_row + m * 16 + ldm_a_row_off;
                    const int c = b * 2 + ldm_a_half;
                    const int sw_c = c ^ ((r >> 1) & 3);
                    fp8_ldmatrix_x4(a[m], &sh.w[1][r][sw_c * 4]);
                }
                #pragma unroll
                for (int n2 = 0; n2 < NT / 2; n2++) {
                    const int tok = warp_token + n2 * 16 + ldm_b_tok_off;
                    const int c = b * 2 + ldm_b_half;
                    const int sw_c = c ^ ((tok >> 1) & 3);
                    u32 bx[4];
                    fp8_ldmatrix_x4(bx, &sh.x[1][tok][sw_c * 4]);
                    #pragma unroll
                    for (int k2 = 0; k2 < 2; k2++) {
                        const int n = n2 * 2 + k2;
                        const u32 b0 = bx[k2 * 2], b1 = bx[k2 * 2 + 1];
                        #pragma unroll
                        for (int m = 0; m < 2; m++) {
                            fp8_mma_m16n8k32_f16(sub_h2[m][n], a[m], b0, b1);
                        }
                    }
                }
            }

            // End of 128-K block: unpack f16x2 -> f32 and apply ONE scalar w_scale * xs_scale rescale!
            const float ws = __ldg(w_scales + (u64)w_scale_row * num_k128 + k128);
            const int xs_buf = k128 & 1;
            #pragma unroll
            for (int n = 0; n < NT; n++) {
                const int tb = warp_token + n * 8;
                const float2 s01 = *reinterpret_cast<const float2 *>(&sh.xs[xs_buf][tb + 2 * t]);
                const float ws0 = ws * s01.x;
                const float ws1 = ws * s01.y;
                #pragma unroll
                for (int m = 0; m < 2; m++) {
                    const float2 d0 = fp8_f16x2_to_f32x2(sub_h2[m][n][0]);
                    const float2 d1 = fp8_f16x2_to_f32x2(sub_h2[m][n][1]);
                    acc[m][n][0] = fmaf(d0.x, ws0, acc[m][n][0]);
                    acc[m][n][1] = fmaf(d0.y, ws1, acc[m][n][1]);
                    acc[m][n][2] = fmaf(d1.x, ws0, acc[m][n][2]);
                    acc[m][n][3] = fmaf(d1.y, ws1, acc[m][n][3]);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < 2; m++)
        #pragma unroll
        for (int n = 0; n < NT; n++)
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const int row = first_row + warp_row + m * 16 + (i >> 1) * 8 + g;
                const int token = first_token + warp_token + n * 8 + 2 * t + (i & 1);
                if (row < rows && token < tokens) {
                    if (!isfinite(acc[m][n][i])) atomicOr(status, 4);
                    y[(u64)token * rows + row] = acc[m][n][i];
                }
            }
}

extern "C" __global__ void __launch_bounds__(256, 2)
fp8_prompt_multi128(
    const u8 *w0, const u8 *w1, const u8 *w2,
    float *y0, float *y1, float *y2,
    int rows0, int rows1, int rows2,
    const u8 *values, const float *scales,
    int width, int tokens, int *status) {
    __shared__ Fp8PromptShared<128, 128> sh;
    fp8_prompt_multi_impl<128, 128, 256>(
        w0, w1, w2, y0, y1, y2, rows0, rows1, rows2, values, scales, width, tokens, status, sh);
}

extern "C" __global__ void __launch_bounds__(128, 4)
fp8_prompt_multi64(
    const u8 *w0, const u8 *w1, const u8 *w2,
    float *y0, float *y1, float *y2,
    int rows0, int rows1, int rows2,
    const u8 *values, const float *scales,
    int width, int tokens, int *status) {
    __shared__ Fp8PromptShared<64, 64> sh;
    fp8_prompt_multi_impl<64, 64, 128>(
        w0, w1, w2, y0, y1, y2, rows0, rows1, rows2, values, scales, width, tokens, status, sh);
}

// ============================================================================
// 3. High-Bandwidth B = 1 Single-Stream Decode Kernels (6 CTAs/SM, 0 Spills)
// ============================================================================

__device__ __forceinline__ float fp8_dot4_u32_f4(u32 q, float4 x) {
    float2 d0 = fp8_e4m3x2_to_f32x2((u16)(q & 0xFFFFu));
    float2 d1 = fp8_e4m3x2_to_f32x2((u16)(q >> 16));
    float s = fmaf(d0.x, x.x, d0.y * x.y);
    s = fmaf(d1.x, x.z, s);
    return fmaf(d1.y, x.w, s);
}

__device__ __forceinline__ float fp8_dot16_u4_ptr(uint4 q, const float4 *x4) {
    float s = fp8_dot4_u32_f4(q.x, __ldg(x4));
    s += fp8_dot4_u32_f4(q.y, __ldg(x4 + 1));
    s += fp8_dot4_u32_f4(q.z, __ldg(x4 + 2));
    s += fp8_dot4_u32_f4(q.w, __ldg(x4 + 3));
    return s;
}

__device__ __forceinline__ void fp8_matvec_impl(
    const u8 *w, const float *x, float *y, int rows, int width, int local_bx, int *status) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int row0 = local_bx * 8 + warp * 2;
    if (row0 >= rows) return;
    const bool has_row1 = (row0 + 1) < rows;

    const int num_k128 = width >> 7;
    const int blk_lane = lane >> 3;  // 0..3: which 128-block in the 512-wide warp step
    const int sub_lane = lane & 7;   // 0..7: which 16-byte chunk inside the 128-block
    const float *w_scales = fp8_weight_scales(w, rows, width);
    const float *ws_row = w_scales + (u64)(row0 >> 7) * num_k128;

    const u8 *r0_ptr = w + (u64)row0 * width;
    const u8 *r1_ptr = r0_ptr + width;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int k128 = blk_lane; k128 < num_k128; k128 += 4) {
        const u64 k_off = (u64)k128 * 128 + (u64)sub_lane * 16;
        const float4 *x4 = reinterpret_cast<const float4 *>(x + k_off);
        const float ws = __ldg(ws_row + k128);
        acc0 = fmaf(fp8_dot16_u4_ptr(fp8_ld_cs_v4(r0_ptr + k_off), x4), ws, acc0);
        if (has_row1) {
            acc1 = fmaf(fp8_dot16_u4_ptr(fp8_ld_cs_v4(r1_ptr + k_off), x4), ws, acc1);
        }
    }

    acc0 = fp8_warp_sum(acc0);
    acc1 = fp8_warp_sum(acc1);
    if (lane == 0) {
        if (!isfinite(acc0)) atomicOr(status, 4);
        y[row0] = acc0;
        if (has_row1) {
            if (!isfinite(acc1)) atomicOr(status, 4);
            y[row0 + 1] = acc1;
        }
    }
}

// Grid: (ceil(rows / 8), 1, 1), block: 128 (4 warps x 2 rows/warp).
extern "C" __global__ void __launch_bounds__(128, 10)
fp8_matvec(const u8 *w, const float *x, float *y, int rows, int width, int *status) {
    fp8_matvec_impl(w, x, y, rows, width, (int)blockIdx.x, status);
}

// Grid: (ceil(rq/8) + ceil(rk/8) + ceil(rv/8), 1, 1), block: 128.
extern "C" __global__ void __launch_bounds__(128, 10)
fp8_matvec_qkv(
    const u8 *wq, const u8 *wk, const u8 *wv,
    const float *x,
    float *yq, float *yk, float *yv,
    int rq, int rk, int rv, int width, int *status) {
    const int bx = (int)blockIdx.x;
    const int tq = (rq + 7) >> 3;
    const int tk = (rk + 7) >> 3;
    const u8 *w = wq;
    float *y = yq;
    int rows = rq, local_bx = bx;
    if (bx >= tq + tk) {
        w = wv; y = yv; rows = rv; local_bx = bx - tq - tk;
    } else if (bx >= tq) {
        w = wk; y = yk; rows = rk; local_bx = bx - tq;
    }
    fp8_matvec_impl(w, x, y, rows, width, local_bx, status);
}

// Fused Gate + Up matvec + SwiGLU (1 output row = 2 weight rows/warp: Gate + Up, reads x once!).
// Grid: (ceil(rows / 4), 1, 1), block: 128 (4 warps/CTA).
extern "C" __global__ void __launch_bounds__(128, 10)
fp8_matvec_gate_up_swiglu(
    const u8 *wg, const u8 *wu, const float *x, float *y,
    int rows, int width, int *status) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int row = (int)blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int num_k128 = width >> 7;
    const int blk_lane = lane >> 3;
    const int sub_lane = lane & 7;
    const u64 s_off = (u64)(row >> 7) * num_k128;
    const float *wsg_row = fp8_weight_scales(wg, rows, width) + s_off;
    const float *wsu_row = fp8_weight_scales(wu, rows, width) + s_off;

    const u8 *g_ptr = wg + (u64)row * width;
    const u8 *u_ptr = wu + (u64)row * width;

    float ga = 0.0f, ua = 0.0f;
    #pragma unroll 1
    for (int k128 = blk_lane; k128 < num_k128; k128 += 4) {
        const u64 k_off = (u64)k128 * 128 + (u64)sub_lane * 16;
        const float4 *x4 = reinterpret_cast<const float4 *>(x + k_off);
        ga = fmaf(fp8_dot16_u4_ptr(fp8_ld_cs_v4(g_ptr + k_off), x4), __ldg(wsg_row + k128), ga);
        ua = fmaf(fp8_dot16_u4_ptr(fp8_ld_cs_v4(u_ptr + k_off), x4), __ldg(wsu_row + k128), ua);
    }

    ga = fp8_warp_sum(ga);
    ua = fp8_warp_sum(ua);
    if (lane == 0) {
        const float v = __fdividef(ga, 1.0f + __expf(-ga)) * ua;
        if (!isfinite(v)) atomicOr(status, 4);
        y[row] = v;
    }
}

// ============================================================================
// 4. CUDA-Graphed Multi-Slot Batched Decode (N = 2..16) + Fused Epilogues
// ============================================================================

// 4-way Split-K FP8 MMA multi-matrix decode (32 rows/CTA, 2 warps = 64 threads, 128-K step):
// stages x (LOAD_TOKENS x 128 B) in SMEM, streams weights via 128-bit ld.global.cs.v4.u32
// into a 4 KB warp SMEM staging tile, accumulates 4 consecutive k=32 MMAs per 128-K block
// before applying ONE scalar w_scale * x_scale rescale!
// Grid: (ceil(rows0/32) + ceil(rows1/32) + ceil(rows2/32), 4, 1), block: 64.
// Requires width % 512 == 0 and rows0/1/2 % 16 == 0 (for multi-matrix, rows0/1 % 32 == 0).
template<int NT, int LOAD_TOKENS>
__device__ __forceinline__ void fp8_slot_splitk4_impl(
    const u8 *w0, const u8 *w1, const u8 *w2, float *partials,
    int rows0, int rows1, int rows2,
    const u8 *values, const float *scales,
    int width, int tokens) {
    constexpr int TOKENS = NT * 8;
    __shared__ __align__(16) u32 x_sh[TOKENS][32];
    __shared__ __align__(16) float xs_sh[TOKENS];
    __shared__ __align__(16) u32 w_buf[2][16][32];

    const int tile = (int)blockIdx.x, split = (int)blockIdx.y;
    const int t0 = (rows0 + 31) >> 5;
    const int t1 = (rows1 + 31) >> 5;
    const u8 *w = w0;
    int rows = rows0, local = tile, row_offset = 0;
    if (tile >= t0 + t1) {
        w = w2; rows = rows2; local = tile - t0 - t1; row_offset = rows0 + rows1;
    } else if (tile >= t0) {
        w = w1; rows = rows1; local = tile - t0; row_offset = rows0;
    }

    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int first_row = local * 32 + warp * 16;
    const bool warp_active = first_row < rows;
    const int total_rows = rows0 + rows1 + rows2;
    const int num_k128 = width >> 7;
    const float *w_scales = fp8_weight_scales(w, rows, width);
    const float *ws_row = w_scales + (u64)(warp_active ? (first_row >> 7) : 0) * num_k128;

    const u8 *row_ptr[2] = {
        w + (u64)(warp_active ? (first_row + g) : 0) * width,
        w + (u64)(warp_active ? (first_row + 8 + g) : 0) * width,
    };

    float acc[2][NT][2];
    #pragma unroll
    for (int h = 0; h < 2; h++)
        #pragma unroll
        for (int n = 0; n < NT; n++) acc[h][n][0] = acc[h][n][1] = 0.0f;

    const int seg_k128 = num_k128 / FP8_SPLITK_SPLITS;
    const int k128_begin = split * seg_k128;
    const int k128_end = k128_begin + seg_k128;

    const int ldm_a_row_off = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ldm_a_half = (lane >> 4) & 1;

    for (int k128 = k128_begin; k128 < k128_end; k128++) {
        const u64 k_off = (u64)k128 * 128;
        // Stage LOAD_TOKENS x 128 B of activations into SMEM via 16B cp.async.cg.
        #pragma unroll
        for (int i = tid; i < LOAD_TOKENS * 8; i += 64) {
            const int tok = i >> 3, c = i & 7;
            const int gt = min(tok, tokens - 1);
            fp8_cp_async16(&x_sh[tok][c * 4], values + (u64)gt * width + k_off + c * 16, true);
        }
        if (tid < LOAD_TOKENS) {
            const int gt = min(tid, tokens - 1);
            xs_sh[tid] = __ldg(scales + (u64)gt * num_k128 + k128);
        } else if (tid < TOKENS) {
            xs_sh[tid] = 0.0f;
        }
        asm volatile("cp.async.commit_group;" ::: "memory");

        // Overlap 128-bit streaming weight loads (16 rows x 128 B = 2 KB/warp) with x cp.async!
        if (warp_active) {
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const uint4 *q4 = reinterpret_cast<const uint4 *>(row_ptr[h] + k_off);
                const uint4 v0 = fp8_ld_cs_v4(q4 + t);
                const uint4 v1 = fp8_ld_cs_v4(q4 + 4 + t);
                u32 *dst = w_buf[warp][h * 8 + g];
                *reinterpret_cast<uint4 *>(dst + t * 4) = v0;
                *reinterpret_cast<uint4 *>(dst + 16 + t * 4) = v1;
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        if (warp_active) {
            float sub[NT][4];
            #pragma unroll
            for (int n = 0; n < NT; n++)
                #pragma unroll
                for (int i = 0; i < 4; i++) sub[n][i] = 0.0f;

            // 4 consecutive k=32 FP8 MMAs into `sub` before a single rescale!
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                u32 a[4];
                fp8_ldmatrix_x4(a, &w_buf[warp][ldm_a_row_off][b * 8 + ldm_a_half * 4]);
                #pragma unroll
                for (int n = 0; n < NT; n++) {
                    const int tok = min(n * 8 + g, LOAD_TOKENS - 1);
                    const u32 b0 = x_sh[tok][b * 8 + t];
                    const u32 b1 = x_sh[tok][b * 8 + 4 + t];
                    fp8_mma_m16n8k32(sub[n], a, b0, b1);
                }
            }

            const float ws = __ldg(ws_row + k128);
            #pragma unroll
            for (int n = 0; n < NT; n++) {
                const int tb = n * 8;
                const float ws0 = ws * xs_sh[tb + 2 * t];
                const float ws1 = ws * xs_sh[tb + 2 * t + 1];
                acc[0][n][0] = fmaf(sub[n][0], ws0, acc[0][n][0]);
                acc[0][n][1] = fmaf(sub[n][1], ws1, acc[0][n][1]);
                acc[1][n][0] = fmaf(sub[n][2], ws0, acc[1][n][0]);
                acc[1][n][1] = fmaf(sub[n][3], ws1, acc[1][n][1]);
            }
        }
        __syncthreads();
    }

    if (!warp_active) return;
    const u64 split_base = (u64)split * tokens * total_rows + row_offset + first_row;
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        const int r = h * 8 + g;
        if (first_row + r < rows) {
            #pragma unroll
            for (int n = 0; n < NT; n++) {
                const int c0 = n * 8 + 2 * t;
                const int c1 = c0 + 1;
                if (c0 < tokens) {
                    partials[split_base + (u64)c0 * total_rows + r] = acc[h][n][0];
                }
                if (c1 < tokens) {
                    partials[split_base + (u64)c1 * total_rows + r] = acc[h][n][1];
                }
            }
        }
    }
}

#define FP8_SLOT_SPLITK4(Name, NT, LoadTok, Blocks) \
extern "C" __global__ void __launch_bounds__(64, Blocks) \
Name(const u8 *w0, const u8 *w1, const u8 *w2, float *partials, \
     int rows0, int rows1, int rows2, const u8 *values, const float *scales, \
     int width, int tokens) { \
    fp8_slot_splitk4_impl<NT, LoadTok>( \
        w0, w1, w2, partials, rows0, rows1, rows2, values, scales, width, tokens); \
}
FP8_SLOT_SPLITK4(fp8_slot_splitk4_4,  1,  4, 12)
FP8_SLOT_SPLITK4(fp8_slot_splitk4_8,  1,  8, 12)
FP8_SLOT_SPLITK4(fp8_slot_splitk4_16, 2, 16, 10)

// Fused Split-K=4 reduce + residual += sum + RMSNorm + 1x128 FP8 quantize.
// Grid: (tokens, 1, 1), block: width / 4 when width <= 4096 && width % 128 == 0, else 256.
extern "C" __global__ void __launch_bounds__(1024)
fp8_slot_splitk4_reduce_add_norm_quant(
    float *residual, const float *partials, const float *norm_w, float eps,
    u8 *q_out, float *scales_out, int width, int tokens, int *status) {
    const int tok = (int)blockIdx.x;
    if (tok >= tokens) return;
    const int tid = (int)threadIdx.x;
    const int n4 = width >> 2;
    const u64 split_stride4 = (u64)tokens * n4;
    const float4 *p4 = reinterpret_cast<const float4 *>(partials) + (u64)tok * n4;
    float4 *r4 = reinterpret_cast<float4 *>(residual) + (u64)tok * n4;
    const float4 *w4_ptr = reinterpret_cast<const float4 *>(norm_w);
    u32 *qr4 = reinterpret_cast<u32 *>(q_out + (u64)tok * width);
    float *sr = scales_out + (u64)tok * (width >> 7);

    if ((int)blockDim.x == n4) {
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int s = 0; s < FP8_SPLITK_SPLITS; s++) {
            const float4 pv = __ldg(p4 + (u64)s * split_stride4 + tid);
            sum.x += pv.x; sum.y += pv.y; sum.z += pv.z; sum.w += pv.w;
        }
        const float4 rv = r4[tid];
        const float4 v = make_float4(rv.x + sum.x, rv.y + sum.y, rv.z + sum.z, rv.w + sum.w);
        r4[tid] = v;
        const float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        const float inv_rms = rsqrtf(fp8_sum_block_var(sq) / (float)width + eps);
        const float4 nw = __ldg(w4_ptr + tid);
        fp8_quantize_warp128(
            v.x * inv_rms * nw.x, v.y * inv_rms * nw.y,
            v.z * inv_rms * nw.z, v.w * inv_rms * nw.w,
            qr4 + tid, sr + (tid >> 5), status);
        return;
    }

    float sq = 0.0f;
    for (int i4 = tid; i4 < n4; i4 += (int)blockDim.x) {
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int s = 0; s < FP8_SPLITK_SPLITS; s++) {
            const float4 pv = __ldg(p4 + (u64)s * split_stride4 + i4);
            sum.x += pv.x; sum.y += pv.y; sum.z += pv.z; sum.w += pv.w;
        }
        const float4 rv = r4[i4];
        const float4 v = make_float4(rv.x + sum.x, rv.y + sum.y, rv.z + sum.z, rv.w + sum.w);
        r4[i4] = v;
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv_rms = rsqrtf(fp8_sum_block_var(sq) / (float)width + eps);
    for (int base4 = 0; base4 < n4; base4 += (int)blockDim.x) {
        const int i4 = base4 + tid;
        if (i4 < n4) {
            const float4 v = r4[i4];
            const float4 nw = __ldg(w4_ptr + i4);
            fp8_quantize_warp128(
                v.x * inv_rms * nw.x, v.y * inv_rms * nw.y,
                v.z * inv_rms * nw.z, v.w * inv_rms * nw.w,
                qr4 + i4, sr + (i4 >> 5), status);
        }
    }
}

// Fused Split-K=4 Gate & Up reduce + SwiGLU + 1x128 FP8 quantize.
// `partials` layout: [4, tokens, 2 * inter_width] (Gate in [0..inter_width), Up in [inter_width..2*inter_width)).
// Grid: (ceil(inter_width / 512), tokens, 1), block: 128. Requires inter_width % 128 == 0.
extern "C" __global__ void __launch_bounds__(128, 6)
fp8_slot_splitk4_gate_up_swiglu_quant(
    const float *partials, u8 *q_out, float *scales_out,
    int inter_width, int tokens, int *status) {
    const int i4 = (int)blockIdx.x * 128 + (int)threadIdx.x;
    const int tok = (int)blockIdx.y;
    const int n4 = inter_width >> 2;
    if (i4 >= n4 || tok >= tokens) return;

    const u64 total_row4 = (u64)n4 * 2;
    const u64 split_stride4 = (u64)tokens * total_row4;
    const float4 *g_base = reinterpret_cast<const float4 *>(partials) + (u64)tok * total_row4 + i4;
    const float4 *u_base = g_base + n4;

    float4 gv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 uv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int s = 0; s < FP8_SPLITK_SPLITS; s++) {
        const float4 pg = __ldg(g_base + (u64)s * split_stride4);
        const float4 pu = __ldg(u_base + (u64)s * split_stride4);
        gv.x += pg.x; gv.y += pg.y; gv.z += pg.z; gv.w += pg.w;
        uv.x += pu.x; uv.y += pu.y; uv.z += pu.z; uv.w += pu.w;
    }

    const float f0 = __fdividef(gv.x, 1.0f + __expf(-gv.x)) * uv.x;
    const float f1 = __fdividef(gv.y, 1.0f + __expf(-gv.y)) * uv.y;
    const float f2 = __fdividef(gv.z, 1.0f + __expf(-gv.z)) * uv.z;
    const float f3 = __fdividef(gv.w, 1.0f + __expf(-gv.w)) * uv.w;

    u32 *qr4 = reinterpret_cast<u32 *>(q_out + (u64)tok * inter_width) + i4;
    float *sr = scales_out + (u64)tok * (inter_width >> 7) + (i4 >> 5);
    fp8_quantize_warp128(f0, f1, f2, f3, qr4, sr, status);
}

// Fused 4-split Q+K+V reduction + Q/K per-head RMSNorm (head_dim=128) + RoPE + FP16 KV write.
// Grid: (heads + kv_heads, tokens, 1), block: 256.
extern "C" __global__ void __launch_bounds__(256)
fp8_slot_splitk4_qkv_rope_cache_f16(
    const float *partials,
    float *q_out,
    const float *q_norm, int heads,
    const float *k_norm,
    const u64 *keys, const u64 *values,
    int kv_heads, float eps, const int *positions, float base, int neox,
    int tokens, int *status) {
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
    const u64 seg_stride = (u64)tokens * total_rows;
    const int position = positions[tok];

    float val = 0.0f;
    if (tid < 128) {
        const int col = (is_q ? (head * 128) : (q_rows + head * 128)) + tid;
        const float *p = partials + (u64)tok * total_rows + col;
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < FP8_SPLITK_SPLITS; s++) acc += __ldg(p + (u64)s * seg_stride);
        if (!isfinite(acc)) atomicOr(status, 4);
        val = acc;
    }
    const float sq = tid < 128 ? (val * val) : 0.0f;
    const float inverse = rsqrtf(fp8_sum_block_var(sq) / 128.0f + eps);
    const float *nw = is_q ? q_norm : k_norm;
    if (tid < 128) {
        normed[tid] = val * (inverse * __ldg(nw + tid));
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
            u16 *kd = reinterpret_cast<u16 *>(keys[tok]) + ((u64)position * kv_heads + head) * 128;
            kd[a] = fp8_f32_to_f16(ra);
            kd[b_idx] = fp8_f32_to_f16(rb);
        }
    }
    if (!is_q && tid >= 128) {
        const int i = tid - 128;
        const int col = q_rows + k_rows + head * 128 + i;
        const float *p = partials + (u64)tok * total_rows + col;
        float v_val = 0.0f;
        #pragma unroll
        for (int s = 0; s < FP8_SPLITK_SPLITS; s++) v_val += __ldg(p + (u64)s * seg_stride);
        if (!isfinite(v_val)) atomicOr(status, 4);
        u16 *vd = reinterpret_cast<u16 *>(values[tok]) + ((u64)position * kv_heads + head) * 128;
        vd[i] = fp8_f32_to_f16(v_val);
    }
}

// ============================================================================
// 5. Batched BF16 LM-Head (N = 1..16+, mma.m16n8k16.f32.bf16.bf16.f32)
// ============================================================================

// High-bandwidth 64-row/CTA BF16 LM-head (4 warps x 16 rows/warp, 128 threads/CTA):
// stages x (16 tokens x 64 BF16s = 2 KB) in SMEM, streams BF16 weights via 128-bit
// ld.global.cs.v4.u32 into 8 KB warp SMEM staging tile -> 10 KB SMEM -> 6 CTAs/SM!
// Grid: (ceil(rows / 64), ceil(tokens / 16), 1), block: 128. Requires width % 64 == 0.
extern "C" __global__ void __launch_bounds__(128, 6)
bf16_slot_lmhead(
    const u16 *w_bf16, const float *x_f32, float *logits,
    int rows, int width, int tokens, int *status) {
    __shared__ __align__(16) u32 x_sh[16][32];
    __shared__ __align__(16) u32 w_buf[4][16][32];

    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int first_row = (int)blockIdx.x * 64 + warp * 16;
    const int first_token = (int)blockIdx.y * 16;
    const bool warp_active = first_row < rows;

    const u16 *row_ptr[2] = {
        w_bf16 + (u64)(warp_active && (first_row + g < rows) ? (first_row + g) : 0) * width,
        w_bf16 + (u64)(warp_active && (first_row + 8 + g < rows) ? (first_row + 8 + g) : 0) * width,
    };

    float acc[2][4];
    #pragma unroll
    for (int n = 0; n < 2; n++)
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[n][i] = 0.0f;

    const int ldm_a_row_off = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ldm_a_half = (lane >> 4) & 1;

    const int steps = width >> 6; // 64 BF16s = 128 bytes per step
    for (int step = 0; step < steps; step++) {
        const u64 k_off = (u64)step * 64;
        // Cooperatively load 16 tokens x 64 f32 -> 16 x 32 bf16x2 (128 threads x 4 float2s).
        #pragma unroll
        for (int i = tid; i < 16 * 32; i += 128) {
            const int tok = i >> 5, p = i & 31;
            const int gt = min(first_token + tok, tokens - 1);
            const float2 fv = __ldg(reinterpret_cast<const float2 *>(x_f32 + (u64)gt * width + k_off) + p);
            x_sh[tok][p] = fp8_pack2_bf16(fv.x, fv.y);
        }

        // Stream 16 rows x 64 BF16s (128 B/row) via 128-bit ld.global.cs.v4.u32.
        if (warp_active) {
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const uint4 *q4 = reinterpret_cast<const uint4 *>(row_ptr[h] + k_off);
                const uint4 v0 = fp8_ld_cs_v4(q4 + t);
                const uint4 v1 = fp8_ld_cs_v4(q4 + 4 + t);
                u32 *dst = w_buf[warp][h * 8 + g];
                *reinterpret_cast<uint4 *>(dst + t * 4) = v0;
                *reinterpret_cast<uint4 *>(dst + 16 + t * 4) = v1;
            }
        }
        __syncthreads();

        if (warp_active) {
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                u32 a[4];
                fp8_ldmatrix_x4(a, &w_buf[warp][ldm_a_row_off][b * 8 + ldm_a_half * 4]);
                #pragma unroll
                for (int n = 0; n < 2; n++) {
                    const u32 b0 = x_sh[n * 8 + g][b * 8 + t];
                    const u32 b1 = x_sh[n * 8 + g][b * 8 + 4 + t];
                    bf16_mma_m16n8k16(acc[n], a, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (!warp_active) return;
    #pragma unroll
    for (int n = 0; n < 2; n++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const int row = first_row + (i >> 1) * 8 + g;
            const int tok = first_token + n * 8 + 2 * t + (i & 1);
            if (row < rows && tok < tokens) {
                if (!isfinite(acc[n][i])) atomicOr(status, 4);
                logits[(u64)tok * rows + row] = acc[n][i];
            }
        }
    }
}
