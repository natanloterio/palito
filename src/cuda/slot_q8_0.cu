// INT8 tensor-core projections and fused slot kernels for packed Q8_0 weights (slot_q8_0.rs).
//
// Weights stay in the GGUF layout: 34-byte blocks {f16 d, 32 x s8}. Eight blocks are 272
// bytes = 17 aligned uint4s (16-byte aligned for every row when width % 1024 == 0).
// Activations are the quantize32_q8 planes: values[token * width + k] and one scale per 32.
//
// Kernels:
// - Decode:
//   * q8_0_slot_lmhead8/16: 64 rows/CTA (4 warps), x staged once in SMEM + ldmatrix.x4,
//     128-bit cache-streaming (ld.global.cs.v4.u32) weight loads, 13.8 KB SMEM -> 28 warps/SM.
//   * q8_0_slot_multi8/16: 16 rows/CTA (4 warps = 4 K-segments in-CTA, zero global partials),
//     128-bit cache-streaming weight loads, 9.2 KB SMEM -> 32 warps/SM (Gate+Up, small prompts).
//   * q8_0_slot_splitk4_8/16: 16 rows/CTA x 4 K-splits (2 warps/CTA = 8 warps/16 rows),
//     128-bit cache-streaming weight loads, 4.6 KB SMEM -> 32 warps/SM (QKV, O, Down),
//     reduced by parallel 256-CTA q8_0_splitk4_add_residual or 640-CTA q8_0_splitk4_qkv_rope_cache_f16.
// - Prompt:
//   * q8_0_prompt_multi128: BM=128, BN=128, BK=64, 2-stage register-prefetched W + cp.async.cg X,
//     XOR-swizzled SMEM with ldmatrix.m8n8.x4 on BOTH A and B, 8-wide L2 CTA swizzle,
//     36.0 KB static SMEM, <= 128 regs/thread, 0 spills -> 2 CTAs/SM (16 warps/SM).
//   * q8_0_prompt_multi64: BM=128, BN=64, BK=64, 27.0 KB static SMEM, <= 80 regs/thread,
//     0 spills -> 3 CTAs/SM (24 warps/SM).
// - Fused elementwise & attention:
//   * q8_0_rms_norm_quant, q8_0_residual_rms_norm_quant, q8_0_swiglu_quant, q8_0_quantize32,
//     q8_0_attention_decode_slots_g4_f16 (non-cascade PC OFF), q8_0_attention_combine_quant_slots.
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned long long u64;

#define Q8S_PAIR_WORDS 17
#define Q8S_DECODE_STEP 256
#define Q8S_WBUF_STRIDE 36
#define Q8S_MULTI_SEGMENTS 4
#define Q8S_SPLITK_SPLITS 4
#define Q8P_BM 128
#define Q8P_BK 64
#define Q8_ATTN_DIM 128
#define Q8_ATTN_ROW_BATCH 32

__device__ __forceinline__ float q8s_half(unsigned int bits) {
    float out;
    unsigned short h = (unsigned short)bits;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ u16 q8s_f32_to_f16(float x) {
    u16 out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float2 q8s_f16x2_to_f32x2(unsigned int packed) {
    float lo, hi;
    asm("{.reg .f16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b;}"
        : "=f"(lo), "=f"(hi) : "r"(packed));
    return make_float2(lo, hi);
}

// 128-bit evict-first streaming global load (bypasses L1 cache so activations stay hot).
__device__ __forceinline__ uint4 q8s_ld_cs_v4(const void *ptr) {
    uint4 out;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr));
    return out;
}

__device__ __forceinline__ void q8s_mma(int (&d)[4], const unsigned int (&a)[4],
                                        unsigned int b0, unsigned int b1) {
    d[0] = d[1] = d[2] = d[3] = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void q8p_copy16(void *dst, const void *src, bool valid) {
    unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ void q8p_copy8(void *dst, const void *src, bool valid) {
    unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
        :: "r"(d), "l"(src), "r"(valid ? 8 : 0) : "memory");
}

__device__ __forceinline__ void q8p_copy4(void *dst, const void *src, bool valid) {
    unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
        :: "r"(d), "l"(src), "r"(valid ? 4 : 0) : "memory");
}

__device__ __forceinline__ void q8p_ldmatrix_x4(unsigned int (&r)[4], const void *src) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(src);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ float q8s_warp_sum(float val) {
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1)
        val += __shfl_xor_sync(0xffffffffu, val, stride);
    return val;
}

// Exact tree reduction matching kernels.cu's sum_block for 256 threads.
__device__ __forceinline__ float q8s_sum_block256(float value) {
    __shared__ float partial[256];
    const int lane = (int)threadIdx.x;
    partial[lane] = value;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        __syncthreads();
    }
    return partial[0];
}

// Bit-exact warp quantization matching quantize32_q8 (residual_quantize32_precise<1>).
__device__ __forceinline__ void q8s_quantize_warp32(float val, signed char *q_dst,
                                                    float *scale_dst, int *status) {
    const int lane = (int)threadIdx.x & 31;
    if (__any_sync(0xffffffffu, !isfinite(val))) {
        atomicOr(status, 1);
        return;
    }
    float maximum = fabsf(val);
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, stride));
    const float d = maximum == 0.0f
        ? 0.0f
        : fmaxf(__fdiv_rn(maximum, 127.0f), __uint_as_float(1));
    const int value = d == 0.0f
        ? 0
        : max(-127, min(127, __float2int_rn(__fdiv_rn(val, d))));
    const float reconstructed = d * (float)value;
    const float remaining = fmaf(-d, (float)value, val);
    if (__any_sync(0xffffffffu, !isfinite(reconstructed) || !isfinite(remaining))) {
        atomicOr(status, 2);
        return;
    }
    q_dst[lane] = (signed char)value;
    if (lane == 0) *scale_dst = d;
}

// ============================================================================
// 1. 128-Bit Streaming Multi-Slot Decode Kernels (LM Head, Gate+Up, Split-K=4)
// ============================================================================

// Evaluates 2 block pairs (4 Q8_0 blocks = 128 values) already staged in `w_buf[16][36]`
// against L1-cached activations `x[n]` and scales `xs[n]`.
template<int NT>
__device__ __forceinline__ void q8s_compute_4blocks_gmem_x(
    const unsigned int (&w_buf)[16][Q8S_WBUF_STRIDE],
    const unsigned int *const (&x)[NT], const float *scales,
    int blocks, int first_token, int tokens,
    int pair_base, float (&acc)[2][NT][2]) {
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int quad = lane & ~3, next = quad | ((t + 1) & 3);
    #pragma unroll 1
    for (int pair = 0; pair < 2; pair++) {
        const int p = pair_base + pair;
        unsigned int a[4];
        float d0[2], d1[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const unsigned int *q = w_buf[h * 8 + g] + pair * Q8S_PAIR_WORDS;
            const unsigned int r0 = q[t];
            const unsigned int r1 = q[4 + t];
            const unsigned int r2 = (t == 3) ? q[8] : 0u;
            const unsigned int n0 = __shfl_sync(0xffffffffu, r0, next);
            const unsigned int n1 = __shfl_sync(0xffffffffu, r1, next);
            a[h] = __byte_perm(r0, t < 3 ? n0 : n1, 0x5432);
            a[h + 2] = __byte_perm(r1, t < 3 ? n1 : r2, 0x5432);
            d0[h] = q8s_half(__shfl_sync(0xffffffffu, r0, quad) & 0xffffu);
            d1[h] = q8s_half(__shfl_sync(0xffffffffu, r2, quad | 3) >> 16);
        }
        float2 sc0[NT], sc1[NT];
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            const int base = first_token + n * 8;
            const int tok0 = min(base + 2 * t, tokens - 1);
            const int tok1 = min(base + 2 * t + 1, tokens - 1);
            const unsigned int b0 = __ldg(x[n] + p * 16);
            const unsigned int b1 = __ldg(x[n] + p * 16 + 4);
            sc0[n] = __ldg(reinterpret_cast<const float2 *>(scales + (u64)tok0 * blocks) + p);
            sc1[n] = __ldg(reinterpret_cast<const float2 *>(scales + (u64)tok1 * blocks) + p);
            int dot[4];
            q8s_mma(dot, a, b0, b1);
            acc[0][n][0] = fmaf(d0[0], (float)dot[0] * sc0[n].x, acc[0][n][0]);
            acc[0][n][1] = fmaf(d0[0], (float)dot[1] * sc1[n].x, acc[0][n][1]);
            acc[1][n][0] = fmaf(d0[1], (float)dot[2] * sc0[n].x, acc[1][n][0]);
            acc[1][n][1] = fmaf(d0[1], (float)dot[3] * sc1[n].x, acc[1][n][1]);
        }
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const unsigned int *q = w_buf[h * 8 + g] + pair * Q8S_PAIR_WORDS;
            a[h] = q[9 + t];
            a[h + 2] = q[13 + t];
        }
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            const unsigned int b2 = __ldg(x[n] + p * 16 + 8);
            const unsigned int b3 = __ldg(x[n] + p * 16 + 12);
            int dot[4];
            q8s_mma(dot, a, b2, b3);
            acc[0][n][0] = fmaf(d1[0], (float)dot[0] * sc0[n].y, acc[0][n][0]);
            acc[0][n][1] = fmaf(d1[0], (float)dot[1] * sc1[n].y, acc[0][n][1]);
            acc[1][n][0] = fmaf(d1[1], (float)dot[2] * sc0[n].y, acc[1][n][0]);
            acc[1][n][1] = fmaf(d1[1], (float)dot[3] * sc1[n].y, acc[1][n][1]);
        }
    }
}

// Streams `step_begin .. step_end` (each step = 256 K-values = 8 Q8_0 blocks = 17 uint4s/row)
// for 16 rows using 128-bit evict-first loads (ld.global.cs.v4.u32) into a 2.25 KB warp SMEM
// staging tile (zero L1 pollution, zero /17 divisions, 512 bytes per warp load instruction!).
template<int NT>
__device__ __forceinline__ void q8s_eval_range_v2(
    const u8 *w, int first_row, u64 row_bytes,
    const unsigned int *const (&x)[NT], const float *scales,
    int blocks, int first_token, int tokens,
    int step_begin, int step_end,
    unsigned int (&w_buf)[16][Q8S_WBUF_STRIDE],
    float (&acc)[2][NT][2]) {
    const int lane = (int)threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const u8 *row_ptr[2] = {
        w + (u64)(first_row + g) * row_bytes,
        w + (u64)(first_row + g + 8) * row_bytes,
    };

    #pragma unroll
    for (int h = 0; h < 2; h++)
        #pragma unroll
        for (int n = 0; n < NT; n++) acc[h][n][0] = acc[h][n][1] = 0.0f;

    for (int step = step_begin; step < step_end; step++) {
        // Half 0: 128-bit streaming loads for blocks 0..3 (bytes 0..135) + carry bytes 136..143.
        uint2 carry[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint4 *q4 = reinterpret_cast<const uint4 *>(row_ptr[h] + (u64)step * 272);
            const uint4 v0 = q8s_ld_cs_v4(q4 + t);
            const uint4 v1 = q8s_ld_cs_v4(q4 + 4 + t);
            const uint4 v2 = (t == 0) ? q8s_ld_cs_v4(q4 + 8) : make_uint4(0u, 0u, 0u, 0u);
            unsigned int *dst = w_buf[h * 8 + g];
            *reinterpret_cast<uint4 *>(dst + t * 4) = v0;
            *reinterpret_cast<uint4 *>(dst + 16 + t * 4) = v1;
            if (t == 0) {
                dst[32] = v2.x;
                dst[33] = v2.y;
            }
            carry[h] = make_uint2(v2.z, v2.w);
        }
        __syncwarp();
        q8s_compute_4blocks_gmem_x<NT>(
            w_buf, x, scales, blocks, first_token, tokens, step * 4, acc);

        // Half 1: 128-bit streaming loads for blocks 4..7 (bytes 144..271) + carry.
        __syncwarp();
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint4 *q4 = reinterpret_cast<const uint4 *>(row_ptr[h] + (u64)step * 272);
            const uint4 v3 = q8s_ld_cs_v4(q4 + 9 + t);
            const uint4 v4 = q8s_ld_cs_v4(q4 + 13 + t);
            unsigned int *dst = w_buf[h * 8 + g];
            if (t == 0) {
                dst[0] = carry[h].x;
                dst[1] = carry[h].y;
            }
            *reinterpret_cast<uint2 *>(dst + 2 + t * 4) = make_uint2(v3.x, v3.y);
            *reinterpret_cast<uint2 *>(dst + 4 + t * 4) = make_uint2(v3.z, v3.w);
            *reinterpret_cast<uint2 *>(dst + 18 + t * 4) = make_uint2(v4.x, v4.y);
            *reinterpret_cast<uint2 *>(dst + 20 + t * 4) = make_uint2(v4.z, v4.w);
        }
        __syncwarp();
        q8s_compute_4blocks_gmem_x<NT>(
            w_buf, x, scales, blocks, first_token, tokens, step * 4 + 2, acc);
    }
}

// High-bandwidth LM head kernel (64 rows/CTA, 4 warps = 128 threads, ZERO reduction):
// stages x (16 tokens x 256 values = 4 KB) ONCE in SMEM shared across all 4 warps,
// streams weights via 128-bit ld.global.cs.v4.u32 (L1-bypassing), 13.8 KB SMEM -> 28 warps/SM!
// Accumulates in ascending block order (bit-exact with prompt_multi64/128!).
// High-bandwidth 64-row/CTA shared-x decode kernel (4 warps x 16 rows/warp, 128-bit streaming
// loads, zero cross-warp reduction, 13.8 KB SMEM -> 6 CTAs/SM). Supports 1..=2 matrices
// (LM head: rows1=0; Gate+Up: rows0=12288, rows1=12288 -> 384 CTAs = 2.26 waves on 170 SMs).
// Grid: (ceil(rows0 / 64) + ceil(rows1 / 64), ceil(tokens / (8 * NT)), 1), block 128.
template<int NT>
__device__ __forceinline__ void q8_0_slot_lmhead_impl(
    const u8 *w0, const u8 *w1, float *y0, float *y1, int rows0, int rows1,
    const signed char *values, const float *scales,
    int width, int tokens, int *status) {
    constexpr int TOKENS = NT * 8;
    __shared__ __align__(16) unsigned int w_buf[4][16][Q8S_WBUF_STRIDE];
    __shared__ __align__(16) unsigned int x_sh[TOKENS][64];
    __shared__ __align__(16) float xs_sh[TOKENS][8];

    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int quad = lane & ~3, next = quad | ((t + 1) & 3);
    const int t0 = (rows0 + 63) >> 6;
    const int bx = (int)blockIdx.x;
    const u8 *weights = (bx < t0) ? w0 : w1;
    float *y = (bx < t0) ? y0 : y1;
    const int rows = (bx < t0) ? rows0 : rows1;
    const int local_bx = (bx < t0) ? bx : (bx - t0);
    const int first_row = local_bx * 64 + warp * 16;
    const int first_token = (int)blockIdx.y * TOKENS;
    const bool warp_active = first_row < rows;
    const int blocks = width >> 5;
    const u64 row_bytes = (u64)blocks * 34;
    const int steps = width / Q8S_DECODE_STEP;

    const u8 *row_ptr[2] = {
        weights + (u64)(warp_active ? (first_row + g) : 0) * row_bytes,
        weights + (u64)(warp_active ? (first_row + g + 8) : 0) * row_bytes,
    };

    float acc[2][NT][2];
    #pragma unroll
    for (int h = 0; h < 2; h++)
        #pragma unroll
        for (int n = 0; n < NT; n++) acc[h][n][0] = acc[h][n][1] = 0.0f;

    auto compute_4blocks_smem_x = [&](int half_idx) {
        const int blk_base = half_idx * 4;
        #pragma unroll
        for (int pair = 0; pair < 2; pair++) {
            const int b0_idx = blk_base + pair * 2;
            const int b1_idx = b0_idx + 1;
            unsigned int a[4];
            float d0[2], d1[2];
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const unsigned int *q = w_buf[warp][h * 8 + g] + pair * Q8S_PAIR_WORDS;
                const unsigned int r0 = q[t];
                const unsigned int r1 = q[4 + t];
                const unsigned int r2 = (t == 3) ? q[8] : 0u;
                const unsigned int n0 = __shfl_sync(0xffffffffu, r0, next);
                const unsigned int n1 = __shfl_sync(0xffffffffu, r1, next);
                a[h] = __byte_perm(r0, t < 3 ? n0 : n1, 0x5432);
                a[h + 2] = __byte_perm(r1, t < 3 ? n1 : r2, 0x5432);
                d0[h] = q8s_half(__shfl_sync(0xffffffffu, r0, quad) & 0xffffu);
                d1[h] = q8s_half(__shfl_sync(0xffffffffu, r2, quad | 3) >> 16);
            }
            #pragma unroll
            for (int n = 0; n < NT; n++) {
                const int tb = n * 8;
                const unsigned int b0 = x_sh[tb + g][b0_idx * 8 + t];
                const unsigned int b1 = x_sh[tb + g][b0_idx * 8 + 4 + t];
                const float s0 = xs_sh[tb + 2 * t][b0_idx];
                const float s1 = xs_sh[tb + 2 * t + 1][b0_idx];
                int dot[4];
                q8s_mma(dot, a, b0, b1);
                acc[0][n][0] = fmaf(d0[0], (float)dot[0] * s0, acc[0][n][0]);
                acc[0][n][1] = fmaf(d0[0], (float)dot[1] * s1, acc[0][n][1]);
                acc[1][n][0] = fmaf(d0[1], (float)dot[2] * s0, acc[1][n][0]);
                acc[1][n][1] = fmaf(d0[1], (float)dot[3] * s1, acc[1][n][1]);
            }
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const unsigned int *q = w_buf[warp][h * 8 + g] + pair * Q8S_PAIR_WORDS;
                a[h] = q[9 + t];
                a[h + 2] = q[13 + t];
            }
            #pragma unroll
            for (int n = 0; n < NT; n++) {
                const int tb = n * 8;
                const unsigned int b2 = x_sh[tb + g][b1_idx * 8 + t];
                const unsigned int b3 = x_sh[tb + g][b1_idx * 8 + 4 + t];
                const float s0 = xs_sh[tb + 2 * t][b1_idx];
                const float s1 = xs_sh[tb + 2 * t + 1][b1_idx];
                int dot[4];
                q8s_mma(dot, a, b2, b3);
                acc[0][n][0] = fmaf(d1[0], (float)dot[0] * s0, acc[0][n][0]);
                acc[0][n][1] = fmaf(d1[0], (float)dot[1] * s1, acc[0][n][1]);
                acc[1][n][0] = fmaf(d1[1], (float)dot[2] * s0, acc[1][n][0]);
                acc[1][n][1] = fmaf(d1[1], (float)dot[3] * s1, acc[1][n][1]);
            }
        }
    };

    for (int step = 0; step < steps; step++) {
        // Cooperatively stage x (16 x 256 B) and xs (16 x 8 floats) into SMEM via cp.async.cg.
        const u64 x_off = (u64)step * Q8S_DECODE_STEP;
        #pragma unroll
        for (int k = 0; k < NT; k++) {
            const int idx = tid + k * 128;
            const int tok = idx >> 4, c = idx & 15;
            const int gt = min(first_token + tok, tokens - 1);
            q8p_copy16(&x_sh[tok][c * 4], values + (u64)gt * width + x_off + c * 16, true);
        }
        if (tid < TOKENS * 2) {
            const int tok = tid >> 1, half_s = tid & 1;
            const int gt = min(first_token + tok, tokens - 1);
            q8p_copy16(&xs_sh[tok][half_s * 4],
                       scales + (u64)gt * blocks + step * 8 + half_s * 4, true);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");

        // Overlap Half 0 weight 128-bit streaming loads with x cp.async!
        uint4 v0[2], v1[2], v2[2];
        if (warp_active) {
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const uint4 *q4 = reinterpret_cast<const uint4 *>(row_ptr[h] + (u64)step * 272);
                v0[h] = q8s_ld_cs_v4(q4 + t);
                v1[h] = q8s_ld_cs_v4(q4 + 4 + t);
                v2[h] = (t == 0) ? q8s_ld_cs_v4(q4 + 8) : make_uint4(0u, 0u, 0u, 0u);
            }
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                unsigned int *dst = w_buf[warp][h * 8 + g];
                *reinterpret_cast<uint4 *>(dst + t * 4) = v0[h];
                *reinterpret_cast<uint4 *>(dst + 16 + t * 4) = v1[h];
                if (t == 0) {
                    dst[32] = v2[h].x;
                    dst[33] = v2[h].y;
                }
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        if (warp_active) {
            compute_4blocks_smem_x(0);
            uint4 v3[2], v4[2];
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const uint4 *q4 = reinterpret_cast<const uint4 *>(row_ptr[h] + (u64)step * 272);
                v3[h] = q8s_ld_cs_v4(q4 + 9 + t);
                v4[h] = q8s_ld_cs_v4(q4 + 13 + t);
            }
            __syncwarp();
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                unsigned int *dst = w_buf[warp][h * 8 + g];
                if (t == 0) {
                    dst[0] = v2[h].z;
                    dst[1] = v2[h].w;
                }
                *reinterpret_cast<uint2 *>(dst + 2 + t * 4) = make_uint2(v3[h].x, v3[h].y);
                *reinterpret_cast<uint2 *>(dst + 4 + t * 4) = make_uint2(v3[h].z, v3[h].w);
                *reinterpret_cast<uint2 *>(dst + 18 + t * 4) = make_uint2(v4[h].x, v4[h].y);
                *reinterpret_cast<uint2 *>(dst + 20 + t * 4) = make_uint2(v4[h].z, v4[h].w);
            }
            __syncwarp();
            compute_4blocks_smem_x(1);
        }
        __syncthreads();
    }

    if (!warp_active) return;
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        const int row = first_row + h * 8 + g;
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            const int tok0 = first_token + n * 8 + 2 * t;
            const int tok1 = tok0 + 1;
            if (tok0 < tokens) {
                const float v = acc[h][n][0];
                if (!isfinite(v)) atomicOr(status, 4);
                y[(u64)tok0 * rows + row] = v;
            }
            if (tok1 < tokens) {
                const float v = acc[h][n][1];
                if (!isfinite(v)) atomicOr(status, 4);
                y[(u64)tok1 * rows + row] = v;
            }
        }
    }
}

// Single-pass multi-matrix decode kernel for Gate+Up (1,536 CTAs = 36 warps/SM) and small
// prompts (<= 64 tokens): 4 warps = 4 K-segments in-CTA, 128-bit cache-streaming weights,
// 9.2 KB unioned SMEM -> 32 warps/SM, ZERO global partials!
// Grid: (sum of rows / 16, ceil(tokens / (8 * NT)), 1), block 128.
template<int NT>
__device__ __forceinline__ void q8_0_slot_multi_impl(
    const u8 *w0, const u8 *w1, const u8 *w2, float *y0, float *y1, float *y2,
    int rows0, int rows1, int rows2, const signed char *values, const float *scales,
    int width, int tokens, int *status) {
    constexpr int TOKENS = NT * 8;
    __shared__ __align__(16) union {
        unsigned int w[Q8S_MULTI_SEGMENTS][16][Q8S_WBUF_STRIDE];
        float part[Q8S_MULTI_SEGMENTS][16][TOKENS];
    } sh;

    const int tile = (int)blockIdx.x, t0 = rows0 >> 4, t1 = rows1 >> 4;
    const u8 *w = w0;
    float *y = y0;
    int rows = rows0, local = tile;
    if (tile >= t0 + t1) {
        w = w2; y = y2; rows = rows2; local = tile - t0 - t1;
    } else if (tile >= t0) {
        w = w1; y = y1; rows = rows1; local = tile - t0;
    }
    const int first_row = local * 16, first_token = (int)blockIdx.y * TOKENS;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int blocks = width >> 5;
    const u64 row_bytes = (u64)blocks * 34;

    const unsigned int *x[NT];
    #pragma unroll
    for (int n = 0; n < NT; n++) {
        const int base = first_token + n * 8;
        x[n] = reinterpret_cast<const unsigned int *>(
            values + (u64)min(base + g, tokens - 1) * width) + t;
    }

    const int steps = width / Q8S_DECODE_STEP;
    const int seg_steps = steps / Q8S_MULTI_SEGMENTS;
    float acc[2][NT][2];
    q8s_eval_range_v2<NT>(w, first_row, row_bytes, x, scales, blocks, first_token, tokens,
                          warp * seg_steps, (warp + 1) * seg_steps, sh.w[warp], acc);
    __syncthreads();

    #pragma unroll
    for (int h = 0; h < 2; h++)
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            sh.part[warp][h * 8 + g][n * 8 + 2 * t] = acc[h][n][0];
            sh.part[warp][h * 8 + g][n * 8 + 2 * t + 1] = acc[h][n][1];
        }
    __syncthreads();

    for (int idx = tid; idx < 16 * TOKENS; idx += 128) {
        const int r = idx / TOKENS, c = idx % TOKENS, token = first_token + c;
        if (token < tokens) {
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < Q8S_MULTI_SEGMENTS; i++) sum += sh.part[i][r][c];
            if (!isfinite(sum)) atomicOr(status, 4);
            y[(u64)token * rows + first_row + r] = sum;
        }
    }
}

// 4-way Split-K with shared SMEM x (32 rows/CTA, 2 warps = 64 threads, 9.0 KB SMEM ->
// 10 CTAs/SM = 20 warps/SM, ZERO cross-warp reduction!) for QKV (768 CTAs), O (512 CTAs),
// and Down (512 CTAs). Requires rows % 32 == 0 and width % 1024 == 0.
// Grid: (sum of rows / 32, 4, 1), block 64.
template<int NT>
__device__ __forceinline__ void q8_0_slot_splitk4_impl(
    const u8 *w0, const u8 *w1, const u8 *w2, float *partials,
    int rows0, int rows1, int rows2, const signed char *values, const float *scales,
    int width, int tokens) {
    constexpr int TOKENS = NT * 8;
    __shared__ __align__(16) unsigned int x_sh[TOKENS][64];
    __shared__ __align__(16) float xs_sh[TOKENS][8];
    __shared__ __align__(16) unsigned int w_buf[2][16][Q8S_WBUF_STRIDE];

    const int tile = (int)blockIdx.x, split = (int)blockIdx.y;
    const int t0 = rows0 >> 5, t1 = rows1 >> 5;
    const u8 *w = w0;
    int local = tile, row_offset = 0;
    if (tile >= t0 + t1) {
        w = w2; local = tile - t0 - t1; row_offset = rows0 + rows1;
    } else if (tile >= t0) {
        w = w1; local = tile - t0; row_offset = rows0;
    }
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int first_row = local * 32 + warp * 16;
    const int total_rows = rows0 + rows1 + rows2;
    const int blocks = width >> 5;
    const u64 row_bytes = (u64)blocks * 34;

    const u8 *row_ptr[2] = {
        w + (u64)(first_row + g) * row_bytes,
        w + (u64)(first_row + 8 + g) * row_bytes,
    };

    float acc[2][NT][2];
    #pragma unroll
    for (int h = 0; h < 2; h++)
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            acc[h][n][0] = 0.0f;
            acc[h][n][1] = 0.0f;
        }

    auto compute_4blocks_smem_x = [&](int half) {
        #pragma unroll
        for (int pair = 0; pair < 2; pair++) {
            const int b0_idx = half * 4 + pair * 2;
            const int b1_idx = b0_idx + 1;
            unsigned int a[4];
            float d0[2], d1[2];
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const unsigned int *q = w_buf[warp][h * 8 + g] + pair * Q8S_PAIR_WORDS;
                const unsigned int w0v = q[t], w1v = q[t + 1], w2v = q[t + 4], w3v = q[t + 5];
                a[h] = __byte_perm(w0v, w1v, 0x5432);
                a[h + 2] = __byte_perm(w2v, w3v, 0x5432);
                d0[h] = q8s_half(q[0] & 0xffffu);
                d1[h] = q8s_half(q[8] >> 16);
            }
            #pragma unroll
            for (int n = 0; n < NT; n++) {
                const int tb = n * 8;
                const unsigned int b0 = x_sh[tb + g][b0_idx * 8 + t];
                const unsigned int b1 = x_sh[tb + g][b0_idx * 8 + 4 + t];
                const float s0 = xs_sh[tb + 2 * t][b0_idx];
                const float s1 = xs_sh[tb + 2 * t + 1][b0_idx];
                int dot[4];
                q8s_mma(dot, a, b0, b1);
                acc[0][n][0] = fmaf(d0[0], (float)dot[0] * s0, acc[0][n][0]);
                acc[0][n][1] = fmaf(d0[0], (float)dot[1] * s1, acc[0][n][1]);
                acc[1][n][0] = fmaf(d0[1], (float)dot[2] * s0, acc[1][n][0]);
                acc[1][n][1] = fmaf(d0[1], (float)dot[3] * s1, acc[1][n][1]);
            }
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const unsigned int *q = w_buf[warp][h * 8 + g] + pair * Q8S_PAIR_WORDS;
                a[h] = q[9 + t];
                a[h + 2] = q[13 + t];
            }
            #pragma unroll
            for (int n = 0; n < NT; n++) {
                const int tb = n * 8;
                const unsigned int b2 = x_sh[tb + g][b1_idx * 8 + t];
                const unsigned int b3 = x_sh[tb + g][b1_idx * 8 + 4 + t];
                const float s0 = xs_sh[tb + 2 * t][b1_idx];
                const float s1 = xs_sh[tb + 2 * t + 1][b1_idx];
                int dot[4];
                q8s_mma(dot, a, b2, b3);
                acc[0][n][0] = fmaf(d1[0], (float)dot[0] * s0, acc[0][n][0]);
                acc[0][n][1] = fmaf(d1[0], (float)dot[1] * s1, acc[0][n][1]);
                acc[1][n][0] = fmaf(d1[1], (float)dot[2] * s0, acc[1][n][0]);
                acc[1][n][1] = fmaf(d1[1], (float)dot[3] * s1, acc[1][n][1]);
            }
        }
    };

    const int steps = width / Q8S_DECODE_STEP;
    const int seg_steps = steps / Q8S_SPLITK_SPLITS;
    const int start_step = split * seg_steps;
    const int end_step = start_step + seg_steps;

    for (int step = start_step; step < end_step; step++) {
        const u64 x_off = (u64)step * Q8S_DECODE_STEP;
        #pragma unroll
        for (int k = 0; k < NT * 2; k++) {
            const int idx = tid + k * 64;
            const int tok = idx >> 4, c = idx & 15;
            const int gt = min(tok, tokens - 1);
            q8p_copy16(&x_sh[tok][c * 4], values + (u64)gt * width + x_off + c * 16, true);
        }
        if (tid < TOKENS * 2) {
            const int tok = tid >> 1, half_s = tid & 1;
            const int gt = min(tok, tokens - 1);
            q8p_copy16(&xs_sh[tok][half_s * 4],
                       scales + (u64)gt * blocks + step * 8 + half_s * 4, true);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");

        uint4 v0[2], v1[2], v2[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint4 *q4 = reinterpret_cast<const uint4 *>(row_ptr[h] + (u64)step * 272);
            v0[h] = q8s_ld_cs_v4(q4 + t);
            v1[h] = q8s_ld_cs_v4(q4 + 4 + t);
            v2[h] = (t == 0) ? q8s_ld_cs_v4(q4 + 8) : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            unsigned int *dst = w_buf[warp][h * 8 + g];
            *reinterpret_cast<uint4 *>(dst + t * 4) = v0[h];
            *reinterpret_cast<uint4 *>(dst + 16 + t * 4) = v1[h];
            if (t == 0) {
                dst[32] = v2[h].x;
                dst[33] = v2[h].y;
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        compute_4blocks_smem_x(0);
        uint4 v3[2], v4[2];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint4 *q4 = reinterpret_cast<const uint4 *>(row_ptr[h] + (u64)step * 272);
            v3[h] = q8s_ld_cs_v4(q4 + 9 + t);
            v4[h] = q8s_ld_cs_v4(q4 + 13 + t);
        }
        __syncwarp();
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            unsigned int *dst = w_buf[warp][h * 8 + g];
            if (t == 0) {
                dst[0] = v2[h].z;
                dst[1] = v2[h].w;
            }
            *reinterpret_cast<uint2 *>(dst + 2 + t * 4) = make_uint2(v3[h].x, v3[h].y);
            *reinterpret_cast<uint2 *>(dst + 4 + t * 4) = make_uint2(v3[h].z, v3[h].w);
            *reinterpret_cast<uint2 *>(dst + 18 + t * 4) = make_uint2(v4[h].x, v4[h].y);
            *reinterpret_cast<uint2 *>(dst + 20 + t * 4) = make_uint2(v4[h].z, v4[h].w);
        }
        __syncwarp();
        compute_4blocks_smem_x(1);
        __syncthreads();
    }

    const u64 split_base = (u64)split * tokens * total_rows + row_offset + first_row;
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        const int r = h * 8 + g;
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

#define Q8_0_SLOT_LMHEAD(Name, NT, Blocks) \
extern "C" __global__ void __launch_bounds__(128, Blocks) \
Name(const u8 *weights, float *y, int rows, const signed char *values, const float *scales, \
     int width, int tokens, int *status) { \
    q8_0_slot_lmhead_impl<NT>(weights, weights, y, y, rows, 0, values, scales, width, tokens, status); \
}
Q8_0_SLOT_LMHEAD(q8_0_slot_lmhead8, 1, 6)
Q8_0_SLOT_LMHEAD(q8_0_slot_lmhead16, 2, 6)

#define Q8_0_SLOT_SHARED2(Name, NT, Blocks) \
extern "C" __global__ void __launch_bounds__(128, Blocks) \
Name(const u8 *w0, const u8 *w1, float *y0, float *y1, int rows0, int rows1, \
     const signed char *values, const float *scales, \
     int width, int tokens, int *status) { \
    q8_0_slot_lmhead_impl<NT>(w0, w1, y0, y1, rows0, rows1, values, scales, width, tokens, status); \
}
Q8_0_SLOT_SHARED2(q8_0_slot_shared2_8, 1, 6)
Q8_0_SLOT_SHARED2(q8_0_slot_shared2_16, 2, 6)

#define Q8_0_SLOT_MULTI(Name, NT, Blocks) \
extern "C" __global__ void __launch_bounds__(128, Blocks) \
Name(const u8 *w0, const u8 *w1, const u8 *w2, float *y0, float *y1, float *y2, \
     int rows0, int rows1, int rows2, const signed char *values, const float *scales, \
     int width, int tokens, int *status) { \
    q8_0_slot_multi_impl<NT>(w0, w1, w2, y0, y1, y2, rows0, rows1, rows2, values, scales, \
                             width, tokens, status); \
}
Q8_0_SLOT_MULTI(q8_0_slot_multi8, 1, 6)
Q8_0_SLOT_MULTI(q8_0_slot_multi16, 2, 6)

#define Q8_0_SLOT_SPLITK4(Name, NT, Blocks) \
extern "C" __global__ void __launch_bounds__(64, Blocks) \
Name(const u8 *w0, const u8 *w1, const u8 *w2, float *partials, \
     int rows0, int rows1, int rows2, const signed char *values, const float *scales, \
     int width, int tokens) { \
    q8_0_slot_splitk4_impl<NT>(w0, w1, w2, partials, rows0, rows1, rows2, values, scales, \
                               width, tokens); \
}
Q8_0_SLOT_SPLITK4(q8_0_slot_splitk4_8, 1, 12)
Q8_0_SLOT_SPLITK4(q8_0_slot_splitk4_16, 2, 10)

// ============================================================================
// 2. Full 128x128 & 128x64 High-Occupancy Prompt GEMMs (ldmatrix.x4 on A & B!)
// ============================================================================
//
// BM = 128, BN = 64 or 128, BK = 64 (2 Q8_0 blocks), 2-stage pipeline:
// - 128x128: 36.0 KB static SMEM, <= 128 regs/thread, 0 spills -> 2 CTAs/SM (16 warps/SM,
//   2x occupancy vs master's 77.8 KB / 231-reg 1-CTA/SM kernel while keeping FULL 128x128 AI!)
// - 128x64:  27.0 KB static SMEM, <= 80 regs/thread,  0 spills -> 3 CTAs/SM (24 warps/SM!)
// - Weights register-prefetched into 2 zero-divergence warp groups (warps 0..3 = block 0,
//   warps 4..7 = block 1) and unpacked into XOR-swizzled SMEM so BOTH A and B use ldmatrix.x4!
// - Activations streamed via 16-byte cp.async.cg into XOR-swizzled SMEM.
// - 8-wide M-group L2 CTA swizzling + multi-matrix Q+K+V and Gate+Up fusion.
// - 1-segment ascending block accumulation (bit-exact across prompt_multi64, prompt_multi128,
//   and slot_lmhead!).
// ============================================================================
// 2. Full 64x64 & 128x128 Async 8-Byte cp.async Prompt GEMMs (Q8P_STEP = 128)
// ============================================================================
//
// Q8P_STEP = 64 (2 Q8_0 blocks = 68 B; aligned down to 8 B -> 72 B = 9 x 8 B cp.async.ca/row):
// - q8_0_prompt_multi64 (MR=64, BN=64): 18.0 KB static SMEM -> 4 CTAs/SM (32 warps/SM).
// - q8_0_prompt_multi128 (MR=128, BN=128): 36.0 KB static SMEM -> 2 CTAs/SM (16 warps/SM),
//   <= 128 regs/thread, 0 spills, XOR-swizzled ldmatrix.m8n8.x4 on X, LDS.64 on scales,
//   8-wide M-group L2 CTA swizzle, multi-matrix QKV/Gate+Up.
#define Q8P_STEP 64
#define Q8P_W_STRIDE 18

template<int MR, int BN>
struct __align__(16) Q8Prompt64Shared {
    unsigned int w[2][MR][Q8P_W_STRIDE];
    unsigned int x[2][BN][Q8P_STEP / 4];
    float xs[2][2][BN];
};

static_assert(sizeof(Q8Prompt64Shared<128, 128>) == 36864, "Q8Prompt64Shared<128,128>");
static_assert(sizeof(Q8Prompt64Shared<64, 64>) == 18432, "Q8Prompt64Shared<64,64>");

template<int MR, int BN>
__device__ __forceinline__ void q8_0_prompt_multi_impl(
    const u8 *w0, const u8 *w1, const u8 *w2,
    float *y0, float *y1, float *y2,
    int rows0, int rows1, int rows2,
    const signed char *values, const float *scales,
    int width, int tokens, int *status,
    Q8Prompt64Shared<MR, BN> &sh) {
    static_assert((MR == 64 && BN == 64) || (MR == 128 && BN == 128), "supported prompt tile");
    constexpr int ROW_GROUPS = MR / 32, TOKEN_GROUPS = 8 / ROW_GROUPS;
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

    const int t0 = (rows0 + MR - 1) / MR;
    const int t1 = (rows1 + MR - 1) / MR;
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
    const int first_row = local_m * MR, first_token = tile_n * BN;
    const int warp_row = (warp / TOKEN_GROUPS) * 32;
    const int warp_token = (warp % TOKEN_GROUPS) * NT * 8;
    const int blocks = width >> 5;
    const u64 row_bytes = (u64)blocks * 34;

    auto issue = [&](int stage, int step) {
        // Even step: offset = step * 68 (8B-aligned), 68 B live at words [0..16].
        // Odd  step: offset = step * 68 - 4 (8B-aligned), 68 B live at words [1..17].
        // Since width % 1024 == 0, steps = width / 64 is even, so both are strictly in-bounds.
        const u64 w_step_off = ((u64)step * 68ull) & ~7ull;
        #pragma unroll 1
        for (int i = tid; i < MR * 9; i += 256) {
            const int row = i / 9, c = i - row * 9;
            const bool valid = first_row + row < rows;
            const u8 *src = weights + (u64)(valid ? first_row + row : 0) * row_bytes
                + w_step_off + c * 8;
            q8p_copy8(&sh.w[stage][row][c * 2], src, valid);
        }
        #pragma unroll
        for (int i = tid; i < BN * 4; i += 256) {
            const int token = i >> 2, c = i & 3;
            const int sw_c = c ^ ((token >> 1) & 3);
            const bool valid = first_token + token < tokens;
            const signed char *src = values + (u64)(valid ? first_token + token : 0) * width
                + (u64)step * Q8P_STEP + c * 16;
            q8p_copy16(&sh.x[stage][token][sw_c * 4], src, valid);
        }
        if (tid < BN) {
            const bool valid = first_token + tid < tokens;
            const float2 s01 = valid
                ? __ldg(reinterpret_cast<const float2 *>(
                    scales + (u64)(first_token + tid) * blocks + step * 2))
                : make_float2(0.0f, 0.0f);
            sh.xs[stage][0][tid] = s01.x;
            sh.xs[stage][1][tid] = s01.y;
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

    const int ldm_tok_base = warp_token + (lane >> 4) * 8 + (lane & 7);
    const int ldm_half = (lane >> 3) & 1;

    const int steps = width / Q8P_STEP;
    issue(0, 0);
    for (int step = 0; step < steps; step++) {
        const int stage = step & 1;
        if (step + 1 < steps) {
            issue(stage ^ 1, step + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        const int w_off = step & 1;

        #pragma unroll 1
        for (int b = 0; b < 2; b++) {
            unsigned int a[2][4];
            float d[2][2];
            #pragma unroll
            for (int m = 0; m < 2; m++) {
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    const unsigned int *q = sh.w[stage][warp_row + m * 16 + h * 8 + g] + w_off;
                    if (b == 0) {
                        const unsigned int qt = q[t];
                        const unsigned int qt1 = q[t + 1];
                        const unsigned int q4t = q[4 + t];
                        const unsigned int q5t = q[5 + t];
                        a[m][h] = __byte_perm(qt, qt1, 0x5432);
                        a[m][h + 2] = __byte_perm(q4t, q5t, 0x5432);
                        d[m][h] = q8s_half(__shfl_sync(0xffffffffu, qt, g * 4) & 0xffffu);
                    } else {
                        a[m][h] = q[9 + t];
                        a[m][h + 2] = q[13 + t];
                        d[m][h] = q8s_half(q[8] >> 16);
                    }
                }
            }
            const int c_base = b * 2 + ldm_half;
            #pragma unroll
            for (int n2 = 0; n2 < NT / 2; n2++) {
                const int ldm_tok = ldm_tok_base + n2 * 16;
                unsigned int bx[4];
                q8p_ldmatrix_x4(bx, &sh.x[stage][ldm_tok][(c_base ^ ((ldm_tok >> 1) & 3)) * 4]);
                #pragma unroll
                for (int k2 = 0; k2 < 2; k2++) {
                    const int n = n2 * 2 + k2;
                    const int tb = warp_token + n * 8;
                    const float2 s01 = *reinterpret_cast<const float2 *>(&sh.xs[stage][b][tb + 2 * t]);
                    const unsigned int b0 = bx[k2 * 2], b1 = bx[k2 * 2 + 1];
                    #pragma unroll
                    for (int m = 0; m < 2; m++) {
                        int dot[4];
                        q8s_mma(dot, a[m], b0, b1);
                        acc[m][n][0] = fmaf(d[m][0], (float)dot[0] * s01.x, acc[m][n][0]);
                        acc[m][n][1] = fmaf(d[m][0], (float)dot[1] * s01.y, acc[m][n][1]);
                        acc[m][n][2] = fmaf(d[m][1], (float)dot[2] * s01.x, acc[m][n][2]);
                        acc[m][n][3] = fmaf(d[m][1], (float)dot[3] * s01.y, acc[m][n][3]);
                    }
                }
            }
        }
        __syncthreads();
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

extern "C" __global__ void __launch_bounds__(256, 3)
q8_0_prompt_multi64(
    const u8 *w0, const u8 *w1, const u8 *w2,
    float *y0, float *y1, float *y2,
    int rows0, int rows1, int rows2,
    const signed char *values, const float *scales,
    int width, int tokens, int *status) {
    __shared__ Q8Prompt64Shared<64, 64> sh;
    q8_0_prompt_multi_impl<64, 64>(
        w0, w1, w2, y0, y1, y2, rows0, rows1, rows2, values, scales, width, tokens, status, sh);
}

extern "C" __global__ void __launch_bounds__(256, 2)
q8_0_prompt_multi128(
    const u8 *w0, const u8 *w1, const u8 *w2,
    float *y0, float *y1, float *y2,
    int rows0, int rows1, int rows2,
    const signed char *values, const float *scales,
    int width, int tokens, int *status) {
    __shared__ Q8Prompt64Shared<128, 128> sh;
    q8_0_prompt_multi_impl<128, 128>(
        w0, w1, w2, y0, y1, y2, rows0, rows1, rows2, values, scales, width, tokens, status, sh);
}

// ============================================================================
// 3. Fused Norm / Residual / Parallel Split-K=4 Reduce / SwiGLU Quantizers
// ============================================================================

// Parallel 256-CTA Split-K=4 residual add (replaces the 16-CTA bottleneck in v1!):
// reduces 4 L2-resident partials (1.05 MB) into x += sum_s partials[s] using float4 loads.
// Grid: (width / 256, tokens, 1) = 256 CTAs for width=4096, tokens=16; block 64.
extern "C" __global__ void __launch_bounds__(64)
q8_0_splitk4_add_residual(float *x, const float *partials, int width, int tokens, int *status) {
    const int n4 = width >> 2;
    const int g4 = (int)blockIdx.x * 64 + (int)threadIdx.x;
    const int tok = (int)blockIdx.y;
    if (g4 >= n4 || tok >= tokens) return;
    const u64 split_stride4 = (u64)tokens * n4;
    const float4 *p4 = reinterpret_cast<const float4 *>(partials) + (u64)tok * n4 + g4;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int s = 0; s < Q8S_SPLITK_SPLITS; s++) {
        const float4 v = __ldg(p4 + (u64)s * split_stride4);
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    if (!isfinite(acc.x) || !isfinite(acc.y) || !isfinite(acc.z) || !isfinite(acc.w)) {
        atomicOr(status, 4);
    }
    float4 *x4 = reinterpret_cast<float4 *>(x) + (u64)tok * n4 + g4;
    const float4 xv = *x4;
    *x4 = make_float4(xv.x + acc.x, xv.y + acc.y, xv.z + acc.z, xv.w + acc.w);
}

__device__ __forceinline__ unsigned int q8s_pack4_i8(float f0, float f1, float f2, float f3, float inv_d) {
    int q0 = max(-127, min(127, __float2int_rn(f0 * inv_d)));
    int q1 = max(-127, min(127, __float2int_rn(f1 * inv_d)));
    int q2 = max(-127, min(127, __float2int_rn(f2 * inv_d)));
    int q3 = max(-127, min(127, __float2int_rn(f3 * inv_d)));
    return ((unsigned int)(q0 & 0xff))
         | ((unsigned int)(q1 & 0xff) << 8)
         | ((unsigned int)(q2 & 0xff) << 16)
         | ((unsigned int)(q3 & 0xff) << 24);
}

__device__ __forceinline__ float q8s_sum_block_var(float v) {
    __shared__ float smem[32];
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, nwarps = (int)blockDim.x >> 5;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = (tid < nwarps) ? smem[tid] : 0.0f;
    if (warp == 0) {
        for (int off = 16; off > 0; off >>= 1) total += __shfl_xor_sync(0xffffffffu, total, off);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

// Single-pass float4 RMSNorm + quantize32_q8 (zero second GMEM read of x when blockDim.x*4 == width!).
// Grid: (tokens, 1, 1), block: width/4 when width<=4096 && width%128==0, else 256.
extern "C" __global__ void __launch_bounds__(1024)
q8_0_rms_norm_quant(const float *x, const u8 *norm_w, signed char *q_out, float *scales_out,
                    int width, float epsilon, int *status) {
    const int tok = (int)blockIdx.x, tid = (int)threadIdx.x;
    const float *xr = x + (u64)tok * width;
    const float *nw = reinterpret_cast<const float *>(norm_w);
    signed char *qr = q_out + (u64)tok * width;
    float *sr = scales_out + (u64)tok * (width >> 5);
    if ((int)blockDim.x * 4 == width) {
        const float4 v = __ldg(reinterpret_cast<const float4 *>(xr) + tid);
        const float sum = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        const float inverse = 1.0f / sqrtf(q8s_sum_block_var(sum) / (float)width + epsilon);
        const float4 w4 = __ldg(reinterpret_cast<const float4 *>(nw) + tid);
        const float f0 = v.x * inverse * w4.x;
        const float f1 = v.y * inverse * w4.y;
        const float f2 = v.z * inverse * w4.z;
        const float f3 = v.w * inverse * w4.w;
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if (!isfinite(amax)) atomicOr(status, 4);
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        reinterpret_cast<unsigned int *>(qr)[tid] = q8s_pack4_i8(f0, f1, f2, f3, inv_d);
        if ((tid & 7) == 0) sr[tid >> 3] = d;
        return;
    }
    const int warp = tid >> 5;
    float sum = 0.0f;
    for (int i = tid; i < width; i += (int)blockDim.x) {
        const float v = __ldg(xr + i);
        sum += v * v;
    }
    const float inverse = 1.0f / sqrtf(q8s_sum_block_var(sum) / (float)width + epsilon);
    for (int base = 0; base < width; base += (int)blockDim.x) {
        const int i = base + tid;
        const float nv = __ldg(xr + i) * inverse * __ldg(nw + i);
        q8s_quantize_warp32(nv, qr + base + warp * 32, sr + (base >> 5) + warp, status);
    }
}

// Single-pass float4 Residual-Add + RMSNorm + quantize32_q8 (zero second read of x!).
// Grid: (tokens, 1, 1), block: width/4 when width<=4096 && width%128==0, else 256.
extern "C" __global__ void __launch_bounds__(1024)
q8_0_residual_rms_norm_quant(float *x, const float *delta, const u8 *norm_w,
                             signed char *q_out, float *scales_out,
                             int width, float epsilon, int *status) {
    const int tok = (int)blockIdx.x, tid = (int)threadIdx.x;
    float *xr = x + (u64)tok * width;
    const float *dr = delta + (u64)tok * width;
    const float *nw = reinterpret_cast<const float *>(norm_w);
    signed char *qr = q_out + (u64)tok * width;
    float *sr = scales_out + (u64)tok * (width >> 5);
    if ((int)blockDim.x * 4 == width) {
        float4 *x4 = reinterpret_cast<float4 *>(xr) + tid;
        const float4 xv = *x4;
        const float4 dv = __ldg(reinterpret_cast<const float4 *>(dr) + tid);
        const float4 v = make_float4(xv.x + dv.x, xv.y + dv.y, xv.z + dv.z, xv.w + dv.w);
        *x4 = v;
        const float sum = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        const float inverse = 1.0f / sqrtf(q8s_sum_block_var(sum) / (float)width + epsilon);
        const float4 w4 = __ldg(reinterpret_cast<const float4 *>(nw) + tid);
        const float f0 = v.x * inverse * w4.x;
        const float f1 = v.y * inverse * w4.y;
        const float f2 = v.z * inverse * w4.z;
        const float f3 = v.w * inverse * w4.w;
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if (!isfinite(amax)) atomicOr(status, 4);
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        reinterpret_cast<unsigned int *>(qr)[tid] = q8s_pack4_i8(f0, f1, f2, f3, inv_d);
        if ((tid & 7) == 0) sr[tid >> 3] = d;
        return;
    }
    const int warp = tid >> 5;
    float sum = 0.0f;
    for (int i = tid; i < width; i += (int)blockDim.x) {
        const float v = xr[i] + __ldg(dr + i);
        xr[i] = v;
        sum += v * v;
    }
    const float inverse = 1.0f / sqrtf(q8s_sum_block_var(sum) / (float)width + epsilon);
    for (int base = 0; base < width; base += (int)blockDim.x) {
        const int i = base + tid;
        const float nv = xr[i] * inverse * __ldg(nw + i);
        q8s_quantize_warp32(nv, qr + base + warp * 32, sr + (base >> 5) + warp, status);
    }
}

// Fused 4-split Q+K+V reduction + Q/K per-head RMSNorm + RoPE + FP16 KV write (640 CTAs).
// Grid: (heads + kv_heads, tokens, 1), block 256.
extern "C" __global__ void __launch_bounds__(256)
q8_0_splitk4_qkv_rope_cache_f16(
    const float *partials,
    float *q_out,
    const u8 *q_norm, int heads,
    const u8 *k_norm,
    const u64 *keys, const u64 *values,
    int kv_heads, float epsilon, const int *positions, float base, int neox,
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
        for (int s = 0; s < Q8S_SPLITK_SPLITS; s++) acc += __ldg(p + (u64)s * seg_stride);
        if (!isfinite(acc)) atomicOr(status, 4);
        val = acc;
    }
    const float sq = tid < 128 ? (val * val) : 0.0f;
    const float inverse = 1.0f / sqrtf(q8s_sum_block256(sq) / 128.0f + epsilon);
    const float *nw = reinterpret_cast<const float *>(is_q ? q_norm : k_norm);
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
            kd[a] = q8s_f32_to_f16(ra);
            kd[b_idx] = q8s_f32_to_f16(rb);
        }
    }
    if (!is_q && tid >= 128) {
        const int i = tid - 128;
        const int col = q_rows + k_rows + head * 128 + i;
        const float *p = partials + (u64)tok * total_rows + col;
        float v_val = 0.0f;
        #pragma unroll
        for (int s = 0; s < Q8S_SPLITK_SPLITS; s++) v_val += __ldg(p + (u64)s * seg_stride);
        if (!isfinite(v_val)) atomicOr(status, 4);
        u16 *vd = reinterpret_cast<u16 *>(values[tok]) + ((u64)position * kv_heads + head) * 128;
        vd[i] = q8s_f32_to_f16(v_val);
    }
}

// Vectorized float4 SwiGLU + quantize32_q8 (8 threads = 32 elements, 1024 elements/CTA).
// Grid: (ceil(count / 1024), 1, 1), block 256. Requires count % 32 == 0.
extern "C" __global__ void __launch_bounds__(256)
q8_0_swiglu_quant(const float *gate, const float *up, signed char *q, float *scales,
                  int count, int *status) {
    const int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const bool active = i4 * 4 < count;
    const float4 gv = active
        ? __ldg(reinterpret_cast<const float4 *>(gate) + i4)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 uv = active
        ? __ldg(reinterpret_cast<const float4 *>(up) + i4)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float f0 = __fdividef(gv.x, 1.0f + __expf(-gv.x)) * uv.x;
    const float f1 = __fdividef(gv.y, 1.0f + __expf(-gv.y)) * uv.y;
    const float f2 = __fdividef(gv.z, 1.0f + __expf(-gv.z)) * uv.z;
    const float f3 = __fdividef(gv.w, 1.0f + __expf(-gv.w)) * uv.w;
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    if (active) {
        if (!isfinite(amax)) atomicOr(status, 1);
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        reinterpret_cast<unsigned int *>(q)[i4] = q8s_pack4_i8(f0, f1, f2, f3, inv_d);
        if ((i4 & 7) == 0) scales[i4 >> 3] = d;
    }
}

// Vectorized float4 quantize32_q8 (8 threads = 32 elements, 1024 elements/CTA).
// Grid: (ceil(count / 1024), 1, 1), block 256. Requires count % 32 == 0.
extern "C" __global__ void __launch_bounds__(256)
q8_0_quantize32(const float *x, signed char *q, float *scales, int count, int *status) {
    const int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const bool active = i4 * 4 < count;
    const float4 xv = active
        ? __ldg(reinterpret_cast<const float4 *>(x) + i4)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float amax = fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    if (active) {
        if (!isfinite(amax)) atomicOr(status, 1);
        const float d = amax / 127.0f;
        const float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        reinterpret_cast<unsigned int *>(q)[i4] = q8s_pack4_i8(xv.x, xv.y, xv.z, xv.w, inv_d);
        if ((i4 & 7) == 0) scales[i4 >> 3] = d;
    }
}

// ============================================================================
// 4. High-Occupancy Non-Cascade Decode Attention + Fused Combine-Quant
// ============================================================================

__device__ __forceinline__ int q8_attn_row_chunk(int count, int chunks) {
    const int per = (count + chunks - 1) / chunks;
    return max(Q8_ATTN_ROW_BATCH,
               (per + Q8_ATTN_ROW_BATCH - 1) / Q8_ATTN_ROW_BATCH * Q8_ATTN_ROW_BATCH);
}

// 4-warp key-split F16 multi-slot decode attention (dim == 128, group == 4, 2.1 KB SMEM):
// used for non-cascade decode (PC OFF, prefix_len == 0) where 16 slots stream ~4.7 GB KV/step.
// Grid: (kv_heads, chunks, rows), block 128.
extern "C" __global__ void __launch_bounds__(128, 6)
q8_0_attention_decode_slots_g4_f16(
    const float *q, const u64 *keys, const u64 *values, float *partial,
    int heads, int kv_heads, const int *positions, int prefix_len, int prefix_chunks) {
    constexpr int GROUP = 4;
    __shared__ float sh_o[4][Q8_ATTN_DIM];
    __shared__ float sh_m[4];
    __shared__ float sh_l[4];

    const int kv_head = (int)blockIdx.x;
    const int chunk_idx = (int)blockIdx.y;
    const int chunks = (int)gridDim.y;
    const int r = (int)blockIdx.z;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;

    const int count = positions[r] + 1;
    const int span = count - prefix_len;
    if (span <= 0) return;
    const int chunk = q8_attn_row_chunk(span, chunks);
    const int begin = prefix_len + chunk_idx * chunk;
    const int end = min(count, begin + chunk);
    if (begin >= end) return;

    const int total_keys = end - begin;
    const int per_warp = (total_keys + 3) >> 2;
    const int w_begin = begin + warp * per_warp;
    const int w_end = min(end, w_begin + per_warp);

    const float qscale = 1.4426950408889634f * rsqrtf((float)Q8_ATTN_DIM);
    float4 qv[GROUP], ov[GROUP];
    float mv[GROUP], lv[GROUP];
    const int d0 = lane * 4;
    #pragma unroll
    for (int h = 0; h < GROUP; h++) {
        const float *qh = q + ((u64)r * heads + kv_head * GROUP + h) * Q8_ATTN_DIM + d0;
        const float4 raw = *reinterpret_cast<const float4 *>(qh);
        qv[h] = make_float4(raw.x * qscale, raw.y * qscale, raw.z * qscale, raw.w * qscale);
        ov[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        mv[h] = -__int_as_float(0x7f800000);
        lv[h] = 0.0f;
    }

    const u64 kv_stride = (u64)kv_heads * (Q8_ATTN_DIM / 4);
    const uint2 *k_base = reinterpret_cast<const uint2 *>(keys[r]) + (u64)kv_head * (Q8_ATTN_DIM / 4) + lane;
    const uint2 *v_base = reinterpret_cast<const uint2 *>(values[r]) + (u64)kv_head * (Q8_ATTN_DIM / 4) + lane;

    if (w_begin < w_end) {
        uint2 k_cur = __ldg(k_base + (u64)w_begin * kv_stride);
        uint2 v_cur = __ldg(v_base + (u64)w_begin * kv_stride);
        for (int pos = w_begin; pos < w_end; pos++) {
            uint2 k_nxt = make_uint2(0u, 0u);
            uint2 v_nxt = make_uint2(0u, 0u);
            if (pos + 1 < w_end) {
                k_nxt = __ldg(k_base + (u64)(pos + 1) * kv_stride);
                v_nxt = __ldg(v_base + (u64)(pos + 1) * kv_stride);
            }
            const float2 k01 = q8s_f16x2_to_f32x2(k_cur.x);
            const float2 k23 = q8s_f16x2_to_f32x2(k_cur.y);
            const float2 v01 = q8s_f16x2_to_f32x2(v_cur.x);
            const float2 v23 = q8s_f16x2_to_f32x2(v_cur.y);
            #pragma unroll
            for (int h = 0; h < GROUP; h++) {
                float dot = qv[h].x * k01.x + qv[h].y * k01.y + qv[h].z * k23.x + qv[h].w * k23.y;
                dot = q8s_warp_sum(dot);
                const float m_new = fmaxf(mv[h], dot);
                const float alpha = exp2f(mv[h] - m_new);
                const float p = exp2f(dot - m_new);
                mv[h] = m_new;
                lv[h] = fmaf(lv[h], alpha, p);
                ov[h].x = fmaf(ov[h].x, alpha, p * v01.x);
                ov[h].y = fmaf(ov[h].y, alpha, p * v01.y);
                ov[h].z = fmaf(ov[h].z, alpha, p * v23.x);
                ov[h].w = fmaf(ov[h].w, alpha, p * v23.y);
            }
            k_cur = k_nxt;
            v_cur = v_nxt;
        }
    }

    const int out_stride = prefix_chunks + chunks;
    #pragma unroll
    for (int h = 0; h < GROUP; h++) {
        *reinterpret_cast<float4 *>(&sh_o[warp][d0]) = ov[h];
        if (lane == 0) {
            sh_m[warp] = mv[h];
            sh_l[warp] = lv[h];
        }
        __syncthreads();
        float gm = fmaxf(fmaxf(sh_m[0], sh_m[1]), fmaxf(sh_m[2], sh_m[3]));
        const float w0 = sh_l[0] > 0.0f ? exp2f(sh_m[0] - gm) : 0.0f;
        const float w1 = sh_l[1] > 0.0f ? exp2f(sh_m[1] - gm) : 0.0f;
        const float w2 = sh_l[2] > 0.0f ? exp2f(sh_m[2] - gm) : 0.0f;
        const float w3 = sh_l[3] > 0.0f ? exp2f(sh_m[3] - gm) : 0.0f;
        const float merged = w0 * sh_o[0][tid] + w1 * sh_o[1][tid]
                           + w2 * sh_o[2][tid] + w3 * sh_o[3][tid];
        float *out = partial
            + (((u64)r * heads + kv_head * GROUP + h) * out_stride + prefix_chunks + chunk_idx)
            * (Q8_ATTN_DIM + 2);
        out[tid] = merged;
        if (tid == 0) {
            out[Q8_ATTN_DIM] = gm * 0.6931471805599453f;
            out[Q8_ATTN_DIM + 1] = w0 * sh_l[0] + w1 * sh_l[1] + w2 * sh_l[2] + w3 * sh_l[3];
        }
        __syncthreads();
    }
}

// Fused multi-slot attention combine (both non-cascade and cascade) + quantize32_q8.
// Grid: (heads, rows, 1), block 128.
extern "C" __global__ void __launch_bounds__(128)
q8_0_attention_combine_quant_slots(
    const float *partial, signed char *q_out, float *scales_out,
    int heads, int prefix_chunks, int suffix_chunks, int prefix_len,
    const int *positions, int *status) {
    __shared__ float weights[64];
    __shared__ float denominator;

    const int head = (int)blockIdx.x, r = (int)blockIdx.y;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int stride = prefix_chunks + suffix_chunks;
    const int count = positions[r] + 1;

    int prefix_active = 0, active = 0;
    if (prefix_len > 0) {
        const int pc = q8_attn_row_chunk(prefix_len, prefix_chunks);
        prefix_active = (prefix_len + pc - 1) / pc;
        const int suffix = count - prefix_len;
        const int sc = q8_attn_row_chunk(suffix, suffix_chunks);
        active = prefix_active + (suffix + sc - 1) / sc;
    } else {
        const int c = q8_attn_row_chunk(count, suffix_chunks);
        active = (count + c - 1) / c;
    }

    const float *base = partial + ((u64)r * heads + head) * stride * (Q8_ATTN_DIM + 2);
    auto chunk_at = [&](int j) -> u64 {
        if (prefix_len > 0) {
            return (u64)(j < prefix_active ? j : (prefix_chunks + (j - prefix_active)))
                 * (Q8_ATTN_DIM + 2);
        }
        return (u64)j * (Q8_ATTN_DIM + 2);
    };

    if (warp == 0) {
        float maximum = -__int_as_float(0x7f800000);
        for (int j = lane; j < active; j += 32)
            maximum = fmaxf(maximum, __ldg(base + chunk_at(j) + Q8_ATTN_DIM));
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
        float total = 0.0f;
        for (int j = lane; j < active; j += 32) {
            const float *stats = base + chunk_at(j) + Q8_ATTN_DIM;
            const float w = expf(__ldg(stats) - maximum);
            weights[j] = w;
            total += w * __ldg(stats + 1);
        }
        total = q8s_warp_sum(total);
        if (lane == 0) denominator = total;
    }
    __syncthreads();

    float value = 0.0f;
    for (int j = 0; j < active; j++) {
        value = fmaf(weights[j], __ldg(base + chunk_at(j) + tid), value);
    }
    const float out_val = value / denominator;
    const u64 elem_base = ((u64)r * heads + head) * Q8_ATTN_DIM + warp * 32;
    q8s_quantize_warp32(out_val, q_out + elem_base, scales_out + (elem_base >> 5), status);
}
