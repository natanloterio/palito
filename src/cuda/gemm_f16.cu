// F16-weight prefill projection on FP16 tensor cores for the relaxed profiles
// (int8-prefill, int8-fast); same ABI as prefill_matmul, grid
// (ceil(rows / 128), ceil(tokens / 128)), 256 threads, 40 KB static shared memory.
// y[t * rows + r] = sum_k w[r][k] * x[t][k] with F16 weights read as stored, the
// F32 activations rounded to F16 as they are staged (as llama.cpp's cuBLAS F16
// path), and F32 accumulation. Requires width % 32 == 0.
// Each block covers 128 rows x 128 tokens in K steps of 32: weights arrive by
// cp.async into the other buffer while the current one computes, activations by
// register prefetch. 8 warps (2 along rows x 4 along tokens) each own 64 x 32
// outputs: 4 x 4 m16n8k16 MMAs per 16 columns, fragments loaded with ldmatrix.
#define GF16_BM 128
#define GF16_BN 128
#define GF16_BK 32
// Halves per shared row: 80 bytes keeps ldmatrix rows on distinct banks.
#define GF16_STRIDE 40

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned int gf16_pair(float lo, float hi) {
    unsigned int pair;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(hi), "f"(lo));
    return pair;
}

__device__ __forceinline__ unsigned int gbf16_pair(float lo, float hi) {
    unsigned int pair;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(hi), "f"(lo));
    return pair;
}

__device__ __forceinline__ unsigned int gf16_shared(const void *p) {
    return (unsigned int)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void gf16_ldmatrix(unsigned int (&r)[4], const unsigned short *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(gf16_shared(p)));
}

// x minus its BF16 rounding: the low part of a two-term BF16 split of x.
__device__ __forceinline__ float gbf16_residual(float v) {
    return v - __uint_as_float(gbf16_pair(v, 0.0f) << 16);
}

template<bool IsBf16, bool Lo = false>
__device__ __forceinline__ void gemm_f16_bf16_impl(
    const u8 *w, const float *x, float *y, int width, int rows, int tokens,
    unsigned short (&a_tile)[2][GF16_BM][GF16_STRIDE],
    unsigned short (&b_tile)[2][GF16_BN][GF16_STRIDE]) {
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int group = lane / 4, thread = lane % 4;
    const int row0 = blockIdx.x * GF16_BM, token0 = blockIdx.y * GF16_BN;
    const int warp_row = (warp % 2) * 64, warp_token = (warp / 2) * 32;
    const unsigned short *weights = (const unsigned short *)w;

    auto load_weights = [&](int k, int buffer) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            int chunk = tid + j * 256, row = chunk / 4, column = (chunk % 4) * 8;
            bool valid = row0 + row < rows;
            const unsigned short *source =
                valid ? weights + (u64)(row0 + row) * width + k + column : weights;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                :: "r"(gf16_shared(&a_tile[buffer][row][column])), "l"(source),
                   "r"(valid ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float4 staged[4];
    auto fetch_inputs = [&](int k) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int item = tid + j * 256, token = item / 8, column = (item % 8) * 4;
            staged[j] = token0 + token < tokens
                ? *(const float4 *)(x + (u64)(token0 + token) * width + k + column)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    auto store_inputs = [&](int buffer) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int item = tid + j * 256, token = item / 8, column = (item % 8) * 4;
            if constexpr (Lo) {
                *(uint2 *)&b_tile[buffer][token][column] = make_uint2(
                    gbf16_pair(gbf16_residual(staged[j].x), gbf16_residual(staged[j].y)),
                    gbf16_pair(gbf16_residual(staged[j].z), gbf16_residual(staged[j].w)));
            } else if constexpr (IsBf16) {
                *(uint2 *)&b_tile[buffer][token][column] = make_uint2(
                    gbf16_pair(staged[j].x, staged[j].y), gbf16_pair(staged[j].z, staged[j].w));
            } else {
                *(uint2 *)&b_tile[buffer][token][column] = make_uint2(
                    gf16_pair(staged[j].x, staged[j].y), gf16_pair(staged[j].z, staged[j].w));
            }
        }
    };

    float acc[4][4][4];
    #pragma unroll
    for (int m = 0; m < 4; m++)
        #pragma unroll
        for (int n = 0; n < 4; n++)
            #pragma unroll
            for (int i = 0; i < 4; i++) acc[m][n][i] = 0.0f;

    load_weights(0, 0);
    fetch_inputs(0);
    store_inputs(0);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    for (int k = 0; k < width; k += GF16_BK) {
        const int current = (k / GF16_BK) % 2;
        const bool more = k + GF16_BK < width;
        if (more) {
            load_weights(k + GF16_BK, current ^ 1);
            fetch_inputs(k + GF16_BK);
        }
        #pragma unroll
        for (int kk = 0; kk < GF16_BK; kk += 16) {
            unsigned int a[4][4], b[2][4];
            #pragma unroll
            for (int m = 0; m < 4; m++)
                gf16_ldmatrix(a[m], &a_tile[current][warp_row + m * 16 + lane % 16][kk + (lane / 16) * 8]);
            #pragma unroll
            for (int p = 0; p < 2; p++)
                gf16_ldmatrix(b[p], &b_tile[current][warp_token + p * 16 + (lane / 16) * 8 + lane % 8]
                                           [kk + ((lane / 8) % 2) * 8]);
            #pragma unroll
            for (int m = 0; m < 4; m++)
                #pragma unroll
                for (int n = 0; n < 4; n++) {
                    if constexpr (IsBf16) {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                                : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]),
                                  "r"(b[n / 2][(n % 2) * 2]), "r"(b[n / 2][(n % 2) * 2 + 1]));
                    } else {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                                : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]),
                                  "r"(b[n / 2][(n % 2) * 2]), "r"(b[n / 2][(n % 2) * 2 + 1]));
                    }
                }
        }
        if (more) store_inputs(current ^ 1);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int row = row0 + warp_row + m * 16 + group + (i / 2) * 8;
                int token = token0 + warp_token + n * 8 + thread * 2 + i % 2;
                if (row < rows && token < tokens) {
                    if constexpr (Lo) y[(u64)token * rows + row] += acc[m][n][i];
                    else y[(u64)token * rows + row] = acc[m][n][i];
                }
            }
        }
    }
}
#endif

extern "C" __global__ void __launch_bounds__(256)
gemm_f16(const u8 *w, int kind, const float *x, float *y, int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short a_tile[2][GF16_BM][GF16_STRIDE];
    __shared__ __align__(16) unsigned short b_tile[2][GF16_BN][GF16_STRIDE];
    if (kind == 30) {
        gemm_f16_bf16_impl<true>(w, x, y, width, rows, tokens, a_tile, b_tile);
    } else {
        gemm_f16_bf16_impl<false>(w, x, y, width, rows, tokens, a_tile, b_tile);
    }
#endif
}

// Second term of a two-term BF16 split for BF16 weights: y += W . (x - bf16(x)).
// Run after gemm_f16 (kind 30) on the same grid; together they keep ~16 mantissa bits
// of the F32 activations instead of BF16's 8.
extern "C" __global__ void __launch_bounds__(256)
gemm_bf16_lo(const u8 *w, int kind, const float *x, float *y, int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short a_tile[2][GF16_BM][GF16_STRIDE];
    __shared__ __align__(16) unsigned short b_tile[2][GF16_BN][GF16_STRIDE];
    gemm_f16_bf16_impl<true, true>(w, x, y, width, rows, tokens, a_tile, b_tile);
#endif
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ float gf16_block_max256(float val, float (&sh)[8]) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));
    if (lane == 0) sh[warp] = val;
    __syncthreads();
    float mx = (lane < 8) ? sh[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    return __shfl_sync(0xffffffffu, mx, 0);
}
#endif

// Per-token dynamically scaled F32 -> FP16 row quantizer (full FP32 dynamic range, 11-bit mantissa).
// Grid: (tokens, 1, 1), Block: 256. Requires width % 8 == 0.
extern "C" __global__ void __launch_bounds__(256)
quantize_row_f16(const float *x, unsigned short *x_f16, float *x_scales, int width) {
#if __CUDA_ARCH__ >= 800
    __shared__ float sh_max[8];
    const int tid = threadIdx.x, tok = blockIdx.x, n4 = width >> 2;
    const float4 *xr = reinterpret_cast<const float4 *>(x + (u64)tok * width);
    uint2 *yr = reinterpret_cast<uint2 *>(x_f16 + (u64)tok * width);
    float mx = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 v = xr[i];
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    mx = gf16_block_max256(mx, sh_max);
    float scale = mx > 0.0f ? (mx * (1.0f / 256.0f)) : 0.0f;
    float inv = mx > 0.0f ? (256.0f / mx) : 0.0f;
    if (tid == 0) x_scales[tok] = scale;
    for (int i = tid; i < n4; i += 256) {
        float4 v = xr[i];
        yr[i] = make_uint2(gf16_pair(v.x * inv, v.y * inv), gf16_pair(v.z * inv, v.w * inv));
    }
#endif
}

// Fused SwiGLU + per-token scaled FP16 quantizer (zero spills, L1-cached 2-pass).
// Grid: (tokens, 1, 1), Block: 256. Requires width % 4 == 0.
extern "C" __global__ void __launch_bounds__(256)
swiglu_row_f16(const float *gate, const float *up, unsigned short *x_f16, float *x_scales, int width) {
#if __CUDA_ARCH__ >= 800
    __shared__ float sh_max[8];
    const int tid = threadIdx.x, tok = blockIdx.x, n4 = width >> 2;
    const float4 *gr = reinterpret_cast<const float4 *>(gate + (u64)tok * width);
    const float4 *ur = reinterpret_cast<const float4 *>(up + (u64)tok * width);
    uint2 *yr = reinterpret_cast<uint2 *>(x_f16 + (u64)tok * width);
    auto act = [](float g, float u) { return (g / (1.0f + expf(-g))) * u; };
    float mx = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 gv = gr[i], uv = ur[i];
        float4 v = make_float4(act(gv.x, uv.x), act(gv.y, uv.y), act(gv.z, uv.z), act(gv.w, uv.w));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    mx = gf16_block_max256(mx, sh_max);
    float scale = mx > 0.0f ? (mx * (1.0f / 256.0f)) : 0.0f;
    float inv = mx > 0.0f ? (256.0f / mx) : 0.0f;
    if (tid == 0) x_scales[tok] = scale;
    for (int i = tid; i < n4; i += 256) {
        float4 gv = gr[i], uv = ur[i];
        float4 v = make_float4(act(gv.x, uv.x), act(gv.y, uv.y), act(gv.z, uv.z), act(gv.w, uv.w));
        yr[i] = make_uint2(gf16_pair(v.x * inv, v.y * inv), gf16_pair(v.z * inv, v.w * inv));
    }
#endif
}

// Fused Gemma 4 GeGLU + per-token scaled FP16 quantizer (zero spills, L1-cached 2-pass).
// Grid: (tokens, 1, 1), Block: 256. Requires width % 4 == 0.
extern "C" __global__ void __launch_bounds__(256)
geglu_row_f16(const float *gate, const float *up, unsigned short *x_f16, float *x_scales, int width) {
#if __CUDA_ARCH__ >= 800
    __shared__ float sh_max[8];
    const int tid = threadIdx.x, tok = blockIdx.x, n4 = width >> 2;
    const float4 *gr = reinterpret_cast<const float4 *>(gate + (u64)tok * width);
    const float4 *ur = reinterpret_cast<const float4 *>(up + (u64)tok * width);
    uint2 *yr = reinterpret_cast<uint2 *>(x_f16 + (u64)tok * width);
    auto act = [](float g, float u) {
        return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * g * (1.0f + 0.044715f * g * g))) * u;
    };
    float mx = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 gv = gr[i], uv = ur[i];
        float4 v = make_float4(act(gv.x, uv.x), act(gv.y, uv.y), act(gv.z, uv.z), act(gv.w, uv.w));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    mx = gf16_block_max256(mx, sh_max);
    float scale = mx > 0.0f ? (mx * (1.0f / 256.0f)) : 0.0f;
    float inv = mx > 0.0f ? (256.0f / mx) : 0.0f;
    if (tid == 0) x_scales[tok] = scale;
    for (int i = tid; i < n4; i += 256) {
        float4 gv = gr[i], uv = ur[i];
        float4 v = make_float4(act(gv.x, uv.x), act(gv.y, uv.y), act(gv.z, uv.z), act(gv.w, uv.w));
        yr[i] = make_uint2(gf16_pair(v.x * inv, v.y * inv), gf16_pair(v.z * inv, v.w * inv));
    }
#endif
}

// Fused sigmoid/SiLU gate + per-token scaled FP16 quantizer. Grid: (tokens, 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256)
sigmoid_gate_row_f16(const float *src, const float *gate, unsigned short *x_f16, float *x_scales,
                     int width, int silu) {
#if __CUDA_ARCH__ >= 800
    __shared__ float sh_max[8];
    const int tid = threadIdx.x, tok = blockIdx.x, n4 = width >> 2;
    const float4 *sr = reinterpret_cast<const float4 *>(src + (u64)tok * width);
    const float4 *gr = reinterpret_cast<const float4 *>(gate + (u64)tok * width);
    uint2 *yr = reinterpret_cast<uint2 *>(x_f16 + (u64)tok * width);
    auto act = [&](float s, float g) { return s * ((silu ? g : 1.0f) / (1.0f + expf(-g))); };
    float mx = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 sv = sr[i], gv = gr[i];
        float4 v = make_float4(act(sv.x, gv.x), act(sv.y, gv.y), act(sv.z, gv.z), act(sv.w, gv.w));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    mx = gf16_block_max256(mx, sh_max);
    float scale = mx > 0.0f ? (mx * (1.0f / 256.0f)) : 0.0f;
    float inv = mx > 0.0f ? (256.0f / mx) : 0.0f;
    if (tid == 0) x_scales[tok] = scale;
    for (int i = tid; i < n4; i += 256) {
        float4 sv = sr[i], gv = gr[i];
        float4 v = make_float4(act(sv.x, gv.x), act(sv.y, gv.y), act(sv.z, gv.z), act(sv.w, gv.w));
        yr[i] = make_uint2(gf16_pair(v.x * inv, v.y * inv), gf16_pair(v.z * inv, v.w * inv));
    }
#endif
}

// High-occupancy (2-3 blocks/SM, 0 spills) on-the-fly dequantizing Q4_K / Q6_K -> FP16 Tensor-Core GEMM.
// Unpacks 16 weights/thread into shared memory once across BN=64/128 tokens while streaming pre-converted
// FP16 activations via cp.async, accumulating straight in FP32 MMA registers across all K.
#if __CUDA_ARCH__ >= 800
template<int Kind, int BN>
__device__ __forceinline__ void gemm_packed_f16_scaled_impl(
    const u8 *w, const unsigned short *x_f16, const float *x_scales, float *y,
    int width, int rows, int tokens,
    unsigned short (&a_tile)[2][GF16_BM][GF16_STRIDE],
    unsigned short (&b_tile)[2][BN][GF16_STRIDE]) {
    constexpr int WT = BN / 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, thread = lane & 3;
    const int m_tiles = (int)gridDim.x, n_tiles = (int)gridDim.y;
    const int bid = (int)blockIdx.y * m_tiles + (int)blockIdx.x;
    const int group_blocks = 8 * n_tiles;
    const int group_id = bid / group_blocks;
    const int first_m = group_id * 8;
    const int gs = min(m_tiles - first_m, 8);
    const int rem = bid - group_id * group_blocks;
    const int row0 = (first_m + (rem % gs)) * GF16_BM;
    const int token0 = (rem / gs) * BN;
    const int warp_row = (warp & 1) * 64, warp_token = (warp >> 1) * (BN / 4);
    const int w_row = tid >> 1, w_half = tid & 1;
    const bool row_ok = row0 + w_row < rows;

    auto load_b = [&](int k, int buf) {
        constexpr int ITERS = (BN * 4) / 256;
        #pragma unroll
        for (int j = 0; j < ITERS; j++) {
            int chunk = tid + j * 256, tok = chunk >> 2, col = (chunk & 3) * 8;
            bool ok = token0 + tok < tokens;
            const unsigned short *src = x_f16 + (u64)(ok ? (token0 + tok) : 0) * width + k + col;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                :: "r"(gf16_shared(&b_tile[buf][tok][col])), "l"(src), "r"(ok ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    uint4 wq, wh;
    float w_scale = 0.0f, w_nmin = 0.0f;
    auto fetch_all = [&](int k) {
        wq = make_uint4(0u, 0u, 0u, 0u);
        wh = make_uint4(0u, 0u, 0u, 0u);
        w_scale = 0.0f;
        w_nmin = 0.0f;
        if (!row_ok) return;
        if constexpr (Kind == 12) {
            const u8 *p = w + (((u64)(row0 + w_row) * width + k) >> 8) * 144;
            int gi = (k & 255) >> 5;
            uint4 hdr = *(const uint4 *)p;
            wq = *(const uint4 *)(p + 16 + (gi >> 1) * 32 + w_half * 16);
            int sh8 = 8 * (gi & 3);
            int b_lo = (int)((hdr.y >> sh8) & 255u);
            int b_mi = (int)((hdr.z >> sh8) & 255u);
            int b_hi = (int)((hdr.w >> sh8) & 255u);
            int sc = gi < 4 ? (b_lo & 63) : ((b_hi & 15) | ((b_lo >> 6) << 4));
            int mn = gi < 4 ? (b_mi & 63) : ((b_hi >> 4) | ((b_mi >> 6) << 4));
            w_scale = half_value_bits(hdr.x & 0xffffu) * (float)sc;
            w_nmin = -half_value_bits(hdr.x >> 16) * (float)mn;
        } else {
            const u8 *p = w + (((u64)(row0 + w_row) * width + k) >> 8) * 210;
            int i = (k & 255) + w_half * 16;
            int ph = i >> 7, pq = (i & 127) >> 5, col0 = i & 31;
            const unsigned short *lo = (const unsigned short *)(p + ph * 64 + (pq & 1) * 32 + col0);
            const unsigned short *hi = (const unsigned short *)(p + 128 + ph * 32 + col0);
            wq = make_uint4(
                (unsigned int)lo[0] | ((unsigned int)lo[1] << 16),
                (unsigned int)lo[2] | ((unsigned int)lo[3] << 16),
                (unsigned int)lo[4] | ((unsigned int)lo[5] << 16),
                (unsigned int)lo[6] | ((unsigned int)lo[7] << 16));
            wh = make_uint4(
                (unsigned int)hi[0] | ((unsigned int)hi[1] << 16),
                (unsigned int)hi[2] | ((unsigned int)hi[3] << 16),
                (unsigned int)hi[4] | ((unsigned int)hi[5] << 16),
                (unsigned int)hi[6] | ((unsigned int)hi[7] << 16));
            w_scale = half_value_bits(*(const unsigned short *)(p + 208))
                * (float)(signed char)p[192 + (i >> 4)];
        }
    };

    auto store_w = [&](int k, int buf) {
        unsigned int words[4] = {wq.x, wq.y, wq.z, wq.w};
        unsigned int hwords[4] = {wh.x, wh.y, wh.z, wh.w};
        unsigned int out_p[8];
        if constexpr (Kind == 12) {
            int shift = ((k >> 5) & 1) * 4;
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                unsigned int v = words[u] >> shift;
                float f0 = fmaf(w_scale, (float)(v & 15u), w_nmin);
                float f1 = fmaf(w_scale, (float)((v >> 8) & 15u), w_nmin);
                float f2 = fmaf(w_scale, (float)((v >> 16) & 15u), w_nmin);
                float f3 = fmaf(w_scale, (float)((v >> 24) & 15u), w_nmin);
                out_p[2 * u] = gf16_pair(f0, f1);
                out_p[2 * u + 1] = gf16_pair(f2, f3);
            }
        } else {
            int pq = ((k & 127) >> 5);
            int lsh = 4 * (pq >> 1), hsh = 2 * pq;
            float bias = -32.0f * w_scale;
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                unsigned int lo = (words[u] >> lsh) & 0x0f0f0f0fu;
                unsigned int hi = ((hwords[u] >> hsh) & 0x03030303u) << 4;
                unsigned int v = lo | hi;
                float f0 = fmaf(w_scale, (float)(v & 63u), bias);
                float f1 = fmaf(w_scale, (float)((v >> 8) & 63u), bias);
                float f2 = fmaf(w_scale, (float)((v >> 16) & 63u), bias);
                float f3 = fmaf(w_scale, (float)((v >> 24) & 63u), bias);
                out_p[2 * u] = gf16_pair(f0, f1);
                out_p[2 * u + 1] = gf16_pair(f2, f3);
            }
        }
        uint4 *dst = reinterpret_cast<uint4 *>(&a_tile[buf][w_row][w_half * 16]);
        dst[0] = make_uint4(out_p[0], out_p[1], out_p[2], out_p[3]);
        dst[1] = make_uint4(out_p[4], out_p[5], out_p[6], out_p[7]);
    };

    float acc[4][WT][4];
    #pragma unroll
    for (int m = 0; m < 4; m++)
        #pragma unroll
        for (int n = 0; n < WT; n++)
            #pragma unroll
            for (int i = 0; i < 4; i++) acc[m][n][i] = 0.0f;

    load_b(0, 0);
    fetch_all(0);
    store_w(0, 0);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    for (int k = 0; k < width; k += GF16_BK) {
        int cur = (k >> 5) & 1;
        bool more = k + GF16_BK < width;
        if (more) {
            load_b(k + GF16_BK, cur ^ 1);
            fetch_all(k + GF16_BK);
        }
        #pragma unroll
        for (int kk = 0; kk < GF16_BK; kk += 16) {
            unsigned int a[4][4], b[WT / 2][4];
            #pragma unroll
            for (int m = 0; m < 4; m++)
                gf16_ldmatrix(a[m], &a_tile[cur][warp_row + m * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
            #pragma unroll
            for (int p = 0; p < WT / 2; p++)
                gf16_ldmatrix(b[p], &b_tile[cur][warp_token + p * 16 + (lane >> 4) * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]);
            #pragma unroll
            for (int m = 0; m < 4; m++)
                #pragma unroll
                for (int n = 0; n < WT; n++)
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                        : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]),
                          "r"(b[n / 2][(n % 2) * 2]), "r"(b[n / 2][(n % 2) * 2 + 1]));
        }
        if (more) store_w(k + GF16_BK, cur ^ 1);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    #pragma unroll
    for (int n = 0; n < WT; n++) {
        int t0 = token0 + warp_token + n * 8 + thread * 2;
        float s0 = t0 < tokens ? x_scales[t0] : 0.0f;
        float s1 = t0 + 1 < tokens ? x_scales[t0 + 1] : 0.0f;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int r0 = row0 + warp_row + m * 16 + group;
            if (r0 < rows) {
                if (t0 < tokens) y[(u64)t0 * rows + r0] = acc[m][n][0] * s0;
                if (t0 + 1 < tokens) y[(u64)(t0 + 1) * rows + r0] = acc[m][n][1] * s1;
            }
            if (r0 + 8 < rows) {
                if (t0 < tokens) y[(u64)t0 * rows + r0 + 8] = acc[m][n][2] * s0;
                if (t0 + 1 < tokens) y[(u64)(t0 + 1) * rows + r0 + 8] = acc[m][n][3] * s1;
            }
        }
    }
}
#endif

extern "C" __global__ void __launch_bounds__(256, 2)
gemm_q4k_f16_bn128(const u8 *w, const unsigned short *x_f16, const float *x_scales, float *y,
                   int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short a_tile[2][GF16_BM][GF16_STRIDE];
    __shared__ __align__(16) unsigned short b_tile[2][128][GF16_STRIDE];
    gemm_packed_f16_scaled_impl<12, 128>(w, x_f16, x_scales, y, width, rows, tokens, a_tile, b_tile);
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2)
gemm_q6k_f16_bn128(const u8 *w, const unsigned short *x_f16, const float *x_scales, float *y,
                   int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short a_tile[2][GF16_BM][GF16_STRIDE];
    __shared__ __align__(16) unsigned short b_tile[2][128][GF16_STRIDE];
    gemm_packed_f16_scaled_impl<14, 128>(w, x_f16, x_scales, y, width, rows, tokens, a_tile, b_tile);
#endif
}

extern "C" __global__ void __launch_bounds__(256, 3)
gemm_q4k_f16_bn64(const u8 *w, const unsigned short *x_f16, const float *x_scales, float *y,
                  int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short a_tile[2][GF16_BM][GF16_STRIDE];
    __shared__ __align__(16) unsigned short b_tile[2][64][GF16_STRIDE];
    gemm_packed_f16_scaled_impl<12, 64>(w, x_f16, x_scales, y, width, rows, tokens, a_tile, b_tile);
#endif
}

extern "C" __global__ void __launch_bounds__(256, 3)
gemm_q6k_f16_bn64(const u8 *w, const unsigned short *x_f16, const float *x_scales, float *y,
                  int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short a_tile[2][GF16_BM][GF16_STRIDE];
    __shared__ __align__(16) unsigned short b_tile[2][64][GF16_STRIDE];
    gemm_packed_f16_scaled_impl<14, 64>(w, x_f16, x_scales, y, width, rows, tokens, a_tile, b_tile);
#endif
}

#if __CUDA_ARCH__ >= 800
// BK = 64, BN = 64 XOR-swizzled 48 KB Tensor-Core GEMM (2 blocks/SM, 0 spills):
// unpacks both low and high nibbles of each Q4_K uint4 in a single load (50% fewer global
// weight reads and 50% fewer barriers than BK = 32, hiding full GDDR7 HBM latency).
template<int Kind, int BN>
__device__ __forceinline__ void gemm_packed_f16_bk64_impl(
    const u8 *w, const unsigned short *x_f16, const float *x_scales, float *y,
    int width, int rows, int tokens,
    unsigned short (&a_tile)[2][128][64], unsigned short (&b_tile)[2][BN][64]) {
    constexpr int WT = BN / 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, thread = lane & 3, l7 = lane & 7;
    const int m_tiles = (int)gridDim.x, n_tiles = (int)gridDim.y;
    const int bid = (int)blockIdx.y * m_tiles + (int)blockIdx.x;
    const int group_blocks = 8 * n_tiles;
    const int group_id = bid / group_blocks;
    const int first_m = group_id * 8;
    const int gs = min(m_tiles - first_m, 8);
    const int rem = bid - group_id * group_blocks;
    const int row0 = (first_m + (rem % gs)) * 128;
    const int token0 = (rem / gs) * BN;
    const int warp_row = (warp & 1) * 64, warp_token = (warp >> 1) * (BN / 4);
    const int w_row = tid >> 1, w_half = tid & 1, r7 = w_row & 7;
    const bool row_ok = row0 + w_row < rows;

    auto load_b = [&](int k, int buf) {
        constexpr int ITERS = (BN * 8) / 256;
        #pragma unroll
        for (int j = 0; j < ITERS; j++) {
            int chunk = tid + j * 256, tok = chunk >> 3, c8 = chunk & 7;
            bool ok = token0 + tok < tokens;
            const unsigned short *src = x_f16 + (u64)(ok ? (token0 + tok) : 0) * width + k + c8 * 8;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                :: "r"(gf16_shared(&b_tile[buf][tok][(c8 ^ (tok & 7)) * 8])), "l"(src), "r"(ok ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    uint4 wq0, wq1, wh;
    float ws0 = 0.0f, wm0 = 0.0f, ws1 = 0.0f, wm1 = 0.0f;
    auto fetch_all = [&](int k) {
        wq0 = make_uint4(0u, 0u, 0u, 0u);
        wq1 = make_uint4(0u, 0u, 0u, 0u);
        wh = make_uint4(0u, 0u, 0u, 0u);
        ws0 = wm0 = ws1 = wm1 = 0.0f;
        if (!row_ok) return;
        if constexpr (Kind == 12) {
            const u8 *p = w + (((u64)(row0 + w_row) * width + k) >> 8) * 144;
            int gi = (k & 255) >> 5;
            uint4 hdr = *(const uint4 *)p;
            wq0 = *(const uint4 *)(p + 16 + (gi >> 1) * 32 + w_half * 16);
            float d = half_value_bits(hdr.x & 0xffffu);
            float dm = -half_value_bits(hdr.x >> 16);
            #pragma unroll
            for (int subg = 0; subg < 2; subg++) {
                int g = gi + subg, sh8 = 8 * (g & 3);
                int b_lo = (int)((hdr.y >> sh8) & 255u);
                int b_mi = (int)((hdr.z >> sh8) & 255u);
                int b_hi = (int)((hdr.w >> sh8) & 255u);
                int sc = g < 4 ? (b_lo & 63) : ((b_hi & 15) | ((b_lo >> 6) << 4));
                int mn = g < 4 ? (b_mi & 63) : ((b_hi >> 4) | ((b_mi >> 6) << 4));
                if (subg == 0) {
                    ws0 = d * (float)sc;
                    wm0 = dm * (float)mn;
                } else {
                    ws1 = d * (float)sc;
                    wm1 = dm * (float)mn;
                }
            }
        } else {
            const u8 *p = w + (((u64)(row0 + w_row) * width + k) >> 8) * 210;
            int sub = k & 255, ph = sub >> 7, col0 = w_half * 16;
            const unsigned short *lo0 = (const unsigned short *)(p + ph * 64 + col0);
            const unsigned short *lo1 = (const unsigned short *)(p + ph * 64 + 32 + col0);
            const unsigned short *hi = (const unsigned short *)(p + 128 + ph * 32 + col0);
            wq0 = make_uint4(
                (unsigned int)lo0[0] | ((unsigned int)lo0[1] << 16),
                (unsigned int)lo0[2] | ((unsigned int)lo0[3] << 16),
                (unsigned int)lo0[4] | ((unsigned int)lo0[5] << 16),
                (unsigned int)lo0[6] | ((unsigned int)lo0[7] << 16));
            wq1 = make_uint4(
                (unsigned int)lo1[0] | ((unsigned int)lo1[1] << 16),
                (unsigned int)lo1[2] | ((unsigned int)lo1[3] << 16),
                (unsigned int)lo1[4] | ((unsigned int)lo1[5] << 16),
                (unsigned int)lo1[6] | ((unsigned int)lo1[7] << 16));
            wh = make_uint4(
                (unsigned int)hi[0] | ((unsigned int)hi[1] << 16),
                (unsigned int)hi[2] | ((unsigned int)hi[3] << 16),
                (unsigned int)hi[4] | ((unsigned int)hi[5] << 16),
                (unsigned int)hi[6] | ((unsigned int)hi[7] << 16));
            float d = half_value_bits(*(const unsigned short *)(p + 208));
            int sc_base = 192 + (sub >> 4) + w_half;
            ws0 = d * (float)(signed char)p[sc_base];
            ws1 = d * (float)(signed char)p[sc_base + 2];
        }
    };

    auto store_w = [&](int k, int buf) {
        unsigned int w0[4] = {wq0.x, wq0.y, wq0.z, wq0.w};
        if constexpr (Kind == 12) {
            #pragma unroll
            for (int subg = 0; subg < 2; subg++) {
                float sc = subg == 0 ? ws0 : ws1;
                float mn = subg == 0 ? wm0 : wm1;
                int shift = subg * 4;
                unsigned int out_p[8];
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    unsigned int v = w0[u] >> shift;
                    out_p[2 * u] = gf16_pair(
                        fmaf(sc, (float)(v & 15u), mn),
                        fmaf(sc, (float)((v >> 8) & 15u), mn));
                    out_p[2 * u + 1] = gf16_pair(
                        fmaf(sc, (float)((v >> 16) & 15u), mn),
                        fmaf(sc, (float)((v >> 24) & 15u), mn));
                }
                int c8_0 = subg * 4 + w_half * 2;
                *reinterpret_cast<uint4 *>(&a_tile[buf][w_row][(c8_0 ^ r7) * 8]) =
                    make_uint4(out_p[0], out_p[1], out_p[2], out_p[3]);
                *reinterpret_cast<uint4 *>(&a_tile[buf][w_row][((c8_0 + 1) ^ r7) * 8]) =
                    make_uint4(out_p[4], out_p[5], out_p[6], out_p[7]);
            }
        } else {
            unsigned int w1[4] = {wq1.x, wq1.y, wq1.z, wq1.w};
            unsigned int hw[4] = {wh.x, wh.y, wh.z, wh.w};
            int pq0 = (k & 127) >> 5;
            int lsh = 4 * (pq0 >> 1);
            #pragma unroll
            for (int subg = 0; subg < 2; subg++) {
                float sc = subg == 0 ? ws0 : ws1;
                float bias = -32.0f * sc;
                int hsh = 2 * (pq0 + subg);
                unsigned int out_p[8];
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    unsigned int src_w = subg == 0 ? w0[u] : w1[u];
                    unsigned int v = ((src_w >> lsh) & 0x0f0f0f0fu)
                        | (((hw[u] >> hsh) & 0x03030303u) << 4);
                    out_p[2 * u] = gf16_pair(
                        fmaf(sc, (float)(v & 63u), bias),
                        fmaf(sc, (float)((v >> 8) & 63u), bias));
                    out_p[2 * u + 1] = gf16_pair(
                        fmaf(sc, (float)((v >> 16) & 63u), bias),
                        fmaf(sc, (float)((v >> 24) & 63u), bias));
                }
                int c8_0 = subg * 4 + w_half * 2;
                *reinterpret_cast<uint4 *>(&a_tile[buf][w_row][(c8_0 ^ r7) * 8]) =
                    make_uint4(out_p[0], out_p[1], out_p[2], out_p[3]);
                *reinterpret_cast<uint4 *>(&a_tile[buf][w_row][((c8_0 + 1) ^ r7) * 8]) =
                    make_uint4(out_p[4], out_p[5], out_p[6], out_p[7]);
            }
        }
    };

    float acc[4][WT][4];
    #pragma unroll
    for (int m = 0; m < 4; m++)
        #pragma unroll
        for (int n = 0; n < WT; n++)
            #pragma unroll
            for (int i = 0; i < 4; i++) acc[m][n][i] = 0.0f;

    load_b(0, 0);
    fetch_all(0);
    store_w(0, 0);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    for (int k = 0; k < width; k += 64) {
        int cur = (k >> 6) & 1;
        bool more = k + 64 < width;
        if (more) {
            load_b(k + 64, cur ^ 1);
            fetch_all(k + 64);
        }
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            unsigned int a[4][4], b[WT / 2][4];
            int ac8 = (kk >> 3) + (lane >> 4);
            int bc8 = (kk >> 3) + ((lane >> 3) & 1);
            #pragma unroll
            for (int m = 0; m < 4; m++)
                gf16_ldmatrix(a[m], &a_tile[cur][warp_row + m * 16 + (lane & 15)][(ac8 ^ l7) * 8]);
            #pragma unroll
            for (int p = 0; p < WT / 2; p++)
                gf16_ldmatrix(b[p], &b_tile[cur][warp_token + p * 16 + (lane >> 4) * 8 + l7][(bc8 ^ l7) * 8]);
            #pragma unroll
            for (int m = 0; m < 4; m++)
                #pragma unroll
                for (int n = 0; n < WT; n++)
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                        : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]),
                          "r"(b[n / 2][(n % 2) * 2]), "r"(b[n / 2][(n % 2) * 2 + 1]));
        }
        if (more) store_w(k + 64, cur ^ 1);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    #pragma unroll
    for (int n = 0; n < WT; n++) {
        int t0 = token0 + warp_token + n * 8 + thread * 2;
        float s0 = t0 < tokens ? x_scales[t0] : 0.0f;
        float s1 = t0 + 1 < tokens ? x_scales[t0 + 1] : 0.0f;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int r0 = row0 + warp_row + m * 16 + group;
            if (r0 < rows) {
                if (t0 < tokens) y[(u64)t0 * rows + r0] = acc[m][n][0] * s0;
                if (t0 + 1 < tokens) y[(u64)(t0 + 1) * rows + r0] = acc[m][n][1] * s1;
            }
            if (r0 + 8 < rows) {
                if (t0 < tokens) y[(u64)t0 * rows + r0 + 8] = acc[m][n][2] * s0;
                if (t0 + 1 < tokens) y[(u64)(t0 + 1) * rows + r0 + 8] = acc[m][n][3] * s1;
            }
        }
    }
}
#endif

extern "C" __global__ void __launch_bounds__(256, 2)
gemm_q4k_f16_bk64_bn64(const u8 *w, const unsigned short *x_f16, const float *x_scales, float *y,
                       int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short a_tile[2][128][64];
    __shared__ __align__(16) unsigned short b_tile[2][64][64];
    gemm_packed_f16_bk64_impl<12, 64>(w, x_f16, x_scales, y, width, rows, tokens, a_tile, b_tile);
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2)
gemm_q6k_f16_bk64_bn64(const u8 *w, const unsigned short *x_f16, const float *x_scales, float *y,
                       int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short a_tile[2][128][64];
    __shared__ __align__(16) unsigned short b_tile[2][64][64];
    gemm_packed_f16_bk64_impl<14, 64>(w, x_f16, x_scales, y, width, rows, tokens, a_tile, b_tile);
#endif
}

extern "C" __global__ void __launch_bounds__(256, 1)
gemm_q4k_f16_bk64_bn128(const u8 *w, const unsigned short *x_f16, const float *x_scales, float *y,
                        int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char raw_bk64[];
    auto &a_tile = *reinterpret_cast<unsigned short (*)[2][128][64]>(raw_bk64);
    auto &b_tile = *reinterpret_cast<unsigned short (*)[2][128][64]>(raw_bk64 + 32768);
    gemm_packed_f16_bk64_impl<12, 128>(w, x_f16, x_scales, y, width, rows, tokens, a_tile, b_tile);
#endif
}

extern "C" __global__ void __launch_bounds__(256, 1)
gemm_q6k_f16_bk64_bn128(const u8 *w, const unsigned short *x_f16, const float *x_scales, float *y,
                        int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char raw_bk64[];
    auto &a_tile = *reinterpret_cast<unsigned short (*)[2][128][64]>(raw_bk64);
    auto &b_tile = *reinterpret_cast<unsigned short (*)[2][128][64]>(raw_bk64 + 32768);
    gemm_packed_f16_bk64_impl<14, 128>(w, x_f16, x_scales, y, width, rows, tokens, a_tile, b_tile);
#endif
}

// ============================================================================
// High-bandwidth Small-M (2 <= tokens < 128) FP16 / BF16 Tensor-Core GEMM:
// BM = 64, BN = 32, BK = 64, 128 threads (4 warps), 24 KB static XOR-swizzled
// SMEM -> 4 CTAs/SM on sm_120 (680 resident CTAs), full 128-byte aligned cache-line
// weight bursts via cp.async, 2x fewer barriers than BK=32, arbitrary Split-K,
// plus fused QKV and fused Gate+Up(+SwiGLU) multi-matrix entry points.
// ============================================================================
#if __CUDA_ARCH__ >= 800
template<bool IsBf16, bool SplitK>
__device__ __forceinline__ void gemm_f16_small_bk64_impl(
    const u8 *w, const float *x, float *y, int width, int rows, int tokens,
    int row0, int token0,
    unsigned short (&a_tile)[2][64][64],
    unsigned short (&b_tile)[2][32][64]) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, thread = lane & 3, l7 = lane & 7;
    const int warp_row = (warp & 1) * 32, warp_token = (warp >> 1) * 16;
    const unsigned short *weights = reinterpret_cast<const unsigned short *>(w);

    const int chunks = width >> 6;
    const int k_begin = SplitK ? (((chunks * (int)blockIdx.z) / (int)gridDim.z) << 6) : 0;
    const int k_end = SplitK ? (((chunks * ((int)blockIdx.z + 1)) / (int)gridDim.z) << 6) : width;
    if (SplitK) y += (u64)blockIdx.z * tokens * rows;

    auto load_weights = [&](int k, int buf) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int chunk = tid + j * 128, row = chunk >> 3, c8 = chunk & 7;
            bool valid = (row0 + row) < rows;
            const unsigned short *src =
                valid ? weights + (u64)(row0 + row) * width + k + (c8 << 3) : weights;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                :: "r"(gf16_shared(&a_tile[buf][row][(c8 ^ (row & 7)) << 3])),
                   "l"(src), "r"(valid ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float4 staged[4];
    auto fetch_inputs = [&](int k) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int item = tid + j * 128, tok = item >> 4, col4 = item & 15;
            staged[j] = (token0 + tok < tokens)
                ? *reinterpret_cast<const float4 *>(x + (u64)(token0 + tok) * width + k + (col4 << 2))
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };

    auto store_inputs = [&](int buf) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int item = tid + j * 128, tok = item >> 4, col4 = item & 15;
            int c8 = col4 >> 1, sub4 = (col4 & 1) << 2;
            int scol = ((c8 ^ (tok & 7)) << 3) | sub4;
            if constexpr (IsBf16) {
                *reinterpret_cast<uint2 *>(&b_tile[buf][tok][scol]) = make_uint2(
                    gbf16_pair(staged[j].x, staged[j].y), gbf16_pair(staged[j].z, staged[j].w));
            } else {
                *reinterpret_cast<uint2 *>(&b_tile[buf][tok][scol]) = make_uint2(
                    gf16_pair(staged[j].x, staged[j].y), gf16_pair(staged[j].z, staged[j].w));
            }
        }
    };

    float acc[2][2][4];
    #pragma unroll
    for (int m = 0; m < 2; m++)
        #pragma unroll
        for (int n = 0; n < 2; n++)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    if (k_begin < k_end) {
        load_weights(k_begin, 0);
        fetch_inputs(k_begin);
        store_inputs(0);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        for (int k = k_begin; k < k_end; k += 64) {
            const int cur = ((k - k_begin) >> 6) & 1;
            const bool more = (k + 64) < k_end;
            if (more) {
                load_weights(k + 64, cur ^ 1);
                fetch_inputs(k + 64);
            }
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                unsigned int a[2][4], b[4];
                int ac8 = (kk >> 3) + (lane >> 4);
                int bc8 = (kk >> 3) + ((lane >> 3) & 1);
                #pragma unroll
                for (int m = 0; m < 2; m++)
                    gf16_ldmatrix(a[m], &a_tile[cur][warp_row + m * 16 + (lane & 15)][(ac8 ^ l7) << 3]);
                gf16_ldmatrix(b, &b_tile[cur][warp_token + (lane >> 4) * 8 + l7][(bc8 ^ l7) << 3]);
                #pragma unroll
                for (int m = 0; m < 2; m++)
                    #pragma unroll
                    for (int n = 0; n < 2; n++) {
                        if constexpr (IsBf16) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                                : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]),
                                  "r"(b[n * 2]), "r"(b[n * 2 + 1]));
                        } else {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                                : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]),
                                  "r"(b[n * 2]), "r"(b[n * 2 + 1]));
                        }
                    }
            }
            if (more) store_inputs(cur ^ 1);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < 2; m++) {
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int row = row0 + warp_row + m * 16 + group + (i >> 1) * 8;
                int tok = token0 + warp_token + n * 8 + thread * 2 + (i & 1);
                if (row < rows && tok < tokens) y[(u64)tok * rows + row] = acc[m][n][i];
            }
        }
    }
}
#endif

extern "C" __global__ void __launch_bounds__(128, 4)
gemm_f16_small_bk64(const u8 *w, int kind, const float *x, float *y,
                    int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short a_tile[2][64][64];
    __shared__ __align__(16) unsigned short b_tile[2][32][64];
    const int row0 = (int)blockIdx.x * 64, token0 = (int)blockIdx.y * 32;
    if (gridDim.z > 1) {
        if (kind == 30) gemm_f16_small_bk64_impl<true, true>(w, x, y, width, rows, tokens, row0, token0, a_tile, b_tile);
        else gemm_f16_small_bk64_impl<false, true>(w, x, y, width, rows, tokens, row0, token0, a_tile, b_tile);
    } else {
        if (kind == 30) gemm_f16_small_bk64_impl<true, false>(w, x, y, width, rows, tokens, row0, token0, a_tile, b_tile);
        else gemm_f16_small_bk64_impl<false, false>(w, x, y, width, rows, tokens, row0, token0, a_tile, b_tile);
    }
#else
    (void)w; (void)kind; (void)x; (void)y; (void)width; (void)rows; (void)tokens;
#endif
}

// Fused Q + K + V Small-M FP16/BF16 GEMM (single launch sharing x).
// Grid: (ceil(q_rows/64) + ceil(k_rows/64) + ceil(v_rows/64), ceil(tokens/32), splits).
// When splits > 1, writes contiguous per-matrix split partials into `partials` (ignoring yq/yk/yv).
extern "C" __global__ void __launch_bounds__(128, 4)
gemm_f16_small_bk64_qkv(
    const u8 *wq, int q_rows, float *yq,
    const u8 *wk, int k_rows, float *yk,
    const u8 *wv, int v_rows, float *yv,
    float *partials, int kind, const float *x, int width, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short a_tile[2][64][64];
    __shared__ __align__(16) unsigned short b_tile[2][32][64];
    const int gx_q = (q_rows + 63) >> 6;
    const int gx_k = (k_rows + 63) >> 6;
    const int bx = (int)blockIdx.x;
    const int token0 = (int)blockIdx.y * 32;
    const bool splitk = gridDim.z > 1;
    const u8 *w;
    float *y;
    int rows, row0;
    if (bx < gx_q) {
        w = wq; rows = q_rows; row0 = bx * 64;
        y = splitk ? partials : yq;
    } else if (bx < gx_q + gx_k) {
        w = wk; rows = k_rows; row0 = (bx - gx_q) * 64;
        y = splitk ? (partials + (u64)gridDim.z * tokens * q_rows) : yk;
    } else {
        w = wv; rows = v_rows; row0 = (bx - gx_q - gx_k) * 64;
        y = splitk ? (partials + (u64)gridDim.z * tokens * (q_rows + k_rows)) : yv;
    }
    if (splitk) {
        if (kind == 30) gemm_f16_small_bk64_impl<true, true>(w, x, y, width, rows, tokens, row0, token0, a_tile, b_tile);
        else gemm_f16_small_bk64_impl<false, true>(w, x, y, width, rows, tokens, row0, token0, a_tile, b_tile);
    } else {
        if (kind == 30) gemm_f16_small_bk64_impl<true, false>(w, x, y, width, rows, tokens, row0, token0, a_tile, b_tile);
        else gemm_f16_small_bk64_impl<false, false>(w, x, y, width, rows, tokens, row0, token0, a_tile, b_tile);
    }
#else
    (void)wq; (void)q_rows; (void)yq; (void)wk; (void)k_rows; (void)yk;
    (void)wv; (void)v_rows; (void)yv; (void)partials; (void)kind; (void)x; (void)width; (void)tokens;
#endif
}

// Fused Gate + Up Small-M FP16/BF16 GEMM (single launch sharing x).
// Grid: (2 * ceil(rows/64), ceil(tokens/32), splits).
// When splits > 1, writes Gate partials to `partials[0..splits*tokens*rows]` and
// Up partials to `partials[splits*tokens*rows..2*splits*tokens*rows]`.
extern "C" __global__ void __launch_bounds__(128, 4)
gemm_f16_small_bk64_gate_up(
    const u8 *wg, const u8 *wu, int kind, const float *x,
    float *yg, float *yu, float *partials, int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short a_tile[2][64][64];
    __shared__ __align__(16) unsigned short b_tile[2][32][64];
    const int gx = (rows + 63) >> 6;
    const int bx = (int)blockIdx.x;
    const int token0 = (int)blockIdx.y * 32;
    const bool is_up = bx >= gx;
    const bool splitk = gridDim.z > 1;
    const u8 *w = is_up ? wu : wg;
    const int row0 = (is_up ? (bx - gx) : bx) * 64;
    float *y = splitk
        ? (partials + (is_up ? (u64)gridDim.z * tokens * rows : 0ull))
        : (is_up ? yu : yg);
    if (splitk) {
        if (kind == 30) gemm_f16_small_bk64_impl<true, true>(w, x, y, width, rows, tokens, row0, token0, a_tile, b_tile);
        else gemm_f16_small_bk64_impl<false, true>(w, x, y, width, rows, tokens, row0, token0, a_tile, b_tile);
    } else {
        if (kind == 30) gemm_f16_small_bk64_impl<true, false>(w, x, y, width, rows, tokens, row0, token0, a_tile, b_tile);
        else gemm_f16_small_bk64_impl<false, false>(w, x, y, width, rows, tokens, row0, token0, a_tile, b_tile);
    }
#else
    (void)wg; (void)wu; (void)kind; (void)x; (void)yg; (void)yu; (void)partials;
    (void)width; (void)rows; (void)tokens;
#endif
}

// Single-launch Split-K reducer for fused Q+K+V partials produced by `gemm_f16_small_bk64_qkv`.
extern "C" __global__ void __launch_bounds__(256)
f16_splitk_reduce_qkv(const float *partials, float *yq, float *yk, float *yv,
                      int q_count, int k_count, int v_count, int splits) {
    const int total = q_count + k_count + v_count;
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= total) return;
    const float *base;
    float *dst;
    int local, stride;
    if (idx < q_count) {
        base = partials;
        dst = yq;
        local = idx;
        stride = q_count;
    } else if (idx < q_count + k_count) {
        base = partials + (u64)splits * q_count;
        dst = yk;
        local = idx - q_count;
        stride = k_count;
    } else {
        base = partials + (u64)splits * (q_count + k_count);
        dst = yv;
        local = idx - q_count - k_count;
        stride = v_count;
    }
    float acc = 0.0f;
    for (int s = 0; s < splits; s++) {
        acc += __ldg(base + (u64)s * stride + local);
    }
    dst[local] = acc;
}

// Single-launch Split-K reducer + SwiGLU for `gemm_f16_small_bk64_gate_up`:
// y[i] = silu(sum_s gate_partials[s, i]) * (sum_s up_partials[s, i]).
extern "C" __global__ void __launch_bounds__(256)
f16_splitk_reduce_swiglu(const float *partials, float *y, int count, int splits) {
    if ((count & 3) == 0) {
        const int n4 = count >> 2;
        const int idx4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
        if (idx4 >= n4) return;
        const float4 *gp = reinterpret_cast<const float4 *>(partials) + idx4;
        const float4 *up = reinterpret_cast<const float4 *>(partials + (u64)splits * count) + idx4;
        float4 g = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 u = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < splits; s++) {
            float4 gv = __ldg(gp + (u64)s * n4);
            float4 uv = __ldg(up + (u64)s * n4);
            g.x += gv.x; g.y += gv.y; g.z += gv.z; g.w += gv.w;
            u.x += uv.x; u.y += uv.y; u.z += uv.z; u.w += uv.w;
        }
        auto silu = [](float v) { return v / (1.0f + expf(-v)); };
        reinterpret_cast<float4 *>(y)[idx4] = make_float4(
            silu(g.x) * u.x, silu(g.y) * u.y, silu(g.z) * u.z, silu(g.w) * u.w);
        return;
    }
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= count) return;
    const float *gp = partials + idx;
    const float *up = partials + (u64)splits * count + idx;
    float g = 0.0f, u = 0.0f;
    for (int s = 0; s < splits; s++) {
        g += __ldg(gp + (u64)s * count);
        u += __ldg(up + (u64)s * count);
    }
    y[idx] = (g / (1.0f + expf(-g))) * u;
}

