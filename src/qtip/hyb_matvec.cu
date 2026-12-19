// QTIP HYB (L=16, Q=9, V=2) GPU kernels for Blackwell SM_120 (RTX 5090):
// 1. hyb_matvec_fused: B=1 decode with 32x bank-replicated 64KB SMEM LUT,
//    optional offline-folded RHT (HYB_SKIP_IN_RHT / HYB_SKIP_OUT_RHT), and
//    exact circular tile sizes (48B / 64B / 80B / 96B for 1.5 / 2.0 / 2.5 / 3.0 bpw).
// 2. hyb_matvec_multivec: Multi-vector verification (k = 4, 8, 16 tokens) that
//    reads and decodes each weight ONCE and applies it to k activation vectors
//    in registers — solving the short-prefill / speculative verification bottleneck.

#ifndef HYB_L
#define HYB_L 16
#endif
#ifndef HYB_B
#define HYB_B 4
#endif
#ifndef HYB_Q
#define HYB_Q 5
#endif
#ifndef HYB_MAX_K
#define HYB_MAX_K 16
#endif
#define HYB_STATE_MASK ((1u << HYB_L) - 1u)
#ifndef HYB_UNROLL
#define HYB_UNROLL 4
#endif
#ifndef HYB_SKIP_IN_RHT
#define HYB_SKIP_IN_RHT 0
#endif
#ifndef HYB_SKIP_OUT_RHT
#define HYB_SKIP_OUT_RHT 0
#endif
#ifndef HYB_VEC_K
#define HYB_VEC_K 8
#endif

#define HYB_TILE 16
#define HYB_CHUNK 256
#define HYB_FUSED_WARPS 16
#define HYB_PAIRS_PER_TILE 128
#define HYB_WORDS ((HYB_PAIRS_PER_TILE * HYB_B) / 32)
#define HYB_HASH_MULT 0x9E3779B1u

static_assert(HYB_B >= 3 && HYB_B <= 6, "HYB_B must be in 3..=6 (1.5..=3.0 bpw)");
static_assert(HYB_WORDS <= 24, "HYB_WORDS must fit within one warp");

__device__ __forceinline__ void hyb_fwht256_warp(float (&v)[8]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if ((e & span) == 0) {
                const float a = v[e], b = v[e + span];
                v[e] = a + b;
                v[e + span] = a - b;
            }
        }
    }
#pragma unroll
    for (int span = 1; span < 32; span <<= 1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float other = __shfl_xor_sync(0xffffffffu, v[e], span);
            v[e] = (lane & span) ? other - v[e] : v[e] + other;
        }
    }
}

#define HYB_LUT_SIZE (1 << HYB_Q)
#define HYB_LUT_MASK ((HYB_LUT_SIZE - 1) << 5)

__device__ __forceinline__ void hyb_decode_pair_lut(
    const unsigned* __restrict__ smem_lut, unsigned reg_lut, unsigned state, int lane, float& wa, float& wb) {
    const unsigned h = state * HYB_HASH_MULT;
#if HYB_Q == 5
    // Zero-SMEM warp-register LUT: 32 entries held across the 32 lanes of each warp!
    // One __shfl_sync instruction, 0 SMEM, 0 bank conflicts, 100% SM occupancy.
    const unsigned raw = __shfl_sync(0xffffffffu, reg_lut, (h >> 5) & 31u) ^ (h & 0x80008000u);
#else
    // Low 5 bits = lane => strictly 0 SMEM bank conflicts across all 32 lanes!
    const unsigned raw = smem_lut[(h & HYB_LUT_MASK) | (unsigned)lane] ^ (h & 0x80008000u);
#endif
    asm("cvt.f32.f16 %0, %1;" : "=f"(wa) : "h"((unsigned short)(raw & 0xFFFFu)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(wb) : "h"((unsigned short)(raw >> 16)));
}

// B=1 decode kernel with zero-SMEM (Q=5) or bank-replicated SMEM LUT (Q=6..9).
// Grid: (rows / 256, splits), Block: 512 threads (16 warps).
extern "C" __global__ void __launch_bounds__(512)
hyb_matvec_fused(const unsigned* __restrict__ tiles,
                 const unsigned* __restrict__ lut_global,
                 const float* __restrict__ x,
                 const float* __restrict__ col_signs,
                 const float* __restrict__ row_signs,
                 float* __restrict__ y,
                 int cols,
                 int tiles_per_split,
                 float scale) {
    extern __shared__ unsigned smem_raw[];
#if HYB_Q == 5
    const unsigned* smem_lut = nullptr;
    float* xs = reinterpret_cast<float*>(smem_raw);
    const unsigned reg_lut = __ldg(lut_global + (threadIdx.x & 31));
#else
    unsigned* smem_lut = smem_raw; // HYB_LUT_SIZE * 32 u32
    float* xs = reinterpret_cast<float*>(smem_raw + HYB_LUT_SIZE * 32);
    const unsigned reg_lut = 0u;
    for (int i = threadIdx.x; i < HYB_LUT_SIZE * 32; i += 512) {
        smem_lut[i] = __ldg(lut_global + (i >> 5));
    }
#endif
    __shared__ float partial[HYB_CHUNK];

    const int col_tiles = cols / HYB_TILE;
    const int k0 = blockIdx.y * tiles_per_split;
    const int k1 = min(k0 + tiles_per_split, col_tiles);
    const int c_first = (k0 * HYB_TILE) / HYB_CHUNK * HYB_CHUNK;
    const int chunks = (k1 * HYB_TILE - c_first + HYB_CHUNK - 1) / HYB_CHUNK;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;

    for (int chunk = warp; chunk < chunks; chunk += HYB_FUSED_WARPS) {
        const int c = c_first + chunk * HYB_CHUNK;
        float v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] = __ldg(x + c + lane + 32 * e);
        }
#if !HYB_SKIP_IN_RHT
        float sign[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sign[e] = __ldg(col_signs + c + lane + 32 * e);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] *= sign[e];
        }
        hyb_fwht256_warp(v);
#endif
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            xs[chunk * HYB_CHUNK + lane + 32 * e] = v[e];
        }
    }
    __syncthreads();

    const int group = blockIdx.x * HYB_FUSED_WARPS + warp;
    const int row_in_tile = lane >> 1;
    const int col_in_tile = (lane & 1) * 8;
    const int bit = lane * 4 * HYB_B;
    const int w0_idx = (bit / 32) % HYB_WORDS;
    const int w1_idx = (w0_idx + 1) % HYB_WORDS;
#if HYB_B == 6
    const int w2_idx = (w0_idx + 2) % HYB_WORDS;
#endif
    const int shift = bit & 31;

    const unsigned* base = tiles + (size_t)group * col_tiles * HYB_WORDS;
    const float* xbase = xs + (k0 * HYB_TILE - c_first);
    float acc = 0.0f;

    for (int k = k0; k < k1; k += HYB_UNROLL) {
        unsigned words[HYB_UNROLL];
#pragma unroll
        for (int u = 0; u < HYB_UNROLL; ++u) {
            const int kk = k + u;
            words[u] = (lane < HYB_WORDS && kk < k1)
                           ? __ldg(base + (size_t)kk * HYB_WORDS + lane)
                           : 0u;
        }
#pragma unroll
        for (int u = 0; u < HYB_UNROLL; ++u) {
            const int kk = k + u;
            const unsigned r0 = __shfl_sync(0xffffffffu, words[u], w0_idx);
            const unsigned r1 = __shfl_sync(0xffffffffu, words[u], w1_idx);
#if HYB_B == 6
            const unsigned r2 = __shfl_sync(0xffffffffu, words[u], w2_idx);
#endif
            if (kk >= k1) {
                break;
            }
            const unsigned bits0 = __funnelshift_r(r0, r1, shift);
#if HYB_B == 6
            const unsigned bits1 = __funnelshift_r(r1, r2, shift);
#endif
            const float* xv = xbase + (kk - k0) * HYB_TILE + col_in_tile;
            const float4 xa = *reinterpret_cast<const float4*>(xv);
            const float4 xb = *reinterpret_cast<const float4*>(xv + 4);
            const float xx[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};

#pragma unroll
            for (int p = 0; p < 4; ++p) {
#if HYB_B == 6
                const unsigned state = (p < 3)
                    ? ((bits0 >> (p * 6)) & 0xFFFFu)
                    : (((bits0 >> 18) | (bits1 << 14)) & 0xFFFFu);
#else
                const unsigned state = (bits0 >> (p * HYB_B)) & 0xFFFFu;
#endif
                float wa, wb;
                hyb_decode_pair_lut(smem_lut, reg_lut, state, lane, wa, wb);
                acc = fmaf(wa, xx[2 * p], acc);
                acc = fmaf(wb, xx[2 * p + 1], acc);
            }
        }
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if ((lane & 1) == 0) {
        partial[warp * HYB_TILE + row_in_tile] = acc;
    }
    __syncthreads();

    if (warp == 0) {
        float v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] = partial[lane + 32 * e];
        }
#if !HYB_SKIP_OUT_RHT
        hyb_fwht256_warp(v);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = blockIdx.x * HYB_CHUNK + lane + 32 * e;
            atomicAdd(&y[row], v[e] * __ldg(row_signs + row) * scale);
        }
#else
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = blockIdx.x * HYB_CHUNK + lane + 32 * e;
            atomicAdd(&y[row], v[e] * scale);
        }
#endif
    }
}

// Multi-vector verification kernel (k = HYB_VEC_K tokens, e.g. 4, 8, 16).
// Decodes each weight pair ONCE via the 64KB SMEM LUT and applies it to all
// HYB_VEC_K token vectors in registers. Assumes input activations x[t * cols + c]
// are already rotated (or offline-folded). Output y[t * rows + r] accumulated
// via atomicAdd.
// Grid: (rows / 256, splits), Block: 512 threads (16 warps).
// Dynamic shared memory: 64 KB (LUT) only — x is read from L1/L2 cache via __ldg
// (for k<=16, cols<=16384, x is <= 1 MB and stays 100% resident in RTX 5090's 96 MB L2!).
extern "C" __global__ void __launch_bounds__(512)
hyb_matvec_multivec(const unsigned* __restrict__ tiles,
                    const unsigned* __restrict__ lut_global,
                    const float* __restrict__ x,
                    float* __restrict__ y,
                    int rows,
                    int cols,
                    int tiles_per_split,
                    float scale) {
#if HYB_Q == 5
    const unsigned* smem_lut = nullptr;
    const unsigned reg_lut = __ldg(lut_global + (threadIdx.x & 31));
#else
    extern __shared__ unsigned smem_lut[];
    const unsigned reg_lut = 0u;
    for (int i = threadIdx.x; i < HYB_LUT_SIZE * 32; i += 512) {
        smem_lut[i] = __ldg(lut_global + (i >> 5));
    }
    __syncthreads();
#endif

    const int col_tiles = cols / HYB_TILE;
    const int k0 = blockIdx.y * tiles_per_split;
    const int k1 = min(k0 + tiles_per_split, col_tiles);
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;

    const int group = blockIdx.x * HYB_FUSED_WARPS + warp;
    const int row_in_tile = lane >> 1;
    const int col_in_tile = (lane & 1) * 8;
    const int bit = lane * 4 * HYB_B;
    const int w0_idx = (bit / 32) % HYB_WORDS;
    const int w1_idx = (w0_idx + 1) % HYB_WORDS;
#if HYB_B == 6
    const int w2_idx = (w0_idx + 2) % HYB_WORDS;
#endif
    const int shift = bit & 31;

    const unsigned* base = tiles + (size_t)group * col_tiles * HYB_WORDS;
    float acc[HYB_VEC_K];
#pragma unroll
    for (int t = 0; t < HYB_VEC_K; ++t) {
        acc[t] = 0.0f;
    }

    for (int k = k0; k < k1; k += HYB_UNROLL) {
        unsigned words[HYB_UNROLL];
#pragma unroll
        for (int u = 0; u < HYB_UNROLL; ++u) {
            const int kk = k + u;
            words[u] = (lane < HYB_WORDS && kk < k1)
                           ? __ldg(base + (size_t)kk * HYB_WORDS + lane)
                           : 0u;
        }
#pragma unroll
        for (int u = 0; u < HYB_UNROLL; ++u) {
            const int kk = k + u;
            const unsigned r0 = __shfl_sync(0xffffffffu, words[u], w0_idx);
            const unsigned r1 = __shfl_sync(0xffffffffu, words[u], w1_idx);
#if HYB_B == 6
            const unsigned r2 = __shfl_sync(0xffffffffu, words[u], w2_idx);
#endif
            if (kk >= k1) {
                break;
            }
            const unsigned bits0 = __funnelshift_r(r0, r1, shift);
#if HYB_B == 6
            const unsigned bits1 = __funnelshift_r(r1, r2, shift);
#endif
            float w_dec[8];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
#if HYB_B == 6
                const unsigned state = (p < 3)
                    ? ((bits0 >> (p * 6)) & 0xFFFFu)
                    : (((bits0 >> 18) | (bits1 << 14)) & 0xFFFFu);
#else
                const unsigned state = (bits0 >> (p * HYB_B)) & 0xFFFFu;
#endif
                hyb_decode_pair_lut(smem_lut, reg_lut, state, lane, w_dec[2 * p], w_dec[2 * p + 1]);
            }

            const int col_off = kk * HYB_TILE + col_in_tile;
#pragma unroll
            for (int t = 0; t < HYB_VEC_K; ++t) {
                const float* xv = x + (size_t)t * cols + col_off;
                const float4 xa = __ldg(reinterpret_cast<const float4*>(xv));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(xv + 4));
                acc[t] = fmaf(w_dec[0], xa.x, acc[t]);
                acc[t] = fmaf(w_dec[1], xa.y, acc[t]);
                acc[t] = fmaf(w_dec[2], xa.z, acc[t]);
                acc[t] = fmaf(w_dec[3], xa.w, acc[t]);
                acc[t] = fmaf(w_dec[4], xb.x, acc[t]);
                acc[t] = fmaf(w_dec[5], xb.y, acc[t]);
                acc[t] = fmaf(w_dec[6], xb.z, acc[t]);
                acc[t] = fmaf(w_dec[7], xb.w, acc[t]);
            }
        }
    }

    const int row = group * HYB_TILE + row_in_tile;
#pragma unroll
    for (int t = 0; t < HYB_VEC_K; ++t) {
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 1);
        if ((lane & 1) == 0) {
            atomicAdd(&y[(size_t)t * rows + row], acc[t] * scale);
        }
    }
}

// Tensor-Core multi-vector verification kernel (k = HYB_VEC_K, multiple of 8: 8 or 16).
// Assumes the 128 pairs of each 16x16 tile are pre-swizzled offline into exact
// mma.sync.aligned.m16n8k16 A-fragment register order:
//   lane l = (groupID << 2) | tid_in_group:
//     pair 0 -> row groupID,     cols 2*tid..2*tid+1   (a0)
//     pair 1 -> row groupID + 8, cols 2*tid..2*tid+1   (a1)
//     pair 2 -> row groupID,     cols 2*tid+8..2*tid+9 (a2)
//     pair 3 -> row groupID + 8, cols 2*tid+8..2*tid+9 (a3)
// Zero SMEM staging, zero cvt.f32.f16, zero transpose: decoded half2 registers
// feed mma.sync.aligned.m16n8k16 directly!
// Input x_h2: [k, cols/2] as packed half2 (unsigned).
// Output y:   [k, rows] FP32.
extern "C" __global__ void __launch_bounds__(512)
hyb_matvec_mma(const unsigned* __restrict__ tiles,
               const unsigned* __restrict__ lut_global,
               const unsigned* __restrict__ x_h2,
               float* __restrict__ y,
               int rows,
               int cols,
               int tiles_per_split,
               float scale) {
#if HYB_Q == 5
    const unsigned* smem_lut = nullptr;
    const unsigned reg_lut = __ldg(lut_global + (threadIdx.x & 31));
#else
    extern __shared__ unsigned smem_lut[];
    const unsigned reg_lut = 0u;
    for (int i = threadIdx.x; i < HYB_LUT_SIZE * 32; i += 512) {
        smem_lut[i] = __ldg(lut_global + (i >> 5));
    }
    __syncthreads();
#endif

    const int col_tiles = cols / HYB_TILE;
    const int cols_h2 = cols / 2;
    const int k0 = blockIdx.y * tiles_per_split;
    const int k1 = min(k0 + tiles_per_split, col_tiles);
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int group = blockIdx.x * HYB_FUSED_WARPS + warp;
    const int group_id = lane >> 2;      // 0..7
    const int tid_in_group = lane & 3;   // 0..3

    const int bit = lane * 4 * HYB_B;
    const int w0_idx = (bit / 32) % HYB_WORDS;
    const int w1_idx = (w0_idx + 1) % HYB_WORDS;
#if HYB_B == 6
    const int w2_idx = (w0_idx + 2) % HYB_WORDS;
#endif
    const int shift = bit & 31;

    const unsigned* base = tiles + (size_t)group * col_tiles * HYB_WORDS;
    constexpr int N_CHUNKS = HYB_VEC_K / 8;
    float d0[N_CHUNKS], d1[N_CHUNKS], d2[N_CHUNKS], d3[N_CHUNKS];
#pragma unroll
    for (int nc = 0; nc < N_CHUNKS; ++nc) {
        d0[nc] = 0.0f;
        d1[nc] = 0.0f;
        d2[nc] = 0.0f;
        d3[nc] = 0.0f;
    }

    for (int k = k0; k < k1; k += HYB_UNROLL) {
        unsigned words[HYB_UNROLL];
#pragma unroll
        for (int u = 0; u < HYB_UNROLL; ++u) {
            const int kk = k + u;
            words[u] = (lane < HYB_WORDS && kk < k1)
                           ? __ldg(base + (size_t)kk * HYB_WORDS + lane)
                           : 0u;
        }
#pragma unroll
        for (int u = 0; u < HYB_UNROLL; ++u) {
            const int kk = k + u;
            const unsigned r0 = __shfl_sync(0xffffffffu, words[u], w0_idx);
            const unsigned r1 = __shfl_sync(0xffffffffu, words[u], w1_idx);
#if HYB_B == 6
            const unsigned r2 = __shfl_sync(0xffffffffu, words[u], w2_idx);
#endif
            if (kk >= k1) {
                break;
            }
            const unsigned bits0 = __funnelshift_r(r0, r1, shift);
#if HYB_B == 6
            const unsigned bits1 = __funnelshift_r(r1, r2, shift);
#endif
            unsigned a[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
#if HYB_B == 6
                const unsigned state = (p < 3)
                    ? ((bits0 >> (p * 6)) & 0xFFFFu)
                    : (((bits0 >> 18) | (bits1 << 14)) & 0xFFFFu);
#else
                const unsigned state = (bits0 >> (p * HYB_B)) & 0xFFFFu;
#endif
                const unsigned h = state * HYB_HASH_MULT;
#if HYB_Q == 5
                a[p] = __shfl_sync(0xffffffffu, reg_lut, (h >> 5) & 31u) ^ (h & 0x80008000u);
#else
                a[p] = smem_lut[(h & HYB_LUT_MASK) | (unsigned)lane] ^ (h & 0x80008000u);
#endif
            }

            const int col_h2_base = kk * 8 + tid_in_group;
#pragma unroll
            for (int nc = 0; nc < N_CHUNKS; ++nc) {
                const int tok = nc * 8 + group_id;
                const unsigned* xtok = x_h2 + (size_t)tok * cols_h2 + col_h2_base;
                const unsigned b0 = __ldg(xtok);
                const unsigned b1 = __ldg(xtok + 4);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0[nc]), "+f"(d1[nc]), "+f"(d2[nc]), "+f"(d3[nc])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
            }
        }
    }

    const int row0 = group * HYB_TILE + group_id;
    const int row1 = row0 + 8;
#pragma unroll
    for (int nc = 0; nc < N_CHUNKS; ++nc) {
        const int tok0 = nc * 8 + 2 * tid_in_group;
        const int tok1 = tok0 + 1;
        atomicAdd(&y[(size_t)tok0 * rows + row0], d0[nc] * scale);
        atomicAdd(&y[(size_t)tok1 * rows + row0], d1[nc] * scale);
        atomicAdd(&y[(size_t)tok0 * rows + row1], d2[nc] * scale);
        atomicAdd(&y[(size_t)tok1 * rows + row1], d3[nc] * scale);
    }
}

// Fused small-batch (2 <= tokens <= 16) HYB Q=5 Tensor-Core verification block:
// Zero-SMEM warp-register LUT (Q=5), MMA-swizzled circular tiles (48/64/80/96B),
// optional offline-folded RHT (HYB_SKIP_IN_RHT / HYB_SKIP_OUT_RHT), and optional
// fused SwiGLU. 1-2 mma.sync.aligned.m16n8k16 instructions compute up to 16 tokens
// directly from decoded half2 LUT registers with ZERO weight cvt!
// Prepacked: `x` holds [tokens][cols / 2] f16x2 words already rotated (for instance by
// hyb_splitk_swiglu_prep_b1), so staging is a plain copy.
template <bool SwiGLU, bool Prepacked = false>
__device__ __forceinline__ void hyb_small_k_block(
    const unsigned* __restrict__ tiles, const unsigned* __restrict__ lut_global,
    const float* __restrict__ x, const float* __restrict__ x_up,
    const float* __restrict__ col_signs, const float* __restrict__ row_signs,
    float* __restrict__ y, float* __restrict__ partials, int rows, int total_rows, int cols,
    int tokens, int chunks_per_split, float scale, int row_block, int global_row_block,
    int split) {
    __shared__ unsigned xs_h2[HYB_MAX_K][HYB_CHUNK / 2 + 4]; // padded: conflict-free MMA B loads; 4 KB (K=8) or 8 KB (K=16)
    __shared__ float partial[HYB_MAX_K][HYB_CHUNK];      // 8 KB (K=8) or 16 KB (K=16)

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
#if HYB_B == 6
    const int w2_idx = (w0_idx + 2) % HYB_WORDS;
#endif
    const int shift = bit & 31;

    const unsigned* base = tiles + (size_t)group * col_tiles * HYB_WORDS;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if HYB_MAX_K > 8
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    const bool has_hi = tokens > 8;
#endif

    for (int ch = ch0; ch < ch1; ++ch) {
        const int c = ch * HYB_CHUNK;
        if (Prepacked) {
            if (warp < tokens) {
                const unsigned* xh =
                    reinterpret_cast<const unsigned*>(x) + ((size_t)warp * cols + c) / 2;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    xs_h2[warp][lane + 32 * e] = __ldg(xh + lane + 32 * e);
                }
            }
        } else if (warp < tokens) {
            float v[8];
            const float* xt = x + (size_t)warp * cols + c;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = __ldg(xt + lane + 32 * e);
            }
            if (SwiGLU) {
                const float* ut = x_up + (size_t)warp * cols + c;
                float up[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    up[e] = __ldg(ut + lane + 32 * e);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    v[e] = v[e] / (1.0f + expf(-v[e])) * up[e];
                }
            }
#if !HYB_SKIP_IN_RHT
            float sign[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sign[e] = __ldg(col_signs + c + lane + 32 * e);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] *= sign[e];
            }
            hyb_fwht256_warp(v);
#endif
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                partial[warp][lane + 32 * e] = v[e];
            }
            __syncwarp();
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int j = lane + 32 * e;
                const float x0 = partial[warp][2 * j];
                const float x1 = partial[warp][2 * j + 1];
                unsigned h2;
                asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h2) : "f"(x0), "f"(x1));
                xs_h2[warp][j] = h2;
            }
        }
        __syncthreads();

        const int k0 = ch * 16;
        for (int tk = 0; tk < 16; tk += HYB_UNROLL) {
            unsigned words[HYB_UNROLL];
#pragma unroll
            for (int u = 0; u < HYB_UNROLL; ++u) {
                const int kk = k0 + tk + u;
                words[u] = (lane < HYB_WORDS) ? __ldg(base + (size_t)kk * HYB_WORDS + lane) : 0u;
            }
#pragma unroll
            for (int u = 0; u < HYB_UNROLL; ++u) {
                const unsigned r0 = __shfl_sync(0xffffffffu, words[u], w0_idx);
                const unsigned r1 = __shfl_sync(0xffffffffu, words[u], w1_idx);
#if HYB_B == 6
                const unsigned r2 = __shfl_sync(0xffffffffu, words[u], w2_idx);
#endif
                const unsigned bits0 = __funnelshift_r(r0, r1, shift);
#if HYB_B == 6
                const unsigned bits1 = __funnelshift_r(r1, r2, shift);
#endif
                unsigned a[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
#if HYB_B == 6
                    const unsigned state = (p < 3)
                        ? ((bits0 >> (p * 6)) & HYB_STATE_MASK)
                        : (((bits0 >> 18) | (bits1 << 14)) & HYB_STATE_MASK);
#else
                    const unsigned state = (bits0 >> (p * HYB_B)) & HYB_STATE_MASK;
#endif
                    const unsigned h = state * HYB_HASH_MULT;
                    a[p] = __shfl_sync(0xffffffffu, reg_lut, (h >> 5) & 31u) ^ (h & 0x80008000u);
                }

                const int xoff = (tk + u) * 8 + tid;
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
            }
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
            float* yt = y + (size_t)warp * rows;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row_block * HYB_CHUNK + lane + 32 * e;
#if !HYB_SKIP_OUT_RHT
                yt[row] = v[e] * __ldg(row_signs + row) * scale;
#else
                yt[row] = v[e] * scale;
#endif
            }
        } else if (partials != nullptr) {
            float* pt = partials + ((size_t)split * tokens + warp) * total_rows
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
        } else {
            float* yt = y + (size_t)warp * rows;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row_block * HYB_CHUNK + lane + 32 * e;
#if !HYB_SKIP_OUT_RHT
                atomicAdd(&yt[row], v[e] * __ldg(row_signs + row) * scale);
#else
                atomicAdd(&yt[row], v[e] * scale);
#endif
            }
        }
    }
}

#define HYB_SMALL_K_MULTI_PARAMS                                                            \
    const unsigned* __restrict__ t0, const unsigned* __restrict__ t1,                       \
        const unsigned* __restrict__ t2, const unsigned* __restrict__ l0,                   \
        const unsigned* __restrict__ l1, const unsigned* __restrict__ l2,                   \
        const float* __restrict__ c0, const float* __restrict__ c1,                         \
        const float* __restrict__ c2, const float* __restrict__ r0,                         \
        const float* __restrict__ r1, const float* __restrict__ r2, float* __restrict__ y0, \
        float* __restrict__ y1, float* __restrict__ y2, float s0, float s1, float s2,       \
        int rows0, int rows1, int rows2, int rb0, int rb1, const float* __restrict__ x,     \
        const float* __restrict__ x_up, float* __restrict__ z0, float* __restrict__ z1,     \
        float* __restrict__ z2, int n0, int n1, int n2, int cols, int tokens,               \
        int chunks_per_split, float* __restrict__ partials

template <bool SwiGLU, bool Prepacked = false>
__device__ __forceinline__ void hyb_small_k_multi_body(HYB_SMALL_K_MULTI_PARAMS) {
    // Zero the next projection's output buffers in-kernel when using legacy atomicAdd path.
    if (partials == nullptr && (n0 > 0 || n1 > 0 || n2 > 0)) {
        const int tid_global = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
        const int stride_global = gridDim.x * gridDim.y * blockDim.x;
        if (n0 > 0) {
            for (int i = tid_global; i < n0; i += stride_global) z0[i] = 0.0f;
        }
        if (n1 > 0) {
            for (int i = tid_global; i < n1; i += stride_global) z1[i] = 0.0f;
        }
        if (n2 > 0) {
            for (int i = tid_global; i < n2; i += stride_global) z2[i] = 0.0f;
        }
    }

    int row_block = blockIdx.x;
    const unsigned *tiles = t0, *lut = l0;
    const float *col_signs = c0, *row_signs = r0;
    float* y = y0;
    float scale = s0;
    int rows = rows0;
    if (row_block >= rb0) {
        row_block -= rb0;
        tiles = t1, lut = l1, col_signs = c1, row_signs = r1, y = y1, scale = s1, rows = rows1;
        if (row_block >= rb1) {
            row_block -= rb1;
            tiles = t2, lut = l2, col_signs = c2, row_signs = r2, y = y2, scale = s2, rows = rows2;
        }
    }
    const int total_rows = gridDim.x * HYB_CHUNK;
    hyb_small_k_block<SwiGLU, Prepacked>(tiles, lut, x, SwiGLU ? x_up : nullptr, col_signs, row_signs, y,
                              partials, rows, total_rows, cols, tokens, chunks_per_split, scale,
                              row_block, blockIdx.x, blockIdx.y);
}

#define HYB_SMALL_K_MULTI_ARGS                                                              \
    t0, t1, t2, l0, l1, l2, c0, c1, c2, r0, r1, r2, y0, y1, y2, s0, s1, s2, rows0, rows1,   \
        rows2, rb0, rb1, x, x_up, z0, z1, z2, n0, n1, n2, cols, tokens, chunks_per_split,   \
        partials

extern "C" __global__ void __launch_bounds__(512)
hyb_small_k_multi(HYB_SMALL_K_MULTI_PARAMS) {
    hyb_small_k_multi_body<false>(HYB_SMALL_K_MULTI_ARGS);
}

extern "C" __global__ void __launch_bounds__(512)
hyb_small_k_multi_swiglu(HYB_SMALL_K_MULTI_PARAMS) {
    hyb_small_k_multi_body<true>(HYB_SMALL_K_MULTI_ARGS);
}

// `x` is [tokens][cols / 2] prepacked f16x2 input (see hyb_splitk_swiglu_prep_b1).
extern "C" __global__ void __launch_bounds__(512)
hyb_small_k_multi_prepacked(HYB_SMALL_K_MULTI_PARAMS) {
    hyb_small_k_multi_body<false, true>(HYB_SMALL_K_MULTI_ARGS);
}

#ifndef HYB_ONLY_SMALL_K
// Deterministic split-K reduction for both dense (hyb_small_k_multi) and MoE (hyb_moe_small_k).
// Grid: (ceil(total_rows / 128), tokens, 1), Block: 32 threads (1 warp/block, float4 vectorized).
// Spreading across 8x more SMs than 256-thread blocks avoids SM underutilization on small total_rows.
extern "C" __global__ void hyb_splitk_reduce_multi(const float* __restrict__ partials,
                                                   float* __restrict__ y0,
                                                   float* __restrict__ y1,
                                                   float* __restrict__ y2,
                                                   int rows0,
                                                   int rows1,
                                                   int rows2,
                                                   int tokens,
                                                   int splits) {
    const int total_rows4 = (rows0 + rows1 + rows2) >> 2;
    const int g4 = blockIdx.x * 32 + threadIdx.x;
    const int t = blockIdx.y;
    if (g4 >= total_rows4 || t >= tokens) {
        return;
    }
    const size_t split_stride4 = (size_t)tokens * total_rows4;
    const float4* base =
        reinterpret_cast<const float4*>(partials) + (size_t)t * total_rows4 + g4;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < splits; ++s) {
        const float4 v = __ldg(base + (size_t)s * split_stride4);
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    const int r0_4 = rows0 >> 2;
    const int r1_4 = rows1 >> 2;
    if (g4 < r0_4) {
        reinterpret_cast<float4*>(y0)[(size_t)t * r0_4 + g4] = acc;
    } else if (g4 < r0_4 + r1_4) {
        reinterpret_cast<float4*>(y1)[(size_t)t * r1_4 + (g4 - r0_4)] = acc;
    } else {
        const int r2_4 = rows2 >> 2;
        reinterpret_cast<float4*>(y2)[(size_t)t * r2_4 + (g4 - r0_4 - r1_4)] = acc;
    }
}

// Once-per-step residual-stream R_1 rotation enter: x <- (H_256 * S_res / 16) * x.
// Grid: (cols / 256, tokens, 1), Block: 32 threads (1 warp per 256-chunk).
extern "C" __global__ void hyb_r1_enter(float* __restrict__ x,
                                        const float* __restrict__ r1_signs,
                                        int cols) {
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * HYB_CHUNK;
    float* xt = x + (size_t)blockIdx.y * cols + c;
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int idx = lane + 32 * e;
        v[e] = xt[idx] * __ldg(r1_signs + c + idx);
    }
    hyb_fwht256_warp(v);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        xt[lane + 32 * e] = v[e] * (1.0f / 16.0f);
    }
}

// Once-per-step residual-stream R_1 rotation exit: x <- S_res * (H_256 / 16) * x.
// Grid: (cols / 256, tokens, 1), Block: 32 threads (1 warp per 256-chunk).
extern "C" __global__ void hyb_r1_exit(float* __restrict__ x,
                                       const float* __restrict__ r1_signs,
                                       int cols) {
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * HYB_CHUNK;
    float* xt = x + (size_t)blockIdx.y * cols + c;
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] = xt[lane + 32 * e];
    }
    hyb_fwht256_warp(v);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int idx = lane + 32 * e;
        xt[idx] = v[e] * __ldg(r1_signs + c + idx) * (1.0f / 16.0f);
    }
}

// Fused B=1 Gate+Up splitk_reduce + SwiGLU + Down input RHT + f16x2 packing.
// Computes SwiGLU and H_256 ONCE per 256-col chunk instead of redundantly in all 8-16 Down
// row-blocks, cutting intermediate memory footprint by 4x (gate+up F32 -> xr_h2 F16) with 0-bit diff.
// Grid: (cols / 256, used, 1), Block: 32.
extern "C" __global__ void __launch_bounds__(32)
hyb_splitk_swiglu_prep_b1(const float* __restrict__ partials,
                          const float* __restrict__ down_col_signs,
                          unsigned* __restrict__ xr_h2,
                          int cols,
                          int used,
                          int splits,
                          int skip_down_rht) {
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * HYB_CHUNK;
    const int assign = blockIdx.y;
    const int total_rows = 2 * cols;
    const size_t split_stride = (size_t)used * total_rows;
    const float* base_g = partials + (size_t)assign * total_rows + c + lane;
    const float* base_u = base_g + cols;
    float v[8], up[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] = 0.0f;
        up[e] = 0.0f;
    }
    for (int s = 0; s < splits; ++s) {
        const size_t soff = (size_t)s * split_stride;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] += __ldg(base_g + soff + 32 * e);
            up[e] += __ldg(base_u + soff + 32 * e);
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] = v[e] / (1.0f + expf(-v[e])) * up[e];
    }
    if (!skip_down_rht) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] *= __ldg(down_col_signs + c + lane + 32 * e);
        }
        hyb_fwht256_warp(v);
    }
    unsigned* dst = xr_h2 + (size_t)assign * (cols >> 1) + (c >> 1);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float other = __shfl_xor_sync(0xffffffffu, v[e], 1);
        if ((lane & 1) == 0) {
            unsigned h2;
            asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h2) : "f"(v[e]), "f"(other));
            dst[(lane >> 1) + 16 * e] = h2;
        }
    }
}

// Group MoE assignments [0..total_assigns) by expert_id into sub-groups of size 1..=8.
// Single warp (32 threads), zero __syncthreads(), handles up to 256 assignments in < 1 us.
extern "C" __global__ void hyb_moe_group_assignments(const int* __restrict__ ids,
                                                     int total_assigns,
                                                     int* __restrict__ group_experts,
                                                     int* __restrict__ group_offsets,
                                                     int* __restrict__ group_assigns,
                                                     int* __restrict__ num_groups_out) {
    const int lane = threadIdx.x & 31;
    int my_exp[8];
    unsigned rem_mask[8];
    const int n_chunks = (total_assigns + 31) >> 5;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int idx = (c << 5) + lane;
        const bool valid = idx < total_assigns;
        my_exp[c] = valid ? __ldg(ids + idx) : -1;
        rem_mask[c] = __ballot_sync(0xffffffffu, valid);
    }

    int num_groups = 0;
    int out_pos = 0;
    if (lane == 0) {
        group_offsets[0] = 0;
    }

    for (int c0 = 0; c0 < n_chunks; ++c0) {
        while (rem_mask[c0] != 0u) {
            const int first_lane = __ffs(rem_mask[c0]) - 1;
            const int target_exp = __shfl_sync(0xffffffffu, my_exp[c0], first_lane);

            int g_count = 0;
            for (int c = c0; c < n_chunks; ++c) {
                const bool match = ((rem_mask[c] >> lane) & 1u) && (my_exp[c] == target_exp);
                unsigned m = __ballot_sync(0xffffffffu, match);
                rem_mask[c] &= ~m;
                while (m != 0u) {
                    const int bit = __ffs(m) - 1;
                    m &= m - 1u;
                    if (lane == 0) {
                        group_assigns[out_pos] = (c << 5) + bit;
                    }
                    ++out_pos;
                    ++g_count;
                    if (g_count == 8) {
                        if (lane == 0) {
                            group_experts[num_groups] = target_exp;
                            group_offsets[num_groups + 1] = out_pos;
                        }
                        ++num_groups;
                        g_count = 0;
                    }
                }
            }
            if (g_count > 0) {
                if (lane == 0) {
                    group_experts[num_groups] = target_exp;
                    group_offsets[num_groups + 1] = out_pos;
                }
                ++num_groups;
            }
        }
    }

    if (lane == 0) {
        num_groups_out[0] = num_groups;
    }
}

// MoE PLT1 HYB Q=5 Tensor-Core kernel for 3D expert tensors ([n_experts, rows, cols], MMA tiles).
// Grid: (total_row_blocks, max_groups, splits), Block: 512 threads (16 warps = 256 rows).
// Reads each active expert's weights ONCE per group of up to 8 assignments, decodes via
// zero-SMEM warp-register LUT (Q=5), and executes mma.sync.aligned.m16n8k16 directly!
// Direct store when splits == 1 (zero atomics, zero memset); atomicAdd when splits > 1.
template <bool SwiGLU>
__device__ __forceinline__ void hyb_moe_block(const unsigned* __restrict__ tiles,
                                              const unsigned* __restrict__ lut_global,
                                              const float* __restrict__ scales,
                                              const float* __restrict__ col_signs,
                                              const float* __restrict__ row_signs,
                                              const float* __restrict__ x,
                                              const float* __restrict__ x_up,
                                              const int* __restrict__ group_experts,
                                              const int* __restrict__ group_offsets,
                                              const int* __restrict__ group_assigns,
                                              const int* __restrict__ num_groups_ptr,
                                              float* __restrict__ y,
                                              float* __restrict__ partials,
                                              int rows,
                                              int total_rows,
                                              int total_assigns,
                                              int cols,
                                              int used,
                                              int chunks_per_split,
                                              int splits,
                                              int row_block,
                                              int global_row_block,
                                              int group_idx,
                                              int split) {
    const int num_groups = __ldg(num_groups_ptr);
    if (group_idx >= num_groups) {
        return;
    }

    const int total_chunks = cols / HYB_CHUNK;
    const int ch0 = split * chunks_per_split;
    const int ch1 = min(ch0 + chunks_per_split, total_chunks);
    if (ch0 >= ch1) {
        return;
    }

    __shared__ unsigned xs_h2[8][HYB_CHUNK / 2]; // 4 KB
    __shared__ float partial[8][HYB_CHUNK];      // 8 KB

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;  // 0..7
    const int tid = lane & 3;        // 0..3
    const unsigned reg_lut = __ldg(lut_global + lane);

    const int expert = __ldg(group_experts + group_idx);
    const int g_start = __ldg(group_offsets + group_idx);
    const int g_end = __ldg(group_offsets + group_idx + 1);
    const int g_len = g_end - g_start;
    const float scale = __ldg(scales + expert);

    const int my_assign = (warp < g_len) ? __ldg(group_assigns + g_start + warp) : 0;
    const int my_x_tok = SwiGLU ? my_assign : (my_assign / used);

    const int col_tiles = cols / HYB_TILE;
    const size_t expert_stride = (size_t)(rows / HYB_TILE) * col_tiles * HYB_WORDS;
    const int group = row_block * HYB_FUSED_WARPS + warp;
    const unsigned* base =
        tiles + (size_t)expert * expert_stride + (size_t)group * col_tiles * HYB_WORDS;

    const int bit = lane * 4 * HYB_B;
    const int w0_idx = (bit / 32) % HYB_WORDS;
    const int w1_idx = (w0_idx + 1) % HYB_WORDS;
#if HYB_B == 6
    const int w2_idx = (w0_idx + 2) % HYB_WORDS;
#endif
    const int shift = bit & 31;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int ch = ch0; ch < ch1; ++ch) {
        const int c = ch * HYB_CHUNK;
        if (warp < g_len) {
            float v[8];
            const float* xt = x + (size_t)my_x_tok * cols + c;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = __ldg(xt + lane + 32 * e);
            }
            if (SwiGLU) {
                const float* ut = x_up + (size_t)my_x_tok * cols + c;
                float up[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    up[e] = __ldg(ut + lane + 32 * e);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    v[e] = v[e] / (1.0f + expf(-v[e])) * up[e];
                }
            }
#if !HYB_SKIP_IN_RHT
            float sign[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sign[e] = __ldg(col_signs + c + lane + 32 * e);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] *= sign[e];
            }
            hyb_fwht256_warp(v);
#endif
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                partial[warp][lane + 32 * e] = v[e];
            }
            __syncwarp();
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int j = lane + 32 * e;
                const float x0 = partial[warp][2 * j];
                const float x1 = partial[warp][2 * j + 1];
                unsigned h2;
                asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h2) : "f"(x0), "f"(x1));
                xs_h2[warp][j] = h2;
            }
        }
        __syncthreads();

        const int k0 = ch * 16;
        for (int tk = 0; tk < 16; tk += HYB_UNROLL) {
            unsigned words[HYB_UNROLL];
#pragma unroll
            for (int u = 0; u < HYB_UNROLL; ++u) {
                const int kk = k0 + tk + u;
                words[u] = (lane < HYB_WORDS) ? __ldg(base + (size_t)kk * HYB_WORDS + lane) : 0u;
            }
#pragma unroll
            for (int u = 0; u < HYB_UNROLL; ++u) {
                const unsigned r0 = __shfl_sync(0xffffffffu, words[u], w0_idx);
                const unsigned r1 = __shfl_sync(0xffffffffu, words[u], w1_idx);
#if HYB_B == 6
                const unsigned r2 = __shfl_sync(0xffffffffu, words[u], w2_idx);
#endif
                const unsigned bits0 = __funnelshift_r(r0, r1, shift);
#if HYB_B == 6
                const unsigned bits1 = __funnelshift_r(r1, r2, shift);
#endif
                unsigned a[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
#if HYB_B == 6
                    const unsigned state = (p < 3)
                        ? ((bits0 >> (p * 6)) & HYB_STATE_MASK)
                        : (((bits0 >> 18) | (bits1 << 14)) & HYB_STATE_MASK);
#else
                    const unsigned state = (bits0 >> (p * HYB_B)) & HYB_STATE_MASK;
#endif
                    const unsigned h = state * HYB_HASH_MULT;
                    a[p] = __shfl_sync(0xffffffffu, reg_lut, (h >> 5) & 31u) ^ (h & 0x80008000u);
                }

                const int xoff = (tk + u) * 8 + tid;
                const unsigned b0 = (group_id < g_len) ? xs_h2[group_id][xoff] : 0u;
                const unsigned b1 = (group_id < g_len) ? xs_h2[group_id][xoff + 4] : 0u;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    const int tok0 = 2 * tid;
    const int tok1 = tok0 + 1;
    if (tok0 < g_len) {
        partial[tok0][warp * HYB_TILE + group_id] = d0;
        partial[tok0][warp * HYB_TILE + group_id + 8] = d2;
    }
    if (tok1 < g_len) {
        partial[tok1][warp * HYB_TILE + group_id] = d1;
        partial[tok1][warp * HYB_TILE + group_id + 8] = d3;
    }
    __syncthreads();

    if (warp < g_len) {
        float v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] = partial[warp][lane + 32 * e];
        }
#if !HYB_SKIP_OUT_RHT
        hyb_fwht256_warp(v);
#endif
        if (splits == 1) {
            float* yt = y + (size_t)my_assign * rows;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row_block * HYB_CHUNK + lane + 32 * e;
#if !HYB_SKIP_OUT_RHT
                yt[row] = v[e] * __ldg(row_signs + row) * scale;
#else
                yt[row] = v[e] * scale;
#endif
            }
        } else if (partials != nullptr) {
            float* pt = partials + ((size_t)split * total_assigns + my_assign) * total_rows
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
        } else {
            float* yt = y + (size_t)my_assign * rows;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row_block * HYB_CHUNK + lane + 32 * e;
#if !HYB_SKIP_OUT_RHT
                atomicAdd(&yt[row], v[e] * __ldg(row_signs + row) * scale);
#else
                atomicAdd(&yt[row], v[e] * scale);
#endif
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(512)
hyb_moe_small_k(const unsigned* __restrict__ t0,
                const unsigned* __restrict__ t1,
                const unsigned* __restrict__ l0,
                const unsigned* __restrict__ l1,
                const float* __restrict__ sc0,
                const float* __restrict__ sc1,
                const float* __restrict__ c0,
                const float* __restrict__ c1,
                const float* __restrict__ r0,
                const float* __restrict__ r1,
                float* __restrict__ y0,
                float* __restrict__ y1,
                int rows0,
                int rows1,
                int rb0,
                const float* __restrict__ x,
                const int* __restrict__ group_experts,
                const int* __restrict__ group_offsets,
                const int* __restrict__ group_assigns,
                const int* __restrict__ num_groups_ptr,
                int cols,
                int used,
                int chunks_per_split,
                int splits,
                float* __restrict__ partials,
                int total_assigns) {
    int rb = blockIdx.x;
    const int total_rows = rows0 + rows1;
    if (rb < rb0) {
        hyb_moe_block<false>(t0, l0, sc0, c0, r0, x, nullptr, group_experts, group_offsets,
                             group_assigns, num_groups_ptr, y0, partials, rows0, total_rows,
                             total_assigns, cols, used, chunks_per_split, splits, rb, rb,
                             blockIdx.y, blockIdx.z);
    } else {
        hyb_moe_block<false>(t1, l1, sc1, c1, r1, x, nullptr, group_experts, group_offsets,
                             group_assigns, num_groups_ptr, y1, partials, rows1, total_rows,
                             total_assigns, cols, used, chunks_per_split, splits, rb - rb0, rb,
                             blockIdx.y, blockIdx.z);
    }
}

extern "C" __global__ void __launch_bounds__(512)
hyb_moe_small_k_swiglu(const unsigned* __restrict__ t0,
                       const unsigned* __restrict__ l0,
                       const float* __restrict__ sc0,
                       const float* __restrict__ c0,
                       const float* __restrict__ r0,
                       float* __restrict__ y0,
                       int rows0,
                       const float* __restrict__ x_gate,
                       const float* __restrict__ x_up,
                       const int* __restrict__ group_experts,
                       const int* __restrict__ group_offsets,
                       const int* __restrict__ group_assigns,
                       const int* __restrict__ num_groups_ptr,
                       int cols,
                       int used,
                       int chunks_per_split,
                       int splits,
                       float* __restrict__ partials,
                       int total_assigns) {
    hyb_moe_block<true>(t0, l0, sc0, c0, r0, x_gate, x_up, group_experts, group_offsets,
                        group_assigns, num_groups_ptr, y0, partials, rows0, rows0, total_assigns,
                        cols, used, chunks_per_split, splits, blockIdx.x, blockIdx.x, blockIdx.y,
                        blockIdx.z);
}

// ============================================================================
// Dedicated B=1 (single-token pure decode) PLT1 HYB Q=5 kernels:
// - Parallel 16-warp activation preload into xs_h2[16][128] using register
//   __shfl_xor_sync(..., 1) for f16x2 packing (zero SMEM partial round-trip).
// - Only ONE __syncthreads() per batch of up to 16 chunks (zero syncs inside
//   the weight loop, eliminating 2*N_chunks serial warp-0 stalls).
// - MoE B=1 reads expert = ids[blockIdx.y] directly, completely eliminating
//   hyb_moe_group_assignments (48 launches/token on Qwen3-30B-A3B).
// - Bit-for-bit identical mma.m16n8k16 + split-K accumulation order vs B=2..16.
// ============================================================================

#define HYB_B1_CHUNKS_PER_BATCH 16

template <bool SwiGLU>
__device__ __forceinline__ void hyb_b1_preload_chunks(const float* __restrict__ x,
                                                      const float* __restrict__ x_up,
                                                      const float* __restrict__ col_signs,
                                                      unsigned (&xs_h2)[HYB_B1_CHUNKS_PER_BATCH][HYB_CHUNK / 2],
                                                      int ch_base,
                                                      int n_ch,
                                                      int warp,
                                                      int lane) {
#if HYB_SKIP_IN_RHT
    if (!SwiGLU) {
        const int total_pairs = n_ch * (HYB_CHUNK / 2);
        const float2* x2 = reinterpret_cast<const float2*>(x + ch_base * HYB_CHUNK);
        unsigned* dst = &xs_h2[0][0];
        for (int idx = threadIdx.x; idx < total_pairs; idx += 512) {
            const float2 p = __ldg(x2 + idx);
            unsigned h2;
            asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h2) : "f"(p.x), "f"(p.y));
            dst[idx] = h2;
        }
        return;
    }
#endif
    if (warp < n_ch) {
        const int c = (ch_base + warp) * HYB_CHUNK;
        float v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] = __ldg(x + c + lane + 32 * e);
        }
        if (SwiGLU) {
            float up[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                up[e] = __ldg(x_up + c + lane + 32 * e);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = v[e] / (1.0f + expf(-v[e])) * up[e];
            }
        }
#if !HYB_SKIP_IN_RHT
        float sign[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sign[e] = __ldg(col_signs + c + lane + 32 * e);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] *= sign[e];
        }
        hyb_fwht256_warp(v);
#endif
        // Pair adjacent elements (2*k, 2*k+1) via warp shuffle and pack f16x2 directly to SMEM.
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float other = __shfl_xor_sync(0xffffffffu, v[e], 1);
            if ((lane & 1) == 0) {
                unsigned h2;
                asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h2) : "f"(v[e]), "f"(other));
                xs_h2[warp][(lane >> 1) + 16 * e] = h2;
            }
        }
    }
}

template <bool SwiGLU, bool Prepacked = false>
__device__ __forceinline__ void hyb_b1_core(const unsigned* __restrict__ tiles,
                                            const unsigned* __restrict__ lut_global,
                                            const float* __restrict__ x,
                                            const float* __restrict__ x_up,
                                            const float* __restrict__ col_signs,
                                            const float* __restrict__ row_signs,
                                            float* __restrict__ y,
                                            float* __restrict__ partials,
                                            int rows,
                                            int total_rows,
                                            int cols,
                                            int chunks_per_split,
                                            int splits,
                                            float scale,
                                            int row_block,
                                            int global_row_block,
                                            int split,
                                            int out_slot,
                                            int total_slots) {
    __shared__ __align__(16) unsigned xs_h2[HYB_B1_CHUNKS_PER_BATCH][HYB_CHUNK / 2]; // 8 KB
    __shared__ float out_buf[HYB_CHUNK];                                             // 1 KB

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const unsigned reg_lut = __ldg(lut_global + lane);

    const int col_tiles = cols / HYB_TILE;
    const int total_chunks = cols / HYB_CHUNK;
    const int ch0 = split * chunks_per_split;
    const int ch1 = min(ch0 + chunks_per_split, total_chunks);
    if (ch0 >= ch1) {
        return;
    }

    const int group = row_block * HYB_FUSED_WARPS + warp;
    const int bit = lane * 4 * HYB_B;
    const int w0_idx = (bit / 32) % HYB_WORDS;
    const int w1_idx = (w0_idx + 1) % HYB_WORDS;
#if HYB_B == 6
    const int w2_idx = (w0_idx + 2) % HYB_WORDS;
#endif
    const int shift = bit & 31;

    const unsigned* base = tiles + (size_t)group * col_tiles * HYB_WORDS;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int ch_base = ch0; ch_base < ch1; ch_base += HYB_B1_CHUNKS_PER_BATCH) {
        const int n_ch = min(HYB_B1_CHUNKS_PER_BATCH, ch1 - ch_base);
        if (Prepacked) {
            if (warp < n_ch) {
                const uint4* src4 =
                    reinterpret_cast<const uint4*>(x) + (size_t)(ch_base + warp) * 32;
                reinterpret_cast<uint4*>(xs_h2[warp])[lane] = __ldg(src4 + lane);
            }
        } else {
            hyb_b1_preload_chunks<SwiGLU>(x, x_up, col_signs, xs_h2, ch_base, n_ch, warp, lane);
        }
        __syncthreads();

#if HYB_B == 6
        // 128B-aligned coalesced cache-line loads: 4 tiles (96 words = 384 bytes) map to
        // 3 exact 128-byte cache lines across all 32 warp lanes (halving LSU cache-line
        // requests vs 4 misaligned 96B loads) with 1-instruction mod-32 disjoint-lane selects.
        auto mma_tile6 = [&](unsigned src_reg, int off, int lc, int tile_in_chunk) {
            const unsigned r0 = __shfl_sync(0xffffffffu, src_reg, (off + w0_idx) & 31);
            const unsigned r1 = __shfl_sync(0xffffffffu, src_reg, (off + w1_idx) & 31);
            const unsigned r2 = __shfl_sync(0xffffffffu, src_reg, (off + w2_idx) & 31);
            const unsigned bits0 = __funnelshift_r(r0, r1, shift);
            const unsigned bits1 = __funnelshift_r(r1, r2, shift);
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
            const unsigned b0 = (group_id == 0) ? xs_h2[lc][xoff] : 0u;
            const unsigned b1 = (group_id == 0) ? xs_h2[lc][xoff + 4] : 0u;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
        };
        for (int lc = 0; lc < n_ch; ++lc) {
            const unsigned* cbase = base + (size_t)(ch_base + lc) * 384 + lane;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const unsigned* qbase = cbase + q * 96;
                const unsigned c0 = __ldg(qbase);
                const unsigned c1 = __ldg(qbase + 32);
                const unsigned c2 = __ldg(qbase + 64);
                const int t0 = q * 4;
                mma_tile6(c0, 0, lc, t0 + 0);
                mma_tile6((lane >= 24) ? c0 : c1, 24, lc, t0 + 1);
                mma_tile6((lane >= 16) ? c1 : c2, 16, lc, t0 + 2);
                mma_tile6(c2, 8, lc, t0 + 3);
            }
        }
#else
        for (int lc = 0; lc < n_ch; ++lc) {
            const int k0 = (ch_base + lc) * 16;
            for (int tk = 0; tk < 16; tk += 8) {
                unsigned words[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int kk = k0 + tk + u;
                    words[u] =
                        (lane < HYB_WORDS) ? __ldg(base + (size_t)kk * HYB_WORDS + lane) : 0u;
                }
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const unsigned r0 = __shfl_sync(0xffffffffu, words[u], w0_idx);
                    const unsigned r1 = __shfl_sync(0xffffffffu, words[u], w1_idx);
                    const unsigned bits0 = __funnelshift_r(r0, r1, shift);
                    unsigned a[4];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const unsigned state = (bits0 >> (p * HYB_B)) & HYB_STATE_MASK;
                        const unsigned h = state * HYB_HASH_MULT;
                        a[p] =
                            __shfl_sync(0xffffffffu, reg_lut, (h >> 5) & 31u) ^ (h & 0x80008000u);
                    }
                    const int xoff = (tk + u) * 8 + tid;
                    const unsigned b0 = (group_id == 0) ? xs_h2[lc][xoff] : 0u;
                    const unsigned b1 = (group_id == 0) ? xs_h2[lc][xoff + 4] : 0u;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
                }
            }
        }
#endif
        if (ch_base + HYB_B1_CHUNKS_PER_BATCH < ch1) {
            __syncthreads();
        }
    }

    if (tid == 0) {
        out_buf[warp * HYB_TILE + group_id] = d0;
        out_buf[warp * HYB_TILE + group_id + 8] = d2;
    }
    __syncthreads();

    if (warp == 0) {
        float v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] = out_buf[lane + 32 * e];
        }
#if !HYB_SKIP_OUT_RHT
        hyb_fwht256_warp(v);
#endif
        if (splits == 1) {
            float* yt = y + (size_t)out_slot * rows;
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
            float* pt = partials + ((size_t)split * total_slots + out_slot) * total_rows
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
}

template <bool SwiGLU>
__device__ __forceinline__ void hyb_b1_multi_body(
    const unsigned* __restrict__ t0, const unsigned* __restrict__ t1,
    const unsigned* __restrict__ t2, const unsigned* __restrict__ l0,
    const unsigned* __restrict__ l1, const unsigned* __restrict__ l2,
    const float* __restrict__ c0, const float* __restrict__ c1,
    const float* __restrict__ c2, const float* __restrict__ r0,
    const float* __restrict__ r1, const float* __restrict__ r2,
    float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,
    float s0, float s1, float s2,
    int rows0, int rows1, int rows2, int rb0, int rb1,
    const float* __restrict__ x, const float* __restrict__ x_up,
    int cols, int chunks_per_split, float* __restrict__ partials) {
    int row_block = blockIdx.x;
    const unsigned *tiles = t0, *lut = l0;
    const float *col_signs = c0, *row_signs = r0;
    float* y = y0;
    float scale = s0;
    int rows = rows0;
    if (row_block >= rb0) {
        row_block -= rb0;
        tiles = t1, lut = l1, col_signs = c1, row_signs = r1, y = y1, scale = s1, rows = rows1;
        if (row_block >= rb1) {
            row_block -= rb1;
            tiles = t2, lut = l2, col_signs = c2, row_signs = r2, y = y2, scale = s2, rows = rows2;
        }
    }
    const int total_rows = gridDim.x * HYB_CHUNK;
    hyb_b1_core<SwiGLU>(tiles, lut, x, SwiGLU ? x_up : nullptr, col_signs, row_signs, y, partials,
                        rows, total_rows, cols, chunks_per_split, gridDim.y, scale, row_block,
                        blockIdx.x, blockIdx.y, 0, 1);
}

extern "C" __global__ void __launch_bounds__(512, 3)
hyb_b1_multi(const unsigned* __restrict__ t0, const unsigned* __restrict__ t1,
             const unsigned* __restrict__ t2, const unsigned* __restrict__ l0,
             const unsigned* __restrict__ l1, const unsigned* __restrict__ l2,
             const float* __restrict__ c0, const float* __restrict__ c1,
             const float* __restrict__ c2, const float* __restrict__ r0,
             const float* __restrict__ r1, const float* __restrict__ r2,
             float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,
             float s0, float s1, float s2,
             int rows0, int rows1, int rows2, int rb0, int rb1,
             const float* __restrict__ x, const float* __restrict__ x_up,
             int cols, int chunks_per_split, float* __restrict__ partials) {
    hyb_b1_multi_body<false>(t0, t1, t2, l0, l1, l2, c0, c1, c2, r0, r1, r2, y0, y1, y2, s0, s1,
                             s2, rows0, rows1, rows2, rb0, rb1, x, x_up, cols, chunks_per_split,
                             partials);
}

extern "C" __global__ void __launch_bounds__(512, 3)
hyb_b1_multi_swiglu(const unsigned* __restrict__ t0, const unsigned* __restrict__ t1,
                    const unsigned* __restrict__ t2, const unsigned* __restrict__ l0,
                    const unsigned* __restrict__ l1, const unsigned* __restrict__ l2,
                    const float* __restrict__ c0, const float* __restrict__ c1,
                    const float* __restrict__ c2, const float* __restrict__ r0,
                    const float* __restrict__ r1, const float* __restrict__ r2,
                    float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,
                    float s0, float s1, float s2,
                    int rows0, int rows1, int rows2, int rb0, int rb1,
                    const float* __restrict__ x, const float* __restrict__ x_up,
                    int cols, int chunks_per_split, float* __restrict__ partials) {
    hyb_b1_multi_body<true>(t0, t1, t2, l0, l1, l2, c0, c1, c2, r0, r1, r2, y0, y1, y2, s0, s1, s2,
                            rows0, rows1, rows2, rb0, rb1, x, x_up, cols, chunks_per_split,
                            partials);
}

extern "C" __global__ void __launch_bounds__(512, 3)
hyb_b1_prepacked(const unsigned* __restrict__ t0,
                 const unsigned* __restrict__ l0,
                 const float* __restrict__ r0,
                 float* __restrict__ y0,
                 float s0,
                 int rows0,
                 const unsigned* __restrict__ xr_h2,
                 int cols,
                 int chunks_per_split,
                 float* __restrict__ partials) {
    hyb_b1_core<false, true>(t0, l0, reinterpret_cast<const float*>(xr_h2), nullptr, nullptr, r0,
                             y0, partials, rows0, rows0, cols, chunks_per_split, gridDim.y, s0,
                             blockIdx.x, blockIdx.x, blockIdx.y, 0, 1);
}

extern "C" __global__ void __launch_bounds__(512, 3)
hyb_moe_b1(const unsigned* __restrict__ t0,
           const unsigned* __restrict__ t1,
           const unsigned* __restrict__ l0,
           const unsigned* __restrict__ l1,
           const float* __restrict__ sc0,
           const float* __restrict__ sc1,
           const float* __restrict__ c0,
           const float* __restrict__ c1,
           const float* __restrict__ r0,
           const float* __restrict__ r1,
           float* __restrict__ y0,
           float* __restrict__ y1,
           int rows0,
           int rows1,
           int rb0,
           const float* __restrict__ x,
           const int* __restrict__ ids,
           int cols,
           int used,
           int chunks_per_split,
           int splits,
           float* __restrict__ partials) {
    const int rb = blockIdx.x;
    const int assign = blockIdx.y;
    const int expert = __ldg(ids + assign);
    const int total_rows = rows0 + rows1;
    const int col_tiles = cols / HYB_TILE;
    if (rb < rb0) {
        const size_t expert_stride = (size_t)(rows0 / HYB_TILE) * col_tiles * HYB_WORDS;
        hyb_b1_core<false>(t0 + (size_t)expert * expert_stride, l0, x, nullptr, c0, r0, y0,
                           partials, rows0, total_rows, cols, chunks_per_split, splits,
                           __ldg(sc0 + expert), rb, rb, blockIdx.z, assign, used);
    } else {
        const size_t expert_stride = (size_t)(rows1 / HYB_TILE) * col_tiles * HYB_WORDS;
        hyb_b1_core<false>(t1 + (size_t)expert * expert_stride, l1, x, nullptr, c1, r1, y1,
                           partials, rows1, total_rows, cols, chunks_per_split, splits,
                           __ldg(sc1 + expert), rb - rb0, rb, blockIdx.z, assign, used);
    }
}

extern "C" __global__ void __launch_bounds__(512, 3)
hyb_moe_b1_prepacked(const unsigned* __restrict__ t0,
                     const unsigned* __restrict__ l0,
                     const float* __restrict__ sc0,
                     const float* __restrict__ r0,
                     float* __restrict__ y0,
                     int rows0,
                     const unsigned* __restrict__ xr_h2,
                     const int* __restrict__ ids,
                     int cols,
                     int used,
                     int chunks_per_split,
                     int splits,
                     float* __restrict__ partials) {
    const int assign = blockIdx.y;
    const int expert = __ldg(ids + assign);
    const int col_tiles = cols / HYB_TILE;
    const size_t expert_stride = (size_t)(rows0 / HYB_TILE) * col_tiles * HYB_WORDS;
    const unsigned* x_assign = xr_h2 + (size_t)assign * (cols >> 1);
    hyb_b1_core<false, true>(t0 + (size_t)expert * expert_stride, l0,
                             reinterpret_cast<const float*>(x_assign), nullptr, nullptr, r0, y0,
                             partials, rows0, rows0, cols, chunks_per_split, splits,
                             __ldg(sc0 + expert), blockIdx.x, blockIdx.x, blockIdx.z, assign, used);
}

extern "C" __global__ void __launch_bounds__(512)
hyb_moe_b1_swiglu(const unsigned* __restrict__ t0,
                  const unsigned* __restrict__ l0,
                  const float* __restrict__ sc0,
                  const float* __restrict__ c0,
                  const float* __restrict__ r0,
                  float* __restrict__ y0,
                  int rows0,
                  const float* __restrict__ x_gate,
                  const float* __restrict__ x_up,
                  const int* __restrict__ ids,
                  int cols,
                  int used,
                  int chunks_per_split,
                  int splits,
                  float* __restrict__ partials) {
    const int assign = blockIdx.y;
    const int expert = __ldg(ids + assign);
    const int col_tiles = cols / HYB_TILE;
    const size_t expert_stride = (size_t)(rows0 / HYB_TILE) * col_tiles * HYB_WORDS;
    const float* xg = x_gate + (size_t)assign * cols;
    const float* xu = x_up + (size_t)assign * cols;
    hyb_b1_core<true>(t0 + (size_t)expert * expert_stride, l0, xg, xu, c0, r0, y0, partials, rows0,
                      rows0, cols, chunks_per_split, splits, __ldg(sc0 + expert), blockIdx.x,
                      blockIdx.x, blockIdx.z, assign, used);
}

// ============================================================================
// B=1 fused split-K kernels: the last block to finish a row-block also runs the step that
// used to be the next launch (split-K reduction, SwiGLU prep, residual add + unit norm).
// - Blocks never wait for each other: every block publishes its partials, then counts itself
//   on a device counter; only the block that completes the count continues.
// - That one block sums the partials in split order (and experts in rank order), so the result
//   does not depend on which block finishes last and matches the separate launches bit for bit.
// - Counters wrap to zero on the last arrival (atomicInc), so replays need no reset launch.
// - Partials of the same launch are read with ordinary loads: __ldg is not coherent with them.
// ============================================================================

#define HYB_FUSED_LOADS 8

// Whole block, after its stores. True in the last of `arrivals` blocks, which may then read
// what all of them stored.
__device__ __forceinline__ bool hyb_block_arrives_last(unsigned* counter, unsigned arrivals,
                                                       int& flag) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        flag = atomicInc(counter, arrivals - 1u) == arrivals - 1u ? 1 : 0;
        __threadfence();
    }
    __syncthreads();
    return flag != 0;
}

// p[0] + p[stride] + ... in order from zero, as hyb_splitk_reduce_multi, with
// HYB_FUSED_LOADS loads in flight. Padding adds +0.0f to a sum that is never -0.0f.
__device__ __forceinline__ float hyb_sum_splits(const float* p, size_t stride, int splits) {
    float acc = 0.0f;
    for (int s = 0; s < splits; s += HYB_FUSED_LOADS) {
        float v[HYB_FUSED_LOADS];
#pragma unroll
        for (int u = 0; u < HYB_FUSED_LOADS; ++u) {
            v[u] = (s + u < splits) ? p[(size_t)(s + u) * stride] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < HYB_FUSED_LOADS; ++u) {
            acc += v[u];
        }
    }
    return acc;
}

__device__ __forceinline__ float hyb_warp_sum(float value) {
#pragma unroll
    for (int stride = 16; stride > 0; stride /= 2) {
        value += __shfl_xor_sync(0xffffffffu, value, stride);
    }
    return value;
}

// Whole 512-thread block: norm_out = x * rsqrt(mean(x^2) + eps), the tail of residual_unit_norm
// and combine_unit_norm (kernels.cu). That module is compiled without FMA contraction and this
// one with it, hence the explicit __fmul_rn / __fadd_rn. Needs width <= 2048, a multiple of 4.
__device__ __forceinline__ void hyb_unit_norm_tail(const float* x, float* norm_out, int width,
                                                   float epsilon, float (&partial)[HYB_CHUNK]) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int n4 = width >> 2;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sum = 0.0f;
    if (tid < n4) {
        v = reinterpret_cast<const float4*>(x)[tid];
        sum = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y)),
                                  __fmul_rn(v.z, v.z)),
                        __fmul_rn(v.w, v.w));
    }
    sum = hyb_warp_sum(sum);
    if (lane == 0) {
        partial[tid >> 5] = sum;
    }
    __syncthreads();
    const float total = hyb_warp_sum(lane < 16 ? partial[lane] : 0.0f);
    const float inverse = rsqrtf(__fadd_rn(total / (float)width, epsilon));
    if (tid < n4) {
        reinterpret_cast<float4*>(norm_out)[tid] =
            make_float4(v.x * inverse, v.y * inverse, v.z * inverse, v.w * inverse);
    }
}

// hyb_b1_prepacked + hyb_splitk_reduce_multi, and with `x_res` also residual_unit_norm
// (y0 is then not written). Grid and block as hyb_b1_prepacked with splits > 1.
// Counters: one per row-block, then one for the whole launch.
extern "C" __global__ void __launch_bounds__(512, 3)
hyb_b1_prepacked_fused(const unsigned* __restrict__ t0,
                       const unsigned* __restrict__ l0,
                       const float* __restrict__ r0,
                       float* y0,
                       float s0,
                       int rows0,
                       const unsigned* __restrict__ xr_h2,
                       int cols,
                       int chunks_per_split,
                       float* partials,
                       unsigned* counters,
                       float* x_res,
                       float* norm_out,
                       float epsilon) {
    __shared__ float scratch[HYB_CHUNK];
    __shared__ int last;
    const int rb = blockIdx.x;
    const int splits = gridDim.y;
    hyb_b1_core<false, true>(t0, l0, reinterpret_cast<const float*>(xr_h2), nullptr, nullptr, r0,
                             y0, partials, rows0, rows0, cols, chunks_per_split, splits, s0, rb, rb,
                             blockIdx.y, 0, 1);
    if (!hyb_block_arrives_last(counters + rb, splits, last)) {
        return;
    }
    const int row = rb * HYB_CHUNK + threadIdx.x;
    if (threadIdx.x < HYB_CHUNK) {
        const float sum = hyb_sum_splits(partials + row, rows0, splits);
        if (x_res != nullptr) {
            x_res[row] += sum;
        } else {
            y0[row] = sum;
        }
    }
    if (x_res != nullptr && hyb_block_arrives_last(counters + gridDim.x, gridDim.x, last)) {
        hyb_unit_norm_tail(x_res, norm_out, rows0, epsilon, scratch);
    }
}

// hyb_moe_b1 (splits > 1) + hyb_splitk_swiglu_prep_b1. Gate and Up must have the same shape,
// rows == Down cols. Grid and block as hyb_moe_b1.
// Counters: [used][rows / 256], each counting the Gate and the Up splits of one 256-chunk.
extern "C" __global__ void __launch_bounds__(512, 3)
hyb_moe_b1_gate_up_prep(const unsigned* __restrict__ t0,
                        const unsigned* __restrict__ t1,
                        const unsigned* __restrict__ l0,
                        const unsigned* __restrict__ l1,
                        const float* __restrict__ sc0,
                        const float* __restrict__ sc1,
                        const float* __restrict__ c0,
                        const float* __restrict__ c1,
                        const float* __restrict__ r0,
                        const float* __restrict__ r1,
                        int rows,
                        const float* __restrict__ x,
                        const int* __restrict__ ids,
                        int cols,
                        int used,
                        int chunks_per_split,
                        int splits,
                        float* partials,
                        const float* __restrict__ down_col_signs,
                        unsigned* xr_h2,
                        int skip_down_rht,
                        unsigned* counters) {
    __shared__ float scratch[HYB_CHUNK];
    __shared__ int last;
    const int rbs = rows / HYB_CHUNK;
    const bool is_up = (int)blockIdx.x >= rbs;
    const int chunk = is_up ? blockIdx.x - rbs : blockIdx.x;
    const int assign = blockIdx.y;
    const int expert = __ldg(ids + assign);
    const size_t expert_stride = (size_t)(rows / HYB_TILE) * (cols / HYB_TILE) * HYB_WORDS;
    hyb_b1_core<false>((is_up ? t1 : t0) + (size_t)expert * expert_stride, is_up ? l1 : l0, x,
                       nullptr, is_up ? c1 : c0, is_up ? r1 : r0, nullptr, partials, rows, 2 * rows,
                       cols, chunks_per_split, splits, __ldg((is_up ? sc1 : sc0) + expert), chunk,
                       blockIdx.x, blockIdx.z, assign, used);
    if (!hyb_block_arrives_last(counters + assign * rbs + chunk, 2 * splits, last)) {
        return;
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int c = chunk * HYB_CHUNK;
    if (tid < HYB_CHUNK) {
        const size_t stride = (size_t)used * 2 * rows;
        const float* p = partials + (size_t)assign * 2 * rows + c + tid;
        const float gate = hyb_sum_splits(p, stride, splits);
        const float up = hyb_sum_splits(p + rows, stride, splits);
        float v = gate / (1.0f + expf(-gate)) * up;
        if (!skip_down_rht) {
            v *= __ldg(down_col_signs + c + tid);
        }
        scratch[tid] = v;
    }
    __syncthreads();
    if (tid < 32) {
        float v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[e] = scratch[lane + 32 * e];
        }
        if (!skip_down_rht) {
            hyb_fwht256_warp(v);
        }
        unsigned* dst = xr_h2 + (size_t)assign * (rows >> 1) + (c >> 1);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float other = __shfl_xor_sync(0xffffffffu, v[e], 1);
            if ((lane & 1) == 0) {
                unsigned h2;
                asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h2) : "f"(v[e]), "f"(other));
                dst[(lane >> 1) + 16 * e] = h2;
            }
        }
    }
}

// hyb_moe_b1_prepacked (splits > 1) + hyb_splitk_reduce_multi, and with `x_res` also
// combine_unit_norm over the `used` experts (y0 is then not written).
// Grid and block as hyb_moe_b1_prepacked. Counters: without x_res [rows0 / 256][used], each
// counting the splits; with x_res one per row-block (splits * used), then one for the launch.
extern "C" __global__ void __launch_bounds__(512, 3)
hyb_moe_b1_prepacked_fused(const unsigned* __restrict__ t0,
                           const unsigned* __restrict__ l0,
                           const float* __restrict__ sc0,
                           const float* __restrict__ r0,
                           float* y0,
                           int rows0,
                           const unsigned* __restrict__ xr_h2,
                           const int* __restrict__ ids,
                           int cols,
                           int used,
                           int chunks_per_split,
                           int splits,
                           float* partials,
                           unsigned* counters,
                           float* x_res,
                           const float* __restrict__ weights,
                           float* norm_out,
                           float epsilon) {
    __shared__ float scratch[HYB_CHUNK];
    __shared__ int last;
    const int rb = blockIdx.x;
    const int assign = blockIdx.y;
    const int expert = __ldg(ids + assign);
    const size_t expert_stride = (size_t)(rows0 / HYB_TILE) * (cols / HYB_TILE) * HYB_WORDS;
    const unsigned* x_assign = xr_h2 + (size_t)assign * (cols >> 1);
    hyb_b1_core<false, true>(t0 + (size_t)expert * expert_stride, l0,
                             reinterpret_cast<const float*>(x_assign), nullptr, nullptr, r0, y0,
                             partials, rows0, rows0, cols, chunks_per_split, splits,
                             __ldg(sc0 + expert), rb, rb, blockIdx.z, assign, used);

    const int row = rb * HYB_CHUNK + threadIdx.x;
    const size_t split_stride = (size_t)used * rows0;
    if (x_res == nullptr) {
        if (hyb_block_arrives_last(counters + rb * used + assign, splits, last)
            && threadIdx.x < HYB_CHUNK) {
            const size_t slot = (size_t)assign * rows0 + row;
            y0[slot] = hyb_sum_splits(partials + slot, split_stride, splits);
        }
        return;
    }
    if (!hyb_block_arrives_last(counters + rb, splits * used, last)) {
        return;
    }
    if (threadIdx.x < HYB_CHUNK) {
        // Expert-major walk over [used][splits]: e sums one expert's splits in order from zero,
        // c accumulates fma(weight, e, c) in rank order, as combine_unit_norm.
        float c = 0.0f, e = 0.0f;
        int load_s = 0, load_p = 0, s = 0, p = 0;
        const int slots = used * splits;
        for (int k = 0; k < slots; k += HYB_FUSED_LOADS) {
            float v[HYB_FUSED_LOADS];
#pragma unroll
            for (int u = 0; u < HYB_FUSED_LOADS; ++u) {
                v[u] = (k + u < slots)
                    ? partials[(size_t)load_p * split_stride + (size_t)load_s * rows0 + row]
                    : 0.0f;
                if (++load_p == splits) {
                    load_p = 0;
                    ++load_s;
                }
            }
#pragma unroll
            for (int u = 0; u < HYB_FUSED_LOADS; ++u) {
                if (k + u < slots) {
                    e += v[u];
                    if (++p == splits) {
                        c = fmaf(__ldg(weights + s), e, c);
                        e = 0.0f;
                        p = 0;
                        ++s;
                    }
                }
            }
        }
        x_res[row] += c;
    }
    if (hyb_block_arrives_last(counters + gridDim.x, gridDim.x, last)) {
        hyb_unit_norm_tail(x_res, norm_out, rows0, epsilon, scratch);
    }
}

// ============================================================================
// Large-M PLT1 HYB Q=5 Tensor-Core Prefill Kernels (M > 16, zero reconversion)
// - Direct in-register HYB Q=5 decode via warp-register LUT -> mma.m16n8k16.
// - 16 warps/CTA = 256 rows = exact H_256 chunk size; fused output FWHT in
//   a 16 KB SMEM union (zero partial_output VRAM, zero weight SMEM).
// - Dense: hyb_matmul_mma32_multi (17 <= M < 128) & hyb_matmul_mma64_multi (M >= 128).
// - MoE:   hyb_moe_mma32_gate_up & hyb_moe_mma32_down (consumes self.work.groups
//          from group_experts_fast32, removing the MOE_MAX_ASSIGNS = 256 cap).
// ============================================================================

#if __CUDA_ARCH__ >= 800

typedef unsigned short hyb_f16;

__device__ __forceinline__ unsigned hyb_cvt_f16x2(float lo, float hi) {
    unsigned h2;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h2) : "f"(lo), "f"(hi));
    return h2;
}

__device__ __forceinline__ void hyb_ldmatrix4(unsigned (&r)[4], const void* smem_ptr) {
    const unsigned addr = (unsigned)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void hyb_mma_m16n8k16(float (&c)[4], const unsigned (&a)[4],
                                                 unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Step 1: Prepare FP16 rotated inputs xr_f16[tokens, cols] once per projection group.
// - HYB_SKIP_IN_RHT == 1 (QKV, Gate+Up): pure F32 -> F16 cast.
// - HYB_SKIP_IN_RHT == 0 (O, Down): optional fused SwiGLU + col_signs + H_256 / 16 -> F16.
//   Dividing by 16 gives 4 extra bits of FP16 headroom; compensated by scale * 16 in GEMM.
// Grid: (ceil((cols / 256) / 8), tokens, 1), Block: 256 (8 warps = 8 chunks of 256).
template <bool SwiGLU>
__device__ __forceinline__ void hyb_prep_input_f16_body(const float* __restrict__ x,
                                                        const float* __restrict__ x_up,
                                                        const float* __restrict__ col_signs,
                                                        hyb_f16* __restrict__ xr_f16,
                                                        int cols) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int chunk = blockIdx.x * 8 + warp;
    const int c = chunk * HYB_CHUNK;
    if (c >= cols) return;

    const size_t row_off = (size_t)blockIdx.y * cols + c;
    const float* xt = x + row_off;
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] = __ldg(xt + lane + 32 * e);
    }
    if (SwiGLU) {
        const float* ut = x_up + row_off;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float g = v[e];
            const float u = __ldg(ut + lane + 32 * e);
            v[e] = (g / (1.0f + expf(-g))) * u;
        }
    }
#if !HYB_SKIP_IN_RHT
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] *= __ldg(col_signs + c + lane + 32 * e);
    }
    hyb_fwht256_warp(v);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] *= 0.0625f;
    }
#endif
    unsigned* dst = reinterpret_cast<unsigned*>(xr_f16 + row_off);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float other = __shfl_xor_sync(0xffffffffu, v[e], 1);
        if ((lane & 1) == 0) {
            dst[(lane >> 1) + 16 * e] = hyb_cvt_f16x2(v[e], other);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
hyb_prep_input_f16(const float* __restrict__ x, const float* __restrict__ col_signs,
                   hyb_f16* __restrict__ xr_f16, int cols) {
    hyb_prep_input_f16_body<false>(x, nullptr, col_signs, xr_f16, cols);
}

extern "C" __global__ void __launch_bounds__(256)
hyb_prep_input_f16_swiglu(const float* __restrict__ x, const float* __restrict__ x_up,
                          const float* __restrict__ col_signs, hyb_f16* __restrict__ xr_f16,
                          int cols) {
    hyb_prep_input_f16_body<true>(x, x_up, col_signs, xr_f16, cols);
}

__device__ __forceinline__ void hyb_decode_tile_mma(unsigned word, unsigned reg_lut,
                                                    int w0_idx, int w1_idx,
#if HYB_B == 6
                                                    int w2_idx,
#endif
                                                    int shift, unsigned (&a)[4]) {
    const unsigned r0 = __shfl_sync(0xffffffffu, word, w0_idx);
    const unsigned r1 = __shfl_sync(0xffffffffu, word, w1_idx);
#if HYB_B == 6
    const unsigned r2 = __shfl_sync(0xffffffffu, word, w2_idx);
#endif
    const unsigned bits0 = __funnelshift_r(r0, r1, shift);
#if HYB_B == 6
    const unsigned bits1 = __funnelshift_r(r1, r2, shift);
#endif
#pragma unroll
    for (int p = 0; p < 4; ++p) {
#if HYB_B == 6
        const unsigned state = (p < 3) ? ((bits0 >> (p * 6)) & HYB_STATE_MASK)
                                       : (((bits0 >> 18) | (bits1 << 14)) & HYB_STATE_MASK);
#else
        const unsigned state = (bits0 >> (p * HYB_B)) & HYB_STATE_MASK;
#endif
        const unsigned h = state * HYB_HASH_MULT;
        a[p] = __shfl_sync(0xffffffffu, reg_lut, (h >> 5) & 31u) ^ (h & 0x80008000u);
    }
}

template <int BN>
__device__ __forceinline__ void hyb_matmul_mma_block(
    const unsigned* __restrict__ tiles, const unsigned* __restrict__ lut_global,
    const float* __restrict__ row_signs, const hyb_f16* __restrict__ xr_f16,
    float* __restrict__ y, int rows, int cols, int tokens, float scale, int row_block) {
    constexpr int S = 2;
    constexpr int STRIDE = 40;
    constexpr int N_TILES = BN / 8;

    __shared__ union {
        __align__(16) hyb_f16 xs[2][BN][STRIDE];
        float out[16][HYB_CHUNK];
    } smem;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const unsigned reg_lut = __ldg(lut_global + lane);

    const int col_tiles = cols / HYB_TILE;
    const int steps = col_tiles / S;
    const int group = row_block * HYB_FUSED_WARPS + warp;
    const int token0 = blockIdx.y * BN;
    const unsigned* base = tiles + (size_t)group * col_tiles * HYB_WORDS;

    const int bit = lane * 4 * HYB_B;
    const int w0_idx = (bit / 32) % HYB_WORDS;
    const int w1_idx = (w0_idx + 1) % HYB_WORDS;
#if HYB_B == 6
    const int w2_idx = (w0_idx + 2) % HYB_WORDS;
#endif
    const int shift = bit & 31;

    const int lm_m = lane >> 3, lm_r = lane & 7;
    const int b_tok = (lm_m >> 1) * 8 + lm_r;
    const int b_col = (lm_m & 1) * 8;

    const int x_j = threadIdx.x;
    const bool x_active = x_j < (BN * 4);
    const int x_tok = x_j >> 2;
    const int x_part = x_j & 3;
    const bool x_valid = x_active && (token0 + x_tok < tokens);
    const uint4* x_src =
        x_valid ? (reinterpret_cast<const uint4*>(xr_f16 + (size_t)(token0 + x_tok) * cols) + x_part)
                : nullptr;

    float c[N_TILES][4];
#pragma unroll
    for (int n = 0; n < N_TILES; ++n) {
        c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.0f;
    }

    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    const bool loads_w = lane < HYB_WORDS;
    unsigned words[S];
#pragma unroll
    for (int u = 0; u < S; ++u) {
        words[u] = loads_w ? __ldg(base + (size_t)u * HYB_WORDS + lane) : 0u;
    }
    uint4 xv = x_valid ? x_src[0] : zero4;

    for (int k = 0; k < steps; ++k) {
        const int buf = k & 1;
        if (x_active) {
            *reinterpret_cast<uint4*>(&smem.xs[buf][x_tok][x_part * 8]) = xv;
        }
        unsigned cur[S];
#pragma unroll
        for (int u = 0; u < S; ++u) cur[u] = words[u];

        if (k + 1 < steps) {
#pragma unroll
            for (int u = 0; u < S; ++u) {
                const int tile = (k + 1) * S + u;
                words[u] = loads_w ? __ldg(base + (size_t)tile * HYB_WORDS + lane) : 0u;
            }
            if (x_valid) xv = x_src[4 * (k + 1)];
        }
        __syncthreads();

#pragma unroll
        for (int u = 0; u < S; ++u) {
            unsigned a[4];
            hyb_decode_tile_mma(cur[u], reg_lut, w0_idx, w1_idx,
#if HYB_B == 6
                                w2_idx,
#endif
                                shift, a);
#pragma unroll
            for (int n = 0; n < N_TILES; n += 2) {
                unsigned bf[4];
                hyb_ldmatrix4(bf, &smem.xs[buf][n * 8 + b_tok][16 * u + b_col]);
                hyb_mma_m16n8k16(c[n], a, bf[0], bf[1]);
                hyb_mma_m16n8k16(c[n + 1], a, bf[2], bf[3]);
            }
        }
    }

    const float eff_scale =
#if !HYB_SKIP_IN_RHT
        scale * 16.0f;
#else
        scale;
#endif
#if HYB_SKIP_OUT_RHT
    const int row0 = group * HYB_TILE + group_id;
    const int row1 = row0 + 8;
#pragma unroll
    for (int n = 0; n < N_TILES; ++n) {
        const int t0 = token0 + n * 8 + 2 * tid;
        if (t0 < tokens) {
            y[(size_t)t0 * rows + row0] = c[n][0] * eff_scale;
            y[(size_t)t0 * rows + row1] = c[n][2] * eff_scale;
        }
        if (t0 + 1 < tokens) {
            y[(size_t)(t0 + 1) * rows + row0] = c[n][1] * eff_scale;
            y[(size_t)(t0 + 1) * rows + row1] = c[n][3] * eff_scale;
        }
    }
#else
    for (int n = 0; n < N_TILES; n += 2) {
        __syncthreads();
        const int t0 = 2 * tid;
        smem.out[t0][warp * HYB_TILE + group_id] = c[n][0];
        smem.out[t0][warp * HYB_TILE + group_id + 8] = c[n][2];
        smem.out[t0 + 1][warp * HYB_TILE + group_id] = c[n][1];
        smem.out[t0 + 1][warp * HYB_TILE + group_id + 8] = c[n][3];
        smem.out[8 + t0][warp * HYB_TILE + group_id] = c[n + 1][0];
        smem.out[8 + t0][warp * HYB_TILE + group_id + 8] = c[n + 1][2];
        smem.out[8 + t0 + 1][warp * HYB_TILE + group_id] = c[n + 1][1];
        smem.out[8 + t0 + 1][warp * HYB_TILE + group_id + 8] = c[n + 1][3];
        __syncthreads();

        const int tok = token0 + n * 8 + warp;
        if (tok < tokens) {
            float v[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = smem.out[warp][lane + 32 * e];
            }
            hyb_fwht256_warp(v);
            float* yt = y + (size_t)tok * rows;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row_block * HYB_CHUNK + lane + 32 * e;
                yt[row] = v[e] * __ldg(row_signs + row) * eff_scale;
            }
        }
    }
#endif
}

template <int BN>
__device__ __forceinline__ void hyb_matmul_mma_multi_body(
    const unsigned* __restrict__ t0, const unsigned* __restrict__ t1, const unsigned* __restrict__ t2,
    const unsigned* __restrict__ l0, const unsigned* __restrict__ l1, const unsigned* __restrict__ l2,
    const float* __restrict__ r0, const float* __restrict__ r1, const float* __restrict__ r2,
    float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,
    float s0, float s1, float s2, int rows0, int rows1, int rows2, int rb0, int rb1,
    const hyb_f16* __restrict__ xr_f16, int cols, int tokens) {
    int rb = blockIdx.x;
    const unsigned *tiles = t0, *lut = l0;
    const float* row_signs = r0;
    float* y = y0;
    float scale = s0;
    int rows = rows0;
    if (rb >= rb0) {
        rb -= rb0;
        tiles = t1; lut = l1; row_signs = r1; y = y1; scale = s1; rows = rows1;
        if (rb >= rb1) {
            rb -= rb1;
            tiles = t2; lut = l2; row_signs = r2; y = y2; scale = s2; rows = rows2;
        }
    }
    hyb_matmul_mma_block<BN>(tiles, lut, row_signs, xr_f16, y, rows, cols, tokens, scale, rb);
}

extern "C" __global__ void __launch_bounds__(512)
hyb_matmul_mma32_multi(
    const unsigned* __restrict__ t0, const unsigned* __restrict__ t1, const unsigned* __restrict__ t2,
    const unsigned* __restrict__ l0, const unsigned* __restrict__ l1, const unsigned* __restrict__ l2,
    const float* __restrict__ r0, const float* __restrict__ r1, const float* __restrict__ r2,
    float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,
    float s0, float s1, float s2, int rows0, int rows1, int rows2, int rb0, int rb1,
    const hyb_f16* __restrict__ xr_f16, int cols, int tokens) {
    hyb_matmul_mma_multi_body<32>(t0, t1, t2, l0, l1, l2, r0, r1, r2, y0, y1, y2, s0, s1, s2,
                                  rows0, rows1, rows2, rb0, rb1, xr_f16, cols, tokens);
}

extern "C" __global__ void __launch_bounds__(512)
hyb_matmul_mma64_multi(
    const unsigned* __restrict__ t0, const unsigned* __restrict__ t1, const unsigned* __restrict__ t2,
    const unsigned* __restrict__ l0, const unsigned* __restrict__ l1, const unsigned* __restrict__ l2,
    const float* __restrict__ r0, const float* __restrict__ r1, const float* __restrict__ r2,
    float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,
    float s0, float s1, float s2, int rows0, int rows1, int rows2, int rb0, int rb1,
    const hyb_f16* __restrict__ xr_f16, int cols, int tokens) {
    hyb_matmul_mma_multi_body<64>(t0, t1, t2, l0, l1, l2, r0, r1, r2, y0, y1, y2, s0, s1, s2,
                                  rows0, rows1, rows2, rb0, rb1, xr_f16, cols, tokens);
}

template <int TILE_N, bool AssignmentMajor>
__device__ __forceinline__ void hyb_moe_matmul_mma_block(
    const unsigned* __restrict__ tiles, const unsigned* __restrict__ lut_global,
    const float* __restrict__ scales, const float* __restrict__ row_signs,
    const hyb_f16* __restrict__ xr_f16, const int* __restrict__ groups,
    float* __restrict__ y, int rows, int cols, int used, int row_block, int slot) {
    const int* desc = groups + slot * (TILE_N + 1);
    const int expert = __ldg(desc);
    if (expert < 0) return;

    constexpr int S = 2;
    constexpr int STRIDE = 40;
    constexpr int N_TILES = TILE_N / 8;

    __shared__ int dest[TILE_N];
    __shared__ union {
        __align__(16) hyb_f16 xs[2][TILE_N][STRIDE];
        float out[16][HYB_CHUNK];
    } smem;

    if (threadIdx.x < TILE_N) {
        dest[threadIdx.x] = __ldg(desc + 1 + threadIdx.x);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const unsigned reg_lut = __ldg(lut_global + lane);
    const float scale = __ldg(scales + expert);

    const int col_tiles = cols / HYB_TILE;
    const int steps = col_tiles / S;
    const size_t expert_stride = (size_t)(rows / HYB_TILE) * col_tiles * HYB_WORDS;
    const int group = row_block * HYB_FUSED_WARPS + warp;
    const unsigned* base =
        tiles + (size_t)expert * expert_stride + (size_t)group * col_tiles * HYB_WORDS;

    const int bit = lane * 4 * HYB_B;
    const int w0_idx = (bit / 32) % HYB_WORDS;
    const int w1_idx = (w0_idx + 1) % HYB_WORDS;
#if HYB_B == 6
    const int w2_idx = (w0_idx + 2) % HYB_WORDS;
#endif
    const int shift = bit & 31;

    const int lm_m = lane >> 3, lm_r = lane & 7;
    const int b_tok = (lm_m >> 1) * 8 + lm_r;
    const int b_col = (lm_m & 1) * 8;

    const int x_j = threadIdx.x;
    const bool x_active = x_j < (TILE_N * 4);
    const int x_slot = x_j >> 2;
    const int x_part = x_j & 3;
    const int x_assign = x_active ? dest[x_slot] : -1;
    const int x_src_idx = (x_assign >= 0) ? (AssignmentMajor ? x_assign : (x_assign / used)) : -1;
    const uint4* x_src =
        (x_src_idx >= 0)
            ? (reinterpret_cast<const uint4*>(xr_f16 + (size_t)x_src_idx * cols) + x_part)
            : nullptr;

    float c[N_TILES][4];
#pragma unroll
    for (int n = 0; n < N_TILES; ++n) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.0f;

    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    const bool loads_w = lane < HYB_WORDS;
    unsigned words[S];
#pragma unroll
    for (int u = 0; u < S; ++u) words[u] = loads_w ? __ldg(base + (size_t)u * HYB_WORDS + lane) : 0u;
    uint4 xv = (x_src != nullptr) ? x_src[0] : zero4;

    for (int k = 0; k < steps; ++k) {
        const int buf = k & 1;
        if (x_active) *reinterpret_cast<uint4*>(&smem.xs[buf][x_slot][x_part * 8]) = xv;
        unsigned cur[S];
#pragma unroll
        for (int u = 0; u < S; ++u) cur[u] = words[u];
        if (k + 1 < steps) {
#pragma unroll
            for (int u = 0; u < S; ++u) {
                words[u] = loads_w ? __ldg(base + (size_t)((k + 1) * S + u) * HYB_WORDS + lane) : 0u;
            }
            if (x_src != nullptr) xv = x_src[4 * (k + 1)];
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < S; ++u) {
            unsigned a[4];
            hyb_decode_tile_mma(cur[u], reg_lut, w0_idx, w1_idx,
#if HYB_B == 6
                                w2_idx,
#endif
                                shift, a);
#pragma unroll
            for (int n = 0; n < N_TILES; n += 2) {
                unsigned bf[4];
                hyb_ldmatrix4(bf, &smem.xs[buf][n * 8 + b_tok][16 * u + b_col]);
                hyb_mma_m16n8k16(c[n], a, bf[0], bf[1]);
                hyb_mma_m16n8k16(c[n + 1], a, bf[2], bf[3]);
            }
        }
    }

    const float eff_scale =
#if !HYB_SKIP_IN_RHT
        scale * 16.0f;
#else
        scale;
#endif
#if HYB_SKIP_OUT_RHT
    const int row0 = group * HYB_TILE + group_id;
    const int row1 = row0 + 8;
#pragma unroll
    for (int n = 0; n < N_TILES; ++n) {
        const int a0 = dest[n * 8 + 2 * tid];
        const int a1 = dest[n * 8 + 2 * tid + 1];
        if (a0 >= 0) {
            y[(size_t)a0 * rows + row0] = c[n][0] * eff_scale;
            y[(size_t)a0 * rows + row1] = c[n][2] * eff_scale;
        }
        if (a1 >= 0) {
            y[(size_t)a1 * rows + row0] = c[n][1] * eff_scale;
            y[(size_t)a1 * rows + row1] = c[n][3] * eff_scale;
        }
    }
#else
    for (int n = 0; n < N_TILES; n += 2) {
        __syncthreads();
        const int t0 = 2 * tid;
        smem.out[t0][warp * HYB_TILE + group_id] = c[n][0];
        smem.out[t0][warp * HYB_TILE + group_id + 8] = c[n][2];
        smem.out[t0 + 1][warp * HYB_TILE + group_id] = c[n][1];
        smem.out[t0 + 1][warp * HYB_TILE + group_id + 8] = c[n][3];
        smem.out[8 + t0][warp * HYB_TILE + group_id] = c[n + 1][0];
        smem.out[8 + t0][warp * HYB_TILE + group_id + 8] = c[n + 1][2];
        smem.out[8 + t0 + 1][warp * HYB_TILE + group_id] = c[n + 1][1];
        smem.out[8 + t0 + 1][warp * HYB_TILE + group_id + 8] = c[n + 1][3];
        __syncthreads();

        const int assign = dest[n * 8 + warp];
        if (assign >= 0) {
            float v[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = smem.out[warp][lane + 32 * e];
            hyb_fwht256_warp(v);
            float* yt = y + (size_t)assign * rows;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row_block * HYB_CHUNK + lane + 32 * e;
                yt[row] = v[e] * __ldg(row_signs + row) * eff_scale;
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(512)
hyb_moe_mma32_gate_up(
    const unsigned* __restrict__ t0, const unsigned* __restrict__ t1,
    const unsigned* __restrict__ l0, const unsigned* __restrict__ l1,
    const float* __restrict__ sc0, const float* __restrict__ sc1,
    const float* __restrict__ r0, const float* __restrict__ r1,
    float* __restrict__ y0, float* __restrict__ y1,
    int rows0, int rows1, int rb0,
    const hyb_f16* __restrict__ xr_f16, const int* __restrict__ groups, int cols, int used) {
    if (blockIdx.x < rb0) {
        hyb_moe_matmul_mma_block<32, false>(t0, l0, sc0, r0, xr_f16, groups, y0, rows0, cols, used,
                                            blockIdx.x, blockIdx.y);
    } else {
        hyb_moe_matmul_mma_block<32, false>(t1, l1, sc1, r1, xr_f16, groups, y1, rows1, cols, used,
                                            blockIdx.x - rb0, blockIdx.y);
    }
}

extern "C" __global__ void __launch_bounds__(512)
hyb_moe_mma32_down(
    const unsigned* __restrict__ t0, const unsigned* __restrict__ l0,
    const float* __restrict__ sc0, const float* __restrict__ r0,
    float* __restrict__ y0, int rows0,
    const hyb_f16* __restrict__ xr_f16, const int* __restrict__ groups, int cols, int used) {
    hyb_moe_matmul_mma_block<32, true>(t0, l0, sc0, r0, xr_f16, groups, y0, rows0, cols, used,
                                       blockIdx.x, blockIdx.y);
}

// ============================================================================
// Unthrottled sm_120 INT8 m16n8k32 Tensor-Core PLT1 HYB Q=5 Prefill Kernels
// - Uses mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (1,011.6 TOPS on
//   RTX 5090 GB202 = 4.0x the half-rate 253.0 TFLOP/s HMMA.F32 ceiling).
// - Zero-SMEM 32-entry signed i8x4 warp-register LUT ([+q0, -q0, +q1, -q1]):
//   exact two's-complement sign selection in a single __byte_perm (PRMT).
// - Per-64-column s8 activation quantization after Hadamard rotation preserves
//   full dynamic range even across FFN massive activations.
// - BN = 128 (N_TILES = 16) halves global weight reads and HYB LUT decodes per
//   token, with wave-aware BN = 32 / 64 dispatch for single-wave shapes.
// ============================================================================

template <bool SwiGLU>
__device__ __forceinline__ void hyb_prep_input_i8_body(const float* __restrict__ x,
                                                       const float* __restrict__ x_up,
                                                       const float* __restrict__ col_signs,
                                                       signed char* __restrict__ xr_i8,
                                                       float* __restrict__ xr_scales,
                                                       int cols) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int chunk = blockIdx.x * 8 + warp;
    const int c = chunk * HYB_CHUNK;
    if (c >= cols) return;

    const size_t row_off = (size_t)blockIdx.y * cols + c;
    const float* xt = x + row_off;
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] = __ldg(xt + lane + 32 * e);
    }
    if (SwiGLU) {
        const float* ut = x_up + row_off;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float g = v[e];
            const float u = __ldg(ut + lane + 32 * e);
            v[e] = (g / (1.0f + expf(-g))) * u;
        }
    }
#if !HYB_SKIP_IN_RHT
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] *= __ldg(col_signs + c + lane + 32 * e);
    }
    hyb_fwht256_warp(v);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] *= 0.0625f;
    }
#endif

    // Compute 4 per-64-column maxima across the 32 warp lanes.
    float peak[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        peak[g] = fmaxf(fabsf(v[2 * g]), fabsf(v[2 * g + 1]));
    }
#pragma unroll
    for (int span = 16; span > 0; span >>= 1) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            peak[g] = fmaxf(peak[g], __shfl_xor_sync(0xffffffffu, peak[g], span));
        }
    }

    float sc[4], inv[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        sc[g] = peak[g] * (1.0f / 127.0f);
        inv[g] = (peak[g] > 0.0f) ? (127.0f / peak[g]) : 0.0f;
    }
    if (lane == 0) {
        *reinterpret_cast<float4*>(xr_scales + (size_t)blockIdx.y * (cols >> 6) + (chunk << 2)) =
            make_float4(sc[0], sc[1], sc[2], sc[3]);
    }

    unsigned* dst = reinterpret_cast<unsigned*>(xr_i8 + row_off);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int q = __float2int_rn(v[e] * inv[e >> 1]);
        unsigned u = (unsigned)(q & 0xFF);
        u |= __shfl_xor_sync(0xffffffffu, u, 1) << 8;
        u |= __shfl_xor_sync(0xffffffffu, u, 2) << 16;
        if ((lane & 3) == 0) {
            dst[(lane >> 2) + 8 * e] = u;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
hyb_prep_input_i8(const float* __restrict__ x, const float* __restrict__ col_signs,
                  signed char* __restrict__ xr_i8, float* __restrict__ xr_scales, int cols) {
    hyb_prep_input_i8_body<false>(x, nullptr, col_signs, xr_i8, xr_scales, cols);
}

extern "C" __global__ void __launch_bounds__(256)
hyb_prep_input_i8_swiglu(const float* __restrict__ x, const float* __restrict__ x_up,
                         const float* __restrict__ col_signs, signed char* __restrict__ xr_i8,
                         float* __restrict__ xr_scales, int cols) {
    hyb_prep_input_i8_body<true>(x, x_up, col_signs, xr_i8, xr_scales, cols);
}

__device__ __forceinline__ void hyb_imma_m16n8k32(int (&c)[4], const unsigned (&a)[4],
                                                  unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void hyb_imma_m16n8k32_zero(int (&c)[4], const unsigned (&a)[4],
                                                       unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0, 0, 0, 0};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int BIT_OFF>
__device__ __forceinline__ unsigned hyb_extract_state_imma(unsigned bits0, unsigned bits1) {
    if constexpr (BIT_OFF + HYB_L <= 32) {
        return (bits0 >> BIT_OFF) & HYB_STATE_MASK;
    } else if constexpr (BIT_OFF < 32) {
        return __funnelshift_r(bits0, bits1, BIT_OFF) & HYB_STATE_MASK;
    } else {
        return (bits1 >> (BIT_OFF - 32)) & HYB_STATE_MASK;
    }
}

__device__ __forceinline__ unsigned hyb_pack_s8x4_pairs(unsigned reg_lut_i8,
                                                        unsigned st_lo,
                                                        unsigned st_hi) {
    const unsigned h0 = st_lo * HYB_HASH_MULT;
    const unsigned h1 = st_hi * HYB_HASH_MULT;
    const unsigned raw0 = __shfl_sync(0xffffffffu, reg_lut_i8, (h0 >> 5) & 31u);
    const unsigned raw1 = __shfl_sync(0xffffffffu, reg_lut_i8, (h1 >> 5) & 31u);
    const unsigned sel = 0x6420u
                       | ((h0 >> 15) & 0x0001u)
                       | ((h0 >> 27) & 0x0010u)
                       | ((h1 >>  7) & 0x0100u)
                       | ((h1 >> 19) & 0x1000u);
    return __byte_perm(raw0, raw1, sel);
}

__device__ __forceinline__ void hyb_decode_tile_imma(unsigned word, unsigned reg_lut_i8,
                                                     int w0_idx, int w1_idx, int w2_idx,
                                                     int shift, unsigned& a_r0, unsigned& a_r1) {
    const unsigned r0 = __shfl_sync(0xffffffffu, word, w0_idx);
    const unsigned r1 = __shfl_sync(0xffffffffu, word, w1_idx);
    unsigned bits1 = 0u;
    if constexpr (5 * HYB_B + HYB_L > 32) {
        const unsigned r2 = __shfl_sync(0xffffffffu, word, w2_idx);
        bits1 = __funnelshift_r(r1, r2, shift);
    }
    const unsigned bits0 = __funnelshift_r(r0, r1, shift);
    const unsigned st0 = hyb_extract_state_imma<0 * HYB_B>(bits0, bits1);
    const unsigned st1 = hyb_extract_state_imma<1 * HYB_B>(bits0, bits1);
    const unsigned st4 = hyb_extract_state_imma<4 * HYB_B>(bits0, bits1);
    const unsigned st5 = hyb_extract_state_imma<5 * HYB_B>(bits0, bits1);
    a_r0 = hyb_pack_s8x4_pairs(reg_lut_i8, st0, st4);
    a_r1 = hyb_pack_s8x4_pairs(reg_lut_i8, st1, st5);
}

template <int BN, bool SplitK = false>
__device__ __forceinline__ void hyb_matmul_imma_multi_body(
    const unsigned* __restrict__ t0, const unsigned* __restrict__ t1, const unsigned* __restrict__ t2,
    const unsigned* __restrict__ l0, const unsigned* __restrict__ l1, const unsigned* __restrict__ l2,
    const float* __restrict__ r0, const float* __restrict__ r1, const float* __restrict__ r2,
    float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,
    float s0, float s1, float s2, int rows0, int rows1, int rows2, int rb0, int rb1,
    const signed char* __restrict__ xr_i8, const float* __restrict__ xr_scales,
    int cols, int tokens, float* __restrict__ partials = nullptr) {
    constexpr int S = 4;       // 4 x 16 = 64 cols per step (2 x m16n8k32)
    constexpr int STRIDE = 80; // 64 bytes + 16B pad (bank-conflict-free bijection)
    constexpr int N_TILES = BN / 8;

    __shared__ union {
        struct {
            __align__(16) signed char xs[2][BN][STRIDE];
            float x_scale[2][BN + 4];
        } stage;
#if !HYB_SKIP_OUT_RHT
        float out[16][HYB_CHUNK];
#endif
    } smem;

    int row_block = blockIdx.x;
    const unsigned *tiles = t0, *lut_i8_global = l0;
    if (row_block >= rb0) {
        row_block -= rb0;
        tiles = t1;
        lut_i8_global = l1;
        if (row_block >= rb1) {
            row_block -= rb1;
            tiles = t2;
            lut_i8_global = l2;
        }
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const unsigned reg_lut = __ldg(lut_i8_global + lane);

    const int col_tiles = cols / HYB_TILE;
    const int steps = col_tiles / S;
    const int k_begin = SplitK ? (steps * (int)blockIdx.z) / (int)gridDim.z : 0;
    const int k_end = SplitK ? (steps * ((int)blockIdx.z + 1)) / (int)gridDim.z : steps;
    const int num_sc_cols = cols >> 6;
    const int group = row_block * HYB_FUSED_WARPS + warp;
    const int token0 = blockIdx.y * BN;
    const unsigned* base = tiles + (size_t)group * col_tiles * HYB_WORDS;

    const int p_base = (group_id << 4) | ((tid & 1) << 3) | (tid & 2);
    const int bit = p_base * HYB_B;
    const int w0_idx = (bit / 32) % HYB_WORDS;
    const int w1_idx = (w0_idx + 1) % HYB_WORDS;
    const int w2_idx = (w0_idx + 2) % HYB_WORDS;
    const int shift = bit & 31;

    const int lm_m = lane >> 3, lm_r = lane & 7;
    const int b_tok = (lm_m >> 1) * 8 + lm_r;
    const int b_col = (lm_m & 1) * 16;

    const int x_j = threadIdx.x;
    const bool x_active = x_j < (BN * 4);
    const int x_tok = x_j >> 2;
    const int x_part = x_j & 3;
    const bool x_valid = x_active && (token0 + x_tok < tokens);
    const uint4* x_src =
        x_valid ? (reinterpret_cast<const uint4*>(xr_i8 + (size_t)(token0 + x_tok) * cols) + x_part)
                : nullptr;
    const bool sc_active = threadIdx.x < BN;
    const bool sc_valid = sc_active && (token0 + threadIdx.x < tokens);
    const float* sc_src =
        sc_valid ? (xr_scales + (size_t)(token0 + threadIdx.x) * num_sc_cols) : nullptr;

    float c[N_TILES][4];
#pragma unroll
    for (int n = 0; n < N_TILES; ++n) {
        c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.0f;
    }

    if (k_begin < k_end) {
        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        const bool loads_w = lane < HYB_WORDS;
        unsigned words[S];
#pragma unroll
        for (int u = 0; u < S; ++u) {
            const int tile = k_begin * S + u;
            words[u] = loads_w ? __ldg(base + (size_t)tile * HYB_WORDS + lane) : 0u;
        }
        uint4 xv = x_valid ? x_src[4 * k_begin] : zero4;
        float scv = sc_valid ? __ldg(sc_src + k_begin) : 0.0f;

        for (int k = k_begin; k < k_end; ++k) {
            const int buf = (k - k_begin) & 1;
            if (x_active) {
                *reinterpret_cast<uint4*>(&smem.stage.xs[buf][x_tok][x_part * 16]) = xv;
            }
            if (sc_active) {
                smem.stage.x_scale[buf][threadIdx.x] = scv;
            }
            unsigned cur[S];
#pragma unroll
            for (int u = 0; u < S; ++u) cur[u] = words[u];

            if (k + 1 < k_end) {
#pragma unroll
                for (int u = 0; u < S; ++u) {
                    const int tile = (k + 1) * S + u;
                    words[u] = loads_w ? __ldg(base + (size_t)tile * HYB_WORDS + lane) : 0u;
                }
                if (x_valid) xv = x_src[4 * (k + 1)];
                if (sc_valid) scv = __ldg(sc_src + (k + 1));
            }
            __syncthreads();

            unsigned a0[4], a1[4];
            hyb_decode_tile_imma(cur[0], reg_lut, w0_idx, w1_idx, w2_idx, shift, a0[0], a0[1]);
            hyb_decode_tile_imma(cur[1], reg_lut, w0_idx, w1_idx, w2_idx, shift, a0[2], a0[3]);
            hyb_decode_tile_imma(cur[2], reg_lut, w0_idx, w1_idx, w2_idx, shift, a1[0], a1[1]);
            hyb_decode_tile_imma(cur[3], reg_lut, w0_idx, w1_idx, w2_idx, shift, a1[2], a1[3]);

#pragma unroll
            for (int n = 0; n < N_TILES; n += 2) {
                unsigned bf[4];
                int d0[4], d1[4];
                hyb_ldmatrix4(bf, &smem.stage.xs[buf][n * 8 + b_tok][b_col]);
                hyb_imma_m16n8k32_zero(d0, a0, bf[0], bf[1]);
                hyb_imma_m16n8k32_zero(d1, a0, bf[2], bf[3]);
                hyb_ldmatrix4(bf, &smem.stage.xs[buf][n * 8 + b_tok][32 + b_col]);
                hyb_imma_m16n8k32(d0, a1, bf[0], bf[1]);
                hyb_imma_m16n8k32(d1, a1, bf[2], bf[3]);

                const float sc00 = smem.stage.x_scale[buf][n * 8 + 2 * tid];
                const float sc01 = smem.stage.x_scale[buf][n * 8 + 2 * tid + 1];
                const float sc10 = smem.stage.x_scale[buf][(n + 1) * 8 + 2 * tid];
                const float sc11 = smem.stage.x_scale[buf][(n + 1) * 8 + 2 * tid + 1];
                c[n][0] = fmaf((float)d0[0], sc00, c[n][0]);
                c[n][1] = fmaf((float)d0[1], sc01, c[n][1]);
                c[n][2] = fmaf((float)d0[2], sc00, c[n][2]);
                c[n][3] = fmaf((float)d0[3], sc01, c[n][3]);
                c[n + 1][0] = fmaf((float)d1[0], sc10, c[n + 1][0]);
                c[n + 1][1] = fmaf((float)d1[1], sc11, c[n + 1][1]);
                c[n + 1][2] = fmaf((float)d1[2], sc10, c[n + 1][2]);
                c[n + 1][3] = fmaf((float)d1[3], sc11, c[n + 1][3]);
            }
        }
    }

    // Resolve output matrix pointers & scales from constant parameter bank AFTER K-loop
    // so zero GPRs are occupied by epilogue pointers during the inner IMMA loop.
    int rb_out = blockIdx.x;
    const float* row_signs = r0;
    float* y = y0;
    float scale = s0;
    int rows = rows0;
    int row_offset = 0;
    if (rb_out >= rb0) {
        rb_out -= rb0;
        row_signs = r1;
        y = y1;
        scale = s1;
        rows = rows1;
        row_offset = rows0;
        if (rb_out >= rb1) {
            rb_out -= rb1;
            row_signs = r2;
            y = y2;
            scale = s2;
            rows = rows2;
            row_offset = rows0 + rows1;
        }
    }
    const int total_rows = rows0 + rows1 + rows2;
    float* dst_base = SplitK ? (partials + (size_t)blockIdx.z * tokens * total_rows) : y;
    const int dst_stride = SplitK ? total_rows : rows;
    const int dst_row_off = SplitK ? row_offset : 0;

    const float eff_scale =
#if !HYB_SKIP_IN_RHT
        scale * 16.0f;
#else
        scale;
#endif
#if HYB_SKIP_OUT_RHT
    const int row0 = (rb_out * HYB_FUSED_WARPS + warp) * HYB_TILE + group_id;
    const int row1 = row0 + 8;
#pragma unroll
    for (int n = 0; n < N_TILES; ++n) {
        const int t0_tok = token0 + n * 8 + 2 * tid;
        if (t0_tok < tokens) {
            dst_base[(size_t)t0_tok * dst_stride + dst_row_off + row0] = c[n][0] * eff_scale;
            dst_base[(size_t)t0_tok * dst_stride + dst_row_off + row1] = c[n][2] * eff_scale;
        }
        if (t0_tok + 1 < tokens) {
            dst_base[(size_t)(t0_tok + 1) * dst_stride + dst_row_off + row0] = c[n][1] * eff_scale;
            dst_base[(size_t)(t0_tok + 1) * dst_stride + dst_row_off + row1] = c[n][3] * eff_scale;
        }
    }
#else
    for (int n = 0; n < N_TILES; n += 2) {
        __syncthreads();
        const int t0_tok = 2 * tid;
        smem.out[t0_tok][warp * HYB_TILE + group_id] = c[n][0];
        smem.out[t0_tok][warp * HYB_TILE + group_id + 8] = c[n][2];
        smem.out[t0_tok + 1][warp * HYB_TILE + group_id] = c[n][1];
        smem.out[t0_tok + 1][warp * HYB_TILE + group_id + 8] = c[n][3];
        smem.out[8 + t0_tok][warp * HYB_TILE + group_id] = c[n + 1][0];
        smem.out[8 + t0_tok][warp * HYB_TILE + group_id + 8] = c[n + 1][2];
        smem.out[8 + t0_tok + 1][warp * HYB_TILE + group_id] = c[n + 1][1];
        smem.out[8 + t0_tok + 1][warp * HYB_TILE + group_id + 8] = c[n + 1][3];
        __syncthreads();

        const int tok = token0 + n * 8 + warp;
        if (tok < tokens) {
            float v[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = smem.out[warp][lane + 32 * e];
            }
            hyb_fwht256_warp(v);
            float* yt = dst_base + (size_t)tok * dst_stride + dst_row_off;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = rb_out * HYB_CHUNK + lane + 32 * e;
                yt[row] = v[e] * __ldg(row_signs + row) * eff_scale;
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(512, 1)
hyb_matmul_imma32_multi(
    const unsigned* __restrict__ t0, const unsigned* __restrict__ t1, const unsigned* __restrict__ t2,
    const unsigned* __restrict__ l0, const unsigned* __restrict__ l1, const unsigned* __restrict__ l2,
    const float* __restrict__ r0, const float* __restrict__ r1, const float* __restrict__ r2,
    float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,
    float s0, float s1, float s2, int rows0, int rows1, int rows2, int rb0, int rb1,
    const signed char* __restrict__ xr_i8, const float* __restrict__ xr_scales,
    int cols, int tokens) {
    hyb_matmul_imma_multi_body<32, false>(t0, t1, t2, l0, l1, l2, r0, r1, r2, y0, y1, y2, s0, s1, s2,
                                          rows0, rows1, rows2, rb0, rb1, xr_i8, xr_scales, cols, tokens);
}

extern "C" __global__ void __launch_bounds__(512, 1)
hyb_matmul_imma32_splitk_multi(
    const unsigned* __restrict__ t0, const unsigned* __restrict__ t1, const unsigned* __restrict__ t2,
    const unsigned* __restrict__ l0, const unsigned* __restrict__ l1, const unsigned* __restrict__ l2,
    const float* __restrict__ r0, const float* __restrict__ r1, const float* __restrict__ r2,
    float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,
    float s0, float s1, float s2, int rows0, int rows1, int rows2, int rb0, int rb1,
    const signed char* __restrict__ xr_i8, const float* __restrict__ xr_scales,
    int cols, int tokens, float* __restrict__ partials) {
    hyb_matmul_imma_multi_body<32, true>(t0, t1, t2, l0, l1, l2, r0, r1, r2, y0, y1, y2, s0, s1, s2,
                                         rows0, rows1, rows2, rb0, rb1, xr_i8, xr_scales, cols, tokens,
                                         partials);
}

extern "C" __global__ void __launch_bounds__(512, 1)
hyb_matmul_imma64_multi(
    const unsigned* __restrict__ t0, const unsigned* __restrict__ t1, const unsigned* __restrict__ t2,
    const unsigned* __restrict__ l0, const unsigned* __restrict__ l1, const unsigned* __restrict__ l2,
    const float* __restrict__ r0, const float* __restrict__ r1, const float* __restrict__ r2,
    float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,
    float s0, float s1, float s2, int rows0, int rows1, int rows2, int rb0, int rb1,
    const signed char* __restrict__ xr_i8, const float* __restrict__ xr_scales,
    int cols, int tokens) {
    hyb_matmul_imma_multi_body<64>(t0, t1, t2, l0, l1, l2, r0, r1, r2, y0, y1, y2, s0, s1, s2,
                                   rows0, rows1, rows2, rb0, rb1, xr_i8, xr_scales, cols, tokens);
}

extern "C" __global__ void __launch_bounds__(512, 1)
hyb_matmul_imma128_multi(
    const unsigned* __restrict__ t0, const unsigned* __restrict__ t1, const unsigned* __restrict__ t2,
    const unsigned* __restrict__ l0, const unsigned* __restrict__ l1, const unsigned* __restrict__ l2,
    const float* __restrict__ r0, const float* __restrict__ r1, const float* __restrict__ r2,
    float* __restrict__ y0, float* __restrict__ y1, float* __restrict__ y2,
    float s0, float s1, float s2, int rows0, int rows1, int rows2, int rb0, int rb1,
    const signed char* __restrict__ xr_i8, const float* __restrict__ xr_scales,
    int cols, int tokens) {
    hyb_matmul_imma_multi_body<128>(t0, t1, t2, l0, l1, l2, r0, r1, r2, y0, y1, y2, s0, s1, s2,
                                    rows0, rows1, rows2, rb0, rb1, xr_i8, xr_scales, cols, tokens);
}

template <int TILE_N, bool AssignmentMajor>
__device__ __forceinline__ void hyb_moe_matmul_imma_block(
    const unsigned* __restrict__ tiles, const unsigned* __restrict__ lut_i8_global,
    const float* __restrict__ scales_i8, const float* __restrict__ row_signs,
    const signed char* __restrict__ xr_i8, const float* __restrict__ xr_scales,
    const int* __restrict__ groups, float* __restrict__ y,
    int rows, int cols, int used, int row_block, int slot) {
    const int* desc = groups + slot * (TILE_N + 1);
    const int expert = __ldg(desc);
    if (expert < 0) return;

    constexpr int S = 4;
    constexpr int STRIDE = 80;
    constexpr int N_TILES = TILE_N / 8;

    __shared__ int dest[TILE_N];
    __shared__ union {
        struct {
            __align__(16) signed char xs[2][TILE_N][STRIDE];
            float x_scale[2][TILE_N + 4];
        } stage;
#if !HYB_SKIP_OUT_RHT
        float out[16][HYB_CHUNK];
#endif
    } smem;

    if (threadIdx.x < TILE_N) {
        dest[threadIdx.x] = __ldg(desc + 1 + threadIdx.x);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const unsigned reg_lut = __ldg(lut_i8_global + lane);
    const float scale = __ldg(scales_i8 + expert);

    const int col_tiles = cols / HYB_TILE;
    const int steps = col_tiles / S;
    const int num_sc_cols = cols >> 6;
    const size_t expert_stride = (size_t)(rows / HYB_TILE) * col_tiles * HYB_WORDS;
    const int group = row_block * HYB_FUSED_WARPS + warp;
    const unsigned* base =
        tiles + (size_t)expert * expert_stride + (size_t)group * col_tiles * HYB_WORDS;

    const int p_base = (group_id << 4) | ((tid & 1) << 3) | (tid & 2);
    const int bit = p_base * HYB_B;
    const int w0_idx = (bit / 32) % HYB_WORDS;
    const int w1_idx = (w0_idx + 1) % HYB_WORDS;
    const int w2_idx = (w0_idx + 2) % HYB_WORDS;
    const int shift = bit & 31;

    const int lm_m = lane >> 3, lm_r = lane & 7;
    const int b_tok = (lm_m >> 1) * 8 + lm_r;
    const int b_col = (lm_m & 1) * 16;

    const int x_j = threadIdx.x;
    const bool x_active = x_j < (TILE_N * 4);
    const int x_slot = x_j >> 2;
    const int x_part = x_j & 3;
    const int x_assign = x_active ? dest[x_slot] : -1;
    const int x_src_idx = (x_assign >= 0) ? (AssignmentMajor ? x_assign : (x_assign / used)) : -1;
    const uint4* x_src =
        (x_src_idx >= 0)
            ? (reinterpret_cast<const uint4*>(xr_i8 + (size_t)x_src_idx * cols) + x_part)
            : nullptr;

    const bool sc_active = threadIdx.x < TILE_N;
    const int sc_assign = sc_active ? dest[threadIdx.x] : -1;
    const int sc_src_idx =
        (sc_assign >= 0) ? (AssignmentMajor ? sc_assign : (sc_assign / used)) : -1;
    const float* sc_src =
        (sc_src_idx >= 0) ? (xr_scales + (size_t)sc_src_idx * num_sc_cols) : nullptr;

    float c[N_TILES][4];
#pragma unroll
    for (int n = 0; n < N_TILES; ++n) c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.0f;

    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    const bool loads_w = lane < HYB_WORDS;
    unsigned words[S];
#pragma unroll
    for (int u = 0; u < S; ++u) words[u] = loads_w ? __ldg(base + (size_t)u * HYB_WORDS + lane) : 0u;
    uint4 xv = (x_src != nullptr) ? x_src[0] : zero4;
    float scv = (sc_src != nullptr) ? __ldg(sc_src) : 0.0f;

    for (int k = 0; k < steps; ++k) {
        const int buf = k & 1;
        if (x_active) *reinterpret_cast<uint4*>(&smem.stage.xs[buf][x_slot][x_part * 16]) = xv;
        if (sc_active) smem.stage.x_scale[buf][threadIdx.x] = scv;
        unsigned cur[S];
#pragma unroll
        for (int u = 0; u < S; ++u) cur[u] = words[u];
        if (k + 1 < steps) {
#pragma unroll
            for (int u = 0; u < S; ++u) {
                words[u] = loads_w ? __ldg(base + (size_t)((k + 1) * S + u) * HYB_WORDS + lane) : 0u;
            }
            if (x_src != nullptr) xv = x_src[4 * (k + 1)];
            if (sc_src != nullptr) scv = __ldg(sc_src + (k + 1));
        }
        __syncthreads();

        unsigned a0[4], a1[4];
        hyb_decode_tile_imma(cur[0], reg_lut, w0_idx, w1_idx, w2_idx, shift, a0[0], a0[1]);
        hyb_decode_tile_imma(cur[1], reg_lut, w0_idx, w1_idx, w2_idx, shift, a0[2], a0[3]);
        hyb_decode_tile_imma(cur[2], reg_lut, w0_idx, w1_idx, w2_idx, shift, a1[0], a1[1]);
        hyb_decode_tile_imma(cur[3], reg_lut, w0_idx, w1_idx, w2_idx, shift, a1[2], a1[3]);

#pragma unroll
        for (int n = 0; n < N_TILES; n += 2) {
            unsigned bf[4];
            int d0[4], d1[4];
            hyb_ldmatrix4(bf, &smem.stage.xs[buf][n * 8 + b_tok][b_col]);
            hyb_imma_m16n8k32_zero(d0, a0, bf[0], bf[1]);
            hyb_imma_m16n8k32_zero(d1, a0, bf[2], bf[3]);
            hyb_ldmatrix4(bf, &smem.stage.xs[buf][n * 8 + b_tok][32 + b_col]);
            hyb_imma_m16n8k32(d0, a1, bf[0], bf[1]);
            hyb_imma_m16n8k32(d1, a1, bf[2], bf[3]);

            const float sc00 = smem.stage.x_scale[buf][n * 8 + 2 * tid];
            const float sc01 = smem.stage.x_scale[buf][n * 8 + 2 * tid + 1];
            const float sc10 = smem.stage.x_scale[buf][(n + 1) * 8 + 2 * tid];
            const float sc11 = smem.stage.x_scale[buf][(n + 1) * 8 + 2 * tid + 1];
            c[n][0] = fmaf((float)d0[0], sc00, c[n][0]);
            c[n][1] = fmaf((float)d0[1], sc01, c[n][1]);
            c[n][2] = fmaf((float)d0[2], sc00, c[n][2]);
            c[n][3] = fmaf((float)d0[3], sc01, c[n][3]);
            c[n + 1][0] = fmaf((float)d1[0], sc10, c[n + 1][0]);
            c[n + 1][1] = fmaf((float)d1[1], sc11, c[n + 1][1]);
            c[n + 1][2] = fmaf((float)d1[2], sc10, c[n + 1][2]);
            c[n + 1][3] = fmaf((float)d1[3], sc11, c[n + 1][3]);
        }
    }

    const float eff_scale =
#if !HYB_SKIP_IN_RHT
        scale * 16.0f;
#else
        scale;
#endif
#if HYB_SKIP_OUT_RHT
    const int row0 = group * HYB_TILE + group_id;
    const int row1 = row0 + 8;
#pragma unroll
    for (int n = 0; n < N_TILES; ++n) {
        const int a0_idx = dest[n * 8 + 2 * tid];
        const int a1_idx = dest[n * 8 + 2 * tid + 1];
        if (a0_idx >= 0) {
            y[(size_t)a0_idx * rows + row0] = c[n][0] * eff_scale;
            y[(size_t)a0_idx * rows + row1] = c[n][2] * eff_scale;
        }
        if (a1_idx >= 0) {
            y[(size_t)a1_idx * rows + row0] = c[n][1] * eff_scale;
            y[(size_t)a1_idx * rows + row1] = c[n][3] * eff_scale;
        }
    }
#else
    for (int n = 0; n < N_TILES; n += 2) {
        __syncthreads();
        const int t0 = 2 * tid;
        smem.out[t0][warp * HYB_TILE + group_id] = c[n][0];
        smem.out[t0][warp * HYB_TILE + group_id + 8] = c[n][2];
        smem.out[t0 + 1][warp * HYB_TILE + group_id] = c[n][1];
        smem.out[t0 + 1][warp * HYB_TILE + group_id + 8] = c[n][3];
        smem.out[8 + t0][warp * HYB_TILE + group_id] = c[n + 1][0];
        smem.out[8 + t0][warp * HYB_TILE + group_id + 8] = c[n + 1][2];
        smem.out[8 + t0 + 1][warp * HYB_TILE + group_id] = c[n + 1][1];
        smem.out[8 + t0 + 1][warp * HYB_TILE + group_id + 8] = c[n + 1][3];
        __syncthreads();

        const int assign = dest[n * 8 + warp];
        if (assign >= 0) {
            float v[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = smem.out[warp][lane + 32 * e];
            hyb_fwht256_warp(v);
            float* yt = y + (size_t)assign * rows;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row_block * HYB_CHUNK + lane + 32 * e;
                yt[row] = v[e] * __ldg(row_signs + row) * eff_scale;
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(512, 1)
hyb_moe_imma32_gate_up(
    const unsigned* __restrict__ t0, const unsigned* __restrict__ t1,
    const unsigned* __restrict__ l0, const unsigned* __restrict__ l1,
    const float* __restrict__ sc0, const float* __restrict__ sc1,
    const float* __restrict__ r0, const float* __restrict__ r1,
    float* __restrict__ y0, float* __restrict__ y1,
    int rows0, int rows1, int rb0,
    const signed char* __restrict__ xr_i8, const float* __restrict__ xr_scales,
    const int* __restrict__ groups, int cols, int used) {
    if (blockIdx.x < rb0) {
        hyb_moe_matmul_imma_block<32, false>(t0, l0, sc0, r0, xr_i8, xr_scales, groups, y0, rows0,
                                             cols, used, blockIdx.x, blockIdx.y);
    } else {
        hyb_moe_matmul_imma_block<32, false>(t1, l1, sc1, r1, xr_i8, xr_scales, groups, y1, rows1,
                                             cols, used, blockIdx.x - rb0, blockIdx.y);
    }
}

extern "C" __global__ void __launch_bounds__(512, 1)
hyb_moe_imma32_down(
    const unsigned* __restrict__ t0, const unsigned* __restrict__ l0,
    const float* __restrict__ sc0, const float* __restrict__ r0,
    float* __restrict__ y0, int rows0,
    const signed char* __restrict__ xr_i8, const float* __restrict__ xr_scales,
    const int* __restrict__ groups, int cols, int used) {
    hyb_moe_matmul_imma_block<32, true>(t0, l0, sc0, r0, xr_i8, xr_scales, groups, y0, rows0, cols,
                                        used, blockIdx.x, blockIdx.y);
}

#endif // __CUDA_ARCH__ >= 800
#endif // !HYB_ONLY_SMALL_K

