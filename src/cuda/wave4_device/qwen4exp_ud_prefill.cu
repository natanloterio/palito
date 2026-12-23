// Grouped MoE prefill kernels for the 1-2 bit i-quant expert kinds of UD-IQ1_S
// (IQ2_XXS = 16, IQ2_XS = 17, IQ1_S = 19, IQ1_M = 29), resident (dense) or behind
// per-expert pointer tables (offloaded). Appended to `W4_PREFILL_FAST_CU` after the
// ggml IQ codebooks, so `iq1s_grid`, `iq2xxs_grid`, `iq2xs_grid`, `ksigns_iq2xs`,
// `u8`, `u64` and `q4e_warp_sum_xor` are in scope.
//
// Bit-exactness contract: every (selection, row) output reproduces the per-row
// reduction of `iq_row_part` / `w4_iq_gate_up_rows_impl` (src/cuda/wave4.cu) at
// `warps == 1`, which is what `matvec_warps_per_row` returns for these kinds on the
// qwen4exp expert shapes for every selection count >= k_used (the host checks this):
// one warp per row, lane = (ib = lane >> 2, l = lane & 3) owns elements
// `ib * 32 + l * 8 .. +8` of every 256-element super-block, the lane accumulates
// `acc += d * dot` over super-blocks in order, `dot` sums j = 0..7 in order, then a
// `__shfl_xor` butterfly 16, 8, 4, 2, 1. Weights are decoded once per (row, super-block)
// and reused across up to 8 routed tokens of the same expert.
// Grid: (ceil(rows / (8 * ROWS)), n_expert, 1), Block: (256, 1, 1); each warp owns ROWS rows.

// Mirrors `half_value_bits` (kernels.cu) under `CUDA_NATIVE_HALF`, including the
// reserved-exponent fallback, so scales decode to the same bits.
__device__ __forceinline__ float q4e_ud_half_bits(unsigned int h) {
    if ((h & 0x7c00) != 0x7c00) {
        unsigned short packed = (unsigned short)h;
        float value;
        asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(packed));
        return value;
    }
    unsigned int sign = (h & 0x8000) << 16;
    unsigned int exponent = (h >> 10) & 31;
    unsigned int fraction = h & 1023;
    if (exponent == 0) {
        float value = (float)fraction * (1.0f / 16777216.0f);
        return (sign != 0) ? -value : value;
    }
    return __uint_as_float(sign | ((exponent + 112) << 23) | (fraction << 13));
}

__device__ __forceinline__ unsigned int q4e_ud_u16(const u8 *p) {
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8);
}

template <int KIND>
struct Q4eUdKind {
    static constexpr int bytes = KIND == 16 ? 66 : KIND == 17 ? 74 : KIND == 19 ? 50 : 56;
};

// One lane's 8-element group of super-block `p`: scale `d`, packed grid bytes
// `lo`/`hi` and `aux` (sign mask for IQ2_*, f32 bits of `delta` for IQ1_*).
template <int KIND>
__device__ __forceinline__ void q4e_ud_decode(const u8 *p, int ib, int l, float &d,
                                              unsigned int &lo, unsigned int &hi,
                                              unsigned int &aux) {
    if (KIND == 19) {
        unsigned int qh = q4e_ud_u16(p + 34 + 2 * ib);
        d = q4e_ud_half_bits(q4e_ud_u16(p)) * (float)(2 * ((qh >> 12) & 7) + 1);
        float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        unsigned int idx = (unsigned int)p[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8);
        unsigned long long g = iq1s_grid[idx];
        lo = (unsigned int)g;
        hi = (unsigned int)(g >> 32);
        aux = __float_as_uint(delta);
    } else if (KIND == 29) {
        unsigned int s0 = q4e_ud_u16(p + 48), s1 = q4e_ud_u16(p + 50);
        unsigned int s2 = q4e_ud_u16(p + 52), s3 = q4e_ud_u16(p + 54);
        unsigned int dbits = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u)
            | (s3 & 0xf000u);
        unsigned int sc = q4e_ud_u16(p + 48 + 2 * (ib >> 1));
        int shift = 6 * (ib & 1) + 3 * (l >> 1);
        d = q4e_ud_half_bits(dbits) * (float)(2 * ((sc >> shift) & 7) + 1);
        unsigned int qh = p[32 + 2 * ib + (l >> 1)];
        unsigned int hbits = (l & 1) ? ((qh << 4) & 0x700u) : ((qh << 8) & 0x700u);
        unsigned int idx = (unsigned int)p[4 * ib + l] | hbits;
        float delta = (qh & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
        unsigned long long g = iq1s_grid[idx];
        lo = (unsigned int)g;
        hi = (unsigned int)(g >> 32);
        aux = __float_as_uint(delta);
    } else if (KIND == 16) {
        const u8 *q = p + 2 + 8 * ib;
        unsigned int aux1 = (unsigned int)q[4] | ((unsigned int)q[5] << 8)
            | ((unsigned int)q[6] << 16) | ((unsigned int)q[7] << 24);
        d = q4e_ud_half_bits(q4e_ud_u16(p)) * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        unsigned long long g = iq2xxs_grid[q[l]];
        lo = (unsigned int)g;
        hi = (unsigned int)(g >> 32);
        aux = ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
    } else {
        unsigned int sc = p[66 + ib];
        d = q4e_ud_half_bits(q4e_ud_u16(p)) * (0.5f + (float)((sc >> (4 * (l >> 1))) & 15)) * 0.25f;
        unsigned int q = q4e_ud_u16(p + 2 + 2 * (4 * ib + l));
        unsigned long long g = iq2xs_grid[q & 511];
        lo = (unsigned int)g;
        hi = (unsigned int)(g >> 32);
        aux = ksigns_iq2xs[q >> 9];
    }
}

// `dot` over one lane's 8 elements, in `iq_row_part` order (j = 0..7).
template <int KIND>
__device__ __forceinline__ float q4e_ud_dot(unsigned int lo, unsigned int hi, unsigned int aux,
                                            const float *xv) {
    float dot = 0.0f;
    if (KIND == 19 || KIND == 29) {
        float delta = __uint_as_float(aux);
        // (float)(signed char)b computed without I2F (a quarter-rate pipe that bounds this
        // loop): byte b ^ 0x80 goes into the mantissa of 2^23 (`0x4b0000XX` == 8388608 + XX)
        // and 8388608 + 128 is subtracted, which yields the same integer exactly.
        const unsigned int slo = lo ^ 0x80808080u, shi = hi ^ 0x80808080u;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float g = __uint_as_float(__byte_perm(j < 4 ? slo : shi, 0x4b000000u, 0x7650u | (unsigned int)(j & 3)))
                - 8388736.0f;
            dot += (g + delta) * xv[j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            unsigned int g = ((j < 4 ? lo : hi) >> (8 * (j & 3))) & 255u;
            float v = (float)g * xv[j];
            dot += (aux & (1u << j)) ? -v : v;
        }
    }
    return dot;
}

__device__ __forceinline__ void q4e_ud_load_x(const float *xs, float *xv) {
    float4 xa = __ldg((const float4 *)xs), xb = __ldg((const float4 *)(xs + 4));
    xv[0] = xa.x; xv[1] = xa.y; xv[2] = xa.z; xv[3] = xa.w;
    xv[4] = xb.x; xv[5] = xb.y; xv[6] = xb.z; xv[7] = xb.w;
}

// Fused gate+up+SwiGLU for rows `row0 .. row0 + R - 1` of one expert (one warp; the R rows
// are independent work that hides the decode/load latency): `y[sel * rows + row]` for every
// routed selection `sel = exp_sel[start..end]` (token = sel / k_used).
template <int KIND, int R>
__device__ __forceinline__ void q4e_ud_gate_up_rows(const u8 *gate_e, const u8 *up_e,
                                                    const float *__restrict__ x,
                                                    float *__restrict__ y, int width, int rows,
                                                    int row0, int start, int end,
                                                    const int *__restrict__ exp_sel,
                                                    int k_used) {
    constexpr int bs = Q4eUdKind<KIND>::bytes;
    const int lane = threadIdx.x & 31;
    const int ib = lane >> 2, l = lane & 3;
    const int nsb = width >> 8;
    const u64 row_bytes = (u64)nsb * bs;
    for (int t0 = start; t0 < end; t0 += 8) {
        const int m = min(8, end - t0);
        float acc_g[R][8], acc_u[R][8];
        const float *xin[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                acc_g[r][k] = 0.0f;
                acc_u[r][k] = 0.0f;
            }
            int sel = exp_sel[t0 + (k < m ? k : 0)];
            xin[k] = x + (u64)(sel / k_used) * width + ib * 32 + l * 8;
        }
        for (int sb = 0; sb < nsb; ++sb) {
            float dg[R], du[R];
            unsigned int lo_g[R], hi_g[R], ax_g[R], lo_u[R], hi_u[R], ax_u[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = min(row0 + r, rows - 1);
                q4e_ud_decode<KIND>(gate_e + row * row_bytes + (u64)sb * bs, ib, l, dg[r],
                                    lo_g[r], hi_g[r], ax_g[r]);
                q4e_ud_decode<KIND>(up_e + row * row_bytes + (u64)sb * bs, ib, l, du[r],
                                    lo_u[r], hi_u[r], ax_u[r]);
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < m) {
                    float xv[8];
                    q4e_ud_load_x(xin[k] + ((u64)sb << 8), xv);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        acc_g[r][k] += dg[r] * q4e_ud_dot<KIND>(lo_g[r], hi_g[r], ax_g[r], xv);
                        acc_u[r][k] += du[r] * q4e_ud_dot<KIND>(lo_u[r], hi_u[r], ax_u[r], xv);
                    }
                }
            }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < m) {
                const u64 sel = (u64)exp_sel[t0 + k];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float g = q4e_warp_sum_xor(acc_g[r][k]);
                    float u = q4e_warp_sum_xor(acc_u[r][k]);
                    if (lane == 0 && row0 + r < rows)
                        y[sel * rows + row0 + r] = g / (1.0f + expf(-g)) * u;
                }
            }
        }
    }
}

// Down projection for rows `row0 .. row0 + R - 1` of one expert: input `x[sel * width]`
// (the SwiGLU outputs), output `y[sel * rows + row]`, like `w4_matvec_fast(moe = 1,
// batched = 1)`.
template <int KIND, int R>
__device__ __forceinline__ void q4e_ud_down_rows(const u8 *down_e, const float *__restrict__ x,
                                                 float *__restrict__ y, int width, int rows,
                                                 int row0, int start, int end,
                                                 const int *__restrict__ exp_sel) {
    constexpr int bs = Q4eUdKind<KIND>::bytes;
    const int lane = threadIdx.x & 31;
    const int ib = lane >> 2, l = lane & 3;
    const int nsb = width >> 8;
    const u64 row_bytes = (u64)nsb * bs;
    for (int t0 = start; t0 < end; t0 += 8) {
        const int m = min(8, end - t0);
        float acc[R][8];
        const float *xin[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r][k] = 0.0f;
            int sel = exp_sel[t0 + (k < m ? k : 0)];
            xin[k] = x + (u64)sel * width + ib * 32 + l * 8;
        }
        for (int sb = 0; sb < nsb; ++sb) {
            float d[R];
            unsigned int lo[R], hi[R], aux[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int row = min(row0 + r, rows - 1);
                q4e_ud_decode<KIND>(down_e + row * row_bytes + (u64)sb * bs, ib, l, d[r], lo[r],
                                    hi[r], aux[r]);
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < m) {
                    float xv[8];
                    q4e_ud_load_x(xin[k] + ((u64)sb << 8), xv);
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        acc[r][k] += d[r] * q4e_ud_dot<KIND>(lo[r], hi[r], aux[r], xv);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < m) {
                const u64 sel = (u64)exp_sel[t0 + k];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float s = q4e_warp_sum_xor(acc[r][k]);
                    if (lane == 0 && row0 + r < rows) y[sel * rows + row0 + r] = s;
                }
            }
        }
    }
}

// Rows per warp (CTA = 8 warps): grid.x = ceil(rows / (8 * ROWS)).
#ifndef Q4E_UD_GU_ROWS
#define Q4E_UD_GU_ROWS 2
#endif
#ifndef Q4E_UD_DN_ROWS
#define Q4E_UD_DN_ROWS 4
#endif

#define Q4E_UD_DISPATCH(kind, CALL) \
    switch (kind) {                 \
        case 16: CALL(16); break;   \
        case 17: CALL(17); break;   \
        case 19: CALL(19); break;   \
        case 29: CALL(29); break;   \
        default: break;             \
    }

__device__ __forceinline__ void q4e_ud_gate_up_impl(
    const u8 *gate_dense, const u8 *up_dense, const u8 *const *gate_ptrs,
    const u8 *const *up_ptrs, int kind, const float *x, float *y, int width, int rows,
    const int *exp_off, const int *exp_sel, int k_used) {
    const int expert = blockIdx.y;
    const int start = exp_off[expert];
    const int end = exp_off[expert + 1];
    if (start >= end) return;
    const int row0 = ((int)blockIdx.x * 8 + (threadIdx.x >> 5)) * Q4E_UD_GU_ROWS;
    if (row0 >= rows) return;
    const int bs = kind == 16 ? 66 : kind == 17 ? 74 : kind == 19 ? 50 : 56;
    const u64 expert_bytes = (u64)rows * (width >> 8) * bs;
    const u8 *g = gate_ptrs ? gate_ptrs[expert] : gate_dense + (u64)expert * expert_bytes;
    const u8 *u = up_ptrs ? up_ptrs[expert] : up_dense + (u64)expert * expert_bytes;
#define Q4E_UD_GU(K) \
    q4e_ud_gate_up_rows<K, Q4E_UD_GU_ROWS>(g, u, x, y, width, rows, row0, start, end, exp_sel, k_used)
    Q4E_UD_DISPATCH(kind, Q4E_UD_GU)
#undef Q4E_UD_GU
}

__device__ __forceinline__ void q4e_ud_down_impl(
    const u8 *down_dense, const u8 *const *down_ptrs, int kind, const float *x, float *y,
    int width, int rows, const int *exp_off, const int *exp_sel) {
    const int expert = blockIdx.y;
    const int start = exp_off[expert];
    const int end = exp_off[expert + 1];
    if (start >= end) return;
    const int row0 = ((int)blockIdx.x * 8 + (threadIdx.x >> 5)) * Q4E_UD_DN_ROWS;
    if (row0 >= rows) return;
    const int bs = kind == 16 ? 66 : kind == 17 ? 74 : kind == 19 ? 50 : 56;
    const u64 expert_bytes = (u64)rows * (width >> 8) * bs;
    const u8 *dn = down_ptrs ? down_ptrs[expert] : down_dense + (u64)expert * expert_bytes;
#define Q4E_UD_DN(K) \
    q4e_ud_down_rows<K, Q4E_UD_DN_ROWS>(dn, x, y, width, rows, row0, start, end, exp_sel)
    Q4E_UD_DISPATCH(kind, Q4E_UD_DN)
#undef Q4E_UD_DN
}

// Resident experts: `gate`/`up`/`down` are the whole `[n_expert][rows][width]` tensors.
extern "C" __global__ void __launch_bounds__(256) q4e_grouped_ud_gate_up(
    const u8 *__restrict__ gate, const u8 *__restrict__ up, int kind,
    const float *__restrict__ x, float *__restrict__ y, int width, int rows,
    const int *__restrict__ exp_off, const int *__restrict__ exp_sel, int k_used) {
    q4e_ud_gate_up_impl(gate, up, nullptr, nullptr, kind, x, y, width, rows, exp_off, exp_sel,
                        k_used);
}

extern "C" __global__ void __launch_bounds__(256) q4e_grouped_ud_down(
    const u8 *__restrict__ down, int kind, const float *__restrict__ x, float *__restrict__ y,
    int width, int rows, const int *__restrict__ exp_off, const int *__restrict__ exp_sel) {
    q4e_ud_down_impl(down, nullptr, kind, x, y, width, rows, exp_off, exp_sel);
}

// Offloaded experts: per-expert base pointers (VRAM cache slot or mapped host memory).
extern "C" __global__ void __launch_bounds__(256) q4e_grouped_ud_gate_up_ptrs(
    const u8 *const *__restrict__ gate_ptrs, const u8 *const *__restrict__ up_ptrs, int kind,
    const float *__restrict__ x, float *__restrict__ y, int width, int rows,
    const int *__restrict__ exp_off, const int *__restrict__ exp_sel, int k_used) {
    q4e_ud_gate_up_impl(nullptr, nullptr, gate_ptrs, up_ptrs, kind, x, y, width, rows, exp_off,
                        exp_sel, k_used);
}

extern "C" __global__ void __launch_bounds__(256) q4e_grouped_ud_down_ptrs(
    const u8 *const *__restrict__ down_ptrs, int kind, const float *__restrict__ x,
    float *__restrict__ y, int width, int rows, const int *__restrict__ exp_off,
    const int *__restrict__ exp_sel) {
    q4e_ud_down_impl(nullptr, down_ptrs, kind, x, y, width, rows, exp_off, exp_sel);
}

// ============================================================================
// Bit-exact Q4_K (12) / Q5_K (13) prefill matmul, `width % 256 == 0`.
// ============================================================================
// Matches `prefill_matmul_8` (src/cuda/prefill.cu `prompt_tile_workspace<Kind, false, 8>`)
// thread-for-thread: thread `tid` owns element `tid` of every 256-element super-block
// (sub-block `g = tid / 32`, position `tid % 32`), decodes it exactly like `weight()`
// (`d * scale * q - dmin * min`), accumulates `w * x` over super-blocks in order, then
// reduces `128 -> 64 -> 32 -> shfl_down 16..1`. The reference decodes every weight element
// through the generic `weight()` switch once per 8-token tile; here each decoded weight
// serves 16 tokens and each `x` float 4 rows, and the block metadata comes in 4-byte loads.
// Per (row, token) the arithmetic is the reference's, so the token tile size is free.
// Grid: (ceil(rows / 4), ceil(tokens / 16), 1), Block: (256, 1, 1).
#define Q4E_QK_ROWS 4
#define Q4E_QK_TOKENS 16

template <int KIND>
__device__ __forceinline__ float q4e_qk_decode(const u8 *__restrict__ p, int g, int lane) {
    constexpr int low_offset = KIND == 13 ? 48 : 16;
    unsigned int dd = __ldg((const unsigned int *)p);
    const unsigned int *sw = (const unsigned int *)(p + 4);
    unsigned int s0 = __ldg(sw), s1 = __ldg(sw + 1), s2 = __ldg(sw + 2);
    int sh = 8 * (g & 3);
    unsigned int lo = (s0 >> sh) & 255u, mid = (s1 >> sh) & 255u, hi = (s2 >> sh) & 255u;
    // `weight()`: g < 4 -> scale = s[g] & 63, min = s[g + 4] & 63; g >= 4 ->
    // scale = (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4), min = (s[g + 4] >> 4) | ((s[g] >> 6) << 4).
    int scale = g < 4 ? (int)(lo & 63u) : (int)((hi & 15u) | ((lo >> 6) << 4));
    int minimum = g < 4 ? (int)(mid & 63u) : (int)((hi >> 4) | ((mid >> 6) << 4));
    int q = (__ldg(p + low_offset + (g >> 1) * 32 + lane) >> (4 * (g & 1))) & 15;
    if (KIND == 13) q |= ((__ldg(p + 16 + lane) >> g) & 1) << 4;
    // Small non-negative ints: exact via the 2^23 mantissa trick (no I2F).
    return q4e_ud_half_bits(dd & 0xffffu) * q4e_small_uint_float((unsigned int)scale)
            * q4e_small_uint_float((unsigned int)q)
        - q4e_ud_half_bits(dd >> 16) * q4e_small_uint_float((unsigned int)minimum);
}

template <int KIND>
__device__ __forceinline__ void q4e_qk_c16_impl(const u8 *__restrict__ w,
                                                const float *__restrict__ x,
                                                float *__restrict__ y, int width, int rows,
                                                int tokens) {
    constexpr int R = Q4E_QK_ROWS, T = Q4E_QK_TOKENS;
    constexpr int size = KIND == 13 ? 176 : 144;
    __shared__ float partial[R][T][128];
    const int tid = (int)threadIdx.x;
    const int g = tid >> 5;
    const int lane = tid & 31;
    const int r0 = (int)blockIdx.x * R;
    const int first = (int)blockIdx.y * T;
    if (r0 >= rows) return;
    const int n_rows = min(R, rows - r0);
    const int n_tile = min(T, tokens - first);
    const int nsb = width >> 8;
    const float *xb = x + (u64)first * width + tid;
    float a[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) a[r][t] = 0.0f;
    }
    for (int sb = 0; sb < nsb; ++sb) {
        float wt[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            wt[r] = r < n_rows
                ? q4e_qk_decode<KIND>(w + ((u64)(r0 + r) * (u64)nsb + sb) * size, g, lane)
                : 0.0f;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < n_tile) {
                float xv = __ldg(xb + t * width + (sb << 8));
#pragma unroll
                for (int r = 0; r < R; ++r) a[r][t] += wt[r] * xv;
            }
        }
    }
    // Same tree as `prompt_tile_workspace`: 256 -> 128 -> 64 in shared memory, then
    // `partial[lane] + partial[lane + 32]` and a `__shfl_down` butterfly.
    if (tid >= 128) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) partial[r][t][tid - 128] = a[r][t];
        }
    }
    __syncthreads();
    if (tid < 128) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) a[r][t] += partial[r][t][tid];
        }
    }
    __syncthreads();
    if (tid >= 64 && tid < 128) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) partial[r][t][tid - 64] = a[r][t];
        }
    }
    __syncthreads();
    if (tid < 64) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) a[r][t] += partial[r][t][tid];
        }
    }
    __syncthreads();
    if (tid >= 32 && tid < 64) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) partial[r][t][tid - 32] = a[r][t];
        }
    }
    __syncthreads();
    if (tid < 32) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float s = q4e_warp_sum_down(a[r][t] + partial[r][t][tid]);
                if (tid == 0 && r < n_rows && t < n_tile) y[(u64)(first + t) * rows + r0 + r] = s;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) q4e_q4k_c16(
    const u8 *__restrict__ w, const float *__restrict__ x, float *__restrict__ y, int width,
    int rows, int tokens) {
    q4e_qk_c16_impl<12>(w, x, y, width, rows, tokens);
}

extern "C" __global__ void __launch_bounds__(256) q4e_q5k_c16(
    const u8 *__restrict__ w, const float *__restrict__ x, float *__restrict__ y, int width,
    int rows, int tokens) {
    q4e_qk_c16_impl<13>(w, x, y, width, rows, tokens);
}
