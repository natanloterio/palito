// Grouped MoE prompt kernels on int8 tensor cores: every token routed to an expert is
// multiplied while the expert's weights are unpacked once per 32 tokens.
// Appended after qwen4exp_ud_prefill.cu, whose codebooks and `q4e_ud_decode` it uses.
//
// Weights of every supported kind are small integers times one scale per 16 or 32 values, so
// they reach the tensor cores exactly: Q8_0 (8), Q4_K (12), IQ2_XXS (16), IQ2_XS (17),
// IQ1_S (19), IQ3_S (21), IQ4_XS (23) and IQ1_M (29). Activations are the two s8 planes of
// `quantize32_residual_pair_q8w` (mmq.cu): x ~ d * (K * q1 + q2), d and K per 32 values.
//
// Block: 256 threads = 8 warps of 16 weight rows. Gate+up blocks hold 64 rows of each
// (warps 0-3 gate, 4-7 up) and write `silu(gate) * up`; down blocks hold 128 rows.
// Grid: (ceil(rows / 64 or 128), n_expert, 1). Requires width % 256 == 0.
#define Q4E_I8_ROWS 128
#define Q4E_I8_TOKENS 32
#define Q4E_I8_STEP 128
// 32 words per row plus padding, so that neighbouring rows fall on different banks.
#define Q4E_I8_STRIDE 36

struct __align__(16) Q4eI8Shared {
    unsigned int w[Q4E_I8_ROWS][Q4E_I8_STRIDE];
    unsigned int x[2][Q4E_I8_TOKENS][Q4E_I8_STRIDE];
    float scale[Q4E_I8_ROWS][8];
    float minimum[Q4E_I8_ROWS][4];
    float x_scale[Q4E_I8_TOKENS][4], x_sum[Q4E_I8_TOKENS][4];
    int x_factor[Q4E_I8_TOKENS][4];
    int source[Q4E_I8_TOKENS], target[Q4E_I8_TOKENS];
};

template <int KIND>
struct Q4eI8Kind {
    // Bytes per 256 weights.
    static constexpr int bytes = KIND == 8 ? 272 : KIND == 12 ? 144 : KIND == 16 ? 66
        : KIND == 17 ? 74 : KIND == 19 ? 50 : KIND == 21 ? 110 : KIND == 23 ? 136 : 56;
    // One scale per 16 values instead of per 32.
    static constexpr bool half_scales = KIND == 17 || KIND == 29;
};

// Negates the bytes of `v` whose bit in `mask` (bit j: byte j) is set. No byte of `v` is 0.
__device__ __forceinline__ unsigned int q4e_i8_signs(unsigned int v, unsigned int mask) {
    unsigned int ones = ((mask & 15u) * 0x00204081u) & 0x01010101u;
    return (v ^ (ones * 255u)) + ones;
}

// 8 * g + 1 or 8 * g - 1 for the values g of 4 codes g + 1 of 2 bits each.
__device__ __forceinline__ unsigned int q4e_i8_ternary(unsigned int codes, bool minus) {
    unsigned int c = codes & 255u;
    c = (c | (c << 12)) & 0x000f000fu;
    c = (c | (c << 6)) & 0x03030303u;
    return (((c << 3) | 0x80808080u) - (minus ? 0x09090909u : 0x07070707u)) ^ 0x80808080u;
}

// The IQ4 values of 4 nibbles, as bytes.
__device__ __forceinline__ unsigned int q4e_i8_iq4(unsigned int nibbles) {
    const unsigned int at = nibbles & 0x7777u;
    unsigned int high = (nibbles >> 3) & 0x1111u;
    high = (high | (high << 8)) & 0x00110011u;
    high = ((high | (high << 4)) & 0x01010101u) * 255u;
    return (__byte_perm(0xbfad9881u, 0xf6eaddcfu, at) & ~high)
        | (__byte_perm(0x26190d01u, 0x71594535u, at) & high);
}

// Eight weights of super-block `p`: group `l` (0..3) of the 32 values `ib` (0..7). `w0` and
// `w1` belong at words `at0` and `at1` of those 32 values; `scale` applies to their 16 or 32.
template <int KIND>
__device__ __forceinline__ void q4e_i8_unpack(const u8 *p, int ib, int l, unsigned int &w0,
                                              unsigned int &w1, int &at0, int &at1,
                                              float &scale, float &minimum) {
    at0 = 2 * l;
    at1 = 2 * l + 1;
    minimum = 0.0f;
    if (KIND == 8) {
        const u8 *b = p + 34 * ib;
        const unsigned short *q = (const unsigned short *)(b + 2 + 8 * l);
        w0 = (unsigned int)q[0] | ((unsigned int)q[1] << 16);
        w1 = (unsigned int)q[2] | ((unsigned int)q[3] << 16);
        scale = q4e_ud_half_bits(*(const unsigned short *)b);
    } else if (KIND == 12) {
        const unsigned int *head = (const unsigned int *)p;
        unsigned int s0 = head[1] >> (8 * (ib & 3)), s1 = head[2] >> (8 * (ib & 3)),
                     s2 = head[3] >> (8 * (ib & 3));
        unsigned int sc = ib < 4 ? s0 & 63u : (s2 & 15u) | ((s0 >> 2) & 48u);
        unsigned int mn = ib < 4 ? s1 & 63u : ((s2 >> 4) & 15u) | ((s1 >> 2) & 48u);
        uint2 q = *(const uint2 *)(p + 16 + 32 * (ib >> 1) + 8 * l);
        w0 = (q.x >> (4 * (ib & 1))) & 0x0f0f0f0fu;
        w1 = (q.y >> (4 * (ib & 1))) & 0x0f0f0f0fu;
        scale = q4e_ud_half_bits(head[0] & 0xffffu) * (float)sc;
        minimum = q4e_ud_half_bits(head[0] >> 16) * (float)mn;
    } else if (KIND == 21) {
        unsigned int qs = *(const unsigned short *)(p + 2 + 8 * ib + 2 * l);
        unsigned int qh = p[66 + ib], sign = p[74 + 4 * ib + l];
        w0 = q4e_i8_signs(iq3s_grid[(qs & 255u) | ((qh << (8 - 2 * l)) & 256u)], sign);
        w1 = q4e_i8_signs(iq3s_grid[(qs >> 8) | ((qh << (7 - 2 * l)) & 256u)], sign >> 4);
        scale = q4e_ud_half_bits(*(const unsigned short *)p)
            * (float)(1 + 2 * ((p[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15));
    } else if (KIND == 23) {
        unsigned int q = *(const unsigned int *)(p + 8 + 16 * ib + 4 * l);
        // Low nibbles are values 4l .. 4l + 3, high nibbles the ones 16 later.
        const unsigned int v0 = q4e_i8_iq4(q & 0xffffu), v1 = q4e_i8_iq4(q >> 16);
        w0 = __byte_perm(v0, v1, 0x6420);
        w1 = __byte_perm(v0, v1, 0x7531);
        at0 = l;
        at1 = 4 + l;
        unsigned int high = *(const unsigned short *)(p + 2);
        int ls = (int)(((p[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u) | (((high >> (2 * ib)) & 3u) << 4));
        scale = q4e_ud_half_bits(*(const unsigned short *)p) * (float)(ls - 32);
    } else if (KIND == 19) {
        const unsigned int qh = q4e_ud_u16(p + 34 + 2 * ib);
        const unsigned int c =
            q4e_iq1_codes[(unsigned int)p[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8)];
        w0 = q4e_i8_ternary(c, qh & 0x8000u);
        w1 = q4e_i8_ternary(c >> 8, qh & 0x8000u);
        scale = q4e_ud_half_bits(q4e_ud_u16(p)) * (float)(2 * ((qh >> 12) & 7) + 1) * 0.125f;
    } else if (KIND == 29) {
        const unsigned int s0 = q4e_ud_u16(p + 48), s1 = q4e_ud_u16(p + 50),
                           s2 = q4e_ud_u16(p + 52), s3 = q4e_ud_u16(p + 54);
        const unsigned int dbits =
            (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);
        const unsigned int sc = q4e_ud_u16(p + 48 + 2 * (ib >> 1));
        const unsigned int qh = p[32 + 2 * ib + (l >> 1)];
        const unsigned int high = (l & 1) ? ((qh << 4) & 0x700u) : ((qh << 8) & 0x700u);
        const bool minus = qh & ((l & 1) ? 0x80u : 0x08u);
        const unsigned int c = q4e_iq1_codes[(unsigned int)p[4 * ib + l] | high];
        w0 = q4e_i8_ternary(c, minus);
        w1 = q4e_i8_ternary(c >> 8, minus);
        scale = q4e_ud_half_bits(dbits)
            * (float)(2 * ((sc >> (6 * (ib & 1) + 3 * (l >> 1))) & 7) + 1) * 0.125f;
    } else {
        unsigned int lo, hi, aux;
        q4e_ud_decode<KIND>(p, ib, l, scale, lo, hi, aux);
        w0 = q4e_i8_signs(lo, aux);
        w1 = q4e_i8_signs(hi, aux >> 4);
    }
}

// d += A (16 rows) . B (8 tokens) over 32 values, or over 16 without the second words.
template <bool K32>
__device__ __forceinline__ void q4e_i8_mma(const unsigned int (&a)[4], unsigned int b0,
                                           unsigned int b1, int (&d)[4]) {
#if __CUDA_ARCH__ >= 800
    if (K32) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(b0));
    }
#endif
}

// `second` is the up matrix of a gate+up block (GateUp), else unused.
template <int KIND, bool GateUp>
__device__ __forceinline__ void q4e_i8_expert(
    const u8 *__restrict__ first, const u8 *__restrict__ second,
    const signed char *__restrict__ values, const float *__restrict__ scales,
    const int *__restrict__ sums, int plane, float *__restrict__ y, int width, int rows,
    int start, int end, const int *__restrict__ exp_sel, int k_used, Q4eI8Shared &sh) {
    constexpr int block_rows = GateUp ? Q4E_I8_ROWS / 2 : Q4E_I8_ROWS;
    constexpr bool K32 = !Q4eI8Kind<KIND>::half_scales;
    constexpr int bs = Q4eI8Kind<KIND>::bytes;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, thread = lane & 3;
    const int first_row = (int)blockIdx.x * block_rows;
    const u64 row_bytes = (u64)(width >> 8) * bs;
    for (int t0 = start; t0 < end; t0 += Q4E_I8_TOKENS) {
        const int m = min(Q4E_I8_TOKENS, end - t0);
        if (tid < m) {
            const int sel = exp_sel[t0 + tid];
            sh.target[tid] = sel;
            sh.source[tid] = GateUp ? sel / k_used : sel;
        }
        __syncthreads();
        float acc[Q4E_I8_TOKENS / 8][4] = {};
        for (int k = 0; k < width; k += Q4E_I8_STEP) {
#pragma unroll 1
            for (int i = tid; i < Q4E_I8_ROWS * 16; i += 256) {
                const int r = i >> 4, ib = (i >> 2) & 3, l = i & 3;
                const int row = first_row + r % block_rows;
                unsigned int w0 = 0u, w1 = 0u;
                int at0 = 2 * l, at1 = 2 * l + 1;
                float scale = 0.0f, minimum = 0.0f;
                if (row < rows) {
                    const u8 *e = GateUp && r >= block_rows ? second : first;
                    q4e_i8_unpack<KIND>(e + row * row_bytes + (u64)(k >> 8) * bs,
                                        ib + ((k >> 7) & 1) * 4, l, w0, w1, at0, at1, scale,
                                        minimum);
                }
                sh.w[r][8 * ib + at0] = w0;
                sh.w[r][8 * ib + at1] = w1;
                if (!(l & 1)) sh.scale[r][2 * ib + (l >> 1)] = scale;
                if (KIND == 12 && l == 0) sh.minimum[r][ib] = minimum;
            }
#pragma unroll 1
            for (int i = tid; i < 2 * 32 * m; i += 256) {
                const int c = i & 1, word = (i >> 1) & 31, t = i >> 6;
                sh.x[c][t][word] = *(const unsigned int *)(values + (u64)c * plane
                    + (u64)sh.source[t] * width + k + 4 * word);
            }
            if (tid < 4 * m) {
                const int t = tid >> 2, g = tid & 3;
                const u64 at = 2 * (((u64)sh.source[t] * width + k) / 32 + g);
                const float d = scales[at];
                sh.x_scale[t][g] = d;
                sh.x_factor[t][g] = sums[at + 1];
                sh.x_sum[t][g] = KIND == 12 ? (float)sums[at] * d : 0.0f;
            }
            __syncthreads();
            const int r = warp * 16 + group;
#pragma unroll 1
            for (int g = 0; g < 4; ++g) {
#pragma unroll
                for (int half = 0; half < (K32 ? 1 : 2); ++half) {
                    const int at = 8 * g + 4 * half + thread;
                    unsigned int a[4];
                    a[0] = sh.w[r][at];
                    a[1] = sh.w[r + 8][at];
                    a[2] = K32 ? sh.w[r][at + 4] : 0u;
                    a[3] = K32 ? sh.w[r + 8][at + 4] : 0u;
                    const float c0 = sh.scale[r][2 * g + half], c1 = sh.scale[r + 8][2 * g + half];
                    const float m0 = KIND == 12 ? sh.minimum[r][g] : 0.0f;
                    const float m1 = KIND == 12 ? sh.minimum[r + 8][g] : 0.0f;
#pragma unroll
                    for (int n = 0; n < Q4E_I8_TOKENS / 8; ++n) {
                        if (8 * n >= m) break;
                        const int tb = 8 * n, tk = tb + 2 * thread;
                        int d[4] = {0, 0, 0, 0};
                        q4e_i8_mma<K32>(a, sh.x[0][tb + group][at],
                                        K32 ? sh.x[0][tb + group][at + 4] : 0u, d);
                        const int f0 = sh.x_factor[tk][g], f1 = sh.x_factor[tk + 1][g];
                        d[0] *= f0;
                        d[1] *= f1;
                        d[2] *= f0;
                        d[3] *= f1;
                        q4e_i8_mma<K32>(a, sh.x[1][tb + group][at],
                                        K32 ? sh.x[1][tb + group][at + 4] : 0u, d);
                        const float s0 = sh.x_scale[tk][g], s1 = sh.x_scale[tk + 1][g];
                        acc[n][0] += c0 * ((float)d[0] * s0);
                        acc[n][1] += c0 * ((float)d[1] * s1);
                        acc[n][2] += c1 * ((float)d[2] * s0);
                        acc[n][3] += c1 * ((float)d[3] * s1);
                        if (KIND == 12) {
                            const float x0 = sh.x_sum[tk][g], x1 = sh.x_sum[tk + 1][g];
                            acc[n][0] -= m0 * x0;
                            acc[n][1] -= m0 * x1;
                            acc[n][2] -= m1 * x0;
                            acc[n][3] -= m1 * x1;
                        }
                    }
                }
            }
            __syncthreads();
        }
        const int r = (warp * 16) % block_rows + group;
        if (GateUp) {
            // The gate half hands its sums over in the weight buffer, unused by now.
            if (warp < 4) {
#pragma unroll
                for (int i = 0; i < 4 * (Q4E_I8_TOKENS / 8); ++i)
                    sh.w[r + 8 * ((i >> 1) & 1)][8 * (i >> 2) + 2 * thread + (i & 1)] =
                        __float_as_uint(acc[i >> 2][i & 3]);
            }
            __syncthreads();
        }
        if (!GateUp || warp >= 4) {
#pragma unroll
            for (int i = 0; i < 4 * (Q4E_I8_TOKENS / 8); ++i) {
                const int t = 8 * (i >> 2) + 2 * thread + (i & 1), at = r + 8 * ((i >> 1) & 1);
                if (t < m && first_row + at < rows) {
                    float value = acc[i >> 2][i & 3];
                    if (GateUp) {
                        const float g = __uint_as_float(sh.w[at][t]);
                        value *= g / (1.0f + expf(-g));
                    }
                    y[(u64)sh.target[t] * rows + first_row + at] = value;
                }
            }
        }
        __syncthreads();
    }
}

#define Q4E_I8_DISPATCH(CALL) \
    switch (kind) {           \
        case 8: CALL(8); break;   \
        case 12: CALL(12); break; \
        case 16: CALL(16); break; \
        case 17: CALL(17); break; \
        case 19: CALL(19); break; \
        case 21: CALL(21); break; \
        case 23: CALL(23); break; \
        case 29: CALL(29); break; \
        default: break;           \
    }

__device__ __forceinline__ u64 q4e_i8_expert_bytes(int kind, int width, int rows) {
    const int bs = kind == 8 ? 272 : kind == 12 ? 144 : kind == 16 ? 66 : kind == 17 ? 74
        : kind == 19 ? 50 : kind == 21 ? 110 : kind == 23 ? 136 : 56;
    return (u64)rows * (width >> 8) * bs;
}

// `gate_ptrs`/`up_ptrs` (offloaded experts) or, when null, the whole tensors `gate`/`up`.
extern "C" __global__ void __launch_bounds__(256, 2) q4e_int8_moe_gate_up(
    const u8 *gate, const u8 *up, const u8 *const *gate_ptrs, const u8 *const *up_ptrs, int kind,
    const signed char *values, const float *scales, const int *sums, int plane, float *y,
    int width, int rows, const int *exp_off, const int *exp_sel, int k_used) {
    const int expert = blockIdx.y, start = exp_off[expert], end = exp_off[expert + 1];
    if (start >= end) return;
    __shared__ Q4eI8Shared sh;
    const u64 bytes = q4e_i8_expert_bytes(kind, width, rows);
    const u8 *g = gate_ptrs ? gate_ptrs[expert] : gate + expert * bytes;
    const u8 *u = up_ptrs ? up_ptrs[expert] : up + expert * bytes;
#define Q4E_I8_GU(K) \
    q4e_i8_expert<K, true>(g, u, values, scales, sums, plane, y, width, rows, start, end, exp_sel, k_used, sh)
    Q4E_I8_DISPATCH(Q4E_I8_GU)
#undef Q4E_I8_GU
}

extern "C" __global__ void __launch_bounds__(256, 2) q4e_int8_moe_down(
    const u8 *down, const u8 *const *down_ptrs, int kind, const signed char *values,
    const float *scales, const int *sums, int plane, float *y, int width, int rows,
    const int *exp_off, const int *exp_sel) {
    const int expert = blockIdx.y, start = exp_off[expert], end = exp_off[expert + 1];
    if (start >= end) return;
    __shared__ Q4eI8Shared sh;
    const u8 *d = down_ptrs ? down_ptrs[expert]
                            : down + expert * q4e_i8_expert_bytes(kind, width, rows);
#define Q4E_I8_DN(K) \
    q4e_i8_expert<K, false>(d, nullptr, values, scales, sums, plane, y, width, rows, start, end, exp_sel, 1, sh)
    Q4E_I8_DISPATCH(Q4E_I8_DN)
#undef Q4E_I8_DN
}
