// Integer tensor-core prefill projection for packed Q4_K / Q5_K / Q6_K / Q8_0 weights and INT8
// activation planes: same ABI as residual_matmul_mma3. Activations are either C
// residual components (residual_quantize32_precise<C>, one scale/sum per component)
// or, with S16, two residual planes whose scales differ by an integer factor
// (quantize32_residual_pair: x ~ d * (K * q1 + q2), K in [1, 32768] per 32 values);
// S16 combines the two MMAs in the integer accumulator (dot = K * dot1 + dot2,
// bounded by 65024 * 32768 + 65024 < 2^31). Each block stages a 128-row x KS weight tile and a
// BN-token activation tile per component; 8 warps (4 along rows x 2 along
// tokens) issue s8 MMAs whose integer dot products are exact per 32-value (Q4_K)
// or 16-value (Q6_K) scale group. Each output accumulates in F32
//   coefficient * sum_c(dot_c * scale_c) - minimum * sum_c(sum_c * scale_c).
#define MMQ_ROWS 128

// Declared once per kernel and shared by both Kind instantiations.
template<int C, int BN, int KS, int SC>
struct __align__(16) MmqShared {
    static constexpr int PACKS = KS / 4, STRIDE = KS / 4 + 4, GROUPS = KS / 32;
    unsigned int wq[MMQ_ROWS][STRIDE];
    unsigned int xq[C][BN][STRIDE];
    float coefficient[MMQ_ROWS][2 * GROUPS], minimum[MMQ_ROWS][GROUPS];
    float xs[BN][GROUPS][SC];
    // Q4_K minimum term per token: sum over components of activation_sum * scale.
    float msum[BN][GROUPS];
    int factor[BN][GROUPS];
    int destination[BN], source[BN];
};

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mmq_ldmatrix4(unsigned int (&r)[4], const void *p) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
// Prefetch: load the next K tile into registers during the MMAs (more registers);
// without it the block loads, stores and computes in turn and relies on occupancy.
// SplitK (dense only): blockIdx.z covers width / gridDim.z columns (a multiple of
// KS and 256) and writes partial sums to output + blockIdx.z * tokens * rows.
template<int Kind, int C, int BN, int KS, bool S16, bool Prefetch = true, bool SplitK = false>
__device__ void mmq_tile(const u8 *weights, const signed char *values, const float *scales,
                         const int *sums, float *output, int width, int rows, int tokens,
                         const int *groups, int used, int grouped, int assignment_major,
                         int *status, MmqShared<C, BN, KS, S16 ? 2 : C> &sh) {
    // S16 metadata per 32 values: scales {d, unused}, sums {sum of codes, factor K}.
    constexpr int SC = S16 ? 2 : C;
    static_assert(!S16 || C == 2, "split16 uses two planes");
    using Shared = MmqShared<C, BN, KS, SC>;
    constexpr int THREADS = 256, NT = BN / 16, PACKS = Shared::PACKS, GROUPS = Shared::GROUPS;
    static_assert(BN % 16 == 0 && KS % 32 == 0, "tile shape");
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int group = lane / 4, thread = lane % 4;
    int expert = grouped ? groups[blockIdx.y * (BN + 1)] : 0;
    if (grouped && expert < 0) return;
    int first_row = blockIdx.x * MMQ_ROWS;
    int input_count = width * tokens * (grouped && assignment_major ? used : 1);
    for (int t = tid; t < BN; t += THREADS) {
        int assignment;
        if (grouped) {
            // Descriptors: expert, then BN assignment IDs (BN == 32 when grouped).
            assignment = groups[blockIdx.y * (BN + 1) + 1 + t];
        } else {
            int token = blockIdx.y * BN + t;
            assignment = token < tokens ? token : -1;
        }
        sh.destination[t] = assignment;
        sh.source[t] = grouped && !assignment_major && assignment >= 0 ? assignment / used : assignment;
    }
    int warp_row = (warp / 2) * 32, warp_token = (warp % 2) * (BN / 2);
    float acc[2][NT][4];
    #pragma unroll
    for (int m = 0; m < 2; m++)
        #pragma unroll
        for (int n = 0; n < NT; n++)
            #pragma unroll
            for (int i = 0; i < 4; i++) acc[m][n][i] = 0.0f;
    __syncthreads();
    // Raw operands of the next K step are fetched into registers while the
    // current step computes; unpacking happens when they are stored.
    constexpr int W_ITEMS = (MMQ_ROWS * PACKS + THREADS - 1) / THREADS;
    constexpr int P_ITEMS = (MMQ_ROWS * GROUPS + THREADS - 1) / THREADS;
    constexpr int X_ITEMS = (C * BN * PACKS + THREADS - 1) / THREADS;
    constexpr int S_ITEMS = (BN * GROUPS + THREADS - 1) / THREADS;
    constexpr int W_WORDS = Kind == 12 || Kind == 8 ? 1 : 2;
    constexpr bool HAS_MIN = Kind == 12 || Kind == 13;
    // One k32 MMA and one scale per 32 values (Q6_K: two k16 MMAs, two scales).
    constexpr bool K32 = HAS_MIN || Kind == 8;
    // Q8_0: 34-byte blocks of 32 values, {f16 d, 32 x s8}; w = d * q.
    constexpr int BLOCK = Kind == 8 ? 32 : 256;
    unsigned int wraw[W_ITEMS][W_WORDS], praw[P_ITEMS][4], xraw[X_ITEMS];
    float sraw[S_ITEMS][SC];
    int mraw[S_ITEMS][SC];
    auto block_of = [&](int row, int k) {
        return weights + (((u64)expert * rows + first_row + row) * width + k) / BLOCK
            * (Kind == 12 ? 144 : Kind == 13 ? 176 : Kind == 8 ? 34 : 210);
    };
    auto fetch = [&](int k) {
        #pragma unroll
        for (int j = 0; j < W_ITEMS; j++) {
            int index = tid + j * THREADS, row = index / PACKS, pack = index % PACKS;
            wraw[j][0] = 0u;
            if (W_WORDS > 1) wraw[j][W_WORDS - 1] = 0u;
            if (index < MMQ_ROWS * PACKS && first_row + row < rows) {
                const u8 *p = block_of(row, Kind == 8 ? k + pack * 4 : k);
                int i = k % 256 + pack * 4;
                if (Kind == 8) {
                    // Values start 2 bytes into the block: only 2-byte aligned.
                    const unsigned short *q = (const unsigned short *)(p + 2 + (k + pack * 4) % 32);
                    wraw[j][0] = (unsigned int)q[0] | ((unsigned int)q[1] << 16);
                } else if (Kind == 12) {
                    wraw[j][0] = *(const unsigned int *)(p + 16 + (i / 64) * 32 + i % 32);
                } else if (Kind == 13) {
                    wraw[j][0] = *(const unsigned int *)(p + 48 + (i / 64) * 32 + i % 32);
                    wraw[j][W_WORDS - 1] = *(const unsigned int *)(p + 16 + i % 32);
                } else {
                    int h = i / 128, col = i % 32, quarter = (i % 128) / 32;
                    const unsigned short *lo = (const unsigned short *)(p + h * 64 + col + (quarter % 2) * 32);
                    const unsigned short *hi = (const unsigned short *)(p + 128 + h * 32 + col);
                    wraw[j][0] = (unsigned int)lo[0] | ((unsigned int)lo[1] << 16);
                    wraw[j][W_WORDS - 1] = (unsigned int)hi[0] | ((unsigned int)hi[1] << 16);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < P_ITEMS; j++) {
            int index = tid + j * THREADS, row = index / GROUPS, g = index % GROUPS;
            praw[j][0] = praw[j][1] = praw[j][2] = praw[j][3] = 0u;
            if (index < MMQ_ROWS * GROUPS && first_row + row < rows) {
                const u8 *p = block_of(row, Kind == 8 ? k + g * 32 : k);
                if (Kind == 8) {
                    praw[j][0] = *(const unsigned short *)p;
                } else if (HAS_MIN) {
                    const unsigned int *words = (const unsigned int *)p;
                    praw[j][0] = words[0];
                    praw[j][1] = words[1];
                    praw[j][2] = words[2];
                    praw[j][3] = words[3];
                } else {
                    int i = k % 256 + g * 32;
                    praw[j][0] = *(const unsigned short *)(p + 208);
                    praw[j][1] = *(const unsigned short *)(p + 192 + i / 16);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < X_ITEMS; j++) {
            int index = tid + j * THREADS;
            int c = index / (BN * PACKS), rest = index % (BN * PACKS);
            int t = rest / PACKS, pack = rest % PACKS;
            int s = index < C * BN * PACKS ? sh.source[t] : -1;
            xraw[j] = s >= 0
                ? *(const unsigned int *)(values + (u64)c * input_count + (u64)s * width + k + pack * 4)
                : 0u;
        }
        #pragma unroll
        for (int j = 0; j < S_ITEMS; j++) {
            int index = tid + j * THREADS, t = index / GROUPS, g = index % GROUPS;
            int s = index < BN * GROUPS ? sh.source[t] : -1;
            u64 offset = ((u64)(s < 0 ? 0 : s) * width + k) / 32 * SC + g * SC;
            #pragma unroll
            for (int c = 0; c < SC; c++) {
                sraw[j][c] = s >= 0 ? scales[offset + c] : 0.0f;
                if constexpr (HAS_MIN || S16) {
                    mraw[j][c] = s >= 0 ? sums[offset + c] : 0;
                } else {
                    mraw[j][c] = 0;
                }
            }
        }
    };
    auto store = [&](int k) {
        #pragma unroll
        for (int j = 0; j < W_ITEMS; j++) {
            int index = tid + j * THREADS, row = index / PACKS, pack = index % PACKS;
            if (index >= MMQ_ROWS * PACKS) continue;
            int i = k % 256 + pack * 4;
            unsigned int packed;
            if (Kind == 8) {
                packed = wraw[j][0];
            } else if (Kind == 12) {
                packed = (wraw[j][0] >> (4 * ((i / 32) % 2))) & 0x0f0f0f0fu;
            } else if (Kind == 13) {
                int g = i / 32;
                unsigned int lo = (wraw[j][0] >> (4 * (g % 2))) & 0x0f0f0f0fu;
                unsigned int hi = ((wraw[j][W_WORDS - 1] >> g) & 0x01010101u) << 4;
                packed = lo | hi;
            } else {
                int quarter = (i % 128) / 32;
                unsigned int bits = ((wraw[j][0] >> (4 * (quarter / 2))) & 0x0f0f0f0fu)
                    | (((wraw[j][W_WORDS - 1] >> (2 * quarter)) & 0x03030303u) << 4);
                // Same signed bias as residual_packed_quant<14>.
                packed = (bits + 0x60606060u) ^ 0x80808080u;
            }
            sh.wq[row][pack] = packed;
        }
        #pragma unroll
        for (int j = 0; j < P_ITEMS; j++) {
            int index = tid + j * THREADS, row = index / GROUPS, g = index % GROUPS;
            if (index >= MMQ_ROWS * GROUPS) continue;
            float a0, a1 = 0.0f, b = 0.0f;
            if (Kind == 8) {
                a0 = a1 = half_value_bits(praw[j][0]);
            } else if (HAS_MIN) {
                int gi = (k % 256) / 32 + g;
                #define MMQ_SCALE_BYTE(n) ((int)((praw[j][1 + (n) / 4] >> (8 * ((n) % 4))) & 255))
                int sc = gi < 4 ? MMQ_SCALE_BYTE(gi) & 63
                                : (MMQ_SCALE_BYTE(gi + 4) & 15) | ((MMQ_SCALE_BYTE(gi - 4) >> 6) << 4);
                int mn = gi < 4 ? MMQ_SCALE_BYTE(gi + 4) & 63
                                : (MMQ_SCALE_BYTE(gi + 4) >> 4) | ((MMQ_SCALE_BYTE(gi) >> 6) << 4);
                #undef MMQ_SCALE_BYTE
                a0 = half_value_bits(praw[j][0] & 0xffff) * (float)sc;
                b = half_value_bits(praw[j][0] >> 16) * (float)mn;
            } else {
                float d = half_value_bits(praw[j][0]);
                a0 = d * (float)(signed char)(praw[j][1] & 255);
                a1 = d * (float)(signed char)(praw[j][1] >> 8);
            }
            sh.coefficient[row][2 * g] = a0;
            sh.coefficient[row][2 * g + 1] = HAS_MIN ? a0 : a1;
            sh.minimum[row][g] = b;
        }
        #pragma unroll
        for (int j = 0; j < X_ITEMS; j++) {
            int index = tid + j * THREADS;
            if (index >= C * BN * PACKS) continue;
            int c = index / (BN * PACKS), rest = index % (BN * PACKS);
            sh.xq[c][rest / PACKS][rest % PACKS] = xraw[j];
        }
        #pragma unroll
        for (int j = 0; j < S_ITEMS; j++) {
            int index = tid + j * THREADS, t = index / GROUPS, g = index % GROUPS;
            if (index >= BN * GROUPS) continue;
            float m = 0.0f;
            if (S16) {
                sh.xs[t][g][0] = sraw[j][0];
                sh.factor[t][g] = mraw[j][1];
                m = (float)mraw[j][0] * sraw[j][0];
            } else {
                #pragma unroll
                for (int c = 0; c < SC; c++) {
                    sh.xs[t][g][c] = sraw[j][c];
                    if (HAS_MIN) m += (float)mraw[j][c] * sraw[j][c];
                }
            }
            sh.msum[t][g] = HAS_MIN ? m : 0.0f;
        }
    };
    int k_begin = SplitK ? blockIdx.z * (width / gridDim.z) : 0;
    int k_end = SplitK ? k_begin + width / gridDim.z : width;
    if (SplitK) output += (u64)blockIdx.z * tokens * rows;
    fetch(k_begin);
    store(k_begin);
    __syncthreads();
    for (int k = k_begin; k < k_end; k += KS) {
        bool more = k + KS < k_end;
        if (!Prefetch && k > k_begin) {
            fetch(k);
            store(k);
            __syncthreads();
        }
        if (Prefetch && more) fetch(k + KS);
        #pragma unroll 1
        for (int g = 0; g < GROUPS; g++) {
            if constexpr (!S16 && C == 1 && !K32 && (NT % 2 == 0)) {
                unsigned int a_both[2][4];
                float coef[2][2][2];
                #pragma unroll
                for (int m = 0; m < 2; m++) {
                    mmq_ldmatrix4(a_both[m], &sh.wq[warp_row + m * 16 + (lane & 15)][g * 8 + (lane >> 4) * 4]);
                    int r = warp_row + m * 16 + group;
                    #pragma unroll
                    for (int h = 0; h < 2; h++) {
                        coef[m][h][0] = sh.coefficient[r + 8 * h][2 * g];
                        coef[m][h][1] = sh.coefficient[r + 8 * h][2 * g + 1];
                    }
                }
                #pragma unroll
                for (int n = 0; n < NT; n += 2) {
                    int tb = warp_token + n * 8;
                    unsigned int bx[4];
                    mmq_ldmatrix4(bx, &sh.xq[0][tb + (lane >> 4) * 8 + (lane & 7)][g * 8 + ((lane >> 3) & 1) * 4]);
                    #pragma unroll
                    for (int u = 0; u < 2; u++) {
                        int t0 = tb + u * 8 + thread * 2;
                        float s0 = sh.xs[t0][g][0], s1 = sh.xs[t0 + 1][g][0];
                        #pragma unroll
                        for (int half = 0; half < 2; half++) {
                            unsigned int b0 = bx[2 * u + half];
                            #pragma unroll
                            for (int m = 0; m < 2; m++) {
                                int dot[4] = {0, 0, 0, 0};
                                residual_mma_group<Kind>(a_both[m][2 * half], a_both[m][2 * half + 1], 0u, 0u, b0, 0u, dot);
                                acc[m][n + u][0] += coef[m][0][half] * ((float)dot[0] * s0);
                                acc[m][n + u][1] += coef[m][0][half] * ((float)dot[1] * s1);
                                acc[m][n + u][2] += coef[m][1][half] * ((float)dot[2] * s0);
                                acc[m][n + u][3] += coef[m][1][half] * ((float)dot[3] * s1);
                            }
                        }
                    }
                }
            } else {
            #pragma unroll
            for (int half = 0; half < (K32 ? 1 : 2); half++) {
                int pack = g * 8 + half * 4 + thread;
                unsigned int a[2][4];
                float coef[2][2], mins[2][2];
                #pragma unroll
                for (int m = 0; m < 2; m++) {
                    int r = warp_row + m * 16 + group;
                    a[m][0] = sh.wq[r][pack];
                    a[m][1] = sh.wq[r + 8][pack];
                    a[m][2] = K32 ? sh.wq[r][pack + 4] : 0u;
                    a[m][3] = K32 ? sh.wq[r + 8][pack + 4] : 0u;
                    #pragma unroll
                    for (int h = 0; h < 2; h++) {
                        coef[m][h] = sh.coefficient[r + 8 * h][2 * g + half];
                        mins[m][h] = HAS_MIN ? sh.minimum[r + 8 * h][g] : 0.0f;
                    }
                }
                #pragma unroll
                for (int n = 0; n < NT; n++) {
                    int tb = warp_token + n * 8, t0 = tb + thread * 2;
                    float combined[2][4];
                    #pragma unroll
                    for (int m = 0; m < 2; m++)
                        #pragma unroll
                        for (int i = 0; i < 4; i++) combined[m][i] = 0.0f;
                    if (S16) {
                        unsigned int h0 = sh.xq[0][tb + group][pack];
                        unsigned int h1 = K32 ? sh.xq[0][tb + group][pack + 4] : 0u;
                        unsigned int l0 = sh.xq[1][tb + group][pack];
                        unsigned int l1 = K32 ? sh.xq[1][tb + group][pack + 4] : 0u;
                        float s0 = sh.xs[t0][g][0], s1 = sh.xs[t0 + 1][g][0];
                        int e0 = sh.factor[t0][g], e1 = sh.factor[t0 + 1][g];
                        #pragma unroll
                        for (int m = 0; m < 2; m++) {
                            int dot[4] = {0, 0, 0, 0};
                            residual_mma_group<Kind>(a[m][0], a[m][1], a[m][2], a[m][3], h0, h1, dot);
                            dot[0] *= e0;
                            dot[1] *= e1;
                            dot[2] *= e0;
                            dot[3] *= e1;
                            residual_mma_group<Kind>(a[m][0], a[m][1], a[m][2], a[m][3], l0, l1, dot);
                            combined[m][0] = (float)dot[0] * s0;
                            combined[m][1] = (float)dot[1] * s1;
                            combined[m][2] = (float)dot[2] * s0;
                            combined[m][3] = (float)dot[3] * s1;
                        }
                    }
                    #pragma unroll
                    for (int c = 0; c < (S16 ? 0 : C); c++) {
                        unsigned int b0 = sh.xq[c][tb + group][pack];
                        unsigned int b1 = K32 ? sh.xq[c][tb + group][pack + 4] : 0u;
                        float s0 = sh.xs[t0][g][S16 ? 0 : c], s1 = sh.xs[t0 + 1][g][S16 ? 0 : c];
                        #pragma unroll
                        for (int m = 0; m < 2; m++) {
                            int dot[4] = {0, 0, 0, 0};
                            residual_mma_group<Kind>(a[m][0], a[m][1], a[m][2], a[m][3], b0, b1, dot);
                            combined[m][0] += (float)dot[0] * s0;
                            combined[m][1] += (float)dot[1] * s1;
                            combined[m][2] += (float)dot[2] * s0;
                            combined[m][3] += (float)dot[3] * s1;
                        }
                    }
                    float m0 = HAS_MIN && half == 0 ? sh.msum[t0][g] : 0.0f;
                    float m1 = HAS_MIN && half == 0 ? sh.msum[t0 + 1][g] : 0.0f;
                    #pragma unroll
                    for (int m = 0; m < 2; m++) {
                        #pragma unroll
                        for (int i = 0; i < 4; i++) {
                            float value = coef[m][i / 2] * combined[m][i];
                            if (HAS_MIN) value -= mins[m][i / 2] * (i % 2 ? m1 : m0);
                            acc[m][n][i] += value;
                        }
                    }
                }
            }
            }
        }
        __syncthreads();
        if (Prefetch && more) {
            store(k + KS);
            __syncthreads();
        }
    }
    #pragma unroll
    for (int m = 0; m < 2; m++) {
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int row = first_row + warp_row + m * 16 + group + (i / 2) * 8;
                int assignment = sh.destination[warp_token + n * 8 + thread * 2 + i % 2];
                if (row < rows && assignment >= 0) {
                    float result = acc[m][n][i];
                    if (!isfinite(result)) atomicOr(status, 4);
                    output[(u64)assignment * rows + row] = result;
                }
            }
        }
    }
}
#endif

#if __CUDA_ARCH__ >= 800
// int8-fast Q4_K tiles with a two-stage cp.async pipeline: the raw Q4_K nibbles and
// block headers, the s8 activations and their scales / code sums of K step i + 1
// stream into shared memory while step i computes (mmq_tile without prefetch loads,
// unpacks and computes in turn at one block per SM). Same arithmetic as mmq_tile<12, 1>.
__device__ __forceinline__ void mmq_copy(void *dst, const void *src, bool valid, int bytes) {
    unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    int size = valid ? bytes : 0;
    if (bytes == 16)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(size) : "memory");
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(d), "l"(src), "r"(size) : "memory");
}

template<int BN, int KS>
struct __align__(16) MmqPipeShared {
    // Raw nibble words per row (KS / 2 bytes) and s8 activations (KS bytes), XOR-swizzled
    // for zero bank conflicts with zero padding waste (fits 2 CTAs/SM for BN=128, KS=64).
    static constexpr int GROUPS = KS / 32, WSTRIDE = KS / 8, XSTRIDE = KS / 4;
    unsigned int w[2][MMQ_ROWS][WSTRIDE];
    uint4 header[2][MMQ_ROWS];
    unsigned int x[2][BN][XSTRIDE];
    float xs[2][BN][GROUPS];
    int xsum[2][BN][GROUPS];
    int destination[BN], source[BN];
};

template<int BN, int KS, bool SplitK>
__device__ void mmq_pipe_q4(const u8 *weights, const signed char *values, const float *scales,
                            const int *sums, float *output, int width, int rows, int tokens,
                            const int *groups, int used, int grouped, int assignment_major,
                            int *status, MmqPipeShared<BN, KS> &sh) {
    static_assert(KS == 64 || KS == 128, "pipe K step");
    constexpr int THREADS = 256, NT = BN / 16, GROUPS = KS / 32;
    static_assert(NT % 2 == 0, "even warp token tiles");
    constexpr int WCHUNKS = KS / 32, XCHUNKS = KS / 16, SBYTES = GROUPS * 4;
    constexpr int W_SWZ_SHIFT = (KS == 64) ? 2 : 1;
    constexpr int X_SWZ_SHIFT = (KS == 64) ? 1 : 0;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int group = lane / 4, thread = lane % 4;
    int expert = grouped ? groups[blockIdx.y * (BN + 1)] : 0;
    if (grouped && expert < 0) return;
    int first_row = blockIdx.x * MMQ_ROWS;
    for (int t = tid; t < BN; t += THREADS) {
        int assignment;
        if (grouped) {
            assignment = groups[blockIdx.y * (BN + 1) + 1 + t];
        } else {
            int token = blockIdx.y * BN + t;
            assignment = token < tokens ? token : -1;
        }
        sh.destination[t] = assignment;
        sh.source[t] = grouped && !assignment_major && assignment >= 0 ? assignment / used : assignment;
    }
    int warp_row = (warp / 2) * 32, warp_token = (warp % 2) * (BN / 2);
    float acc[2][NT][4];
    #pragma unroll
    for (int m = 0; m < 2; m++)
        #pragma unroll
        for (int n = 0; n < NT; n++)
            #pragma unroll
            for (int i = 0; i < 4; i++) acc[m][n][i] = 0.0f;
    __syncthreads();
    auto issue = [&](int stage, int k) {
        #pragma unroll
        for (int j = 0; j < (MMQ_ROWS * WCHUNKS) / THREADS; j++) {
            int i = tid + j * THREADS, row = i / WCHUNKS, c = i % WCHUNKS;
            bool valid = first_row + row < rows;
            const u8 *p = weights + (((u64)expert * rows + first_row + (valid ? row : 0)) * width + k)
                / 256 * 144;
            int c_swz = c ^ ((row >> W_SWZ_SHIFT) & (WCHUNKS - 1));
            mmq_copy(&sh.w[stage][row][c_swz * 4], p + 16 + (k % 256) / 2 + c * 16, valid, 16);
        }
        if (tid < MMQ_ROWS) {
            bool valid = first_row + tid < rows;
            const u8 *p = weights + (((u64)expert * rows + first_row + (valid ? tid : 0)) * width + k)
                / 256 * 144;
            mmq_copy(&sh.header[stage][tid], p, valid, 16);
        }
        #pragma unroll
        for (int j = 0; j < (BN * XCHUNKS + THREADS - 1) / THREADS; j++) {
            int i = tid + j * THREADS;
            if (BN * XCHUNKS % THREADS == 0 || i < BN * XCHUNKS) {
                int t = i / XCHUNKS, c = i % XCHUNKS, s = sh.source[t];
                int c_swz = c ^ ((t >> X_SWZ_SHIFT) & (XCHUNKS - 1));
                mmq_copy(&sh.x[stage][t][c_swz * 4], values + (u64)(s < 0 ? 0 : s) * width + k + c * 16, s >= 0, 16);
            }
        }
        for (int i = tid; i < 2 * BN; i += THREADS) {
            int t = i < BN ? i : i - BN, s = sh.source[t];
            u64 offset = ((u64)(s < 0 ? 0 : s) * width + k) / 32;
            if (i < BN) mmq_copy(sh.xs[stage][t], scales + offset, s >= 0, SBYTES);
            else mmq_copy(sh.xsum[stage][t], sums + offset, s >= 0, SBYTES);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    int k_begin = SplitK ? blockIdx.z * (width / gridDim.z) : 0;
    int k_end = SplitK ? k_begin + width / gridDim.z : width;
    if (SplitK) output += (u64)blockIdx.z * tokens * rows;
    int steps = (k_end - k_begin) / KS;
    if (steps > 0) {
        issue(0, k_begin);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    for (int step = 0; step < steps; step++) {
        int stage = step & 1, k = k_begin + step * KS;
        bool more = step + 1 < steps;
        if (more) issue(stage ^ 1, k + KS);
        #pragma unroll 1
        for (int g = 0; g < GROUPS; g++) {
            unsigned int a[2][4];
            float coef[2][2], mins[2][2];
            int gi = ((k & 255) >> 5) + g;
            int w_c = (g >> 1) * 2 + (lane >> 4);
            int shift = (g & 1) * 4;
            #pragma unroll
            for (int m = 0; m < 2; m++) {
                int r_ld = warp_row + m * 16 + (lane & 15);
                int w_swz = w_c ^ ((r_ld >> W_SWZ_SHIFT) & (WCHUNKS - 1));
                mmq_ldmatrix4(a[m], &sh.w[stage][r_ld][w_swz * 4]);
                #pragma unroll
                for (int i = 0; i < 4; i++) a[m][i] = (a[m][i] >> shift) & 0x0f0f0f0fu;
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    uint4 hdr = sh.header[stage][warp_row + m * 16 + h * 8 + group];
                    int shift8 = 8 * (gi & 3);
                    int b_lo = (int)((hdr.y >> shift8) & 255u);
                    int b_mi = (int)((hdr.z >> shift8) & 255u);
                    int b_hi = (int)((hdr.w >> shift8) & 255u);
                    int sc = gi < 4 ? (b_lo & 63) : ((b_hi & 15) | ((b_lo >> 6) << 4));
                    int mn = gi < 4 ? (b_mi & 63) : ((b_hi >> 4) | ((b_mi >> 6) << 4));
                    coef[m][h] = half_value_bits(hdr.x & 0xffff) * (float)sc;
                    mins[m][h] = half_value_bits(hdr.x >> 16) * (float)mn;
                }
            }
            #pragma unroll
            for (int n = 0; n < NT; n += 2) {
                int tb = warp_token + n * 8;
                int t_ld = tb + (lane >> 4) * 8 + (lane & 7);
                int x_swz = (g * 2 + ((lane >> 3) & 1)) ^ ((t_ld >> X_SWZ_SHIFT) & (XCHUNKS - 1));
                unsigned int bx[4];
                mmq_ldmatrix4(bx, &sh.x[stage][t_ld][x_swz * 4]);
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    int t0 = tb + u * 8 + thread * 2;
                    unsigned int b0 = bx[2 * u], b1 = bx[2 * u + 1];
                    float s0 = sh.xs[stage][t0][g], s1 = sh.xs[stage][t0 + 1][g];
                    float m0 = (float)sh.xsum[stage][t0][g] * s0;
                    float m1 = (float)sh.xsum[stage][t0 + 1][g] * s1;
                    #pragma unroll
                    for (int m = 0; m < 2; m++) {
                        int dot[4] = {0, 0, 0, 0};
                        residual_mma_group<12>(a[m][0], a[m][1], a[m][2], a[m][3], b0, b1, dot);
                        acc[m][n + u][0] += coef[m][0] * ((float)dot[0] * s0) - mins[m][0] * m0;
                        acc[m][n + u][1] += coef[m][0] * ((float)dot[1] * s1) - mins[m][0] * m1;
                        acc[m][n + u][2] += coef[m][1] * ((float)dot[2] * s0) - mins[m][1] * m0;
                        acc[m][n + u][3] += coef[m][1] * ((float)dot[3] * s1) - mins[m][1] * m1;
                    }
                }
            }
        }
        if (more) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }
    #pragma unroll
    for (int m = 0; m < 2; m++) {
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int row = first_row + warp_row + m * 16 + group + (i / 2) * 8;
                int assignment = sh.destination[warp_token + n * 8 + thread * 2 + i % 2];
                if (row < rows && assignment >= 0) {
                    float result = acc[m][n][i];
                    if (!isfinite(result)) atomicOr(status, 4);
                    output[(u64)assignment * rows + row] = result;
                }
            }
        }
    }
}
#endif

// int8-fast pipelined tiles: Q4_K through mmq_pipe_q4, Q6_K through mmq_tile
// without prefetch (210-byte blocks are not 16-byte aligned for cp.async).
#if __CUDA_ARCH__ >= 800
// KQ: Q4_K K step (mmq_pipe_q4); KS: Q6_K K step (mmq_tile).
#define MMQ_PIPE_SIZE(BN, KQ, KS) (sizeof(MmqPipeShared<BN, KQ>) > sizeof(MmqShared<1, BN, KS, 1>) \
    ? sizeof(MmqPipeShared<BN, KQ>) : sizeof(MmqShared<1, BN, KS, 1>))
#define MMQ_PIPE_BODY(BN, KQ, KS, SK, PF) \
    __shared__ __align__(16) unsigned char raw[MMQ_PIPE_SIZE(BN, KQ, KS)]; \
    MMQ_PIPE_DISPATCH(BN, KQ, KS, SK, PF)
// Dynamic shared memory (> 48 KB): the host sizes it from mmq_dynamic_shared.
#define MMQ_PIPE_BODY_DYNAMIC(BN, KQ, KS, SK, PF) \
    extern __shared__ __align__(16) unsigned char raw[]; \
    MMQ_PIPE_DISPATCH(BN, KQ, KS, SK, PF)
#define MMQ_PIPE_DISPATCH(BN, KQ, KS, SK, PF) \
    if (kind == 12) { mmq_pipe_q4<BN, KQ, SK>(weights, values, scales, sums, output, width, rows, tokens, groups, used, grouped, assignment_major, status, *reinterpret_cast<MmqPipeShared<BN, KQ> *>(raw)); return; } \
    if (kind == 13) { mmq_tile<13, 1, BN, KS, false, PF, SK>(weights, values, scales, sums, output, width, rows, tokens, groups, used, grouped, assignment_major, status, *reinterpret_cast<MmqShared<1, BN, KS, 1> *>(raw)); return; } \
    if (kind == 14) { mmq_tile<14, 1, BN, KS, false, PF, SK>(weights, values, scales, sums, output, width, rows, tokens, groups, used, grouped, assignment_major, status, *reinterpret_cast<MmqShared<1, BN, KS, 1> *>(raw)); return; } \
    if (kind == 8) { mmq_tile<8, 1, BN, KS, false, PF, SK>(weights, values, scales, sums, output, width, rows, tokens, groups, used, grouped, assignment_major, status, *reinterpret_cast<MmqShared<1, BN, KS, 1> *>(raw)); return; } \
    if (threadIdx.x == 0) atomicOr(status, 8);
#else
#define MMQ_PIPE_BODY(BN, KQ, KS, SK, PF) if (threadIdx.x == 0) atomicOr(status, 16);
#define MMQ_PIPE_BODY_DYNAMIC(BN, KQ, KS, SK, PF) if (threadIdx.x == 0) atomicOr(status, 16);
#define MMQ_PIPE_SIZE(BN, KQ, KS) 0
#endif
#define MMQ_PIPE_KERNEL(Name, BN, KS, SK) MMQ_PIPE_KERNEL_BLOCKS(Name, BN, KS, KS, SK, 1, false)
#define MMQ_PIPE_KERNEL_DYNAMIC_BLOCKS(Name, BN, KQ, KS, SK, Blocks) \
extern "C" __global__ void __launch_bounds__(256, Blocks) \
Name(const u8 *weights, int kind, const signed char *values, const float *scales, \
     const int *sums, float *output, int width, int rows, int tokens, const int *groups, \
     int used, int grouped, int assignment_major, int *status) { \
    MMQ_PIPE_BODY_DYNAMIC(BN, KQ, KS, SK, false) \
}
#define MMQ_PIPE_KERNEL_DYNAMIC(Name, BN, KQ, KS, SK) MMQ_PIPE_KERNEL_DYNAMIC_BLOCKS(Name, BN, KQ, KS, SK, 1)
#define MMQ_PIPE_KERNEL_BLOCKS(Name, BN, KQ, KS, SK, Blocks, PF) \
extern "C" __global__ void __launch_bounds__(256, Blocks) \
Name(const u8 *weights, int kind, const signed char *values, const float *scales, \
     const int *sums, float *output, int width, int rows, int tokens, const int *groups, \
     int used, int grouped, int assignment_major, int *status) { \
    MMQ_PIPE_BODY(BN, KQ, KS, SK, PF) \
}

// 256 threads; grid = (ceil(rows / 128), grouped ? slots : ceil(tokens / BN)).
// The activation layout must match the quantizer: C = 3 residual components
// (residual_quantize32_precise3) or the S16 pair (quantize32_residual_pair).
#if __CUDA_ARCH__ >= 800
#define MMQ_BODY(C, BN, KS, S16, PF, SK) \
    __shared__ MmqShared<C, BN, KS, S16 ? 2 : C> sh; \
    if (kind == 12) mmq_tile<12, C, BN, KS, S16, PF, SK>(weights, values, scales, sums, output, width, rows, tokens, groups, used, grouped, assignment_major, status, sh); \
    if (kind == 13) mmq_tile<13, C, BN, KS, S16, PF, SK>(weights, values, scales, sums, output, width, rows, tokens, groups, used, grouped, assignment_major, status, sh); \
    if (kind == 14) mmq_tile<14, C, BN, KS, S16, PF, SK>(weights, values, scales, sums, output, width, rows, tokens, groups, used, grouped, assignment_major, status, sh); \
    if (kind == 8) mmq_tile<8, C, BN, KS, S16, PF, SK>(weights, values, scales, sums, output, width, rows, tokens, groups, used, grouped, assignment_major, status, sh); \
    if (kind != 12 && kind != 13 && kind != 14 && kind != 8 && threadIdx.x == 0) atomicOr(status, 8);
#else
#define MMQ_BODY(C, BN, KS, S16, PF, SK) if (threadIdx.x == 0) atomicOr(status, 16);
#endif
#define MMQ_KERNEL(Name, C, BN, KS, S16) MMQ_KERNEL_BLOCKS(Name, C, BN, KS, S16, 2)
#define MMQ_KERNEL_BLOCKS(Name, C, BN, KS, S16, Blocks) MMQ_KERNEL_FULL(Name, C, BN, KS, S16, Blocks, true)
#define MMQ_KERNEL_FULL(Name, C, BN, KS, S16, Blocks, PF) MMQ_KERNEL_SPLIT(Name, C, BN, KS, S16, Blocks, PF, false)
#define MMQ_KERNEL_SPLIT(Name, C, BN, KS, S16, Blocks, PF, SK) \
extern "C" __global__ void __launch_bounds__(256, Blocks) \
Name(const u8 *weights, int kind, const signed char *values, const float *scales, \
     const int *sums, float *output, int width, int rows, int tokens, const int *groups, \
     int used, int grouped, int assignment_major, int *status) { \
    MMQ_BODY(C, BN, KS, S16, PF, SK) \
}
// int8-prefill (S16 activations, quantize32_residual_pair). Tiles measured on
// Qwen3-30B: KS 128 for 64-token tiles was slower, 32-token tiles beat 16 and 64
// for few-row projections, and expert slots preferred KS 128 over 64 or 256.
MMQ_KERNEL(mmq_s16, 2, 64, 64, true)
MMQ_KERNEL(mmq_s16_rows32, 2, 32, 128, true)
MMQ_KERNEL(mmq_s16_grouped, 2, 32, 128, true)
// Split-K S16 32-token tiles (gridDim.z K splits, then mmq_splitk_reduce) for few-block
// projections (packed embedding batches of a few hundred tokens).
MMQ_KERNEL_SPLIT(mmq_s16_rows32_splitk, 2, 32, 128, true, 2, true, true)
// Three residual components (residual_quantize32_precise3) for FFN inputs.
MMQ_KERNEL(mmq_c3, 3, 64, 64, false)
MMQ_KERNEL(mmq_c3_rows32, 3, 32, 128, false)
#ifndef MMQ_C3_GROUPED_BLOCKS
#define MMQ_C3_GROUPED_BLOCKS 2
#endif
MMQ_KERNEL_BLOCKS(mmq_c3_grouped, 3, 32, 128, false, MMQ_C3_GROUPED_BLOCKS)
// int8-fast: one s8 plane per 32 activations, as llama.cpp's q8_1, pipelined (Q4_K)
// at one block per SM for 64/128-token tiles (register prefetch spills with one
// plane), two for 32-token tiles. Split-K variants: few blocks (short prompts),
// gridDim.z K splits, then mmq_splitk_reduce.
// Q4_K takes 128-wide K steps (half the barriers of 64; Qwen3-30B 0.5k TTFT
// 48 -> 44 ms for the 32-token tiles), Q6_K (mmq_tile) 64. The 64/128-token tiles
// exceed 48 KB of shared memory: dynamic, sized by mmq_dynamic_shared.
// BN=128 with KS=64 XOR-swizzled SMEM uses 33.0 KB, fitting 2 blocks/SM (16 warps/SM).
MMQ_PIPE_KERNEL_DYNAMIC_BLOCKS(mmq_c1_pipe128, 128, 64, 64, false, 2)
MMQ_PIPE_KERNEL_DYNAMIC_BLOCKS(mmq_c1_pipe128_splitk, 128, 64, 64, true, 2)
// BN=64 with KS=128 XOR-swizzled SMEM uses 40.5 KB, fitting 2 blocks/SM (16 warps/SM) on sm_86/89/120.
MMQ_PIPE_KERNEL_DYNAMIC_BLOCKS(mmq_c1_pipe64, 64, 128, 64, false, 2)
MMQ_PIPE_KERNEL_BLOCKS(mmq_c1_pipe32, 32, 128, 64, false, 2, false)
MMQ_PIPE_KERNEL_BLOCKS(mmq_c1_pipe32_splitk, 32, 128, 64, true, 2, false)

// Dedicated zero-spill, multi-block/SM dense int8-fast MMQ kernels (static shared memory <= 48 KB):
// - mmq_q4_pipe64:    Q4_K, BN=64, KS=128, 2 blocks/SM (16 warps/SM), cp.async + ldmatrix, 0 spills
// - mmq_q4_pipe64_b3: Q4_K, BN=64, KS=64,  3 blocks/SM (24 warps/SM), cp.async + ldmatrix, 0 spills
// - mmq_q6_fast64_b3: Q6_K, BN=64, KS=64,  3 blocks/SM (24 warps/SM), ldmatrix, 0 spills
// - mmq_q8_fast64_b3: Q8_0, BN=64, KS=64,  3 blocks/SM (24 warps/SM), ldmatrix, 0 spills
extern "C" __global__ void __launch_bounds__(256, 2)
mmq_q4_pipe64(const u8 *weights, const signed char *values, const float *scales,
              const int *sums, float *output, int width, int rows, int tokens,
              const int *groups, int used, int grouped, int assignment_major, int *status) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) MmqPipeShared<64, 128> sh;
    mmq_pipe_q4<64, 128, false>(weights, values, scales, sums, output, width, rows, tokens,
                                groups, used, grouped, assignment_major, status, sh);
#else
    if (threadIdx.x == 0) atomicOr(status, 16);
#endif
}

extern "C" __global__ void __launch_bounds__(256, 3)
mmq_q4_pipe64_b3(const u8 *weights, const signed char *values, const float *scales,
                 const int *sums, float *output, int width, int rows, int tokens,
                 const int *groups, int used, int grouped, int assignment_major, int *status) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) MmqPipeShared<64, 64> sh;
    mmq_pipe_q4<64, 64, false>(weights, values, scales, sums, output, width, rows, tokens,
                               groups, used, grouped, assignment_major, status, sh);
#else
    if (threadIdx.x == 0) atomicOr(status, 16);
#endif
}

struct __align__(16) MmqQ6PipeShared64 {
    unsigned int wq[128][20];
    unsigned int xq[2][64][20];
    unsigned int hdr[128][2];
    float xs[2][64][2];
};

extern "C" __global__ void __launch_bounds__(256, 2)
mmq_q6_fast64_b3(const u8 *weights, const signed char *values, const float *scales,
                 float *output, int width, int rows, int tokens, int *status) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) MmqQ6PipeShared64 sh;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int group = lane >> 2, thread = lane & 3;
    int first_row = blockIdx.x * 128, first_tok = blockIdx.y * 64;
    int warp_row = (warp >> 1) * 32, warp_token = (warp & 1) * 32;
    float acc[2][4][4];
    #pragma unroll
    for (int m = 0; m < 2; m++)
        #pragma unroll
        for (int n = 0; n < 4; n++)
            #pragma unroll
            for (int i = 0; i < 4; i++) acc[m][n][i] = 0.0f;

    unsigned int wraw[8][2];
    unsigned int praw = 0u;

    auto issue_x = [&](int stage, int k) {
        int t = tid >> 2, c = tid & 3, tok = first_tok + t;
        mmq_copy(&sh.xq[stage][t][c * 4], values + (u64)(tok < tokens ? tok : 0) * width + k + c * 16, tok < tokens, 16);
        if (tid < 64) {
            int tk = first_tok + tid;
            mmq_copy(sh.xs[stage][tid], scales + ((u64)(tk < tokens ? tk : 0) * width + k) / 32, tk < tokens, 8);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    auto fetch_w = [&](int k) {
        int sub = k & 255;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int index = tid + j * 256, row = index >> 4, pack = index & 15;
            wraw[j][0] = 0u;
            wraw[j][1] = 0u;
            if (first_row + row < rows) {
                const u8 *p = weights + (((u64)(first_row + row) * width + k) >> 8) * 210;
                int i = sub + (pack << 2), ph = i >> 7, col = i & 31, pq = (i & 127) >> 5;
                const unsigned short *lo = (const unsigned short *)(p + ph * 64 + col + (pq & 1) * 32);
                const unsigned short *hi = (const unsigned short *)(p + 128 + ph * 32 + col);
                wraw[j][0] = (unsigned int)lo[0] | ((unsigned int)lo[1] << 16);
                wraw[j][1] = (unsigned int)hi[0] | ((unsigned int)hi[1] << 16);
            }
        }
        {
            int row = tid >> 1, g = tid & 1;
            praw = 0u;
            if (first_row + row < rows) {
                const u8 *p = weights + (((u64)(first_row + row) * width + k) >> 8) * 210;
                praw = (unsigned int)(*(const unsigned short *)(p + 208))
                    | ((unsigned int)(*(const unsigned short *)(p + 192 + (sub >> 4) + 2 * g)) << 16);
            }
        }
    };

    auto store_w = [&](int k) {
        int sub = k & 255;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int index = tid + j * 256, row = index >> 4, pack = index & 15;
            int i = sub + (pack << 2), pq = (i & 127) >> 5;
            unsigned int bits = ((wraw[j][0] >> (4 * (pq >> 1))) & 0x0f0f0f0fu)
                | (((wraw[j][1] >> (2 * pq)) & 0x03030303u) << 4);
            sh.wq[row][pack] = (bits + 0x60606060u) ^ 0x80808080u;
        }
        sh.hdr[tid >> 1][tid & 1] = praw;
    };

    issue_x(0, 0);
    fetch_w(0);
    store_w(0);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    int steps = width / 64;
    for (int step = 0; step < steps; step++) {
        int stage = step & 1, k = step * 64;
        bool more = step + 1 < steps;
        if (more) {
            issue_x(stage ^ 1, k + 64);
            fetch_w(k + 64);
        }
        #pragma unroll 1
        for (int g = 0; g < 2; g++) {
            unsigned int a_both[2][4];
            float coef[2][2][2];
            #pragma unroll
            for (int m = 0; m < 2; m++) {
                mmq_ldmatrix4(a_both[m], &sh.wq[warp_row + m * 16 + (lane & 15)][g * 8 + (lane >> 4) * 4]);
                int r = warp_row + m * 16 + group;
                #pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    unsigned int hraw = sh.hdr[r + 8 * hh][g];
                    float d = half_value_bits(hraw & 0xffffu);
                    unsigned int sc2 = hraw >> 16;
                    coef[m][hh][0] = d * (float)(signed char)(sc2 & 255);
                    coef[m][hh][1] = d * (float)(signed char)(sc2 >> 8);
                }
            }
            #pragma unroll
            for (int n = 0; n < 4; n += 2) {
                int tb = warp_token + n * 8;
                unsigned int bx[4];
                mmq_ldmatrix4(bx, &sh.xq[stage][tb + (lane >> 4) * 8 + (lane & 7)][g * 8 + ((lane >> 3) & 1) * 4]);
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    int t0 = tb + u * 8 + thread * 2;
                    float s0 = sh.xs[stage][t0][g], s1 = sh.xs[stage][t0 + 1][g];
                    #pragma unroll
                    for (int half = 0; half < 2; half++) {
                        unsigned int b0 = bx[2 * u + half];
                        #pragma unroll
                        for (int m = 0; m < 2; m++) {
                            int dot[4] = {0, 0, 0, 0};
                            residual_mma_group<14>(a_both[m][2 * half], a_both[m][2 * half + 1], 0u, 0u, b0, 0u, dot);
                            acc[m][n + u][0] += coef[m][0][half] * ((float)dot[0] * s0);
                            acc[m][n + u][1] += coef[m][0][half] * ((float)dot[1] * s1);
                            acc[m][n + u][2] += coef[m][1][half] * ((float)dot[2] * s0);
                            acc[m][n + u][3] += coef[m][1][half] * ((float)dot[3] * s1);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (more) {
            store_w(k + 64);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }
    #pragma unroll
    for (int m = 0; m < 2; m++)
        #pragma unroll
        for (int n = 0; n < 4; n++)
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int row = first_row + warp_row + m * 16 + group + (i / 2) * 8;
                int tok = first_tok + warp_token + n * 8 + thread * 2 + (i & 1);
                if (row < rows && tok < tokens) {
                    float res = acc[m][n][i];
                    if (!isfinite(res)) atomicOr(status, 4);
                    output[(u64)tok * rows + row] = res;
                }
            }
#else
    if (threadIdx.x == 0) atomicOr(status, 16);
#endif
}

// Dynamic shared bytes of mmq_c1_pipe128, mmq_c1_pipe128_splitk, mmq_c1_pipe64.
extern "C" __global__ void mmq_dynamic_shared(int *bytes) {
    bytes[0] = (int)MMQ_PIPE_SIZE(128, 64, 64);
    bytes[1] = (int)MMQ_PIPE_SIZE(128, 64, 64);
    bytes[2] = (int)MMQ_PIPE_SIZE(64, 128, 64);
}

// Sums gridDim-z partials of a split-K MMQ in a fixed order (deterministic).
extern "C" __global__ void mmq_splitk_reduce(const float *partials, float *output, int count,
                                             int splits, int *status) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float sum = partials[i];
    for (int s = 1; s < splits; s++) sum += partials[(u64)s * count + i];
    if (!isfinite(sum)) atomicOr(status, 4);
    output[i] = sum;
}

extern "C" __global__ void quantize32_q8(const float *x, signed char *q, float *scales,
                                         int *sums, int count, int *status) {
    residual_quantize32_precise<1>(x, q, scales, sums, count, status);
}

// swiglu (same expression) fused with quantize32_q8 for the down-projection input:
// the activated values never reach global memory. count % 32 == 0.
extern "C" __global__ void swiglu_quantize32_q8(const float *gate, const float *up, signed char *q,
                                                float *scales, int *sums, int count, int *status) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x % 32;
    if (i >= count) return;
    float g = gate[i];
    float x = g / (1.0f + expf(-g)) * up[i];
    if (__any_sync(0xffffffff, !isfinite(x))) {
        atomicOr(status, 1);
        return;
    }
    float maximum = fabsf(x);
    for (int stride = 16; stride > 0; stride /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, stride));
    float d = maximum == 0.0f ? 0.0f : fmaxf(__fdiv_rn(maximum, 127.0f), __uint_as_float(1));
    int value = d == 0.0f ? 0 : max(-127, min(127, __float2int_rn(__fdiv_rn(x, d))));
    q[i] = (signed char)value;
    for (int stride = 16; stride > 0; stride /= 2)
        value += __shfl_down_sync(0xffffffff, value, stride);
    if (lane == 0) {
        scales[i / 32] = d;
        sums[i / 32] = value;
    }
}

// Gemma 4 GeGLU (tanh approx) fused with quantize32_q8 for the down-projection input:
// the activated values never reach global memory. count % 32 == 0.
extern "C" __global__ void geglu_quantize32_q8(const float *gate, const float *up, signed char *q,
                                               float *scales, int *sums, int count, int *status) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x % 32;
    if (i >= count) return;
    float g = gate[i];
    float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
    float x = 0.5f * g * (1.0f + tanhf(inner)) * up[i];
    if (__any_sync(0xffffffff, !isfinite(x))) {
        atomicOr(status, 1);
        return;
    }
    float maximum = fabsf(x);
    for (int stride = 16; stride > 0; stride /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, stride));
    float d = maximum == 0.0f ? 0.0f : fmaxf(__fdiv_rn(maximum, 127.0f), __uint_as_float(1));
    int value = d == 0.0f ? 0 : max(-127, min(127, __float2int_rn(__fdiv_rn(x, d))));
    q[i] = (signed char)value;
    for (int stride = 16; stride > 0; stride /= 2)
        value += __shfl_down_sync(0xffffffff, value, stride);
    if (lane == 0) {
        scales[i / 32] = d;
        sums[i / 32] = value;
    }
}

// Sigmoid / SiLU gate (qwen35_gate_gqa) fused with quantize32_q8 for attention output projection.
// count % 32 == 0.
extern "C" __global__ void sigmoid_gate_quantize32_q8(const float *src, const float *gate,
                                                      signed char *q, float *scales, int *sums,
                                                      int count, int silu, int *status) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x % 32;
    if (i >= count) return;
    float g = gate[i];
    float x = src[i] * ((silu ? g : 1.0f) / (1.0f + expf(-g)));
    if (__any_sync(0xffffffff, !isfinite(x))) {
        atomicOr(status, 1);
        return;
    }
    float maximum = fabsf(x);
    for (int stride = 16; stride > 0; stride /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, stride));
    float d = maximum == 0.0f ? 0.0f : fmaxf(__fdiv_rn(maximum, 127.0f), __uint_as_float(1));
    int value = d == 0.0f ? 0 : max(-127, min(127, __float2int_rn(__fdiv_rn(x, d))));
    q[i] = (signed char)value;
    for (int stride = 16; stride > 0; stride /= 2)
        value += __shfl_down_sync(0xffffffff, value, stride);
    if (lane == 0) {
        scales[i / 32] = d;
        sums[i / 32] = value;
    }
}

// Two residual s8 planes per 32-value warp block with integer-related scales:
// d1 = max|x| / 127, q1 = round(x / d1), r = x - d1 * q1, K = floor(127 * d1 / max|r|)
// clamped to [1, 32768] (so |q2| <= 127), d = d1 / K, q2 = round(r / d).
// x ~ d * (K * q1 + q2): within K / (K + 1) of the adaptive two-component residual,
// which matters for blocks with large outliers (a uniform int16 code measured
// max_abs 1.05 on real text, a power-of-two factor 0.19).
// q[i] = q1, q[count + i] = q2; scales[2b] = d; sums[2b] = sum of K * q1 + q2,
// sums[2b + 1] = K for block b = i / 32. count % 32 == 0.
#define MMQ_PAIR_FACTOR_MAX 32768
template<int FactorMax>
__device__ __forceinline__ void quantize32_residual_pair_impl(const float *x, signed char *q,
                                                              float *scales, int *sums,
                                                              int count, int *status) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x % 32;
    if (i >= count) return;
    float value = x[i];
    if (__any_sync(0xffffffff, !isfinite(value))) {
        if (lane == 0) atomicOr(status, 1);
        return;
    }
    float maximum = fabsf(value);
    for (int stride = 16; stride > 0; stride /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, stride));
    float d1 = maximum == 0.0f ? 0.0f : fmaxf(__fdiv_rn(maximum, 127.0f), __uint_as_float(1));
    int q1 = d1 == 0.0f ? 0 : max(-127, min(127, __float2int_rn(__fdiv_rn(value, d1))));
    float r = fmaf(-d1, (float)q1, value);
    float rmax = fabsf(r);
    for (int stride = 16; stride > 0; stride /= 2)
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffff, rmax, stride));
    int factor = FactorMax;
    if (rmax > 0.0f) {
        float ratio = __fdiv_rn(127.0f * d1, rmax);
        factor = ratio >= (float)FactorMax ? FactorMax : max(1, (int)ratio);
    }
    float d = __fdiv_rn(d1, (float)factor);
    int q2 = d == 0.0f ? 0 : max(-127, min(127, __float2int_rn(__fdiv_rn(r, d))));
    q[i] = (signed char)q1;
    q[count + i] = (signed char)q2;
    int code = q1 * factor + q2;
    for (int stride = 16; stride > 0; stride /= 2) code += __shfl_down_sync(0xffffffff, code, stride);
    if (lane == 0) {
        scales[2 * (i / 32)] = d;
        scales[2 * (i / 32) + 1] = 0.0f;
        sums[2 * (i / 32)] = code;
        sums[2 * (i / 32) + 1] = factor;
    }
}

extern "C" __global__ void quantize32_residual_pair(const float *x, signed char *q,
                                                    float *scales, int *sums, int count,
                                                    int *status) {
    quantize32_residual_pair_impl<MMQ_PAIR_FACTOR_MAX>(x, q, scales, sums, count, status);
}

// For Q8_0 weights (|w| <= 127): |dot1| <= 32 * 127 * 127 = 516128, so K <= 4096 keeps
// K * dot1 + dot2 <= 516128 * 4097 < 2^31 (32768 overflows the integer accumulator).
extern "C" __global__ void quantize32_residual_pair_q8w(const float *x, signed char *q,
                                                        float *scales, int *sums, int count,
                                                        int *status) {
    quantize32_residual_pair_impl<4096>(x, q, scales, sums, count, status);
}

// int8-fast: per-head RMS norm (head_norm) fused with rotary (rotary): one block of
// dim / 2 threads per head row, one rotary pair per thread. grid = rows of n tokens
// x (width / dim) heads; dim / 2 <= 1024 and a multiple of 32.
extern "C" __global__ void head_norm_rotary(float *x, const u8 *w, int dim, float epsilon,
                                            int width, int position, float base, int neox) {
    __shared__ float partial[32];
    int heads = width / dim, token = blockIdx.x / heads, pair = threadIdx.x;
    x += (u64)blockIdx.x * dim;
    const float *weight = (const float *)w;
    int a = neox ? pair : 2 * pair, b = neox ? pair + dim / 2 : 2 * pair + 1;
    float u = x[a], v = x[b];
    float sum = u * u + v * v;
    for (int stride = 16; stride > 0; stride /= 2) sum += __shfl_xor_sync(0xffffffff, sum, stride);
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int i = 0; i < (int)blockDim.x / 32; i++) sum += partial[i];
    float inverse = 1.0f / sqrtf(sum / (float)dim + epsilon);
    u *= inverse * weight[a];
    v *= inverse * weight[b];
    float angle = (float)(position + token) * powf(base, -(float)(2 * pair) / (float)dim);
    float sine = sinf(angle), cosine = cosf(angle);
    x[a] = u * cosine - v * sine;
    x[b] = u * sine + v * cosine;
}

// -----------------------------------------------------------------------------
// Zero-spill XOR-swizzled multi-CTA/SM INT8 Tensor-Core MMQ v2 + float4 xds quantizers
// -----------------------------------------------------------------------------
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint4 mmq_load_u4_align2(const u8 *ptr) {
    u64 addr = (u64)ptr;
    const uint2 *p8 = reinterpret_cast<const uint2 *>(addr & ~7ULL);
    uint2 c0 = __ldg(p8);
    uint2 c1 = __ldg(p8 + 1);
    uint2 c2 = __ldg(p8 + 2);
    unsigned int w0, w1, w2, w3, w4;
    if (addr & 4ULL) {
        w0 = c0.y; w1 = c1.x; w2 = c1.y; w3 = c2.x; w4 = c2.y;
    } else {
        w0 = c0.x; w1 = c0.y; w2 = c1.x; w3 = c1.y; w4 = c2.x;
    }
    unsigned int sh = (unsigned int)(addr & 2ULL) << 3;
    return make_uint4(
        __funnelshift_r(w0, w1, sh),
        __funnelshift_r(w1, w2, sh),
        __funnelshift_r(w2, w3, sh),
        __funnelshift_r(w3, w4, sh));
}

template<int BN>
struct __align__(16) MmqQ4FastShared {
    unsigned int w[2][128][8];
    uint4 header[2][128];
    unsigned int x[2][BN][16];
    float2 xds[2][BN][2];
};

template<int BN>
__device__ __forceinline__ void mmq_q4_fast_v2_impl(
    const u8 *weights, const signed char *values, const float2 *xds_gl,
    float *output, int width, int rows, int tokens, MmqQ4FastShared<BN> &sh) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, thread = lane & 3;
    const int m_tiles = (int)gridDim.x, n_tiles = (int)gridDim.y;
    const int bid = (int)blockIdx.y * m_tiles + (int)blockIdx.x;
    const int group_blocks = 8 * n_tiles;
    const int group_id = bid / group_blocks;
    const int first_m = group_id * 8;
    const int gs = min(m_tiles - first_m, 8);
    const int rem = bid - group_id * group_blocks;
    const int first_row = (first_m + (rem % gs)) * 128;
    const int first_tok = (rem / gs) * BN;

    constexpr int WM = BN == 128 ? 4 : 2;
    constexpr int WN = 4;
    const int warp_row = BN == 128 ? (warp & 1) * 64 : (warp >> 1) * 32;
    const int warp_token = BN == 128 ? (warp >> 1) * 32 : (warp & 1) * 32;

    float acc[WM][WN][4];
    #pragma unroll
    for (int m = 0; m < WM; m++)
        #pragma unroll
        for (int n = 0; n < WN; n++)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    auto issue = [&](int stage, int k) {
        {
            int row = tid >> 1, c16 = tid & 1;
            bool valid = first_row + row < rows;
            const u8 *p = weights + (((u64)(first_row + (valid ? row : 0)) * width + k) >> 8) * 144;
            int swz = c16 ^ ((row >> 2) & 1);
            mmq_copy(&sh.w[stage][row][swz * 4], p + 16 + ((k & 255) >> 1) + c16 * 16, valid, 16);
        }
        if (tid < 128) {
            bool valid = first_row + tid < rows;
            const u8 *p = weights + (((u64)(first_row + (valid ? tid : 0)) * width + k) >> 8) * 144;
            mmq_copy(&sh.header[stage][tid], p, valid, 16);
        }
        #pragma unroll
        for (int j = 0; j < (BN * 4) / 256; j++) {
            int i = tid + j * 256, t = i >> 2, c16 = i & 3;
            int tok = first_tok + t;
            bool ok = tok < tokens;
            int swz = c16 ^ ((t >> 1) & 3);
            mmq_copy(&sh.x[stage][t][swz * 4], values + (u64)(ok ? tok : 0) * width + k + c16 * 16, ok, 16);
        }
        for (int t = tid; t < BN; t += 256) {
            int tok = first_tok + t;
            bool ok = tok < tokens;
            mmq_copy(sh.xds[stage][t], xds_gl + (((u64)(ok ? tok : 0) * width + k) >> 5), ok, 16);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    const int k_span = width / (int)gridDim.z;
    int k = (int)blockIdx.z * k_span;
    const int k_end = k + k_span;
    int stage = 0;
    issue(0, k);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    for (; k < k_end; k += 64, stage ^= 1) {
        bool more = k + 64 < k_end;
        if (more) issue(stage ^ 1, k + 64);

        #pragma unroll 1
        for (int g = 0; g < 2; g++) {
            int gi = ((k & 255) >> 5) + g;
            int shift = g * 4, sh8 = 8 * (gi & 3);
            unsigned int a[WM][4];
            float coef[WM][2], mins[WM][2];
            #pragma unroll
            for (int m = 0; m < WM; m++) {
                int r_ld = warp_row + m * 16 + (lane & 15);
                int swz = (lane >> 4) ^ ((r_ld >> 2) & 1);
                mmq_ldmatrix4(a[m], &sh.w[stage][r_ld][swz * 4]);
                #pragma unroll
                for (int i = 0; i < 4; i++) a[m][i] = (a[m][i] >> shift) & 0x0f0f0f0fu;
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    uint4 hdr = sh.header[stage][warp_row + m * 16 + h * 8 + group];
                    int b_lo = (int)((hdr.y >> sh8) & 255u);
                    int b_mi = (int)((hdr.z >> sh8) & 255u);
                    int b_hi = (int)((hdr.w >> sh8) & 255u);
                    int sc = gi < 4 ? (b_lo & 63) : ((b_hi & 15) | ((b_lo >> 6) << 4));
                    int mn = gi < 4 ? (b_mi & 63) : ((b_hi >> 4) | ((b_mi >> 6) << 4));
                    coef[m][h] = half_value_bits(hdr.x & 0xffffu) * (float)sc;
                    mins[m][h] = -half_value_bits(hdr.x >> 16) * (float)mn;
                }
            }
            #pragma unroll
            for (int n = 0; n < 4; n += 2) {
                int tb = warp_token + n * 8;
                int t_ld = tb + (lane >> 4) * 8 + (lane & 7);
                int x_c16 = (g * 2 + ((lane >> 3) & 1)) ^ ((t_ld >> 1) & 3);
                unsigned int bx[4];
                mmq_ldmatrix4(bx, &sh.x[stage][t_ld][x_c16 * 4]);
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    int t0 = tb + u * 8 + thread * 2;
                    float2 ds0 = sh.xds[stage][t0][g];
                    float2 ds1 = sh.xds[stage][t0 + 1][g];
                    unsigned int b0 = bx[2 * u], b1 = bx[2 * u + 1];
                    #pragma unroll
                    for (int m = 0; m < WM; m++) {
                        int dot[4] = {0, 0, 0, 0};
                        residual_mma_group<12>(a[m][0], a[m][1], a[m][2], a[m][3], b0, b1, dot);
                        acc[m][n + u][0] = fmaf(coef[m][0], (float)dot[0] * ds0.x, fmaf(mins[m][0], ds0.y, acc[m][n + u][0]));
                        acc[m][n + u][1] = fmaf(coef[m][0], (float)dot[1] * ds1.x, fmaf(mins[m][0], ds1.y, acc[m][n + u][1]));
                        acc[m][n + u][2] = fmaf(coef[m][1], (float)dot[2] * ds0.x, fmaf(mins[m][1], ds0.y, acc[m][n + u][2]));
                        acc[m][n + u][3] = fmaf(coef[m][1], (float)dot[3] * ds1.x, fmaf(mins[m][1], ds1.y, acc[m][n + u][3]));
                    }
                }
            }
        }
        if (more) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < WM; m++)
        #pragma unroll
        for (int n = 0; n < WN; n++)
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int row = first_row + warp_row + m * 16 + group + (i / 2) * 8;
                int tok = first_tok + warp_token + n * 8 + thread * 2 + (i & 1);
                if (row < rows && tok < tokens) {
                    if (gridDim.z == 1) output[(u64)tok * rows + row] = acc[m][n][i];
                    else atomicAdd(&output[(u64)tok * rows + row], acc[m][n][i]);
                }
            }
}

template<int BN>
struct __align__(16) MmqQ6FastShared {
    unsigned int wq[2][128][16];
    unsigned int xq[2][BN][16];
    unsigned int hdr[2][128][2];
    float xs[2][BN][2];
};

template<int BN>
__device__ __forceinline__ void mmq_q6_fast_v2_impl(
    const u8 *weights, const signed char *values, const float2 *xds_gl,
    float *output, int width, int rows, int tokens, MmqQ6FastShared<BN> &sh) {
    constexpr int WM = BN == 128 ? 4 : 2;
    constexpr int WN = 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, thread = lane & 3;
    const int m_tiles = (int)gridDim.x, n_tiles = (int)gridDim.y;
    const int bid = (int)blockIdx.y * m_tiles + (int)blockIdx.x;
    const int group_blocks = 8 * n_tiles;
    const int group_id = bid / group_blocks;
    const int first_m = group_id * 8;
    const int gs = min(m_tiles - first_m, 8);
    const int rem = bid - group_id * group_blocks;
    const int first_row = (first_m + (rem % gs)) * 128;
    const int first_tok = (rem / gs) * BN;
    const int warp_row = BN == 128 ? (warp & 1) * 64 : (warp >> 1) * 32;
    const int warp_token = BN == 128 ? (warp >> 1) * 32 : (warp & 1) * 32;

    float acc[WM][WN][4];
    #pragma unroll
    for (int m = 0; m < WM; m++)
        #pragma unroll
        for (int n = 0; n < WN; n++)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    const int w_row = tid >> 1, w_half = tid & 1;

    auto issue_x = [&](int stage, int k) {
        #pragma unroll
        for (int j = 0; j < (BN * 4) / 256; j++) {
            int i = tid + j * 256, t = i >> 2, c16 = i & 3;
            int tok = first_tok + t;
            bool ok = tok < tokens;
            int swz = c16 ^ ((t >> 1) & 3);
            mmq_copy(&sh.xq[stage][t][swz * 4], values + (u64)(ok ? tok : 0) * width + k + c16 * 16, ok, 16);
        }
        for (int t = tid; t < BN; t += 256) {
            int tok = first_tok + t;
            float s0 = 0.0f, s1 = 0.0f;
            if (tok < tokens) {
                const float2 *pds = xds_gl + (((u64)tok * width + k) >> 5);
                s0 = __ldg(&pds[0].x);
                s1 = __ldg(&pds[1].x);
            }
            sh.xs[stage][t][0] = s0;
            sh.xs[stage][t][1] = s1;
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    auto fetch_and_store_w = [&](int stage, int k) {
        uint4 w_lo0 = make_uint4(0u, 0u, 0u, 0u), w_lo1 = w_lo0, w_hi = w_lo0;
        unsigned int praw = 0u;
        if (first_row + w_row < rows) {
            const u8 *p = weights + (((u64)(first_row + w_row) * width + k) >> 8) * 210;
            int sub = k & 255, ph = sub >> 7, col0 = w_half * 16;
            w_lo0 = mmq_load_u4_align2(p + ph * 64 + col0);
            w_lo1 = mmq_load_u4_align2(p + ph * 64 + 32 + col0);
            w_hi  = mmq_load_u4_align2(p + 128 + ph * 32 + col0);
            praw = (unsigned int)(*(const unsigned short *)(p + 208))
                 | ((unsigned int)(*(const unsigned short *)(p + 192 + (sub >> 4) + 2 * w_half)) << 16);
        }
        int pq0 = (k & 127) >> 5;
        int lsh = 4 * (pq0 >> 1), hsh0 = 2 * pq0, hsh1 = hsh0 + 2;
        auto pack4 = [](uint4 lo, uint4 hi, int ls, int hs) {
            unsigned int r0 = (((lo.x >> ls) & 0x0f0f0f0fu) | (((hi.x >> hs) & 0x03030303u) << 4));
            unsigned int r1 = (((lo.y >> ls) & 0x0f0f0f0fu) | (((hi.y >> hs) & 0x03030303u) << 4));
            unsigned int r2 = (((lo.z >> ls) & 0x0f0f0f0fu) | (((hi.z >> hs) & 0x03030303u) << 4));
            unsigned int r3 = (((lo.w >> ls) & 0x0f0f0f0fu) | (((hi.w >> hs) & 0x03030303u) << 4));
            return make_uint4((r0 + 0x60606060u) ^ 0x80808080u,
                              (r1 + 0x60606060u) ^ 0x80808080u,
                              (r2 + 0x60606060u) ^ 0x80808080u,
                              (r3 + 0x60606060u) ^ 0x80808080u);
        };
        int rswz = (w_row >> 1) & 3;
        *reinterpret_cast<uint4 *>(&sh.wq[stage][w_row][(w_half ^ rswz) * 4]) = pack4(w_lo0, w_hi, lsh, hsh0);
        *reinterpret_cast<uint4 *>(&sh.wq[stage][w_row][((2 + w_half) ^ rswz) * 4]) = pack4(w_lo1, w_hi, lsh, hsh1);
        sh.hdr[stage][w_row][w_half] = praw;
    };

    const int k_span = width / (int)gridDim.z;
    int k = (int)blockIdx.z * k_span;
    const int k_end = k + k_span;
    int stage = 0;
    issue_x(0, k);
    fetch_and_store_w(0, k);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    for (; k < k_end; k += 64, stage ^= 1) {
        bool more = k + 64 < k_end;
        if (more) {
            issue_x(stage ^ 1, k + 64);
            fetch_and_store_w(stage ^ 1, k + 64);
        }

        #pragma unroll 1
        for (int g = 0; g < 2; g++) {
            #pragma unroll
            for (int n = 0; n < 4; n += 2) {
                int tb = warp_token + n * 8;
                int t_ld = tb + (lane >> 4) * 8 + (lane & 7);
                int x_c16 = (g * 2 + ((lane >> 3) & 1)) ^ ((t_ld >> 1) & 3);
                unsigned int bx[4];
                mmq_ldmatrix4(bx, &sh.xq[stage][t_ld][x_c16 * 4]);
                #pragma unroll
                for (int m = 0; m < WM; m++) {
                    int r_ld = warp_row + m * 16 + (lane & 15);
                    int w_c16 = (g * 2 + (lane >> 4)) ^ ((r_ld >> 1) & 3);
                    unsigned int a_both[4];
                    mmq_ldmatrix4(a_both, &sh.wq[stage][r_ld][w_c16 * 4]);
                    int r = warp_row + m * 16 + group;
                    unsigned int h0 = sh.hdr[stage][r][g], h1 = sh.hdr[stage][r + 8][g];
                    float d0 = half_value_bits(h0 & 0xffffu), d1 = half_value_bits(h1 & 0xffffu);
                    int sc00 = (int)(signed char)((h0 >> 16) & 255u), sc01 = (int)(signed char)(h0 >> 24);
                    int sc10 = (int)(signed char)((h1 >> 16) & 255u), sc11 = (int)(signed char)(h1 >> 24);
                    #pragma unroll
                    for (int u = 0; u < 2; u++) {
                        int t0 = tb + u * 8 + thread * 2;
                        float s0 = sh.xs[stage][t0][g], s1 = sh.xs[stage][t0 + 1][g];
                        unsigned int b0 = bx[2 * u], b1 = bx[2 * u + 1];
                        int dot0[4] = {0, 0, 0, 0}, dot1[4] = {0, 0, 0, 0};
                        residual_mma_group<14>(a_both[0], a_both[1], 0u, 0u, b0, 0u, dot0);
                        residual_mma_group<14>(a_both[2], a_both[3], 0u, 0u, b1, 0u, dot1);
                        int id0 = sc00 * dot0[0] + sc01 * dot1[0];
                        int id1 = sc00 * dot0[1] + sc01 * dot1[1];
                        int id2 = sc10 * dot0[2] + sc11 * dot1[2];
                        int id3 = sc10 * dot0[3] + sc11 * dot1[3];
                        acc[m][n + u][0] = fmaf(d0, (float)id0 * s0, acc[m][n + u][0]);
                        acc[m][n + u][1] = fmaf(d0, (float)id1 * s1, acc[m][n + u][1]);
                        acc[m][n + u][2] = fmaf(d1, (float)id2 * s0, acc[m][n + u][2]);
                        acc[m][n + u][3] = fmaf(d1, (float)id3 * s1, acc[m][n + u][3]);
                    }
                }
            }
        }
        if (more) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < WM; m++)
        #pragma unroll
        for (int n = 0; n < WN; n++)
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int row = first_row + warp_row + m * 16 + group + (i / 2) * 8;
                int tok = first_tok + warp_token + n * 8 + thread * 2 + (i & 1);
                if (row < rows && tok < tokens) {
                    if (gridDim.z == 1) output[(u64)tok * rows + row] = acc[m][n][i];
                    else atomicAdd(&output[(u64)tok * rows + row], acc[m][n][i]);
                }
            }
}
#endif

extern "C" __global__ void __launch_bounds__(256, 3)
mmq_q4_fast64_v2(const u8 *w, const signed char *v, const float2 *ds, float *y,
                 int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) MmqQ4FastShared<64> sh;
    mmq_q4_fast_v2_impl<64>(w, v, ds, y, width, rows, tokens, sh);
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2)
mmq_q4_fast128_v2(const u8 *w, const signed char *v, const float2 *ds, float *y,
                  int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) MmqQ4FastShared<128> sh;
    mmq_q4_fast_v2_impl<128>(w, v, ds, y, width, rows, tokens, sh);
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2)
mmq_q6_fast64_v2(const u8 *w, const signed char *v, const float2 *ds, float *y,
                 int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) MmqQ6FastShared<64> sh;
    mmq_q6_fast_v2_impl<64>(w, v, ds, y, width, rows, tokens, sh);
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2)
mmq_q6_fast128_v2(const u8 *w, const signed char *v, const float2 *ds, float *y,
                  int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) MmqQ6FastShared<128> sh;
    mmq_q6_fast_v2_impl<128>(w, v, ds, y, width, rows, tokens, sh);
#endif
}

// Fast 8-lane float4 q8_1 quantizer writing packed {d, d * sum_q} float2 metadata.
// Grid: (ceil(count / 1024), 1, 1), Block: 256. Requires count % 32 == 0.
__device__ __forceinline__ void mmq_store_q8_xds_sub8(
    float4 v, unsigned int *q4_out, float2 *xds_out, u64 idx4) {
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    float d = mx > 0.0f ? (mx * (1.0f / 127.0f)) : 0.0f;
    float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
    q4_out[idx4] = ((unsigned int)(q0 & 0xff))
                 | ((unsigned int)(q1 & 0xff) << 8)
                 | ((unsigned int)(q2 & 0xff) << 16)
                 | ((unsigned int)(q3 & 0xff) << 24);
    int s = q0 + q1 + q2 + q3;
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    if ((threadIdx.x & 7) == 0) {
        xds_out[idx4 >> 3] = make_float2(d, d * (float)s);
    }
}

extern "C" __global__ void __launch_bounds__(256)
quantize32_q8_xds(const float *x, signed char *q, float2 *xds, int count) {
    u64 idx4 = (u64)blockIdx.x * 256 + threadIdx.x;
    if (idx4 >= ((u64)count >> 2)) return;
    float4 v = reinterpret_cast<const float4 *>(x)[idx4];
    mmq_store_q8_xds_sub8(v, reinterpret_cast<unsigned int *>(q), xds, idx4);
}

extern "C" __global__ void __launch_bounds__(256)
swiglu_quantize32_q8_xds(const float *gate, const float *up, signed char *q, float2 *xds, int count) {
    u64 idx4 = (u64)blockIdx.x * 256 + threadIdx.x;
    if (idx4 >= ((u64)count >> 2)) return;
    float4 gv = reinterpret_cast<const float4 *>(gate)[idx4];
    float4 uv = reinterpret_cast<const float4 *>(up)[idx4];
    auto act = [](float g, float u) { return (g / (1.0f + expf(-g))) * u; };
    float4 v = make_float4(act(gv.x, uv.x), act(gv.y, uv.y), act(gv.z, uv.z), act(gv.w, uv.w));
    mmq_store_q8_xds_sub8(v, reinterpret_cast<unsigned int *>(q), xds, idx4);
}

extern "C" __global__ void __launch_bounds__(256)
geglu_quantize32_q8_xds(const float *gate, const float *up, signed char *q, float2 *xds, int count) {
    u64 idx4 = (u64)blockIdx.x * 256 + threadIdx.x;
    if (idx4 >= ((u64)count >> 2)) return;
    float4 gv = reinterpret_cast<const float4 *>(gate)[idx4];
    float4 uv = reinterpret_cast<const float4 *>(up)[idx4];
    auto act = [](float g, float u) {
        return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    };
    float4 v = make_float4(act(gv.x, uv.x), act(gv.y, uv.y), act(gv.z, uv.z), act(gv.w, uv.w));
    mmq_store_q8_xds_sub8(v, reinterpret_cast<unsigned int *>(q), xds, idx4);
}

extern "C" __global__ void __launch_bounds__(256)
sigmoid_gate_quantize32_q8_xds(const float *src, const float *gate, signed char *q, float2 *xds,
                               int count, int silu) {
    u64 idx4 = (u64)blockIdx.x * 256 + threadIdx.x;
    if (idx4 >= ((u64)count >> 2)) return;
    float4 sv = reinterpret_cast<const float4 *>(src)[idx4];
    float4 gv = reinterpret_cast<const float4 *>(gate)[idx4];
    auto act = [&](float s, float g) { return s * ((silu ? g : 1.0f) / (1.0f + expf(-g))); };
    float4 v = make_float4(act(sv.x, gv.x), act(sv.y, gv.y), act(sv.z, gv.z), act(sv.w, gv.w));
    mmq_store_q8_xds_sub8(v, reinterpret_cast<unsigned int *>(q), xds, idx4);
}

// Persistent 2-CTA/SM deterministic Stream-K INT8 Tensor-Core GEMMs (128x128 tiles)
// + deterministic fixup: eliminates multi-wave tail under-utilization on 170-SM GPUs.
#if __CUDA_ARCH__ >= 800
struct __align__(16) MmqQ4HmShared128 {
    unsigned int w[2][128][8];
    float2 hm[2][128][2];
    unsigned int x[2][128][16];
    float2 xds[2][128][2];
};

template<int Kind, typename ShType>
__device__ __forceinline__ void mmq_streamk_128_impl(
    const u8 *weights, const signed char *values, const float2 *xds_gl,
    float *output, float *sk_partials, int width, int rows, int tokens, ShType &sh_in) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, thread = lane & 3;
    const int warp_row = (warp & 1) * 64, warp_token = (warp >> 1) * 32;
    const int w_row = tid >> 1, w_half = tid & 1;
    const int m_tiles = (rows + 127) >> 7, n_tiles = (tokens + 127) >> 7;
    const int total_tiles = m_tiles * n_tiles;
    const int S = width >> 6;
    const int total_iters = total_tiles * S;
    const int sk_ctas = (int)gridDim.x, cid = (int)blockIdx.x;
    int cur = (int)(((u64)cid * (u64)total_iters) / (u64)sk_ctas);
    const int iter1 = (int)(((u64)(cid + 1) * (u64)total_iters) / (u64)sk_ctas);
    if (cur >= iter1) return;

    bool first_tile = true;
    while (cur < iter1) {
        if (!first_tile) __syncthreads();
        first_tile = false;

        const int tile_id = cur / S;
        const int s_beg = cur - tile_id * S;
        const int next_cur = min(iter1, (tile_id + 1) * S);
        const int s_end = next_cur - tile_id * S;

        const int group_blocks = 8 * n_tiles;
        const int group_id = tile_id / group_blocks;
        const int first_m = group_id * 8;
        const int gs = min(m_tiles - first_m, 8);
        const int rem = tile_id - group_id * group_blocks;
        const int first_row = (first_m + (rem % gs)) * 128;
        const int first_tok = (rem / gs) * 128;

        float acc[4][4][4];
        #pragma unroll
        for (int m = 0; m < 4; m++)
            #pragma unroll
            for (int n = 0; n < 4; n++)
                acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

        int k = s_beg << 6;
        const int k_end = s_end << 6;
        int stage = 0;

        if constexpr (Kind == 12) {
            auto &sh4 = sh_in;
            auto issue4 = [&](int stg, int kk) {
                bool valid = first_row + w_row < rows;
                const u8 *p = weights + (((u64)(first_row + (valid ? w_row : 0)) * width + kk) >> 8) * 144;
                int swz = w_half ^ ((w_row >> 2) & 1);
                mmq_copy(&sh4.w[stg][w_row][swz * 4], p + 16 + ((kk & 255) >> 1) + w_half * 16, valid, 16);
                float2 cm = make_float2(0.0f, 0.0f);
                if (valid) {
                    uint4 hdr = __ldg(reinterpret_cast<const uint4 *>(p));
                    int gi = ((kk & 255) >> 5) + w_half, sh8 = 8 * (gi & 3);
                    int b_lo = (int)((hdr.y >> sh8) & 255u);
                    int b_mi = (int)((hdr.z >> sh8) & 255u);
                    int b_hi = (int)((hdr.w >> sh8) & 255u);
                    int sc = gi < 4 ? (b_lo & 63) : ((b_hi & 15) | ((b_lo >> 6) << 4));
                    int mn = gi < 4 ? (b_mi & 63) : ((b_hi >> 4) | ((b_mi >> 6) << 4));
                    cm = make_float2(half_value_bits(hdr.x & 0xffffu) * (float)sc,
                                     -half_value_bits(hdr.x >> 16) * (float)mn);
                }
                sh4.hm[stg][w_row][w_half] = cm;
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    int i = tid + j * 256, t = i >> 2, c16 = i & 3;
                    int tok = first_tok + t;
                    bool ok = tok < tokens;
                    int xswz = c16 ^ ((t >> 1) & 3);
                    mmq_copy(&sh4.x[stg][t][xswz * 4], values + (u64)(ok ? tok : 0) * width + kk + c16 * 16, ok, 16);
                }
                if (tid < 128) {
                    int tok = first_tok + tid;
                    bool ok = tok < tokens;
                    mmq_copy(sh4.xds[stg][tid], xds_gl + (((u64)(ok ? tok : 0) * width + kk) >> 5), ok, 16);
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
            };

            issue4(0, k);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            for (; k < k_end; k += 64, stage ^= 1) {
                bool more = k + 64 < k_end;
                if (more) issue4(stage ^ 1, k + 64);

                #pragma unroll 1
                for (int g = 0; g < 2; g++) {
                    int shift = g * 4;
                    #pragma unroll
                    for (int n = 0; n < 4; n += 2) {
                        int tb = warp_token + n * 8;
                        int t_ld = tb + (lane >> 4) * 8 + (lane & 7);
                        int x_c16 = (g * 2 + ((lane >> 3) & 1)) ^ ((t_ld >> 1) & 3);
                        unsigned int bx[4];
                        mmq_ldmatrix4(bx, &sh4.x[stage][t_ld][x_c16 * 4]);
                        #pragma unroll
                        for (int m = 0; m < 4; m++) {
                            int r_ld = warp_row + m * 16 + (lane & 15);
                            int swz = (lane >> 4) ^ ((r_ld >> 2) & 1);
                            unsigned int a[4];
                            mmq_ldmatrix4(a, &sh4.w[stage][r_ld][swz * 4]);
                            #pragma unroll
                            for (int i = 0; i < 4; i++) a[i] = (a[i] >> shift) & 0x0f0f0f0fu;
                            int r = warp_row + m * 16 + group;
                            float2 cm0 = sh4.hm[stage][r][g], cm1 = sh4.hm[stage][r + 8][g];
                            #pragma unroll
                            for (int u = 0; u < 2; u++) {
                                int t0 = tb + u * 8 + thread * 2;
                                float2 ds0 = sh4.xds[stage][t0][g];
                                float2 ds1 = sh4.xds[stage][t0 + 1][g];
                                int dot[4] = {0, 0, 0, 0};
                                residual_mma_group<12>(a[0], a[1], a[2], a[3], bx[2 * u], bx[2 * u + 1], dot);
                                acc[m][n + u][0] = fmaf(cm0.x, (float)dot[0] * ds0.x, fmaf(cm0.y, ds0.y, acc[m][n + u][0]));
                                acc[m][n + u][1] = fmaf(cm0.x, (float)dot[1] * ds1.x, fmaf(cm0.y, ds1.y, acc[m][n + u][1]));
                                acc[m][n + u][2] = fmaf(cm1.x, (float)dot[2] * ds0.x, fmaf(cm1.y, ds0.y, acc[m][n + u][2]));
                                acc[m][n + u][3] = fmaf(cm1.x, (float)dot[3] * ds1.x, fmaf(cm1.y, ds1.y, acc[m][n + u][3]));
                            }
                        }
                    }
                }
                if (more) {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                    __syncthreads();
                }
            }
        } else {
            auto &sh6 = sh_in;
            auto issue6 = [&](int stg, int kk) {
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    int i = tid + j * 256, t = i >> 2, c16 = i & 3;
                    int tok = first_tok + t;
                    bool ok = tok < tokens;
                    int swz = c16 ^ ((t >> 1) & 3);
                    mmq_copy(&sh6.xq[stg][t][swz * 4], values + (u64)(ok ? tok : 0) * width + kk + c16 * 16, ok, 16);
                }
                if (tid < 128) {
                    int tok = first_tok + tid;
                    float s0 = 0.0f, s1 = 0.0f;
                    if (tok < tokens) {
                        const float2 *pds = xds_gl + (((u64)tok * width + kk) >> 5);
                        s0 = __ldg(&pds[0].x);
                        s1 = __ldg(&pds[1].x);
                    }
                    sh6.xs[stg][tid][0] = s0;
                    sh6.xs[stg][tid][1] = s1;
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
            };
            auto fetch_w6 = [&](int stg, int kk) {
                uint4 w_lo0 = make_uint4(0u, 0u, 0u, 0u), w_lo1 = w_lo0, w_hi = w_lo0;
                unsigned int praw = 0u;
                if (first_row + w_row < rows) {
                    const u8 *p = weights + (((u64)(first_row + w_row) * width + kk) >> 8) * 210;
                    int sub = kk & 255, ph = sub >> 7, col0 = w_half * 16;
                    w_lo0 = mmq_load_u4_align2(p + ph * 64 + col0);
                    w_lo1 = mmq_load_u4_align2(p + ph * 64 + 32 + col0);
                    w_hi  = mmq_load_u4_align2(p + 128 + ph * 32 + col0);
                    praw = (unsigned int)(*(const unsigned short *)(p + 208))
                         | ((unsigned int)(*(const unsigned short *)(p + 192 + (sub >> 4) + 2 * w_half)) << 16);
                }
                int pq0 = (kk & 127) >> 5;
                int lsh = 4 * (pq0 >> 1), hsh0 = 2 * pq0, hsh1 = hsh0 + 2;
                auto pack4 = [](uint4 lo, uint4 hi, int ls, int hs) {
                    unsigned int r0 = (((lo.x >> ls) & 0x0f0f0f0fu) | (((hi.x >> hs) & 0x03030303u) << 4));
                    unsigned int r1 = (((lo.y >> ls) & 0x0f0f0f0fu) | (((hi.y >> hs) & 0x03030303u) << 4));
                    unsigned int r2 = (((lo.z >> ls) & 0x0f0f0f0fu) | (((hi.z >> hs) & 0x03030303u) << 4));
                    unsigned int r3 = (((lo.w >> ls) & 0x0f0f0f0fu) | (((hi.w >> hs) & 0x03030303u) << 4));
                    return make_uint4((r0 + 0x60606060u) ^ 0x80808080u,
                                      (r1 + 0x60606060u) ^ 0x80808080u,
                                      (r2 + 0x60606060u) ^ 0x80808080u,
                                      (r3 + 0x60606060u) ^ 0x80808080u);
                };
                int rswz = (w_row >> 1) & 3;
                *reinterpret_cast<uint4 *>(&sh6.wq[stg][w_row][(w_half ^ rswz) * 4]) = pack4(w_lo0, w_hi, lsh, hsh0);
                *reinterpret_cast<uint4 *>(&sh6.wq[stg][w_row][((2 + w_half) ^ rswz) * 4]) = pack4(w_lo1, w_hi, lsh, hsh1);
                sh6.hdr[stg][w_row][w_half] = praw;
            };

            issue6(0, k);
            fetch_w6(0, k);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            for (; k < k_end; k += 64, stage ^= 1) {
                bool more = k + 64 < k_end;
                if (more) {
                    issue6(stage ^ 1, k + 64);
                    fetch_w6(stage ^ 1, k + 64);
                }
                #pragma unroll 1
                for (int g = 0; g < 2; g++) {
                    #pragma unroll
                    for (int n = 0; n < 4; n += 2) {
                        int tb = warp_token + n * 8;
                        int t_ld = tb + (lane >> 4) * 8 + (lane & 7);
                        int x_c16 = (g * 2 + ((lane >> 3) & 1)) ^ ((t_ld >> 1) & 3);
                        unsigned int bx[4];
                        mmq_ldmatrix4(bx, &sh6.xq[stage][t_ld][x_c16 * 4]);
                        #pragma unroll
                        for (int m = 0; m < 4; m++) {
                            int r_ld = warp_row + m * 16 + (lane & 15);
                            int w_c16 = (g * 2 + (lane >> 4)) ^ ((r_ld >> 1) & 3);
                            unsigned int a_both[4];
                            mmq_ldmatrix4(a_both, &sh6.wq[stage][r_ld][w_c16 * 4]);
                            int r = warp_row + m * 16 + group;
                            unsigned int h0 = sh6.hdr[stage][r][g], h1 = sh6.hdr[stage][r + 8][g];
                            float d0 = half_value_bits(h0 & 0xffffu), d1 = half_value_bits(h1 & 0xffffu);
                            int sc00 = (int)(signed char)((h0 >> 16) & 255u), sc01 = (int)(signed char)(h0 >> 24);
                            int sc10 = (int)(signed char)((h1 >> 16) & 255u), sc11 = (int)(signed char)(h1 >> 24);
                            #pragma unroll
                            for (int u = 0; u < 2; u++) {
                                int t0 = tb + u * 8 + thread * 2;
                                float s0 = sh6.xs[stage][t0][g], s1 = sh6.xs[stage][t0 + 1][g];
                                unsigned int b0 = bx[2 * u], b1 = bx[2 * u + 1];
                                int dot0[4] = {0, 0, 0, 0}, dot1[4] = {0, 0, 0, 0};
                                residual_mma_group<14>(a_both[0], a_both[1], 0u, 0u, b0, 0u, dot0);
                                residual_mma_group<14>(a_both[2], a_both[3], 0u, 0u, b1, 0u, dot1);
                                int id0 = sc00 * dot0[0] + sc01 * dot1[0];
                                int id1 = sc00 * dot0[1] + sc01 * dot1[1];
                                int id2 = sc10 * dot0[2] + sc11 * dot1[2];
                                int id3 = sc10 * dot0[3] + sc11 * dot1[3];
                                acc[m][n + u][0] = fmaf(d0, (float)id0 * s0, acc[m][n + u][0]);
                                acc[m][n + u][1] = fmaf(d0, (float)id1 * s1, acc[m][n + u][1]);
                                acc[m][n + u][2] = fmaf(d1, (float)id2 * s0, acc[m][n + u][2]);
                                acc[m][n + u][3] = fmaf(d1, (float)id3 * s1, acc[m][n + u][3]);
                            }
                        }
                    }
                }
                if (more) {
                    asm volatile("cp.async.wait_group 0;" ::: "memory");
                    __syncthreads();
                }
            }
        }

        if (s_beg == 0) {
            #pragma unroll
            for (int m = 0; m < 4; m++)
                #pragma unroll
                for (int n = 0; n < 4; n++)
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        int row = first_row + warp_row + m * 16 + group + (i / 2) * 8;
                        int tok = first_tok + warp_token + n * 8 + thread * 2 + (i & 1);
                        if (row < rows && tok < tokens) output[(u64)tok * rows + row] = acc[m][n][i];
                    }
        } else {
            float *p_dst = sk_partials + (u64)cid * 16384 + tid;
            #pragma unroll
            for (int m = 0; m < 4; m++)
                #pragma unroll
                for (int n = 0; n < 4; n++)
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        p_dst[((m * 4 + n) * 4 + i) * 256] = acc[m][n][i];
                    }
        }
        cur = next_cur;
    }
}
#endif

extern "C" __global__ void __launch_bounds__(256, 2)
mmq_q4_streamk_128(const u8 *w, const signed char *v, const float2 *ds, float *y, float *sk_p,
                   int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) MmqQ4HmShared128 sh;
    mmq_streamk_128_impl<12>(w, v, ds, y, sk_p, width, rows, tokens, sh);
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2)
mmq_q6_streamk_128(const u8 *w, const signed char *v, const float2 *ds, float *y, float *sk_p,
                   int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) MmqQ6FastShared<128> sh;
    mmq_streamk_128_impl<14>(w, v, ds, y, sk_p, width, rows, tokens, sh);
#endif
}

extern "C" __global__ void __launch_bounds__(256)
mmq_streamk_fixup128(float *output, const float *sk_partials,
                     int width, int rows, int tokens, int sk_ctas) {
    __shared__ __align__(16) float smem_c[64 * 128];
    const int cid = (int)blockIdx.x;
    if (cid <= 0 || cid >= sk_ctas) return;
    const int m_tiles = (rows + 127) >> 7, n_tiles = (tokens + 127) >> 7;
    const int total_tiles = m_tiles * n_tiles;
    const int S = width >> 6;
    const u64 total_iters = (u64)total_tiles * (u64)S;
    auto iter0_of = [&](int c) -> int {
        return (int)(((u64)c * total_iters) / (u64)sk_ctas);
    };
    const int i0 = iter0_of(cid);
    if ((i0 % S) == 0) return;
    const int tile_id = i0 / S;
    if (cid > 1) {
        int prev_i0 = iter0_of(cid - 1);
        if ((prev_i0 % S) != 0 && (prev_i0 / S) == tile_id) return;
    }
    int c_end = cid;
    while (c_end + 1 < sk_ctas) {
        int nxt_i0 = iter0_of(c_end + 1);
        if ((nxt_i0 / S) == tile_id && (nxt_i0 % S) != 0) c_end++;
        else break;
    }
    const int group_blocks = 8 * n_tiles;
    const int group_id = tile_id / group_blocks;
    const int first_m = group_id * 8;
    const int gs = min(m_tiles - first_m, 8);
    const int rem = tile_id - group_id * group_blocks;
    const int first_row = (first_m + (rem % gs)) * 128;
    const int first_tok = (rem / gs) * 128;

    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, thread = lane & 3;
    const int warp_row = (warp & 1) * 64;
    float sum[64];
    const float *p0 = sk_partials + (u64)cid * 16384 + tid;
    #pragma unroll
    for (int it = 0; it < 64; it++) sum[it] = p0[it * 256];
    for (int c = cid + 1; c <= c_end; c++) {
        const float *pc = sk_partials + (u64)c * 16384 + tid;
        #pragma unroll
        for (int it = 0; it < 64; it++) sum[it] += pc[it * 256];
    }

    #pragma unroll
    for (int half_t = 0; half_t < 2; half_t++) {
        if ((warp >> 2) == half_t) {
            int wt_local = (warp & 2) * 16;
            #pragma unroll
            for (int m = 0; m < 4; m++)
                #pragma unroll
                for (int n = 0; n < 4; n++)
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        int lr = warp_row + m * 16 + group + (i / 2) * 8;
                        int lt = wt_local + n * 8 + thread * 2 + (i & 1);
                        smem_c[lt * 128 + lr] = sum[(m * 4 + n) * 4 + i];
                    }
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int idx4 = tid + j * 256;
            int lt = idx4 >> 5, lr = (idx4 & 31) << 2;
            int tok = first_tok + half_t * 64 + lt, row = first_row + lr;
            if (tok < tokens && row < rows) {
                float4 *out4 = reinterpret_cast<float4 *>(output + (u64)tok * rows + row);
                float4 o4 = *out4;
                float4 s4 = *reinterpret_cast<const float4 *>(smem_c + lt * 128 + lr);
                *out4 = make_float4(o4.x + s4.x, o4.y + s4.y, o4.z + s4.z, o4.w + s4.w);
            }
        }
        if (half_t == 0) __syncthreads();
    }
}


