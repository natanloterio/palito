// INT8 tensor-core projections of packed Q8_0 weights for server slots (slot_q8_0.rs).
//
// Weights stay in the GGUF layout: 34-byte blocks {f16 d, 32 x s8}. Two blocks are 68
// bytes = 17 aligned words: word 0 = d0 | first two values of block 0, word 8 = last two
// values of block 0 | d1 << 16, words 9..16 = the values of block 1.
// Activations are the quantize32_q8 planes: values[token * width + k] and one scale per 32.
//
// Every kernel sums in one canonical order, so a row's output has the same bytes whatever
// kernel, batch size or tile evaluates it: the row is cut into Q8S_SEGMENTS equal parts;
// inside a part blocks accumulate in ascending order as acc = fma(d, (float)dot * s, acc);
// the parts are then added in ascending order, starting from 0.
typedef unsigned char u8;
typedef unsigned long long u64;

#define Q8S_SEGMENTS 8
#define Q8S_PAIR_WORDS 17

__device__ __forceinline__ float q8s_half(unsigned int bits) {
    float out;
    unsigned short h = (unsigned short)bits;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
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

// One warp per 16 output rows and K segment, NT * 8 tokens; weights go straight from
// global memory into registers, each read once for all tokens. Up to three matrices that
// share the input run in one launch.
// Grid: (sum of rows / 16, ceil(tokens / (8 * NT)), 1), block 256.
// Requires width % 1024 == 0 and rows % 16 == 0.
template<int NT>
__device__ __forceinline__ void q8_0_slot_multi_impl(
    const u8 *w0, const u8 *w1, const u8 *w2, float *y0, float *y1, float *y2,
    int rows0, int rows1, int rows2, const signed char *values, const float *scales,
    int width, int tokens, int *status) {
    constexpr int TOKENS = NT * 8, UNROLL = 2;
    __shared__ float part[Q8S_SEGMENTS][16][TOKENS];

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
    const int tid = (int)threadIdx.x, segment = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3, quad = lane & ~3, next = quad | ((t + 1) & 3);

    const int blocks = width >> 5, pairs = blocks / (2 * Q8S_SEGMENTS);
    const u64 row_bytes = (u64)blocks * 34;
    const unsigned int *row_words[2] = {
        reinterpret_cast<const unsigned int *>(w + (u64)(first_row + g) * row_bytes),
        reinterpret_cast<const unsigned int *>(w + (u64)(first_row + g + 8) * row_bytes),
    };
    const unsigned int *x[NT];
    const float2 *xs[NT][2];
    #pragma unroll
    for (int n = 0; n < NT; n++) {
        // Slots past the last token repeat it; their sums are not stored.
        const int base = first_token + n * 8;
        x[n] = reinterpret_cast<const unsigned int *>(values + (u64)min(base + g, tokens - 1) * width) + t;
        #pragma unroll
        for (int e = 0; e < 2; e++)
            xs[n][e] = reinterpret_cast<const float2 *>(
                scales + (u64)min(base + 2 * t + e, tokens - 1) * blocks);
    }

    float acc[2][NT][2];
    #pragma unroll
    for (int h = 0; h < 2; h++)
        #pragma unroll
        for (int n = 0; n < NT; n++) acc[h][n][0] = acc[h][n][1] = 0.0f;

    const int pair_begin = segment * pairs;
    for (int p = pair_begin; p < pair_begin + pairs; p += UNROLL) {
        // Issue every load of UNROLL block pairs before the first use.
        unsigned int raw[UNROLL][2][5], xw[UNROLL][NT][4];
        float2 s[UNROLL][NT][2];
        #pragma unroll
        for (int u = 0; u < UNROLL; u++) {
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const unsigned int *q = row_words[h] + (p + u) * Q8S_PAIR_WORDS;
                raw[u][h][0] = __ldg(q + t);
                raw[u][h][1] = __ldg(q + 4 + t);
                raw[u][h][2] = __ldg(q + 9 + t);
                raw[u][h][3] = __ldg(q + 13 + t);
                raw[u][h][4] = t == 3 ? __ldg(q + 8) : 0u;
            }
            #pragma unroll
            for (int n = 0; n < NT; n++) {
                #pragma unroll
                for (int i = 0; i < 4; i++) xw[u][n][i] = __ldg(x[n] + (p + u) * 16 + i * 4);
                s[u][n][0] = __ldg(xs[n][0] + p + u);
                s[u][n][1] = __ldg(xs[n][1] + p + u);
            }
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; u++) {
            unsigned int a[2][4];
            float d[2][2];
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const unsigned int (&r)[5] = raw[u][h];
                // Block 0 starts two bytes into word 0: each value word spans two words.
                const unsigned int n0 = __shfl_sync(0xffffffffu, r[0], next);
                const unsigned int n1 = __shfl_sync(0xffffffffu, r[1], next);
                a[0][h] = __byte_perm(r[0], t < 3 ? n0 : n1, 0x5432);
                a[0][h + 2] = __byte_perm(r[1], t < 3 ? n1 : r[4], 0x5432);
                a[1][h] = r[2];
                a[1][h + 2] = r[3];
                d[0][h] = q8s_half(__shfl_sync(0xffffffffu, r[0], quad) & 0xffffu);
                d[1][h] = q8s_half(__shfl_sync(0xffffffffu, r[4], quad | 3) >> 16);
            }
            #pragma unroll
            for (int b = 0; b < 2; b++) {
                #pragma unroll
                for (int n = 0; n < NT; n++) {
                    int dot[4];
                    q8s_mma(dot, a[b], xw[u][n][2 * b], xw[u][n][2 * b + 1]);
                    const float s0 = b ? s[u][n][0].y : s[u][n][0].x;
                    const float s1 = b ? s[u][n][1].y : s[u][n][1].x;
                    acc[0][n][0] = fmaf(d[b][0], (float)dot[0] * s0, acc[0][n][0]);
                    acc[0][n][1] = fmaf(d[b][0], (float)dot[1] * s1, acc[0][n][1]);
                    acc[1][n][0] = fmaf(d[b][1], (float)dot[2] * s0, acc[1][n][0]);
                    acc[1][n][1] = fmaf(d[b][1], (float)dot[3] * s1, acc[1][n][1]);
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
    if (token >= tokens) return;
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < Q8S_SEGMENTS; i++) sum += part[i][r][c];
    if (!isfinite(sum)) atomicOr(status, 4);
    y[(u64)token * rows + first_row + r] = sum;
}

#define Q8_0_SLOT_MULTI(Name, NT, Blocks) \
extern "C" __global__ void __launch_bounds__(256, Blocks) \
Name(const u8 *w0, const u8 *w1, const u8 *w2, float *y0, float *y1, float *y2, \
     int rows0, int rows1, int rows2, const signed char *values, const float *scales, \
     int width, int tokens, int *status) { \
    q8_0_slot_multi_impl<NT>(w0, w1, w2, y0, y1, y2, rows0, rows1, rows2, values, scales, \
                             width, tokens, status); \
}
Q8_0_SLOT_MULTI(q8_0_slot_multi8, 1, 3)
Q8_0_SLOT_MULTI(q8_0_slot_multi16, 2, 2)

// Prompt GEMM: MR rows x BN tokens per block, 128-value K steps streamed through two
// cp.async stages (raw 34-byte blocks, activations and scales of step i + 1 load while
// step i computes). Grid: (ceil(rows / MR), ceil(tokens / BN), 1), block 256.
// Requires width % 1024 == 0.
#define Q8P_STEP 128
#define Q8P_STRIDE 36

template<int MR, int BN>
struct __align__(16) Q8PromptShared {
    // 34 (weights) / 32 (activations) words per step, padded to a 36-word stride that
    // keeps a warp's 4-word rows in different banks.
    unsigned int w[2][MR][Q8P_STRIDE];
    unsigned int x[2][BN][Q8P_STRIDE];
    float xs[2][BN][Q8P_STEP / 32];
};
// slot_q8_0.rs passes this size (dynamic shared memory above 48 KB).
static_assert(sizeof(Q8PromptShared<128, 128>) == 77824, "Q8_0_PROMPT_128_SHARED");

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

template<int MR, int BN>
__device__ __forceinline__ void q8_0_prompt_impl(
    const u8 *weights, const signed char *values, const float *scales, float *y,
    int width, int rows, int tokens, int *status, Q8PromptShared<MR, BN> &sh) {
    // Warps: MR / 32 row groups x 8 / (MR / 32) token groups.
    constexpr int ROW_GROUPS = MR / 32, TOKEN_GROUPS = 8 / ROW_GROUPS;
    constexpr int NT = BN / TOKEN_GROUPS / 8;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int first_row = (int)blockIdx.x * MR, first_token = (int)blockIdx.y * BN;
    const int warp_row = warp / TOKEN_GROUPS * 32, warp_token = warp % TOKEN_GROUPS * NT * 8;
    const int blocks = width >> 5;
    const u64 row_bytes = (u64)blocks * 34;

    auto issue = [&](int stage, int step) {
        for (int i = tid; i < MR * 17; i += 256) {
            const int row = i / 17, c = i % 17;
            const bool valid = first_row + row < rows;
            const u8 *src = weights + (u64)(valid ? first_row + row : 0) * row_bytes
                + step * (Q8P_STEP / 32 * 34) + c * 8;
            q8p_copy8(&sh.w[stage][row][c * 2], src, valid);
        }
        for (int i = tid; i < BN * 8; i += 256) {
            const int token = i >> 3, c = i & 7;
            const bool valid = first_token + token < tokens;
            const signed char *src = values + (u64)(valid ? first_token + token : 0) * width
                + step * Q8P_STEP + c * 16;
            q8p_copy16(&sh.x[stage][token][c * 4], src, valid);
        }
        if (tid < BN) {
            const bool valid = first_token + tid < tokens;
            q8p_copy16(sh.xs[stage][tid],
                scales + (u64)(valid ? first_token + tid : 0) * blocks + step * (Q8P_STEP / 32), valid);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[2][NT][4], total[2][NT][4];
    #pragma unroll
    for (int m = 0; m < 2; m++)
        #pragma unroll
        for (int n = 0; n < NT; n++)
            #pragma unroll
            for (int i = 0; i < 4; i++) acc[m][n][i] = total[m][n][i] = 0.0f;

    const int steps = width / Q8P_STEP, segment_steps = steps / Q8S_SEGMENTS;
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
        #pragma unroll 1
        for (int b = 0; b < Q8P_STEP / 32; b++) {
            unsigned int a[2][4];
            float d[2][2];
            #pragma unroll
            for (int m = 0; m < 2; m++) {
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    const unsigned int *q = sh.w[stage][warp_row + m * 16 + h * 8 + g]
                        + (b >> 1) * Q8S_PAIR_WORDS;
                    if (b & 1) {
                        a[m][h] = q[9 + t];
                        a[m][h + 2] = q[13 + t];
                        d[m][h] = q8s_half(q[8] >> 16);
                    } else {
                        a[m][h] = __byte_perm(q[t], q[t + 1], 0x5432);
                        a[m][h + 2] = __byte_perm(q[4 + t], q[5 + t], 0x5432);
                        d[m][h] = q8s_half(q[0] & 0xffffu);
                    }
                }
            }
            #pragma unroll
            for (int n = 0; n < NT; n++) {
                const int tb = warp_token + n * 8;
                const unsigned int b0 = sh.x[stage][tb + g][b * 8 + t];
                const unsigned int b1 = sh.x[stage][tb + g][b * 8 + 4 + t];
                const float s0 = sh.xs[stage][tb + 2 * t][b], s1 = sh.xs[stage][tb + 2 * t + 1][b];
                #pragma unroll
                for (int m = 0; m < 2; m++) {
                    int dot[4];
                    q8s_mma(dot, a[m], b0, b1);
                    acc[m][n][0] = fmaf(d[m][0], (float)dot[0] * s0, acc[m][n][0]);
                    acc[m][n][1] = fmaf(d[m][0], (float)dot[1] * s1, acc[m][n][1]);
                    acc[m][n][2] = fmaf(d[m][1], (float)dot[2] * s0, acc[m][n][2]);
                    acc[m][n][3] = fmaf(d[m][1], (float)dot[3] * s1, acc[m][n][3]);
                }
            }
        }
        if ((step + 1) % segment_steps == 0) {
            #pragma unroll
            for (int m = 0; m < 2; m++)
                #pragma unroll
                for (int n = 0; n < NT; n++)
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        total[m][n][i] += acc[m][n][i];
                        acc[m][n][i] = 0.0f;
                    }
        }
        // The next issue overwrites this stage.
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
                    if (!isfinite(total[m][n][i])) atomicOr(status, 4);
                    y[(u64)token * rows + row] = total[m][n][i];
                }
            }
}

extern "C" __global__ void __launch_bounds__(256, 2)
q8_0_prompt64(const u8 *weights, const signed char *values, const float *scales, float *y,
              int width, int rows, int tokens, int *status) {
    __shared__ Q8PromptShared<64, 64> sh;
    q8_0_prompt_impl<64, 64>(weights, values, scales, y, width, rows, tokens, status, sh);
}

extern "C" __global__ void __launch_bounds__(256, 1)
q8_0_prompt128(const u8 *weights, const signed char *values, const float *scales, float *y,
               int width, int rows, int tokens, int *status) {
    extern __shared__ __align__(16) unsigned char raw[];
    q8_0_prompt_impl<128, 128>(weights, values, scales, y, width, rows, tokens, status,
                               *reinterpret_cast<Q8PromptShared<128, 128> *>(raw));
}
