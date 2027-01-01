// Projections of 1 to 4 tokens (decode and MTP verification) on int8 tensor cores.
//
// One MMA multiplies 16 rows by 8 columns. Each token takes two columns, the high and low byte of
// a 16-bit code of its values, so 1 and 4 tokens cost the same and each token gets the same bits
// however many run with it. That is about 15 bits per activation, with one scale per 256 values.
//
// `q4e_few_pack` writes the activations the way the MMA reads them. Per unit of 256 values:
//   int4 codes[4][32]: for lane (g, t), values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of each
//                      32-value group s, column g = 2 * token + (0: high, 1: low)
//   int4 meta[4][3]:   per token, the sums of both bytes per group as s16 pairs, then the scale
#define FEW_TOKENS 4
#define FEW_UNIT_INT4 (4 * 32 + FEW_TOKENS * 3)
#define FEW_WARPS 4
#define FEW_STAGES 2 // units of weights in flight per warp

__device__ __forceinline__ float few_half(unsigned int bits) {
    unsigned short half = (unsigned short)bits;
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(half));
    return value;
}

__device__ __forceinline__ float few_warp_sum(float v) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(~0u, v, s);
    return v;
}

// Packs the 256 values `a` of a warp, lane l holding values [4l, 4l + 4) and [128 + 4l, ...).
// `pairs`: lane t gets values [8t, 8t + 8) of each group instead, the order in which the experts'
// codebooks are read.
__device__ __forceinline__ void few_pack_unit(const float4 (&a)[2], int4 *unit_out, int lane,
                                              int token, int pairs) {
    float top = 0.0f;
    bool finite = true;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        top = fmaxf(top, fmaxf(fmaxf(fabsf(a[i].x), fabsf(a[i].y)), fmaxf(fabsf(a[i].z), fabsf(a[i].w))));
        finite = finite && isfinite(a[i].x + a[i].y) && isfinite(a[i].z + a[i].w);
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, s));
    const float inverse = top > 0.0f ? 32512.0f / top : 0.0f;
    // A value that is not finite makes the token's whole output NaN.
    const float scale = __all_sync(~0u, finite) ? top / 32512.0f : __int_as_float(0x7fc00000);
    int sum[2][2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c[4] = {__float2int_rn(a[i].x * inverse), __float2int_rn(a[i].y * inverse),
                          __float2int_rn(a[i].z * inverse), __float2int_rn(a[i].w * inverse)};
        unsigned int hi = 0, lo = 0;
        int sh = 0, sl = 0;
#pragma unroll
        for (int b = 0; b < 4; b++) {
            const int h = (c[b] + 128) >> 8, l = c[b] - (h << 8);
            hi |= (unsigned int)(h & 255) << (8 * b);
            lo |= (unsigned int)(l & 255) << (8 * b);
            sh += h;
            sl += l;
        }
        const int word = lane + 32 * i, group = word >> 3, e = word & 7;
        const int t = pairs ? e >> 1 : e & 3, half = pairs ? e & 1 : e >> 2;
        int *codes = (int *)(unit_out + (group >> 1) * 32 + t) + 2 * (group & 1) + half;
        codes[(2 * token) * 16] = (int)hi;
        codes[(2 * token + 1) * 16] = (int)lo;
#pragma unroll
        for (int s = 4; s > 0; s >>= 1) {
            sh += __shfl_xor_sync(~0u, sh, s);
            sl += __shfl_xor_sync(~0u, sl, s);
        }
        sum[i][0] = sh;
        sum[i][1] = sl;
    }
    int *meta = (int *)(unit_out + 128 + token * 3);
    if ((lane & 7) == 0) {
        meta[lane >> 3] = (sum[0][0] & 0xffff) | (sum[0][1] << 16);
        meta[4 + (lane >> 3)] = (sum[1][0] & 0xffff) | (sum[1][1] << 16);
    }
    if (lane == 0) meta[8] = __float_as_int(scale);
}

// `groups`: x is [group][4][width], and groups without an expert are skipped
// (qwen4exp_few_moe.cu). Grid: (units, 1 or groups, 1), block: one warp per token.
extern "C" __global__ void __launch_bounds__(128) q4e_few_pack(const float *__restrict__ x,
                                                               int4 *__restrict__ out, int width,
                                                               int tokens, int pairs,
                                                               const int *__restrict__ groups) {
    const int lane = threadIdx.x & 31, token = threadIdx.x >> 5, unit = blockIdx.x;
    if (token >= tokens) return;
    if (groups) {
        const int g = blockIdx.y;
        if (groups[g * 8] < 0 || groups[g * 8 + 5] == 1) return;
        x += (u64)g * FEW_TOKENS * width;
        out += (u64)g * (width >> 8) * FEW_UNIT_INT4;
    }
    const float4 *v = (const float4 *)(x + (u64)token * width + unit * 256) + lane;
    const float4 a[2] = {v[0], v[32]};
    few_pack_unit(a, out + (u64)unit * FEW_UNIT_INT4, lane, token, pairs);
}

// `w4_hc_grouped_rms_norm` of [tokens][hc][2048] into `xn`, and `q4e_few_pack` of the result.
// Grid: (hc, tokens, 1), block: one warp per unit.
extern "C" __global__ void __launch_bounds__(256) q4e_few_norm_pack(
    const float *__restrict__ x, const float *__restrict__ gamma, float *__restrict__ xn,
    int4 *__restrict__ out, int hc, float eps) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, c = blockIdx.x, token = blockIdx.y;
    const u64 at = ((u64)token * hc + c) * 512 + warp * 64 + lane;
    const float4 *g = (const float4 *)gamma + (u64)c * 512 + warp * 64 + lane;
    float4 a[2];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        a[i] = ((const float4 *)x)[at + 32 * i];
        sum += a[i].x * a[i].x + a[i].y * a[i].y + a[i].z * a[i].z + a[i].w * a[i].w;
    }
    __shared__ float sums[8];
    sum = few_warp_sum(sum);
    if (lane == 0) sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++) total += sums[i];
    const float inverse = rsqrtf(total / 2048.0f + eps);
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const float4 by = g[32 * i];
        a[i] = make_float4(a[i].x * inverse * by.x, a[i].y * inverse * by.y,
                           a[i].z * inverse * by.z, a[i].w * inverse * by.w);
        ((float4 *)xn)[at + 32 * i] = a[i];
    }
    few_pack_unit(a, out + (u64)(c * 8 + warp) * FEW_UNIT_INT4, lane, token, 0);
}

// `w4_hc_split_lo_inject` for hc_lr = 256, with `lo` packed instead of stored.
// Grid: (1, 1, 1), block: one warp per token.
extern "C" __global__ void __launch_bounds__(128) q4e_few_split_pack(
    const float *__restrict__ lo_inject, float *__restrict__ inject, int4 *__restrict__ out,
    int hc, int tokens) {
    const int lane = threadIdx.x & 31, token = threadIdx.x >> 5;
    if (token >= tokens) return;
    const float *v = lo_inject + (u64)token * (256 + hc);
    const float scale = 1.0f / (float)hc;
    float4 a[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        float lo[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float r = v[128 * i + 4 * lane + j] * scale;
            lo[j] = r / (1.0f + expf(-r));
        }
        a[i] = make_float4(lo[0], lo[1], lo[2], lo[3]);
    }
    if (lane < hc) inject[(u64)token * hc + lane] = v[256 + lane] * scale;
    few_pack_unit(a, out, lane, token, 0);
}

// The router: y[4][rows] of f32 weights [rows][2048]. Always 4 tokens, all loads before the
// products. Grid: (rows, 1, 1).
extern "C" __global__ void __launch_bounds__(256) q4e_few_f32(const float4 *__restrict__ w,
                                                              const float4 *__restrict__ x,
                                                              float *__restrict__ y, int rows) {
    const int row = blockIdx.x, tid = threadIdx.x;
    float4 wv[2], xv[2][4];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        wv[i] = w[(u64)row * 512 + 256 * i + tid];
#pragma unroll
        for (int t = 0; t < 4; t++) xv[i][t] = x[t * 512 + 256 * i + tid];
    }
    __shared__ float part[4][8];
#pragma unroll
    for (int t = 0; t < 4; t++) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            sum = fmaf(wv[i].x, xv[i][t].x, sum);
            sum = fmaf(wv[i].y, xv[i][t].y, sum);
            sum = fmaf(wv[i].z, xv[i][t].z, sum);
            sum = fmaf(wv[i].w, xv[i][t].w, sum);
        }
        sum = few_warp_sum(sum);
        if ((tid & 31) == 0) part[t][tid >> 5] = sum;
    }
    __syncthreads();
    if (tid >= 4) return;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i++) sum += part[tid][i];
    y[tid * rows + row] = sum;
}

template <int KIND>
__device__ constexpr int few_unit_bytes() {
    return KIND == 8 ? 272 : KIND == 12 ? 144 : 176;
}

__device__ __forceinline__ void few_copy16(char *dst, const u8 *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 : : "r"((unsigned int)__cvta_generic_to_shared(dst)), "l"(src));
}

__device__ __forceinline__ unsigned int few_word(const char *p) {
    return *(const unsigned int *)p;
}

// Lane (g, t): rows g and g + 8 of 16, token t.
struct FewX {
    int4 codes[4], sums[2];
    float scale;
};

__device__ __forceinline__ void few_load_x(FewX &x, const int4 *unit, int lane) {
#pragma unroll
    for (int j = 0; j < 4; j++) x.codes[j] = __ldg(unit + j * 32 + lane);
    const int4 *meta = unit + 128 + (lane & 3) * 3;
    x.sums[0] = __ldg(meta);
    x.sums[1] = __ldg(meta + 1);
    x.scale = __ldg((const float *)(meta + 2));
}

__device__ __forceinline__ int few_part(const int4 &v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// One unit of 256 values of the 16 rows at p[0] (row g) and p[1] (row g + 8).
template <int KIND>
__device__ __forceinline__ void few_dot(const char *const (&p)[2], const FewX &x, int t,
                                        float (&sum)[2]) {
    if constexpr (KIND == 8) {
        float part[2] = {0.0f, 0.0f};
#pragma unroll
        for (int s = 0; s < 8; s++) {
            unsigned int a[2][2];
            float d[2];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const char *b = p[r] + 34 * s;
                d[r] = few_half(*(const unsigned short *)b);
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const char *q = b + 2 + 16 * h + 4 * t;
                    // Blocks are 34 bytes, so every other one starts between two words.
                    a[r][h] = s & 1 ? few_word(q) : __byte_perm(few_word(q - 2), few_word(q + 2), 0x5432);
                }
            }
            int dot[4] = {0, 0, 0, 0};
            residual_mma_group<8>(a[0][0], a[1][0], a[0][1], a[1][1],
                                  few_part(x.codes[s >> 1], 2 * (s & 1)),
                                  few_part(x.codes[s >> 1], 2 * (s & 1) + 1), dot);
#pragma unroll
            for (int r = 0; r < 2; r++)
                part[r] = fmaf(d[r], (float)(256 * dot[2 * r] + dot[2 * r + 1]), part[r]);
        }
#pragma unroll
        for (int r = 0; r < 2; r++) sum[r] = fmaf(x.scale, part[r], sum[r]);
    } else {
        constexpr int QS = KIND == 13 ? 48 : 16;
        unsigned int q[2][4][2], top[2][2], sw[2][3];
        float d[2], dm[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                q[r][j][0] = few_word(p[r] + QS + 32 * j + 4 * t);
                q[r][j][1] = few_word(p[r] + QS + 32 * j + 16 + 4 * t);
            }
            if constexpr (KIND == 13) {
                top[r][0] = few_word(p[r] + 16 + 4 * t);
                top[r][1] = few_word(p[r] + 32 + 4 * t);
            }
            const int4 head = *(const int4 *)p[r];
            d[r] = few_half(head.x & 0xffff);
            dm[r] = few_half((unsigned int)head.x >> 16);
            sw[r][0] = head.y;
            sw[r][1] = head.z;
            sw[r][2] = head.w;
        }
        // At most 8 * 63 * (32 * 31 * 127) < 2^26 each.
        int acc[2][2] = {{0, 0}, {0, 0}}, low[2][2] = {{0, 0}, {0, 0}};
#pragma unroll
        for (int s = 0; s < 8; s++) {
            const int j = s >> 1, shift = 4 * (s & 1);
            unsigned int a[2][2];
            int scale[2], minimum[2];
#pragma unroll
            for (int r = 0; r < 2; r++) {
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    a[r][h] = (q[r][j][h] >> shift) & 0x0f0f0f0fu;
                    if constexpr (KIND == 13) a[r][h] |= ((top[r][h] >> s) & 0x01010101u) << 4;
                }
                const int by = 8 * (s & 3);
                const unsigned int b0 = (sw[r][0] >> by) & 255, b1 = (sw[r][1] >> by) & 255,
                                   b2 = (sw[r][2] >> by) & 255;
                scale[r] = s < 4 ? b0 & 63 : (b2 & 15) | ((b0 >> 6) << 4);
                minimum[r] = s < 4 ? b1 & 63 : (b2 >> 4) | ((b1 >> 6) << 4);
            }
            int dot[4] = {0, 0, 0, 0};
            residual_mma_group<12>(a[0][0], a[1][0], a[0][1], a[1][1],
                                   few_part(x.codes[j], 2 * (s & 1)),
                                   few_part(x.codes[j], 2 * (s & 1) + 1), dot);
            const int sums = few_part(x.sums[s >> 2], s & 3);
#pragma unroll
            for (int r = 0; r < 2; r++) {
                acc[r][0] += scale[r] * dot[2 * r];
                acc[r][1] += scale[r] * dot[2 * r + 1];
                low[r][0] += minimum[r] * (int)(short)sums;
                low[r][1] += minimum[r] * (sums >> 16);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const float weights = fmaf(256.0f, (float)acc[r][0], (float)acc[r][1]);
            const float offsets = (float)(256 * low[r][0] + low[r][1]);
            sum[r] = fmaf(x.scale, fmaf(d[r], weights, -dm[r] * offsets), sum[r]);
        }
    }
}

// y[token][row]. `rows_split`: each warp takes 16 rows of its own, else the 4 warps of a block
// share 16 rows and split the width. Grid: (ceil(rows / (rows_split ? 64 : 16)), 1, 1).
template <int KIND>
__device__ __forceinline__ void few_project(const u8 *__restrict__ w, const int4 *__restrict__ x,
                                            float *__restrict__ y, int width, int rows, int tokens,
                                            int rows_split) {
    constexpr int UNIT = few_unit_bytes<KIND>(), STAGE = 16 * UNIT, COPIES = STAGE / 16;
    __shared__ __align__(16) char ring[FEW_WARPS][FEW_STAGES][STAGE];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, units = width >> 8;
    const int row0 = rows_split ? (blockIdx.x * FEW_WARPS + warp) * 16 : blockIdx.x * 16;
    const int first = rows_split ? 0 : warp, step = rows_split ? 1 : FEW_WARPS;
    const u64 row_bytes = (u64)units * UNIT;
    auto load = [&](int stage, int unit) {
#pragma unroll
        for (int c0 = 0; c0 < COPIES; c0 += 32) {
            const int c = c0 + lane, r = c / (UNIT / 16), i = c % (UNIT / 16);
            if (c < COPIES)
                few_copy16(ring[warp][stage] + c * 16,
                           w + (u64)min(row0 + r, rows - 1) * row_bytes + unit * UNIT + i * 16);
        }
    };
    float sum[2] = {0.0f, 0.0f};
    if (row0 < rows) {
#pragma unroll
        for (int s = 0; s < FEW_STAGES - 1; s++) {
            if (first + s * step < units) load(s, first + s * step);
            asm volatile("cp.async.commit_group;");
        }
        FewX xv;
        if (first < units) few_load_x(xv, x + first * FEW_UNIT_INT4, lane);
        int stage = 0;
        for (int unit = first; unit < units; unit += step) {
            const int ahead = unit + (FEW_STAGES - 1) * step;
            if (ahead < units) load((stage + FEW_STAGES - 1) % FEW_STAGES, ahead);
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group %0;" : : "n"(FEW_STAGES - 1));
            __syncwarp();
            const char *const p[2] = {ring[warp][stage] + (lane >> 2) * UNIT,
                                      ring[warp][stage] + ((lane >> 2) + 8) * UNIT};
            few_dot<KIND>(p, xv, lane & 3, sum);
            if (unit + step < units) few_load_x(xv, x + (unit + step) * FEW_UNIT_INT4, lane);
            __syncwarp();
            stage = (stage + 1) % FEW_STAGES;
        }
        asm volatile("cp.async.wait_all;");
    }
    if (!rows_split) {
        float *partial = (float *)ring;
        __syncthreads();
        if (warp > 0) {
            partial[((warp - 1) * 2) * 32 + lane] = sum[0];
            partial[((warp - 1) * 2 + 1) * 32 + lane] = sum[1];
        }
        __syncthreads();
        if (warp > 0) return;
#pragma unroll
        for (int i = 0; i < FEW_WARPS - 1; i++) {
            sum[0] += partial[(i * 2) * 32 + lane];
            sum[1] += partial[(i * 2 + 1) * 32 + lane];
        }
    }
    const int token = lane & 3;
    if (token >= tokens) return;
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const int row = row0 + (lane >> 2) + 8 * r;
        if (row < rows) y[(u64)token * rows + row] = sum[r];
    }
}

#define FEW_KERNEL(name, KIND)                                                                    \
    extern "C" __global__ void __launch_bounds__(128) name(                                       \
        const u8 *__restrict__ w, const int4 *__restrict__ x, float *__restrict__ y, int width,   \
        int rows, int tokens, int rows_split) {                                                   \
        few_project<KIND>(w, x, y, width, rows, tokens, rows_split);                              \
    }
FEW_KERNEL(q4e_few_q8_0, 8)
FEW_KERNEL(q4e_few_q4k, 12)
FEW_KERNEL(q4e_few_q5k, 13)
