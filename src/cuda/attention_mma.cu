// Causal prefill attention on FP16 tensor cores (FP32 accumulation and softmax)
// for dim == 128 and GQA group == 8. Same layouts and mask as
// attention_prefill_flash4: q/output [token][heads][128], keys/values
// [position][kv_heads][128]; token t sees keys [0, count + t).
//
// grid = (kv_heads, ceil(tokens / (2 * Warps))), block = 32 * Warps.
// Warp w owns 16 query rows: tokens first + 2w and first + 2w + 1, all 8 heads of
// the block's KV head (MMA row r -> token r / 8, head r % 8). Each 64-key tile is
// staged once in shared memory as FP16 hi/lo pairs (K row-major, V transposed) and
// serves 16 * Warps query rows. S = Q K^T and O += P V use mma.m16n8k16 (f16 -> f32).
#define FA_DIM 128
#define FA_KEYS 64
#define FA_K_STRIDE (FA_DIM + 8)
#define FA_V_STRIDE (FA_KEYS + 8)

#if __CUDA_ARCH__ >= 800
#define FA_NEG_INF __int_as_float(0xff800000)

// Two FP32 values -> packed FP16 pair (lo in bits 0..15), round to nearest.
__device__ __forceinline__ unsigned int fa_pack(float lo, float hi) {
    unsigned int out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ float2 fa_unpack(unsigned int packed) {
    float lo, hi;
    asm("{.reg .f16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h;}"
        : "=f"(lo), "=f"(hi) : "r"(packed));
    return make_float2(lo, hi);
}

__device__ __forceinline__ float fa_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// FP16-accumulate variant: c is two packed FP16 pairs (rows g and g + 8).
__device__ __forceinline__ void fa_mma_h(unsigned int c[2], const unsigned int a[4],
                                         unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void fa_mma(float c[4], const unsigned int a[4], unsigned int b0,
                                       unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Stage one FA_KEYS tile from F32 K/V: K rows as FP16 (hi and, with Split, lo),
// V transposed as key pairs (hi and, with SplitV, lo). Keys past n are zero.
template<int THREADS, bool Split, bool SplitV>
__device__ __forceinline__ void fa_stage(const float *keys, const float *values,
                                         unsigned short *ks, unsigned short *kl,
                                         unsigned short *vt, unsigned short *vl, int base, int n,
                                         int kv_heads, int kv_head, int tid) {
    for (int i = tid; i < FA_KEYS * FA_DIM / 4; i += THREADS) {
        int key = i / (FA_DIM / 4), c = 4 * (i % (FA_DIM / 4));
        float4 v = key < n
            ? *(const float4 *)(keys + ((u64)(base + key) * kv_heads + kv_head) * FA_DIM + c)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        unsigned int *dst = (unsigned int *)&ks[key * FA_K_STRIDE + c];
        dst[0] = fa_pack(v.x, v.y);
        dst[1] = fa_pack(v.z, v.w);
        if (Split) {
            float2 h0 = fa_unpack(dst[0]), h1 = fa_unpack(dst[1]);
            unsigned int *low = (unsigned int *)&kl[key * FA_K_STRIDE + c];
            low[0] = fa_pack(v.x - h0.x, v.y - h0.y);
            low[1] = fa_pack(v.z - h1.x, v.w - h1.y);
        }
    }
    for (int i = tid; i < (FA_KEYS / 2) * (FA_DIM / 4); i += THREADS) {
        int pair = i / (FA_DIM / 4), c = 4 * (i % (FA_DIM / 4)), key = 2 * pair;
        float4 a = key < n
            ? *(const float4 *)(values + ((u64)(base + key) * kv_heads + kv_head) * FA_DIM + c)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 b = key + 1 < n
            ? *(const float4 *)(values + ((u64)(base + key + 1) * kv_heads + kv_head) * FA_DIM + c)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float pairs[4][2] = {{a.x, b.x}, {a.y, b.y}, {a.z, b.z}, {a.w, b.w}};
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            unsigned int high = fa_pack(pairs[e][0], pairs[e][1]);
            *(unsigned int *)&vt[(c + e) * FA_V_STRIDE + key] = high;
            if (SplitV) {
                float2 h = fa_unpack(high);
                *(unsigned int *)&vl[(c + e) * FA_V_STRIDE + key] =
                    fa_pack(pairs[e][0] - h.x, pairs[e][1] - h.y);
            }
        }
    }
}

// Stage one FA_KEYS tile from the int8-fast FP16 K/V cache: K and V rows are
// coalesced 16-byte copies. These are the bits the F32 path's FP16 rounding
// produced, so the attention output is unchanged.
template<int THREADS, bool Split, bool SplitV>
__device__ __forceinline__ void fa_stage(const kv_f16 *keys, const kv_f16 *values,
                                         unsigned short *ks, unsigned short *kl,
                                         unsigned short *vt, unsigned short *vl, int base, int n,
                                         int kv_heads, int kv_head, int tid) {
    static_assert(!Split && !SplitV, "the FP16 KV cache has no low planes");
    // V row-major like K, into vt's storage (FA_KEYS x FA_K_STRIDE <= FA_DIM x
    // FA_V_STRIDE); the P.V MMA reads it with ldmatrix.trans (fa_kv_rows). All
    // loads of a thread are issued before its stores.
    constexpr int STEPS = FA_KEYS * FA_DIM / 8 / THREADS;
    static_assert(STEPS * THREADS == FA_KEYS * FA_DIM / 8, "THREADS must divide the tile");
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    uint4 k[STEPS], v[STEPS];
    #pragma unroll
    for (int s = 0; s < STEPS; s++) {
        int i = tid + s * THREADS, key = i / (FA_DIM / 8), c = i % (FA_DIM / 8);
        u64 at = ((u64)(base + key) * kv_heads + kv_head) * FA_DIM + 8 * c;
        k[s] = key < n ? *(const uint4 *)(keys + at) : zero;
        v[s] = key < n ? *(const uint4 *)(values + at) : zero;
    }
    #pragma unroll
    for (int s = 0; s < STEPS; s++) {
        int i = tid + s * THREADS, key = i / (FA_DIM / 8), c = i % (FA_DIM / 8);
        *(uint4 *)&ks[key * FA_K_STRIDE + 8 * c] = k[s];
        *(uint4 *)&vt[key * FA_K_STRIDE + 8 * c] = v[s];
    }
}

// FP16 caches stage V row-major [key][dim]; F32 ones transposed [dim][key].
template<typename KV> struct fa_kv_rows { static const bool value = false; };
template<> struct fa_kv_rows<kv_f16> { static const bool value = true; };

// Four 8x8 FP16 tiles, row-major: lane L addresses row (L & 7) | ((L >> 1) & 8), col ((L >> 3) & 1) * 8.
__device__ __forceinline__ void fa_ldmatrix_x4(unsigned int r[4], const unsigned short *row) {
    unsigned int address = (unsigned int)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}

// Four 8x8 FP16 tiles, transposed: lane L addresses row L of tile L / 8.
__device__ __forceinline__ void fa_ldmatrix_x4_trans(unsigned int r[4], const unsigned short *row) {
    unsigned int address = (unsigned int)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}

// Split: Q and K are carried as FP16 high + low parts and S takes three MMAs
// (hi*hi + lo*hi + hi*lo). SplitV: V and the probabilities P likewise,
// O += Phi*Vhi + Phi*Vlo + Plo*Vhi. Plain FP16 S or V measured max_abs ~1.0 on
// real-text logits; FP16 P alone failed the long MoE gates (cos 0.999988). With all
// splits the 600-token MoE gate stays within max_abs 0.00004 of the oracle.
template<int Warps, bool Split, bool SplitV, typename KV = float>
__device__ __forceinline__ void attention_prefill_mma_impl(
    const float *q, const KV *keys, const KV *values, float *output, int heads,
    int kv_heads, int tokens, int count, const uint4 *halves = nullptr, int stride = 0) {
    constexpr int THREADS = 32 * Warps, GROUP = 8;
    __shared__ __align__(16) unsigned short ks[FA_KEYS * FA_K_STRIDE];
    __shared__ __align__(16) unsigned short kl[Split ? FA_KEYS * FA_K_STRIDE : 2];
    __shared__ __align__(16) unsigned short vl[SplitV ? FA_DIM * FA_V_STRIDE : 2];
    __shared__ __align__(16) unsigned short vt[FA_DIM * FA_V_STRIDE];
    int kv_head = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int group = lane / 4, thread = lane % 4;
    int q_tile = (Split || SplitV) ? (int)blockIdx.y : (int)(gridDim.y - 1 - blockIdx.y);
    int first = q_tile * 2 * Warps;
    int token0 = first + 2 * warp, token1 = token0 + 1;
    // Rows of tokens past the chunk compute on one valid key and are not stored.
    int limit0 = token0 < tokens ? count + token0 : 1;
    int limit1 = token1 < tokens ? count + token1 : 1;
    int warp_limit = max(limit0, limit1);
    int span = count + min(tokens - 1, first + 2 * Warps - 1);
    // Scores are kept in log2 units: Q is pre-scaled by log2(e) / sqrt(dim).
    const float qscale = 1.4426950408889634f * rsqrtf((float)FA_DIM);
    unsigned int qf[FA_DIM / 16][4], ql[Split ? FA_DIM / 16 : 1][4];
    {
        int head = kv_head * GROUP + group;
        const float *q0 = q + ((u64)min(token0, tokens - 1) * heads + head) * FA_DIM;
        const float *q1 = q + ((u64)min(token1, tokens - 1) * heads + head) * FA_DIM;
        #pragma unroll
        for (int s = 0; s < FA_DIM / 16; s++) {
            int d = 16 * s + 2 * thread;
            float2 x0 = *(const float2 *)(q0 + d), x1 = *(const float2 *)(q1 + d);
            float2 y0 = *(const float2 *)(q0 + d + 8), y1 = *(const float2 *)(q1 + d + 8);
            float v[4][2] = {{x0.x * qscale, x0.y * qscale}, {x1.x * qscale, x1.y * qscale},
                             {y0.x * qscale, y0.y * qscale}, {y1.x * qscale, y1.y * qscale}};
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                qf[s][e] = fa_pack(v[e][0], v[e][1]);
                if (Split) {
                    float2 h = fa_unpack(qf[s][e]);
                    ql[Split ? s : 0][e] = fa_pack(v[e][0] - h.x, v[e][1] - h.y);
                }
            }
        }
    }
    float o[FA_DIM / 8][4];
    #pragma unroll
    for (int j = 0; j < FA_DIM / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    // Index 0: row `group` (token0); index 1: row `group + 8` (token1).
    float maximum[2] = {FA_NEG_INF, FA_NEG_INF}, total[2] = {0.0f, 0.0f};
    for (int base = 0; base < span; base += FA_KEYS) {
        int n = min(FA_KEYS, span - base);
        __syncthreads();
        if (halves) {
            // Pre-split tiles (attention_half_kv): plain 16-byte copies. Keys past
            // the span are masked; their V rows are finite (zeroed or older data).
            const uint4 *khi = halves, *klo = halves + (u64)stride * kv_heads * (FA_DIM / 8);
            const uint4 *vhi = klo + (u64)stride * kv_heads * (FA_DIM / 8);
            const uint4 *vlo = vhi + (u64)stride * kv_heads * (FA_DIM / 8);
            for (int i = tid; i < FA_KEYS * FA_DIM / 8; i += THREADS) {
                int key = i / (FA_DIM / 8), c = i % (FA_DIM / 8);
                u64 at = ((u64)(base + key) * kv_heads + kv_head) * (FA_DIM / 8) + c;
                uint4 zero = make_uint4(0u, 0u, 0u, 0u);
                *(uint4 *)&ks[key * FA_K_STRIDE + 8 * c] = key < n ? khi[at] : zero;
                *(uint4 *)&kl[key * FA_K_STRIDE + 8 * c] = key < n ? klo[at] : zero;
                int d = i / (FA_KEYS / 8), part = i % (FA_KEYS / 8);
                u64 row = ((u64)kv_head * FA_DIM + d) * (stride / 8) + base / 8 + part;
                *(uint4 *)&vt[d * FA_V_STRIDE + 8 * part] = vhi[row];
                *(uint4 *)&vl[d * FA_V_STRIDE + 8 * part] = vlo[row];
            }
        } else {
            fa_stage<THREADS, Split, SplitV>(keys, values, ks, kl, vt, vl, base, n, kv_heads,
                                             kv_head, tid);
        }
        __syncthreads();
        if (base >= warp_limit) continue;
        float s[FA_KEYS / 8][4];
        #pragma unroll
        for (int j = 0; j < FA_KEYS / 8; j++) {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
            const unsigned int *row = (const unsigned int *)&ks[(8 * j + group) * FA_K_STRIDE];
            #pragma unroll
            for (int k = 0; k < FA_DIM / 16; k++) {
                unsigned int b0 = row[8 * k + thread], b1 = row[8 * k + 4 + thread];
                fa_mma(s[j], qf[k], b0, b1);
                if (Split) {
                    const unsigned int *low = (const unsigned int *)&kl[(8 * j + group) * FA_K_STRIDE];
                    fa_mma(s[j], ql[Split ? k : 0], b0, b1);
                    fa_mma(s[j], qf[k], low[8 * k + thread], low[8 * k + 4 + thread]);
                }
            }
        }
        float step[2] = {FA_NEG_INF, FA_NEG_INF};
        #pragma unroll
        for (int j = 0; j < FA_KEYS / 8; j++) {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int key = base + 8 * j + 2 * thread + e % 2;
                if (key >= (e < 2 ? limit0 : limit1)) s[j][e] = FA_NEG_INF;
                step[e / 2] = fmaxf(step[e / 2], s[j][e]);
            }
        }
        float rescale[2];
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            step[r] = fmaxf(step[r], __shfl_xor_sync(0xffffffff, step[r], 1));
            step[r] = fmaxf(step[r], __shfl_xor_sync(0xffffffff, step[r], 2));
            float updated = fmaxf(maximum[r], step[r]);
            // updated is finite: every row sees key 0 in the first tile.
            rescale[r] = exp2f(maximum[r] - updated);
            maximum[r] = updated;
            total[r] *= rescale[r];
        }
        #pragma unroll
        for (int j = 0; j < FA_DIM / 8; j++) {
            o[j][0] *= rescale[0];
            o[j][1] *= rescale[0];
            o[j][2] *= rescale[1];
            o[j][3] *= rescale[1];
        }
        #pragma unroll
        for (int j = 0; j < FA_KEYS / 8; j++) {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                s[j][e] = exp2f(s[j][e] - maximum[e / 2]);
                total[e / 2] += s[j][e];
            }
        }
        #pragma unroll
        for (int k = 0; k < FA_KEYS / 16; k++) {
            float pv[4][2] = {{s[2 * k][0], s[2 * k][1]}, {s[2 * k][2], s[2 * k][3]},
                              {s[2 * k + 1][0], s[2 * k + 1][1]}, {s[2 * k + 1][2], s[2 * k + 1][3]}};
            unsigned int p[4], pl[4];
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                p[e] = fa_pack(pv[e][0], pv[e][1]);
                if (SplitV) {
                    float2 h = fa_unpack(p[e]);
                    pl[e] = fa_pack(pv[e][0] - h.x, pv[e][1] - h.y);
                }
            }
            if (fa_kv_rows<KV>::value) {
                // B fragments of keys 16k.. for dims 8j.. and 8(j + 1)..: the same
                // registers the transposed layout yields, so the same MMAs.
                const unsigned short *row =
                    &vt[(16 * k + lane % 16) * FA_K_STRIDE + 8 * (lane / 16)];
                #pragma unroll
                for (int j = 0; j < FA_DIM / 8; j += 2) {
                    unsigned int b[4];
                    fa_ldmatrix_x4_trans(b, row + 8 * j);
                    fa_mma(o[j], p, b[0], b[1]);
                    fa_mma(o[j + 1], p, b[2], b[3]);
                }
                continue;
            }
            #pragma unroll
            for (int j = 0; j < FA_DIM / 8; j++) {
                const unsigned int *row = (const unsigned int *)&vt[(8 * j + group) * FA_V_STRIDE];
                fa_mma(o[j], p, row[8 * k + thread], row[8 * k + 4 + thread]);
                if (SplitV) {
                    const unsigned int *low = (const unsigned int *)&vl[(8 * j + group) * FA_V_STRIDE];
                    fa_mma(o[j], p, low[8 * k + thread], low[8 * k + 4 + thread]);
                    fa_mma(o[j], pl, row[8 * k + thread], row[8 * k + 4 + thread]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        total[r] += __shfl_xor_sync(0xffffffff, total[r], 1);
        total[r] += __shfl_xor_sync(0xffffffff, total[r], 2);
    }
    int head = kv_head * GROUP + group;
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int token = r ? token1 : token0;
        if (token >= tokens) continue;
        float inverse = 1.0f / total[r];
        float *out = output + ((u64)token * heads + head) * FA_DIM + 2 * thread;
        #pragma unroll
        for (int j = 0; j < FA_DIM / 8; j++)
            *(float2 *)(out + 8 * j) = make_float2(o[j][2 * r] * inverse, o[j][2 * r + 1] * inverse);
    }
}
#endif

#ifdef CUDA_SPLIT_FP16_ATTN
extern "C" __global__ void __launch_bounds__(128)
attention_prefill_mma(const float *q, const float *keys, const float *values, float *output,
                      int heads, int kv_heads, int tokens, int count) {
#if __CUDA_ARCH__ >= 800
    attention_prefill_mma_impl<4, true, true>(q, keys, values, output, heads, kv_heads, tokens, count);
#endif
}

// Pre-split K/V for attention_prefill_mma_half: four planes of `stride` positions,
// K hi, K lo as [position][kv_head][128] and V hi, V lo transposed as
// [kv_head][128][stride] (FP16 bits). grid = (ceil(positions / 32), kv_heads),
// 256 threads; stride % 64 == 0 and positions <= stride.
extern "C" __global__ void __launch_bounds__(256)
attention_half_kv(const float *keys, const float *values, unsigned short *halves,
                  int kv_heads, int positions, int stride) {
#if __CUDA_ARCH__ >= 800
    __shared__ float tile[FA_DIM][33];
    int kv_head = blockIdx.y, first = blockIdx.x * 32, tid = threadIdx.x;
    u64 plane = (u64)stride * kv_heads * FA_DIM;
    unsigned short *khi = halves, *klo = halves + plane, *vhi = klo + plane, *vlo = vhi + plane;
    for (int i = tid; i < 32 * FA_DIM / 2; i += 256) {
        int p = i / (FA_DIM / 2), d = 2 * (i % (FA_DIM / 2)), pos = first + p;
        float2 k = make_float2(0.0f, 0.0f), v = make_float2(0.0f, 0.0f);
        if (pos < positions) {
            u64 at = ((u64)pos * kv_heads + kv_head) * FA_DIM + d;
            k = *(const float2 *)(keys + at);
            v = *(const float2 *)(values + at);
            unsigned int high = fa_pack(k.x, k.y);
            float2 h = fa_unpack(high);
            *(unsigned int *)(khi + at) = high;
            *(unsigned int *)(klo + at) = fa_pack(k.x - h.x, k.y - h.y);
        }
        tile[d][p] = v.x;
        tile[d + 1][p] = v.y;
    }
    __syncthreads();
    for (int i = tid; i < FA_DIM * 16; i += 256) {
        int d = i / 16, pair = 2 * (i % 16), pos = first + pair;
        if (pos >= positions) continue;
        float a = tile[d][pair], b = tile[d][pair + 1];
        unsigned int high = fa_pack(a, b);
        float2 h = fa_unpack(high);
        u64 at = ((u64)kv_head * FA_DIM + d) * stride + pos;
        *(unsigned int *)(vhi + at) = high;
        *(unsigned int *)(vlo + at) = fa_pack(a - h.x, b - h.y);
    }
#endif
}

extern "C" __global__ void __launch_bounds__(256)
attention_prefill_mma_half(const float *q, const unsigned short *halves, float *output,
                           int heads, int kv_heads, int tokens, int count, int stride) {
#if __CUDA_ARCH__ >= 800
    attention_prefill_mma_impl<8, true, true>(q, (const float *)nullptr, (const float *)nullptr,
                                              output, heads, kv_heads, tokens, count,
                                              (const uint4 *)halves, stride);
#endif
}
#endif

#ifdef CUDA_KV_F16
// Keys per pipeline stage of attention_prefill_mma_fast_f16 (64 keys x (DIM + 8) FP16:
// ks + vs fit in 34.8 KB static SMEM at 2 CTAs/SM with zero dynamic SMEM, while K and V
// ping-pong via cp.async so global K loads overlap P*V and global V loads overlap Q*K^T).
#define FA_FAST_KEYS 64

// int8-fast causal prefill attention: unthrottled FP16-accumulate tensor cores
// (mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16, 2x issue rate on sm_120 GB202)
// for both S = Q K^T and O_tile = P_tile V_tile, flushed into FP32 softmax and FP32 O
// accumulators once per 64-key tile. Blocks run last-token-first so the longest causal
// spans start in wave 0 and tiny 1-tile blocks fill the tail.
template<int WARPS, int GROUP = 8, int DIM = FA_DIM, bool HasSharedPrefix = false>
__device__ __forceinline__ void attention_prefill_fast_impl(
    const float *q, const kv_f16 *keys, const kv_f16 *values, float *output, int heads,
    int kv_heads, int tokens, int count, int tile = -1, int tiles = -1,
    const kv_f16 *shared_keys = nullptr, const kv_f16 *shared_values = nullptr,
    int shared_prefix = 0) {
#if __CUDA_ARCH__ >= 800
    // Token tile of this block, last-token-first; a slot batch passes its own.
    if (tiles < 0) {
        tile = blockIdx.y;
        tiles = gridDim.y;
    }
    constexpr int THREADS = 32 * WARPS, K = FA_FAST_KEYS;
    constexpr bool SWIZZLE128 = (DIM == 128);
    constexpr int K_STRIDE = SWIZZLE128 ? DIM : (DIM + 8);
    // MMA row r (0..15) -> token r / GROUP of the warp, head r % GROUP.
    static_assert(GROUP == 1 || GROUP == 2 || GROUP == 4 || GROUP == 8, "GROUP must divide 8");
    constexpr int TOKENS_PER_WARP = 16 / GROUP;
    constexpr int BLOCK_TOKENS = TOKENS_PER_WARP * WARPS;
    constexpr int COLS = DIM / 8;
    constexpr int PIECES = K * COLS / THREADS;
    static_assert(PIECES * THREADS == K * COLS, "THREADS must divide the tile");
    __shared__ __align__(16) unsigned short ks[K * K_STRIDE];
    __shared__ __align__(16) unsigned short vs[K * K_STRIDE];
    int kv_head = blockIdx.x, tid = threadIdx.x;
    int first = (tiles - 1 - tile) * BLOCK_TOKENS;
    int span = count + min(tokens - 1, first + BLOCK_TOKENS - 1);
    if (span <= 0) return;

    auto select_k = [&](int end_key) -> const kv_f16 * {
        if constexpr (HasSharedPrefix) {
            return (end_key <= shared_prefix) ? shared_keys : keys;
        } else {
            (void)end_key;
            return keys;
        }
    };
    auto select_v = [&](int end_key) -> const kv_f16 * {
        if constexpr (HasSharedPrefix) {
            return (end_key <= shared_prefix) ? shared_values : values;
        } else {
            (void)end_key;
            return values;
        }
    };

    // Unconditional full-tile async copy: constant swizzle and stride when THREADS % COLS == 0.
    auto issue_plane_full = [&](unsigned short *plane, const kv_f16 *src, int base) {
        if constexpr (THREADS % COLS == 0 && (!SWIZZLE128 || ((THREADS / COLS) % 8 == 0))) {
            constexpr int KEY_STEP = THREADS / COLS;
            int k0 = tid / COLS, c = tid % COLS;
            int c_dst = SWIZZLE128 ? (c ^ (k0 & 7)) : c;
            unsigned short *dst = &plane[k0 * K_STRIDE + 8 * c_dst];
            const kv_f16 *sp = src + ((u64)(base + k0) * kv_heads + kv_head) * DIM + 8 * c;
            const int step = KEY_STEP * kv_heads * DIM;
            #pragma unroll 1
            for (int s = 0; s < PIECES; s++) {
                kv_copy_async(dst, sp);
                dst += KEY_STEP * K_STRIDE;
                sp += step;
            }
        } else {
            #pragma unroll 1
            for (int s = 0; s < PIECES; s++) {
                int i = tid + s * THREADS, key = i / COLS, c = i % COLS;
                int c_dst = SWIZZLE128 ? (c ^ (key & 7)) : c;
                u64 at = ((u64)(base + key) * kv_heads + kv_head) * DIM + 8 * c;
                kv_copy_async(&plane[key * K_STRIDE + 8 * c_dst], src + at);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    // Boundary-tile async copy: keys past span are zero-filled (masked scores, finite V).
    auto issue_plane = [&](unsigned short *plane, const kv_f16 *src, int base) {
        if (base + K <= span) {
            issue_plane_full(plane, src, base);
            return;
        }
        int n = span - base;
        #pragma unroll 1
        for (int s = 0; s < PIECES; s++) {
            int i = tid + s * THREADS, key = i / COLS, c = i % COLS;
            int c_dst = SWIZZLE128 ? (c ^ (key & 7)) : c;
            unsigned short *dst = &plane[key * K_STRIDE + 8 * c_dst];
            if (key < n) {
                u64 at = ((u64)(base + key) * kv_heads + kv_head) * DIM + 8 * c;
                kv_copy_async(dst, src + at);
            } else {
                *(uint4 *)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    issue_plane(ks, select_k(K), 0);
    // Scores are kept in log2 units: Q is pre-scaled by log2(e) / sqrt(dim).
    const float qscale = 1.4426950408889634f * rsqrtf((float)DIM);
    unsigned int qf[DIM / 16][4];
    {
        int warp = tid >> 5, lane = tid & 31, group = lane >> 2, thread = lane & 3;
        int token0 = first + TOKENS_PER_WARP * warp + group / GROUP;
        int token1 = token0 + 8 / GROUP;
        int head = kv_head * GROUP + group % GROUP;
        const float *q0 = q + ((u64)min(token0, tokens - 1) * heads + head) * DIM;
        const float *q1 = q + ((u64)min(token1, tokens - 1) * heads + head) * DIM;
        #pragma unroll
        for (int s = 0; s < DIM / 16; s++) {
            int d = 16 * s + 2 * thread;
            float2 x0 = *(const float2 *)(q0 + d), x1 = *(const float2 *)(q1 + d);
            float2 y0 = *(const float2 *)(q0 + d + 8), y1 = *(const float2 *)(q1 + d + 8);
            qf[s][0] = fa_pack(x0.x * qscale, x0.y * qscale);
            qf[s][1] = fa_pack(x1.x * qscale, x1.y * qscale);
            qf[s][2] = fa_pack(y0.x * qscale, y0.y * qscale);
            qf[s][3] = fa_pack(y1.x * qscale, y1.y * qscale);
        }
    }
    float o[DIM / 8][4];
    #pragma unroll
    for (int j = 0; j < DIM / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    // Index 0: row `group` (token0); index 1: row `group + 8` (token1).
    float maximum[2] = {FA_NEG_INF, FA_NEG_INF}, total[2] = {0.0f, 0.0f};

    // Fast interior loop (single-slot kernels): for every tile with base < full_end, all keys
    // in [base, base + K) are strictly below the causal diagonal for every token in the CTA,
    // AND the next prefetched tile [base + K, base + 2*K) is guaranteed to be a full tile.
    int base = 0;
    if constexpr (!HasSharedPrefix) {
        const int full_end = (first + BLOCK_TOKENS <= tokens && count + first >= 2 * K)
            ? (((count + first) & ~(K - 1)) - K)
            : 0;
        for (; base < full_end; base += K) {
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            issue_plane_full(vs, values, base);

            unsigned int sh[K / 16][4];
            float sf[K / 16][8];
            float step[2] = {FA_NEG_INF, FA_NEG_INF};
            constexpr int HALF_STEPS = (DIM / 16 >= 2) ? (DIM / 16 / 2) : 1;
            {
                const int l = threadIdx.x & 31;
                const int k_row_base = ((l >> 4) << 3) | (l & 7);
                const int k_col_bit = (l >> 3) & 1;
                const int lane_swz = l & 7;
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    const unsigned short *km = &ks[(k_row_base + 16 * m) * K_STRIDE];
                    #pragma unroll
                    for (int h_step = 0; h_step < DIM / 16; h_step += HALF_STEPS) {
                        unsigned int acc_h[4] = {0u, 0u, 0u, 0u};
                        #pragma unroll
                        for (int u = 0; u < HALF_STEPS; u++) {
                            int ku = h_step + u;
                            int c_k = SWIZZLE128 ? ((2 * ku + k_col_bit) ^ lane_swz) : (2 * ku + k_col_bit);
                            unsigned int b[4];
                            fa_ldmatrix_x4(b, km + 8 * c_k);
                            fa_mma_h(&acc_h[0], qf[ku], b[0], b[1]);
                            fa_mma_h(&acc_h[2], qf[ku], b[2], b[3]);
                        }
                        float2 t0 = fa_unpack(acc_h[0]), b0 = fa_unpack(acc_h[1]);
                        float2 t1 = fa_unpack(acc_h[2]), b1 = fa_unpack(acc_h[3]);
                        if (h_step == 0) {
                            sf[m][0] = t0.x; sf[m][1] = t0.y; sf[m][2] = b0.x; sf[m][3] = b0.y;
                            sf[m][4] = t1.x; sf[m][5] = t1.y; sf[m][6] = b1.x; sf[m][7] = b1.y;
                        } else {
                            sf[m][0] += t0.x; sf[m][1] += t0.y; sf[m][2] += b0.x; sf[m][3] += b0.y;
                            sf[m][4] += t1.x; sf[m][5] += t1.y; sf[m][6] += b1.x; sf[m][7] += b1.y;
                        }
                    }
                    step[0] = fmaxf(step[0], fmaxf(fmaxf(sf[m][0], sf[m][1]), fmaxf(sf[m][4], sf[m][5])));
                    step[1] = fmaxf(step[1], fmaxf(fmaxf(sf[m][2], sf[m][3]), fmaxf(sf[m][6], sf[m][7])));
                }
            }
            float rescale[2], local_bias[2], tile_alpha[2];
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                step[r] = fmaxf(step[r], __shfl_xor_sync(0xffffffff, step[r], 1));
                step[r] = fmaxf(step[r], __shfl_xor_sync(0xffffffff, step[r], 2));
                if (step[r] > maximum[r]) {
                    rescale[r] = fa_exp2(maximum[r] - step[r]);
                    maximum[r] = step[r];
                    total[r] *= rescale[r];
                } else {
                    rescale[r] = 1.0f;
                }
                float safe_step = step[r] + 1.0f;
                local_bias[r] = safe_step;
                tile_alpha[r] = fa_exp2(safe_step - maximum[r]);
            }
            if (rescale[0] != 1.0f) {
                #pragma unroll
                for (int j = 0; j < DIM / 8; j++) {
                    o[j][0] *= rescale[0];
                    o[j][1] *= rescale[0];
                }
            }
            if (rescale[1] != 1.0f) {
                #pragma unroll
                for (int j = 0; j < DIM / 8; j++) {
                    o[j][2] *= rescale[1];
                    o[j][3] *= rescale[1];
                }
            }
            float tile_sum0 = 0.0f, tile_sum1 = 0.0f;
            #pragma unroll
            for (int m = 0; m < K / 16; m++) {
                float p0 = fa_exp2(sf[m][0] - local_bias[0]), p1 = fa_exp2(sf[m][1] - local_bias[0]);
                tile_sum0 += p0 + p1; sh[m][0] = fa_pack(p0, p1);
                p0 = fa_exp2(sf[m][2] - local_bias[1]); p1 = fa_exp2(sf[m][3] - local_bias[1]);
                tile_sum1 += p0 + p1; sh[m][1] = fa_pack(p0, p1);
                p0 = fa_exp2(sf[m][4] - local_bias[0]); p1 = fa_exp2(sf[m][5] - local_bias[0]);
                tile_sum0 += p0 + p1; sh[m][2] = fa_pack(p0, p1);
                p0 = fa_exp2(sf[m][6] - local_bias[1]); p1 = fa_exp2(sf[m][7] - local_bias[1]);
                tile_sum1 += p0 + p1; sh[m][3] = fa_pack(p0, p1);
            }
            total[0] = fmaf(tile_alpha[0], tile_sum0, total[0]);
            total[1] = fmaf(tile_alpha[1], tile_sum1, total[1]);

            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            issue_plane_full(ks, keys, base + K);

            {
                const int l = threadIdx.x & 31;
                const int v_row_base = l & 15;
                const int v_col_bit = l >> 4;
                const int lane_swz = l & 7;
                #pragma unroll
                for (int j = 0; j < DIM / 8; j += 2) {
                    int c_v = SWIZZLE128 ? ((j + v_col_bit) ^ lane_swz) : (j + v_col_bit);
                    const unsigned short *vp = &vs[v_row_base * K_STRIDE + 8 * c_v];
                    unsigned int h[2][2] = {{0u, 0u}, {0u, 0u}};
                    #pragma unroll
                    for (int m = 0; m < K / 16; m++) {
                        unsigned int b[4];
                        fa_ldmatrix_x4_trans(b, vp + 16 * m * K_STRIDE);
                        fa_mma_h(h[0], sh[m], b[0], b[1]);
                        fa_mma_h(h[1], sh[m], b[2], b[3]);
                    }
                    #pragma unroll
                    for (int u = 0; u < 2; u++) {
                        float2 top = fa_unpack(h[u][0]), bottom = fa_unpack(h[u][1]);
                        o[j + u][0] = fmaf(tile_alpha[0], top.x, o[j + u][0]);
                        o[j + u][1] = fmaf(tile_alpha[0], top.y, o[j + u][1]);
                        o[j + u][2] = fmaf(tile_alpha[1], bottom.x, o[j + u][2]);
                        o[j + u][3] = fmaf(tile_alpha[1], bottom.y, o[j + u][3]);
                    }
                }
            }
        }
    }

    // Boundary / tail loop: handles causal diagonal tiles and any partial token tiles.
    int warp = tid >> 5, lane = tid & 31, group = lane >> 2, thread = lane & 3;
    int token0 = first + TOKENS_PER_WARP * warp + group / GROUP;
    int token1 = token0 + 8 / GROUP;
    int limit0 = token0 < tokens ? count + token0 : 1;
    int limit1 = token1 < tokens ? count + token1 : 1;
    int min_limit = min(limit0, limit1);
    int warp_last = min(tokens - 1, first + TOKENS_PER_WARP * (warp + 1) - 1);
    int warp_limit = first + TOKENS_PER_WARP * warp < tokens ? count + warp_last : 1;

    for (; base < span; base += K) {
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        issue_plane(vs, select_v(base + K), base);
        unsigned int sh[K / 16][4];
        float tile_alpha[2] = {0.0f, 0.0f};
        if (base < warp_limit) {
            constexpr int HALF_STEPS = (DIM / 16 >= 2) ? (DIM / 16 / 2) : 1;
            float sf[K / 16][8];
            {
                const int l = threadIdx.x & 31;
                const int k_row_base = ((l >> 4) << 3) | (l & 7);
                const int k_col_bit = (l >> 3) & 1;
                const int lane_swz = l & 7;
                #pragma unroll
                for (int h_step = 0; h_step < DIM / 16; h_step += HALF_STEPS) {
                    #pragma unroll
                    for (int m = 0; m < K / 16; m++) {
                        sh[m][0] = sh[m][1] = sh[m][2] = sh[m][3] = 0u;
                    }
                    #pragma unroll
                    for (int u = 0; u < HALF_STEPS; u++) {
                        int ku = h_step + u;
                        int c_k = SWIZZLE128 ? ((2 * ku + k_col_bit) ^ lane_swz) : (2 * ku + k_col_bit);
                        const unsigned short *kp = &ks[k_row_base * K_STRIDE + 8 * c_k];
                        #pragma unroll
                        for (int m = 0; m < K / 16; m++) {
                            unsigned int b[4];
                            fa_ldmatrix_x4(b, kp + 16 * m * K_STRIDE);
                            fa_mma_h(&sh[m][0], qf[ku], b[0], b[1]);
                            fa_mma_h(&sh[m][2], qf[ku], b[2], b[3]);
                        }
                    }
                    #pragma unroll
                    for (int m = 0; m < K / 16; m++) {
                        float2 t0 = fa_unpack(sh[m][0]), b0 = fa_unpack(sh[m][1]);
                        float2 t1 = fa_unpack(sh[m][2]), b1 = fa_unpack(sh[m][3]);
                        if (h_step == 0) {
                            sf[m][0] = t0.x; sf[m][1] = t0.y; sf[m][2] = b0.x; sf[m][3] = b0.y;
                            sf[m][4] = t1.x; sf[m][5] = t1.y; sf[m][6] = b1.x; sf[m][7] = b1.y;
                        } else {
                            sf[m][0] += t0.x; sf[m][1] += t0.y; sf[m][2] += b0.x; sf[m][3] += b0.y;
                            sf[m][4] += t1.x; sf[m][5] += t1.y; sf[m][6] += b1.x; sf[m][7] += b1.y;
                        }
                    }
                }
            }
            float step[2] = {FA_NEG_INF, FA_NEG_INF};
            if (base + K <= min_limit) {
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    step[0] = fmaxf(step[0], fmaxf(fmaxf(sf[m][0], sf[m][1]), fmaxf(sf[m][4], sf[m][5])));
                    step[1] = fmaxf(step[1], fmaxf(fmaxf(sf[m][2], sf[m][3]), fmaxf(sf[m][6], sf[m][7])));
                }
            } else {
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    int ka = base + 16 * m + 2 * thread, kb = ka + 8;
                    if (ka < limit0) step[0] = fmaxf(step[0], sf[m][0]);
                    if (ka + 1 < limit0) step[0] = fmaxf(step[0], sf[m][1]);
                    if (kb < limit0) step[0] = fmaxf(step[0], sf[m][4]);
                    if (kb + 1 < limit0) step[0] = fmaxf(step[0], sf[m][5]);
                    if (ka < limit1) step[1] = fmaxf(step[1], sf[m][2]);
                    if (ka + 1 < limit1) step[1] = fmaxf(step[1], sf[m][3]);
                    if (kb < limit1) step[1] = fmaxf(step[1], sf[m][6]);
                    if (kb + 1 < limit1) step[1] = fmaxf(step[1], sf[m][7]);
                }
            }
            float rescale[2], local_bias[2];
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                step[r] = fmaxf(step[r], __shfl_xor_sync(0xffffffff, step[r], 1));
                step[r] = fmaxf(step[r], __shfl_xor_sync(0xffffffff, step[r], 2));
                if (step[r] > maximum[r]) {
                    rescale[r] = fa_exp2(maximum[r] - step[r]);
                    maximum[r] = step[r];
                    total[r] *= rescale[r];
                } else {
                    rescale[r] = 1.0f;
                }
                float updated = maximum[r];
                float safe_step = (step[r] == FA_NEG_INF) ? updated : (step[r] + 1.0f);
                local_bias[r] = safe_step;
                tile_alpha[r] = (step[r] == FA_NEG_INF) ? 0.0f : fa_exp2(safe_step - updated);
            }
            if (rescale[0] != 1.0f) {
                #pragma unroll
                for (int j = 0; j < DIM / 8; j++) {
                    o[j][0] *= rescale[0];
                    o[j][1] *= rescale[0];
                }
            }
            if (rescale[1] != 1.0f) {
                #pragma unroll
                for (int j = 0; j < DIM / 8; j++) {
                    o[j][2] *= rescale[1];
                    o[j][3] *= rescale[1];
                }
            }
            float tile_sum0 = 0.0f, tile_sum1 = 0.0f;
            if (base + K <= min_limit) {
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    float p00 = fa_exp2(sf[m][0] - local_bias[0]), p01 = fa_exp2(sf[m][1] - local_bias[0]);
                    float p10 = fa_exp2(sf[m][2] - local_bias[1]), p11 = fa_exp2(sf[m][3] - local_bias[1]);
                    float p20 = fa_exp2(sf[m][4] - local_bias[0]), p21 = fa_exp2(sf[m][5] - local_bias[0]);
                    float p30 = fa_exp2(sf[m][6] - local_bias[1]), p31 = fa_exp2(sf[m][7] - local_bias[1]);
                    tile_sum0 += (p00 + p01) + (p20 + p21);
                    tile_sum1 += (p10 + p11) + (p30 + p31);
                    sh[m][0] = fa_pack(p00, p01);
                    sh[m][1] = fa_pack(p10, p11);
                    sh[m][2] = fa_pack(p20, p21);
                    sh[m][3] = fa_pack(p30, p31);
                }
            } else {
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    int ka = base + 16 * m + 2 * thread, kb = ka + 8;
                    float p00 = ka < limit0 ? fa_exp2(sf[m][0] - local_bias[0]) : 0.0f;
                    float p01 = ka + 1 < limit0 ? fa_exp2(sf[m][1] - local_bias[0]) : 0.0f;
                    float p10 = ka < limit1 ? fa_exp2(sf[m][2] - local_bias[1]) : 0.0f;
                    float p11 = ka + 1 < limit1 ? fa_exp2(sf[m][3] - local_bias[1]) : 0.0f;
                    float p20 = kb < limit0 ? fa_exp2(sf[m][4] - local_bias[0]) : 0.0f;
                    float p21 = kb + 1 < limit0 ? fa_exp2(sf[m][5] - local_bias[0]) : 0.0f;
                    float p30 = kb < limit1 ? fa_exp2(sf[m][6] - local_bias[1]) : 0.0f;
                    float p31 = kb + 1 < limit1 ? fa_exp2(sf[m][7] - local_bias[1]) : 0.0f;
                    tile_sum0 += (p00 + p01) + (p20 + p21);
                    tile_sum1 += (p10 + p11) + (p30 + p31);
                    sh[m][0] = fa_pack(p00, p01);
                    sh[m][1] = fa_pack(p10, p11);
                    sh[m][2] = fa_pack(p20, p21);
                    sh[m][3] = fa_pack(p30, p31);
                }
            }
            total[0] = fmaf(tile_alpha[0], tile_sum0, total[0]);
            total[1] = fmaf(tile_alpha[1], tile_sum1, total[1]);
        }
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (base + K < span) {
            issue_plane(ks, select_k(base + 2 * K), base + K);
        }
        if (base < warp_limit) {
            const int l = threadIdx.x & 31;
            const int v_row_base = l & 15;
            const int v_col_bit = l >> 4;
            const int lane_swz = l & 7;
            #pragma unroll
            for (int j = 0; j < DIM / 8; j += 2) {
                int c_v = SWIZZLE128 ? ((j + v_col_bit) ^ lane_swz) : (j + v_col_bit);
                const unsigned short *vp = &vs[v_row_base * K_STRIDE + 8 * c_v];
                unsigned int h[2][2] = {{0u, 0u}, {0u, 0u}};
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    unsigned int b[4];
                    fa_ldmatrix_x4_trans(b, vp + 16 * m * K_STRIDE);
                    fa_mma_h(h[0], sh[m], b[0], b[1]);
                    fa_mma_h(h[1], sh[m], b[2], b[3]);
                }
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    float2 top = fa_unpack(h[u][0]), bottom = fa_unpack(h[u][1]);
                    o[j + u][0] = fmaf(tile_alpha[0], top.x, o[j + u][0]);
                    o[j + u][1] = fmaf(tile_alpha[0], top.y, o[j + u][1]);
                    o[j + u][2] = fmaf(tile_alpha[1], bottom.x, o[j + u][2]);
                    o[j + u][3] = fmaf(tile_alpha[1], bottom.y, o[j + u][3]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        total[r] += __shfl_xor_sync(0xffffffff, total[r], 1);
        total[r] += __shfl_xor_sync(0xffffffff, total[r], 2);
    }
    int head = kv_head * GROUP + group % GROUP;
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int token = r ? token1 : token0;
        if (token >= tokens) continue;
        float inverse = 1.0f / total[r];
        float *out = output + ((u64)token * heads + head) * DIM + 2 * thread;
        #pragma unroll
        for (int j = 0; j < DIM / 8; j++)
            *(float2 *)(out + 8 * j) = make_float2(o[j][2 * r] * inverse, o[j][2 * r + 1] * inverse);
    }
#endif
}

extern "C" __global__ void __launch_bounds__(256)
attention_prefill_mma_fast_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                               float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_fast_impl<8, 8, 128>(q, keys, values, output, heads, kv_heads, tokens, count);
}

// 4 warps (8 tokens) per block: 32 KB swizzled SMEM => 3 CTAs/SM (12 warps/SM) on sm_120.
extern "C" __global__ void __launch_bounds__(128, 3)
attention_prefill_mma_fast4_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_fast_impl<4, 8, 128>(q, keys, values, output, heads, kv_heads, tokens, count);
}

// MHA (heads == kv_heads): 4 warps x 16 tokens = 64 tokens per block, 3 CTAs/SM on sm_120.
extern "C" __global__ void __launch_bounds__(128, 3)
attention_prefill_mma_fast_mha_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                   float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_fast_impl<4, 1, 128>(q, keys, values, output, heads, kv_heads, tokens, count);
}

// GQA group 4 with head_dim == 128 (e.g. Llama 3.1 8B, Qwen 3 8B): 8 warps x 4 tokens = 32 tokens/block.
extern "C" __global__ void __launch_bounds__(256)
attention_prefill_mma_fast_g4d128_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                      float *output, int heads, int kv_heads, int tokens,
                                      int count) {
    attention_prefill_fast_impl<8, 4, 128>(q, keys, values, output, heads, kv_heads, tokens, count);
}

// GQA group 4 with head_dim == 128, 4 warps x 4 tokens = 16 tokens/block: 32 KB SMEM => 3 CTAs/SM (12 warps/SM).
extern "C" __global__ void __launch_bounds__(128, 3)
attention_prefill_mma_fast4_g4d128_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                       float *output, int heads, int kv_heads, int tokens,
                                       int count) {
    attention_prefill_fast_impl<4, 4, 128>(q, keys, values, output, heads, kv_heads, tokens, count);
}

// attention_prefill_mma_fast4_g4d128_f16 over several slots in one launch: grid z is the
// slot, segments[4 * z] = {first row in q/output, tokens, count, shared_prefix};
// keys/values hold each slot's cache base. Tiles inside [0, shared_prefix) read segment 0's
// identical prefix rows from L2; every row computes the exact bytes of the one-slot kernel.
extern "C" __global__ void __launch_bounds__(128, 3)
attention_prefill_mma_fast4_g4d128_slots_f16(const float *q, const unsigned long long *keys,
                                             const unsigned long long *values, float *output,
                                             int heads, int kv_heads, const int *segments) {
    const int *segment = segments + 4 * blockIdx.z;
    int tokens = segment[1];
    int tiles = (tokens + 15) / 16;
    if ((int)blockIdx.y >= tiles) return;
    u64 offset = (u64)segment[0] * heads * 128;
    attention_prefill_fast_impl<4, 4, 128, true>(
        q + offset, (const kv_f16 *)keys[blockIdx.z], (const kv_f16 *)values[blockIdx.z],
        output + offset, heads, kv_heads, tokens, segment[2], blockIdx.y, tiles,
        (const kv_f16 *)keys[0], (const kv_f16 *)values[0], segment[3]);
}

// GQA group 4 with head_dim == 64 (e.g. Llama 3.2 1B): 4 warps x 4 tokens.
extern "C" __global__ void __launch_bounds__(128)
attention_prefill_mma_fast_g4d64_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                     float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_fast_impl<4, 4, 64>(q, keys, values, output, heads, kv_heads, tokens, count);
}

// MHA with head_dim == 96 (e.g. Phi-3-mini): 64 tokens per block on FP16 tensor cores.
extern "C" __global__ void __launch_bounds__(128)
attention_prefill_mma_fast_mha96_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                     float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_fast_impl<4, 1, 96>(q, keys, values, output, heads, kv_heads, tokens, count);
}
#endif

#ifdef CUDA_KV_F16
// GQA decode split pass on tensor cores over the FP16 cache (sm_80+): grid =
// (kv_heads, chunks), block = 32, dim == 128, group = heads / kv_heads <= 8. One
// warp per contiguous key range (attention_row_chunk, multiples of
// ATTENTION_ROW_BATCH) for all `group` query heads: the heads are rows 0..7 of the
// m16n8k16 A operand (rows 8..15 zero), keys its columns, so S = Q K^T and
// O += P V take 2 x 32 MMAs per 32-key stage instead of scalar FMAs. FP16 Q and P,
// FP32 accumulation and softmax (log2 units), as attention_prefill_mma_fast_f16.
// K/V stages stream through shared memory with cp.async, double buffered. Writes
// the attention_split_group partial layout (max in natural-log units) for
// attention_combine_rows.
__device__ __forceinline__ void attention_decode_mma_impl(
    const float *q, const kv_f16 *keys, const kv_f16 *values, float *partial, int heads,
    int kv_heads, int count, const int *selected_pages = nullptr, int budget_tokens = 0,
    int first = 0, int chunk_stride = -1, int chunk_offset = 0) {
#if __CUDA_ARCH__ >= 800
    constexpr int B = ATTENTION_ROW_BATCH;
    __shared__ __align__(16) unsigned short ks[2][B * FA_K_STRIDE];
    __shared__ __align__(16) unsigned short vs[2][B * FA_K_STRIDE];
    int kv_head = blockIdx.x, group = heads / kv_heads, lane = threadIdx.x;
    int g = lane / 4, t = lane % 4;
    int eff_count = (selected_pages != nullptr)
        ? quest_effective_count(count, budget_tokens)
        : count;
    // Keys [first, eff_count) split over the chunks (first is 0 unless a shared prefix
    // is attended separately; it is never combined with selected_pages).
    int chunks = gridDim.y, index = blockIdx.y;
    int chunk = attention_row_chunk(eff_count - first, chunks);
    int begin = first + index * chunk, end = min(eff_count, begin + chunk);
    if (begin >= end) return;
    const int *head_pages = (selected_pages != nullptr)
        ? (selected_pages + (u64)kv_head * (budget_tokens >> 6))
        : nullptr;
    // Scores in log2 units: Q is pre-scaled by log2(e) / sqrt(dim).
    const float qscale = 1.4426950408889634f * rsqrtf((float)FA_DIM);
    bool row = g < group;
    const float *query = q + (u64)(kv_head * group + (row ? g : 0)) * FA_DIM;
    unsigned int qf[FA_DIM / 16][2];
    #pragma unroll
    for (int s = 0; s < FA_DIM / 16; s++) {
        int d = 16 * s + 2 * t;
        float2 x = row ? *(const float2 *)(query + d) : make_float2(0.0f, 0.0f);
        float2 y = row ? *(const float2 *)(query + d + 8) : make_float2(0.0f, 0.0f);
        qf[s][0] = fa_pack(x.x * qscale, x.y * qscale);
        qf[s][1] = fa_pack(y.x * qscale, y.y * qscale);
    }
    float o[FA_DIM / 8][4];
    #pragma unroll
    for (int j = 0; j < FA_DIM / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float maximum = FA_NEG_INF, total = 0.0f;
    u64 stride = (u64)kv_heads * FA_DIM;
    const kv_f16 *key_base = keys + (u64)kv_head * FA_DIM, *value_base = values + (u64)kv_head * FA_DIM;
    auto issue = [&](int buffer, int first) {
        int n = min(B, end - first);
        int phys_first = (head_pages != nullptr)
            ? (head_pages[first >> 6] * 64 + (first & 32))
            : first;
        #pragma unroll
        for (int i = lane; i < B * FA_DIM / 8; i += 32) {
            int key = i / (FA_DIM / 8), c = i % (FA_DIM / 8);
            unsigned short *k = &ks[buffer][key * FA_K_STRIDE + 8 * c];
            unsigned short *v = &vs[buffer][key * FA_K_STRIDE + 8 * c];
            if (key < n) {
                u64 at = (u64)(phys_first + key) * stride + 8 * c;
                kv_copy_async(k, key_base + at);
                kv_copy_async(v, value_base + at);
            } else {
                *(uint4 *)k = make_uint4(0u, 0u, 0u, 0u);
                *(uint4 *)v = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    issue(0, begin);
    int buffer = 0;
    for (int base = begin; base < end; base += B, buffer ^= 1) {
        int n = min(B, end - base);
        if (base + B < end) {
            issue(buffer ^ 1, base + B);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncwarp();
        float s[B / 8][4];
        #pragma unroll
        for (int j = 0; j < B / 8; j++) {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
            const unsigned int *krow = (const unsigned int *)&ks[buffer][(8 * j + g) * FA_K_STRIDE];
            #pragma unroll
            for (int k = 0; k < FA_DIM / 16; k++) {
                unsigned int a[4] = {qf[k][0], 0u, qf[k][1], 0u};
                fa_mma(s[j], a, krow[8 * k + t], krow[8 * k + 4 + t]);
            }
        }
        float step = FA_NEG_INF;
        #pragma unroll
        for (int j = 0; j < B / 8; j++) {
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                if (8 * j + 2 * t + e >= n) s[j][e] = FA_NEG_INF;
                step = fmaxf(step, s[j][e]);
            }
        }
        step = fmaxf(step, __shfl_xor_sync(0xffffffff, step, 1));
        step = fmaxf(step, __shfl_xor_sync(0xffffffff, step, 2));
        // Finite: every stage has at least one key.
        float updated = fmaxf(maximum, step), rescale = exp2f(maximum - updated);
        maximum = updated;
        total *= rescale;
        #pragma unroll
        for (int j = 0; j < FA_DIM / 8; j++) {
            o[j][0] *= rescale;
            o[j][1] *= rescale;
        }
        #pragma unroll
        for (int j = 0; j < B / 8; j++) {
            s[j][0] = exp2f(s[j][0] - maximum);
            s[j][1] = exp2f(s[j][1] - maximum);
            total += s[j][0] + s[j][1];
        }
        #pragma unroll
        for (int k = 0; k < B / 16; k++) {
            unsigned int a[4] = {fa_pack(s[2 * k][0], s[2 * k][1]), 0u,
                                 fa_pack(s[2 * k + 1][0], s[2 * k + 1][1]), 0u};
            const unsigned short *vrow = &vs[buffer][(16 * k + lane % 16) * FA_K_STRIDE + 8 * (lane / 16)];
            #pragma unroll
            for (int j = 0; j < FA_DIM / 8; j += 2) {
                unsigned int b[4];
                fa_ldmatrix_x4_trans(b, vrow + 8 * j);
                fa_mma(o[j], a, b[0], b[1]);
                fa_mma(o[j + 1], a, b[2], b[3]);
            }
        }
        // The next iteration refills the other buffer; this one after it.
        __syncwarp();
    }
    total += __shfl_xor_sync(0xffffffff, total, 1);
    total += __shfl_xor_sync(0xffffffff, total, 2);
    if (!row) return;
    int out_stride = chunk_stride < 0 ? chunks : chunk_stride;
    float *out = partial + ((u64)(kv_head * group + g) * out_stride + chunk_offset + index) * (FA_DIM + 2);
    // dim + 2 is even: partial rows are 8-byte aligned.
    #pragma unroll
    for (int j = 0; j < FA_DIM / 8; j++)
        *(float2 *)(out + 8 * j + 2 * t) = make_float2(o[j][0], o[j][1]);
    if (t == 0) {
        out[FA_DIM] = maximum * 0.6931471805599453f;
        out[FA_DIM + 1] = total;
    }
#endif
}

extern "C" __global__ void __launch_bounds__(32)
attention_decode_mma_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                         float *partial, int dim, int heads, int kv_heads, int count) {
    attention_decode_mma_impl(q, keys, values, partial, heads, kv_heads, count);
}

extern "C" __global__ void __launch_bounds__(32)
attention_decode_mma_decode_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                float *partial, int dim, int heads, int kv_heads,
                                const int *control) {
    attention_decode_mma_impl(q, keys, values, partial, heads, kv_heads, control[1] + 1);
}

extern "C" __global__ void __launch_bounds__(32)
attention_decode_mma_sparse_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                float *partial, const int *selected_pages, int dim, int heads,
                                int kv_heads, int count, int budget_tokens) {
    attention_decode_mma_impl(q, keys, values, partial, heads, kv_heads, count, selected_pages,
                              budget_tokens);
}

// Multi-slot decode: one query token per row, each row with its own slot's FP16 cache.
// grid = (kv_heads, chunks, rows); keys[r] / values[r] are row r's cache base addresses
// for this layer, positions[r] its token's position (it attends to positions[r] + 1 keys).
// Row r writes its own block of the attention_decode_mma_f16 partial layout.
extern "C" __global__ void __launch_bounds__(32)
attention_decode_mma_slots_f16(const float *q, const unsigned long long *keys,
                               const unsigned long long *values, float *partial, int heads,
                               int kv_heads, const int *positions) {
    const int r = blockIdx.z;
    attention_decode_mma_impl(q + (u64)r * heads * FA_DIM, (const kv_f16 *)keys[r],
                              (const kv_f16 *)values[r],
                              partial + (u64)r * heads * gridDim.y * (FA_DIM + 2), heads,
                              kv_heads, positions[r] + 1);
}

extern "C" __global__ void __launch_bounds__(32)
attention_decode_mma_sparse_decode_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                       float *partial, const int *selected_pages, int dim,
                                       int heads, int kv_heads, const int *control,
                                       int budget_tokens) {
    attention_decode_mma_impl(q, keys, values, partial, heads, kv_heads, control[1] + 1,
                              selected_pages, budget_tokens);
}

// ============================================================================
// High-occupancy 4-warp Tensor-Core FP16 GQA decode attention (v2):
// - Grid = (kv_heads, chunks), Block = 128 (4 warps), 32 KB static SMEM union ->
//   3 CTAs/SM = 12 warps/SM on sm_120 (vs 4-5 warps/SM for 1-warp decode).
// - Zero __syncthreads() inside the KV loop: each warp streams its own contiguous
//   16-key tile sub-range into its own XOR-swizzled 4 KB K + 4 KB V plane.
// - Uses ldmatrix.m8n8.x4 for K (eliminating 64 scalar LDS.32/step) and fa_mma_row0
//   (freeing 32 dead row-8..15 accumulator registers -> zero spills at 3 CTAs/SM).
// - Balanced 16-key tile partitioning across `active = min(chunks, ceil(count / 16))`
//   CTAs eliminates wave cliffs at 16k/32k (e.g. 4 * 126 = 504 <= 510 CTAs in 1 wave).
// - Final 4-warp SMEM reduction reuses the KV SMEM union and writes 1 coalesced
//   partial per (head, split) for attention_combine_rows_v2*.
// ============================================================================
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void fa_mma_row0(
    float &c0, float &c1, unsigned int a0, unsigned int a2, unsigned int b0, unsigned int b1) {
    float d2 = 0.0f, d3 = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ void attention_decode_mma_v2_f16_impl(
    const float *q, const kv_f16 *keys, const kv_f16 *values, float *partial,
    int heads, int kv_heads, int count) {
#if __CUDA_ARCH__ >= 800
    constexpr int WARPS = 4, B = 16, DIM = 128;
    union SharedBuf {
        struct {
            unsigned short ks[WARPS][B * DIM]; // 16,384 B
            unsigned short vs[WARPS][B * DIM]; // 16,384 B
        } kv;
        struct {
            float o[WARPS][8][DIM];            // 16,384 B
            float m[WARPS][8];                 // 128 B
            float l[WARPS][8];                 // 128 B
        } red;
    };
    __shared__ __align__(16) SharedBuf smem;

    const int chunks = (int)gridDim.y, index = (int)blockIdx.y;
    const int tiles16 = (count + 15) >> 4;
    const int active = (chunks < tiles16) ? chunks : tiles16;
    if (index >= active) return;

    const int kv_head = (int)blockIdx.x, group = heads / kv_heads;
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;

    const int t0 = (int)(((u64)index * (u64)tiles16) / (u64)active);
    const int t1 = (int)(((u64)(index + 1) * (u64)tiles16) / (u64)active);
    const int cta_tiles = t1 - t0;
    const int wt0 = t0 + (warp * cta_tiles) / WARPS;
    const int wt1 = t0 + ((warp + 1) * cta_tiles) / WARPS;
    const int w_begin = wt0 << 4;
    const int w_end = min(count, wt1 << 4);

    const bool row_ok = g < group;
    float o[DIM / 8][2];
    float maximum = FA_NEG_INF, total = 0.0f;

    if (w_begin < w_end) {
        const float qscale = 1.4426950408889634f * rsqrtf((float)DIM);
        const float *query = q + (u64)(kv_head * group + (row_ok ? g : 0)) * DIM;
        unsigned int qf[DIM / 16][2];
        #pragma unroll
        for (int s = 0; s < DIM / 16; s++) {
            int d = 16 * s + 2 * t;
            float2 x = row_ok ? *(const float2 *)(query + d) : make_float2(0.0f, 0.0f);
            float2 y = row_ok ? *(const float2 *)(query + d + 8) : make_float2(0.0f, 0.0f);
            qf[s][0] = fa_pack(x.x * qscale, x.y * qscale);
            qf[s][1] = fa_pack(y.x * qscale, y.y * qscale);
        }
        #pragma unroll
        for (int j = 0; j < DIM / 8; j++) {
            o[j][0] = 0.0f;
            o[j][1] = 0.0f;
        }

        unsigned short *w_ks = smem.kv.ks[warp];
        unsigned short *w_vs = smem.kv.vs[warp];
        const u64 stride = (u64)kv_heads * DIM;
        const kv_f16 *key_base = keys + (u64)kv_head * DIM;
        const kv_f16 *val_base = values + (u64)kv_head * DIM;

        auto issue_plane = [&](unsigned short *dst_plane, const kv_f16 *src_base, int first) {
            int n = min(B, w_end - first);
            #pragma unroll
            for (int s = 0; s < 8; s++) {
                int i = lane + s * 32;
                int key = i >> 4, c = i & 15;
                int c_dst = c ^ (key & 7);
                unsigned short *dst = &dst_plane[key * DIM + 8 * c_dst];
                unsigned int addr = (unsigned int)__cvta_generic_to_shared(dst);
                int sz = (key < n) ? 16 : 0;
                const kv_f16 *src = src_base + (u64)(first + (key < n ? key : 0)) * stride + 8 * c;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                    :: "r"(addr), "l"(src), "r"(sz) : "memory");
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        };

        const int k_row_base = ((lane >> 4) << 3) | (lane & 7);
        const int k_col_bit = (lane >> 3) & 1;
        const int lane_swz = lane & 7;
        const int v_row_base = lane & 15;
        const int v_col_bit = lane >> 4;

        issue_plane(w_ks, key_base, w_begin);
        issue_plane(w_vs, val_base, w_begin);

        for (int base = w_begin; base < w_end; base += B) {
            const int n = min(B, w_end - base);
            const bool more = (base + B) < w_end;
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            __syncwarp();

            float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
            #pragma unroll
            for (int ku = 0; ku < DIM / 16; ku++) {
                int c_k = (2 * ku + k_col_bit) ^ lane_swz;
                unsigned int b[4];
                fa_ldmatrix_x4(b, &w_ks[k_row_base * DIM + 8 * c_k]);
                fa_mma_row0(s00, s01, qf[ku][0], qf[ku][1], b[0], b[1]);
                fa_mma_row0(s10, s11, qf[ku][0], qf[ku][1], b[2], b[3]);
            }
            __syncwarp();
            if (more) issue_plane(w_ks, key_base, base + B);

            if (n < B) {
                if (2 * t >= n) s00 = FA_NEG_INF;
                if (2 * t + 1 >= n) s01 = FA_NEG_INF;
                if (8 + 2 * t >= n) s10 = FA_NEG_INF;
                if (8 + 2 * t + 1 >= n) s11 = FA_NEG_INF;
            }
            float step = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
            step = fmaxf(step, __shfl_xor_sync(0xffffffffu, step, 1));
            step = fmaxf(step, __shfl_xor_sync(0xffffffffu, step, 2));
            if (step > maximum) {
                float rescale = exp2f(maximum - step);
                maximum = step;
                total *= rescale;
                #pragma unroll
                for (int j = 0; j < DIM / 8; j++) {
                    o[j][0] *= rescale;
                    o[j][1] *= rescale;
                }
            }
            s00 = exp2f(s00 - maximum);
            s01 = exp2f(s01 - maximum);
            s10 = exp2f(s10 - maximum);
            s11 = exp2f(s11 - maximum);
            total += (s00 + s01) + (s10 + s11);

            const unsigned int pa0 = fa_pack(s00, s01);
            const unsigned int pa2 = fa_pack(s10, s11);

            if (more) {
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncwarp();

            #pragma unroll
            for (int j = 0; j < DIM / 8; j += 2) {
                int c_v = (j + v_col_bit) ^ lane_swz;
                unsigned int b[4];
                fa_ldmatrix_x4_trans(b, &w_vs[v_row_base * DIM + 8 * c_v]);
                fa_mma_row0(o[j][0], o[j][1], pa0, pa2, b[0], b[1]);
                fa_mma_row0(o[j + 1][0], o[j + 1][1], pa0, pa2, b[2], b[3]);
            }
            __syncwarp();
            if (more) issue_plane(w_vs, val_base, base + B);
        }

        total += __shfl_xor_sync(0xffffffffu, total, 1);
        total += __shfl_xor_sync(0xffffffffu, total, 2);
    }

    __syncthreads();
    if (row_ok) {
        if (w_begin < w_end) {
            #pragma unroll
            for (int j = 0; j < DIM / 8; j++) {
                smem.red.o[warp][g][8 * j + 2 * t] = o[j][0];
                smem.red.o[warp][g][8 * j + 2 * t + 1] = o[j][1];
            }
            if (t == 0) {
                smem.red.m[warp][g] = maximum;
                smem.red.l[warp][g] = total;
            }
        } else if (t == 0) {
            smem.red.m[warp][g] = FA_NEG_INF;
            smem.red.l[warp][g] = 0.0f;
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (int h = 0; h < group; h++) {
        float m0 = smem.red.m[0][h], l0 = smem.red.l[0][h];
        float m1 = smem.red.m[1][h], l1 = smem.red.l[1][h];
        float m2 = smem.red.m[2][h], l2 = smem.red.l[2][h];
        float m3 = smem.red.m[3][h], l3 = smem.red.l[3][h];
        float mg = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        float w0 = (l0 > 0.0f) ? exp2f(m0 - mg) : 0.0f;
        float w1 = (l1 > 0.0f) ? exp2f(m1 - mg) : 0.0f;
        float w2 = (l2 > 0.0f) ? exp2f(m2 - mg) : 0.0f;
        float w3 = (l3 > 0.0f) ? exp2f(m3 - mg) : 0.0f;
        float val = 0.0f;
        if (w0 > 0.0f) val = fmaf(w0, smem.red.o[0][h][tid], val);
        if (w1 > 0.0f) val = fmaf(w1, smem.red.o[1][h][tid], val);
        if (w2 > 0.0f) val = fmaf(w2, smem.red.o[2][h][tid], val);
        if (w3 > 0.0f) val = fmaf(w3, smem.red.o[3][h][tid], val);
        float *out = partial + ((u64)(kv_head * group + h) * chunks + index) * (DIM + 2);
        out[tid] = val;
        if (tid == 0) {
            out[DIM] = mg * 0.6931471805599453f;
            out[DIM + 1] = (w0 * l0 + w1 * l1) + (w2 * l2 + w3 * l3);
        }
    }
#else
    (void)q; (void)keys; (void)values; (void)partial; (void)heads; (void)kv_heads; (void)count;
#endif
}

extern "C" __global__ void __launch_bounds__(128, 3)
attention_decode_mma_v2_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                            float *partial, int dim, int heads, int kv_heads, int count) {
    (void)dim;
    attention_decode_mma_v2_f16_impl(q, keys, values, partial, heads, kv_heads, count);
}

extern "C" __global__ void __launch_bounds__(128, 3)
attention_decode_mma_v2_decode_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                   float *partial, int dim, int heads, int kv_heads,
                                   const int *control) {
    (void)dim;
    attention_decode_mma_v2_f16_impl(q, keys, values, partial, heads, kv_heads, control[1] + 1);
}

// Shared-Prefix Split-KV Tensor-Core FlashAttention (Stage 1) over FP16 KV cache (sm_80+):
// Grid = (kv_heads, chunks, ceil(tree_len * group / 64)), Block = 128 (4 warps = 64 query rows).
// Streams [0 .. prefix_len) K and V ONCE per (kv_head, split) via double-buffered cp.async
// (34 KB static SMEM, 0 dynamic SMEM) and evaluates ALL R = tree_len * group query rows
// at 100% m16n8k16 Tensor-Core row utilization before Stage 2 (attention_tree_combine).
__device__ __forceinline__ void attention_tree_prefix_mma_f16_impl(
    const float *q, const kv_f16 *keys, const kv_f16 *values, float *partial, int heads,
    int kv_heads, int tree_len, int prefix_len, const int *selected_pages = nullptr,
    int budget_tokens = 0, int chunk_stride = -1) {
#if __CUDA_ARCH__ >= 800
    if (prefix_len <= 0) return;
    constexpr int WARPS = 4, THREADS = 32 * WARPS, B = ATTENTION_ROW_BATCH;
    __shared__ __align__(16) unsigned short ks[2][B * FA_K_STRIDE];
    __shared__ __align__(16) unsigned short vs[2][B * FA_K_STRIDE];
    int kv_head = blockIdx.x, group = heads / kv_heads;
    int total_rows = tree_len * group;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int eff_prefix = (selected_pages != nullptr)
        ? quest_effective_count(prefix_len, budget_tokens)
        : prefix_len;
    int chunks = gridDim.y, index = blockIdx.y, chunk = attention_row_chunk(eff_prefix, chunks);
    int begin = index * chunk, end = min(eff_prefix, begin + chunk);
    if (begin >= end) return;
    int out_stride = chunk_stride < 0 ? chunks : chunk_stride;
    const int *head_pages = (selected_pages != nullptr)
        ? (selected_pages + (u64)kv_head * (budget_tokens >> 6))
        : nullptr;

    int row_base = ((int)blockIdx.z * WARPS + warp) * 16;
    int r0 = row_base + g, r1 = row_base + 8 + g;
    bool valid0 = r0 < total_rows, valid1 = r1 < total_rows;
    const float qscale = 1.4426950408889634f * rsqrtf((float)FA_DIM);
    unsigned int qf[FA_DIM / 16][4];
    {
        const float *q0 = valid0
            ? (q + ((u64)(r0 / group) * heads + kv_head * group + (r0 % group)) * FA_DIM)
            : nullptr;
        const float *q1 = valid1
            ? (q + ((u64)(r1 / group) * heads + kv_head * group + (r1 % group)) * FA_DIM)
            : nullptr;
        #pragma unroll
        for (int s = 0; s < FA_DIM / 16; s++) {
            int d = 16 * s + 2 * t;
            float2 x0 = valid0 ? *(const float2 *)(q0 + d) : make_float2(0.0f, 0.0f);
            float2 x1 = valid1 ? *(const float2 *)(q1 + d) : make_float2(0.0f, 0.0f);
            float2 y0 = valid0 ? *(const float2 *)(q0 + d + 8) : make_float2(0.0f, 0.0f);
            float2 y1 = valid1 ? *(const float2 *)(q1 + d + 8) : make_float2(0.0f, 0.0f);
            qf[s][0] = fa_pack(x0.x * qscale, x0.y * qscale);
            qf[s][1] = fa_pack(x1.x * qscale, x1.y * qscale);
            qf[s][2] = fa_pack(y0.x * qscale, y0.y * qscale);
            qf[s][3] = fa_pack(y1.x * qscale, y1.y * qscale);
        }
    }
    float o[FA_DIM / 8][4];
    #pragma unroll
    for (int j = 0; j < FA_DIM / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float maximum[2] = {FA_NEG_INF, FA_NEG_INF}, total[2] = {0.0f, 0.0f};
    u64 stride = (u64)kv_heads * FA_DIM;
    const kv_f16 *key_base = keys + (u64)kv_head * FA_DIM;
    const kv_f16 *value_base = values + (u64)kv_head * FA_DIM;

    auto issue = [&](int buffer, int first) {
        int n = min(B, end - first);
        int phys_first = (head_pages != nullptr)
            ? (head_pages[first >> 6] * 64 + (first & 32))
            : first;
        #pragma unroll
        for (int i = tid; i < B * FA_DIM / 8; i += THREADS) {
            int key = i / (FA_DIM / 8), c = i % (FA_DIM / 8);
            unsigned short *k = &ks[buffer][key * FA_K_STRIDE + 8 * c];
            unsigned short *v = &vs[buffer][key * FA_K_STRIDE + 8 * c];
            if (key < n) {
                u64 at = (u64)(phys_first + key) * stride + 8 * c;
                kv_copy_async(k, key_base + at);
                kv_copy_async(v, value_base + at);
            } else {
                *(uint4 *)k = make_uint4(0u, 0u, 0u, 0u);
                *(uint4 *)v = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    issue(0, begin);
    int buffer = 0;
    for (int base = begin; base < end; base += B, buffer ^= 1) {
        int n = min(B, end - base);
        if (base + B < end) {
            issue(buffer ^ 1, base + B);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        if (row_base < total_rows) {
            float s[B / 8][4];
            #pragma unroll
            for (int j = 0; j < B / 8; j++) {
                s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
                const unsigned int *krow =
                    (const unsigned int *)&ks[buffer][(8 * j + g) * FA_K_STRIDE];
                #pragma unroll
                for (int k = 0; k < FA_DIM / 16; k++)
                    fa_mma(s[j], qf[k], krow[8 * k + t], krow[8 * k + 4 + t]);
            }
            float step[2] = {FA_NEG_INF, FA_NEG_INF};
            #pragma unroll
            for (int j = 0; j < B / 8; j++) {
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    if (8 * j + 2 * t + (e & 1) >= n) s[j][e] = FA_NEG_INF;
                    step[e >> 1] = fmaxf(step[e >> 1], s[j][e]);
                }
            }
            float rescale[2];
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                step[u] = fmaxf(step[u], __shfl_xor_sync(0xffffffffu, step[u], 1));
                step[u] = fmaxf(step[u], __shfl_xor_sync(0xffffffffu, step[u], 2));
                float updated = fmaxf(maximum[u], step[u]);
                rescale[u] = exp2f(maximum[u] - updated);
                maximum[u] = updated;
                total[u] *= rescale[u];
            }
            #pragma unroll
            for (int j = 0; j < FA_DIM / 8; j++) {
                o[j][0] *= rescale[0];
                o[j][1] *= rescale[0];
                o[j][2] *= rescale[1];
                o[j][3] *= rescale[1];
            }
            #pragma unroll
            for (int j = 0; j < B / 8; j++) {
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    s[j][e] = exp2f(s[j][e] - maximum[e >> 1]);
                    total[e >> 1] += s[j][e];
                }
            }
            #pragma unroll
            for (int k = 0; k < B / 16; k++) {
                unsigned int p[4] = {
                    fa_pack(s[2 * k][0], s[2 * k][1]),
                    fa_pack(s[2 * k][2], s[2 * k][3]),
                    fa_pack(s[2 * k + 1][0], s[2 * k + 1][1]),
                    fa_pack(s[2 * k + 1][2], s[2 * k + 1][3]),
                };
                const unsigned short *vrow =
                    &vs[buffer][(16 * k + (lane & 15)) * FA_K_STRIDE + 8 * (lane >> 4)];
                #pragma unroll
                for (int j = 0; j < FA_DIM / 8; j += 2) {
                    unsigned int b[4];
                    fa_ldmatrix_x4_trans(b, vrow + 8 * j);
                    fa_mma(o[j], p, b[0], b[1]);
                    fa_mma(o[j + 1], p, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int u = 0; u < 2; u++) {
        total[u] += __shfl_xor_sync(0xffffffffu, total[u], 1);
        total[u] += __shfl_xor_sync(0xffffffffu, total[u], 2);
    }
    if (valid0) {
        int tok0 = r0 / group, head0 = kv_head * group + (r0 % group);
        float *out0 = partial + (((u64)tok0 * heads + head0) * out_stride + index) * (FA_DIM + 2);
        #pragma unroll
        for (int j = 0; j < FA_DIM / 8; j++)
            *(float2 *)(out0 + 8 * j + 2 * t) = make_float2(o[j][0], o[j][1]);
        if (t == 0) {
            out0[FA_DIM] = maximum[0] * 0.6931471805599453f;
            out0[FA_DIM + 1] = total[0];
        }
    }
    if (valid1) {
        int tok1 = r1 / group, head1 = kv_head * group + (r1 % group);
        float *out1 = partial + (((u64)tok1 * heads + head1) * out_stride + index) * (FA_DIM + 2);
        #pragma unroll
        for (int j = 0; j < FA_DIM / 8; j++)
            *(float2 *)(out1 + 8 * j + 2 * t) = make_float2(o[j][2], o[j][3]);
        if (t == 0) {
            out1[FA_DIM] = maximum[1] * 0.6931471805599453f;
            out1[FA_DIM + 1] = total[1];
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_mma_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                              float *partial, int dim, int heads, int kv_heads, int tree_len,
                              int prefix_len) {
    attention_tree_prefix_mma_f16_impl(q, keys, values, partial, heads, kv_heads, tree_len,
                                       prefix_len);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_mma_graph_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                    float *partial, int dim, int heads, int kv_heads, int tree_len,
                                    const int *control) {
    attention_tree_prefix_mma_f16_impl(q, keys, values, partial, heads, kv_heads, tree_len,
                                       control[1]);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_mma_sparse_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                     float *partial, const int *selected_pages, int dim, int heads,
                                     int kv_heads, int tree_len, int prefix_len,
                                     int budget_tokens) {
    attention_tree_prefix_mma_f16_impl(q, keys, values, partial, heads, kv_heads, tree_len,
                                       prefix_len, selected_pages, budget_tokens);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_mma_sparse_graph_f16(const float *q, const kv_f16 *keys,
                                           const kv_f16 *values, float *partial,
                                           const int *selected_pages, int dim, int heads,
                                           int kv_heads, int tree_len, const int *control,
                                           int budget_tokens) {
    attention_tree_prefix_mma_f16_impl(q, keys, values, partial, heads, kv_heads, tree_len,
                                       control[1], selected_pages, budget_tokens);
}

// Multi-slot decode over a shared prompt prefix (cascade): keys [0, prefix_len) are
// the same tokens with the same bytes in every row's cache, so row 0's copy serves
// all rows at once. Partials: rows x heads x (prefix_chunks + suffix_chunks) x
// (dim + 2), the prefix chunks first; attention_combine_rows_slots_cascade merges them.
//
// Prefix: grid = (kv_heads, prefix_chunks, ceil(rows * group / 64)), block = 128.
extern "C" __global__ void __launch_bounds__(128)
attention_slots_prefix_f16(const float *q, const unsigned long long *keys,
                           const unsigned long long *values, float *partial, int heads,
                           int kv_heads, int rows, int prefix_len, int chunk_stride) {
    attention_tree_prefix_mma_f16_impl(q, (const kv_f16 *)keys[0], (const kv_f16 *)values[0],
                                       partial, heads, kv_heads, rows, prefix_len, nullptr, 0,
                                       chunk_stride);
}

// Suffix: grid = (kv_heads, suffix_chunks, rows), block = 32. Row r attends to its own
// keys [prefix_len, positions[r] + 1), writing chunks after the prefix_chunks ones.
extern "C" __global__ void __launch_bounds__(32)
attention_slots_suffix_f16(const float *q, const unsigned long long *keys,
                           const unsigned long long *values, float *partial, int heads,
                           int kv_heads, const int *positions, int prefix_len,
                           int prefix_chunks) {
    const int r = blockIdx.z, stride = prefix_chunks + gridDim.y;
    attention_decode_mma_impl(q + (u64)r * heads * FA_DIM, (const kv_f16 *)keys[r],
                              (const kv_f16 *)values[r],
                              partial + (u64)r * heads * stride * (FA_DIM + 2), heads, kv_heads,
                              positions[r] + 1, nullptr, 0, prefix_len, stride, prefix_chunks);
}
#endif

#ifdef CUDA_KV_Q8
#define FA_FAST_KEYS_Q8 64

#if __CUDA_ARCH__ >= 800
struct kv_q8_raw8 {
    unsigned int hdr, p0, p1;
};

__device__ __forceinline__ kv_q8_raw8 kv_prefetch8_q8(const kv_q8 *p, u64 elem_idx) {
    u64 blk = elem_idx >> 5;
    int w0 = (int)((elem_idx & 31) >> 2);
    return {__ldg(&p[blk].header), __ldg(&p[blk].qs4[w0]), __ldg(&p[blk].qs4[w0 + 1])};
}

__device__ __forceinline__ unsigned int kv_unpack4_f16x2_lo(unsigned int u, unsigned int d2) {
    unsigned int out;
    asm("{\n\t"
        ".reg .b32 p, bias;\n\t"
        "prmt.b32 p, %1, 0x64646464, 0x5140;\n\t"
        "mov.b32 bias, 0x64806480;\n\t"
        "sub.rn.f16x2 p, p, bias;\n\t"
        "mul.rn.f16x2 %0, p, %2;\n\t"
        "}"
        : "=r"(out)
        : "r"(u), "r"(d2));
    return out;
}

__device__ __forceinline__ unsigned int kv_unpack4_f16x2_hi(unsigned int u, unsigned int d2) {
    unsigned int out;
    asm("{\n\t"
        ".reg .b32 p, bias;\n\t"
        "prmt.b32 p, %1, 0x64646464, 0x7362;\n\t"
        "mov.b32 bias, 0x64806480;\n\t"
        "sub.rn.f16x2 p, p, bias;\n\t"
        "mul.rn.f16x2 %0, p, %2;\n\t"
        "}"
        : "=r"(out)
        : "r"(u), "r"(d2));
    return out;
}

__device__ __forceinline__ uint4 kv_unpack8_f16x2(kv_q8_raw8 raw) {
    unsigned int d2;
    asm("prmt.b32 %0, %1, %1, 0x1010;" : "=r"(d2) : "r"(raw.hdr));
    unsigned int u0 = raw.p0 ^ 0x80808080u;
    unsigned int u1 = raw.p1 ^ 0x80808080u;
    return make_uint4(
        kv_unpack4_f16x2_lo(u0, d2),
        kv_unpack4_f16x2_hi(u0, d2),
        kv_unpack4_f16x2_lo(u1, d2),
        kv_unpack4_f16x2_hi(u1, d2)
    );
}

// Unpacks 8 consecutive Q8_0 KV elements (`elem_idx % 8 == 0`, always inside one 32-elem
// kv_q8 block) into 4 packed f16x2 words (`uint4`) for tensor-core SMEM staging.
__device__ __forceinline__ uint4 kv_load8_f16x2(const kv_q8 *p, u64 elem_idx) {
    return kv_unpack8_f16x2(kv_prefetch8_q8(p, elem_idx));
}
#endif

template<int WARPS, int GROUP = 8, int DIM = FA_DIM>
__device__ __forceinline__ void attention_prefill_fast_q8_impl(
    const float *q, const kv_q8 *keys, const kv_q8 *values, float *output, int heads,
    int kv_heads, int tokens, int count) {
#if __CUDA_ARCH__ >= 800
    constexpr int THREADS = 32 * WARPS, K = FA_FAST_KEYS_Q8;
    constexpr bool SWIZZLE128 = (DIM == 128);
    constexpr int K_STRIDE = SWIZZLE128 ? DIM : (DIM + 8);
    static_assert(GROUP == 1 || GROUP == 2 || GROUP == 4 || GROUP == 8, "GROUP must divide 8");
    static_assert(DIM % 32 == 0, "Q8_0 KV cache requires DIM % 32 == 0");
    constexpr int TOKENS_PER_WARP = 16 / GROUP;
    constexpr int BLOCK_TOKENS = TOKENS_PER_WARP * WARPS;
    constexpr int PIECES = K * DIM / 8 / THREADS;
    static_assert(PIECES * THREADS == K * DIM / 8, "THREADS must divide the tile");
    __shared__ __align__(16) unsigned short ks[K * K_STRIDE];
    __shared__ __align__(16) unsigned short vs[K * K_STRIDE];
    int kv_head = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int group = lane / 4, thread = lane % 4;
    int first = (gridDim.y - 1 - blockIdx.y) * BLOCK_TOKENS;
    int token0 = first + TOKENS_PER_WARP * warp + group / GROUP;
    int token1 = token0 + 8 / GROUP;
    int limit0 = token0 < tokens ? count + token0 : 1;
    int limit1 = token1 < tokens ? count + token1 : 1;
    int min_limit = min(limit0, limit1);
    int warp_last = min(tokens - 1, first + TOKENS_PER_WARP * (warp + 1) - 1);
    int warp_limit = first + TOKENS_PER_WARP * warp < tokens ? count + warp_last : 1;
    int span = count + min(tokens - 1, first + BLOCK_TOKENS - 1);
    if (span <= 0) return;
    const float qscale = 1.4426950408889634f * rsqrtf((float)DIM);
    unsigned int qf[DIM / 16][4];
    {
        int head = kv_head * GROUP + group % GROUP;
        const float *q0 = q + ((u64)min(token0, tokens - 1) * heads + head) * DIM;
        const float *q1 = q + ((u64)min(token1, tokens - 1) * heads + head) * DIM;
        #pragma unroll
        for (int s = 0; s < DIM / 16; s++) {
            int d = 16 * s + 2 * thread;
            float2 x0 = *(const float2 *)(q0 + d), x1 = *(const float2 *)(q1 + d);
            float2 y0 = *(const float2 *)(q0 + d + 8), y1 = *(const float2 *)(q1 + d + 8);
            qf[s][0] = fa_pack(x0.x * qscale, x0.y * qscale);
            qf[s][1] = fa_pack(x1.x * qscale, x1.y * qscale);
            qf[s][2] = fa_pack(y0.x * qscale, y0.y * qscale);
            qf[s][3] = fa_pack(y1.x * qscale, y1.y * qscale);
        }
    }
    float o[DIM / 8][4];
    #pragma unroll
    for (int j = 0; j < DIM / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float maximum[2] = {FA_NEG_INF, FA_NEG_INF}, total[2] = {0.0f, 0.0f};
    const kv_q8_raw8 zero_raw = {0u, 0u, 0u};
    auto prefetch_plane = [&](kv_q8_raw8 (&reg)[PIECES], const kv_q8 *src, int base) {
        if (base + K <= span) {
            #pragma unroll
            for (int s = 0; s < PIECES; s++) {
                int i = tid + s * THREADS, key = i / (DIM / 8), c = i % (DIM / 8);
                u64 elem_idx = ((u64)(base + key) * kv_heads + kv_head) * DIM + 8 * c;
                reg[s] = kv_prefetch8_q8(src, elem_idx);
            }
        } else {
            int n = span - base;
            #pragma unroll
            for (int s = 0; s < PIECES; s++) {
                int i = tid + s * THREADS, key = i / (DIM / 8), c = i % (DIM / 8);
                if (key < n) {
                    u64 elem_idx = ((u64)(base + key) * kv_heads + kv_head) * DIM + 8 * c;
                    reg[s] = kv_prefetch8_q8(src, elem_idx);
                } else {
                    reg[s] = zero_raw;
                }
            }
        }
    };
    auto unpack_plane = [&](unsigned short *plane, const kv_q8_raw8 (&reg)[PIECES]) {
        #pragma unroll
        for (int s = 0; s < PIECES; s++) {
            int i = tid + s * THREADS, key = i / (DIM / 8), c = i % (DIM / 8);
            int c_dst = SWIZZLE128 ? (c ^ (key & 7)) : c;
            *(uint4 *)&plane[key * K_STRIDE + 8 * c_dst] = kv_unpack8_f16x2(reg[s]);
        }
    };
    {
        kv_q8_raw8 kr0[PIECES];
        prefetch_plane(kr0, keys, 0);
        unpack_plane(ks, kr0);
    }
    const int k_row_base = ((lane >> 4) << 3) | (lane & 7);
    const int k_col_bit = (lane >> 3) & 1;
    const int lane_swz = lane & 7;
    const int v_row_base = lane & 15;
    const int v_col_bit = lane >> 4;
    for (int base = 0; base < span; base += K) {
        __syncthreads();
        kv_q8_raw8 vr[PIECES];
        prefetch_plane(vr, values, base);
        unsigned int sh[K / 16][4];
        float tile_alpha[2] = {0.0f, 0.0f};
        if (base < warp_limit) {
            constexpr int HALF_STEPS = (DIM / 16 >= 2) ? (DIM / 16 / 2) : 1;
            float sf[K / 16][8] = {};
            #pragma unroll
            for (int h_step = 0; h_step < DIM / 16; h_step += HALF_STEPS) {
                unsigned int th[K / 16][4] = {};
                #pragma unroll
                for (int u = 0; u < HALF_STEPS; u++) {
                    int ku = h_step + u;
                    int c_k = SWIZZLE128 ? ((2 * ku + k_col_bit) ^ lane_swz) : (2 * ku + k_col_bit);
                    const unsigned short *kp = &ks[k_row_base * K_STRIDE + 8 * c_k];
                    #pragma unroll
                    for (int m = 0; m < K / 16; m++) {
                        unsigned int b[4];
                        fa_ldmatrix_x4(b, kp + 16 * m * K_STRIDE);
                        fa_mma_h(&th[m][0], qf[ku], b[0], b[1]);
                        fa_mma_h(&th[m][2], qf[ku], b[2], b[3]);
                    }
                }
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    float2 t0 = fa_unpack(th[m][0]), b0 = fa_unpack(th[m][1]);
                    float2 t1 = fa_unpack(th[m][2]), b1 = fa_unpack(th[m][3]);
                    sf[m][0] += t0.x; sf[m][1] += t0.y; sf[m][2] += b0.x; sf[m][3] += b0.y;
                    sf[m][4] += t1.x; sf[m][5] += t1.y; sf[m][6] += b1.x; sf[m][7] += b1.y;
                }
            }
            float step[2] = {FA_NEG_INF, FA_NEG_INF};
            if (base + K <= min_limit) {
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    step[0] = fmaxf(step[0], fmaxf(fmaxf(sf[m][0], sf[m][1]), fmaxf(sf[m][4], sf[m][5])));
                    step[1] = fmaxf(step[1], fmaxf(fmaxf(sf[m][2], sf[m][3]), fmaxf(sf[m][6], sf[m][7])));
                }
            } else {
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    int ka = base + 16 * m + 2 * thread, kb = ka + 8;
                    if (ka < limit0) step[0] = fmaxf(step[0], sf[m][0]);
                    if (ka + 1 < limit0) step[0] = fmaxf(step[0], sf[m][1]);
                    if (kb < limit0) step[0] = fmaxf(step[0], sf[m][4]);
                    if (kb + 1 < limit0) step[0] = fmaxf(step[0], sf[m][5]);
                    if (ka < limit1) step[1] = fmaxf(step[1], sf[m][2]);
                    if (ka + 1 < limit1) step[1] = fmaxf(step[1], sf[m][3]);
                    if (kb < limit1) step[1] = fmaxf(step[1], sf[m][6]);
                    if (kb + 1 < limit1) step[1] = fmaxf(step[1], sf[m][7]);
                }
            }
            float rescale[2], local_bias[2];
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                step[r] = fmaxf(step[r], __shfl_xor_sync(0xffffffff, step[r], 1));
                step[r] = fmaxf(step[r], __shfl_xor_sync(0xffffffff, step[r], 2));
                float updated = fmaxf(maximum[r], step[r]);
                rescale[r] = exp2f(maximum[r] - updated);
                maximum[r] = updated;
                total[r] *= rescale[r];
                float safe_step = (step[r] == FA_NEG_INF) ? updated : (step[r] + 1.0f);
                local_bias[r] = safe_step;
                tile_alpha[r] = (step[r] == FA_NEG_INF) ? 0.0f : exp2f(safe_step - updated);
            }
            #pragma unroll
            for (int j = 0; j < DIM / 8; j++) {
                o[j][0] *= rescale[0];
                o[j][1] *= rescale[0];
                o[j][2] *= rescale[1];
                o[j][3] *= rescale[1];
            }
            float tile_sum0 = 0.0f, tile_sum1 = 0.0f;
            if (base + K <= min_limit) {
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    float p00 = exp2f(sf[m][0] - local_bias[0]), p01 = exp2f(sf[m][1] - local_bias[0]);
                    float p10 = exp2f(sf[m][2] - local_bias[1]), p11 = exp2f(sf[m][3] - local_bias[1]);
                    float p20 = exp2f(sf[m][4] - local_bias[0]), p21 = exp2f(sf[m][5] - local_bias[0]);
                    float p30 = exp2f(sf[m][6] - local_bias[1]), p31 = exp2f(sf[m][7] - local_bias[1]);
                    tile_sum0 += (p00 + p01) + (p20 + p21);
                    tile_sum1 += (p10 + p11) + (p30 + p31);
                    sh[m][0] = fa_pack(p00, p01);
                    sh[m][1] = fa_pack(p10, p11);
                    sh[m][2] = fa_pack(p20, p21);
                    sh[m][3] = fa_pack(p30, p31);
                }
            } else {
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    int ka = base + 16 * m + 2 * thread, kb = ka + 8;
                    float p00 = ka < limit0 ? exp2f(sf[m][0] - local_bias[0]) : 0.0f;
                    float p01 = ka + 1 < limit0 ? exp2f(sf[m][1] - local_bias[0]) : 0.0f;
                    float p10 = ka < limit1 ? exp2f(sf[m][2] - local_bias[1]) : 0.0f;
                    float p11 = ka + 1 < limit1 ? exp2f(sf[m][3] - local_bias[1]) : 0.0f;
                    float p20 = kb < limit0 ? exp2f(sf[m][4] - local_bias[0]) : 0.0f;
                    float p21 = kb + 1 < limit0 ? exp2f(sf[m][5] - local_bias[0]) : 0.0f;
                    float p30 = kb < limit1 ? exp2f(sf[m][6] - local_bias[1]) : 0.0f;
                    float p31 = kb + 1 < limit1 ? exp2f(sf[m][7] - local_bias[1]) : 0.0f;
                    tile_sum0 += (p00 + p01) + (p20 + p21);
                    tile_sum1 += (p10 + p11) + (p30 + p31);
                    sh[m][0] = fa_pack(p00, p01);
                    sh[m][1] = fa_pack(p10, p11);
                    sh[m][2] = fa_pack(p20, p21);
                    sh[m][3] = fa_pack(p30, p31);
                }
            }
            total[0] = fmaf(tile_alpha[0], tile_sum0, total[0]);
            total[1] = fmaf(tile_alpha[1], tile_sum1, total[1]);
        }
        unpack_plane(vs, vr);
        __syncthreads();
        kv_q8_raw8 kr_next[PIECES];
        if (base + K < span) {
            prefetch_plane(kr_next, keys, base + K);
        }
        if (base < warp_limit) {
            #pragma unroll
            for (int j = 0; j < DIM / 8; j += 2) {
                int c_v = SWIZZLE128 ? ((j + v_col_bit) ^ lane_swz) : (j + v_col_bit);
                const unsigned short *vp = &vs[v_row_base * K_STRIDE + 8 * c_v];
                unsigned int h[2][2] = {{0u, 0u}, {0u, 0u}};
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    unsigned int b[4];
                    fa_ldmatrix_x4_trans(b, vp + 16 * m * K_STRIDE);
                    fa_mma_h(h[0], sh[m], b[0], b[1]);
                    fa_mma_h(h[1], sh[m], b[2], b[3]);
                }
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    float2 top = fa_unpack(h[u][0]), bottom = fa_unpack(h[u][1]);
                    o[j + u][0] = fmaf(tile_alpha[0], top.x, o[j + u][0]);
                    o[j + u][1] = fmaf(tile_alpha[0], top.y, o[j + u][1]);
                    o[j + u][2] = fmaf(tile_alpha[1], bottom.x, o[j + u][2]);
                    o[j + u][3] = fmaf(tile_alpha[1], bottom.y, o[j + u][3]);
                }
            }
        }
        if (base + K < span) {
            unpack_plane(ks, kr_next);
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        total[r] += __shfl_xor_sync(0xffffffff, total[r], 1);
        total[r] += __shfl_xor_sync(0xffffffff, total[r], 2);
    }
    int head = kv_head * GROUP + group % GROUP;
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int token = r ? token1 : token0;
        if (token >= tokens) continue;
        float inverse = 1.0f / total[r];
        float *out = output + ((u64)token * heads + head) * DIM + 2 * thread;
        #pragma unroll
        for (int j = 0; j < DIM / 8; j++)
            *(float2 *)(out + 8 * j) = make_float2(o[j][2 * r] * inverse, o[j][2 * r + 1] * inverse);
    }
#endif
}

extern "C" __global__ void __launch_bounds__(256)
attention_prefill_mma_fast_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                              float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_fast_q8_impl<8, 8, 128>(q, keys, values, output, heads, kv_heads, tokens, count);
}

extern "C" __global__ void __launch_bounds__(128, 3)
attention_prefill_mma_fast4_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                               float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_fast_q8_impl<4, 8, 128>(q, keys, values, output, heads, kv_heads, tokens, count);
}

extern "C" __global__ void __launch_bounds__(128, 3)
attention_prefill_mma_fast_mha_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                                  float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_fast_q8_impl<4, 1, 128>(q, keys, values, output, heads, kv_heads, tokens, count);
}

extern "C" __global__ void __launch_bounds__(256)
attention_prefill_mma_fast_g4d128_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                                     float *output, int heads, int kv_heads, int tokens,
                                     int count) {
    attention_prefill_fast_q8_impl<8, 4, 128>(q, keys, values, output, heads, kv_heads, tokens, count);
}

extern "C" __global__ void __launch_bounds__(128, 3)
attention_prefill_mma_fast4_g4d128_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                                      float *output, int heads, int kv_heads, int tokens,
                                      int count) {
    attention_prefill_fast_q8_impl<4, 4, 128>(q, keys, values, output, heads, kv_heads, tokens, count);
}

extern "C" __global__ void __launch_bounds__(128)
attention_prefill_mma_fast_g4d64_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                                    float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_fast_q8_impl<4, 4, 64>(q, keys, values, output, heads, kv_heads, tokens, count);
}

extern "C" __global__ void __launch_bounds__(128)
attention_prefill_mma_fast_mha96_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                                    float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_fast_q8_impl<4, 1, 96>(q, keys, values, output, heads, kv_heads, tokens, count);
}

// GQA decode split pass on tensor cores over the 4-byte-aligned Q8_0 cache (sm_80+).
// Uses half the SMEM of double-buffered FP16 (17 KB vs 34 KB per 1-warp CTA) for 2x SM
// block occupancy while cutting GDDR7 KV traffic by 43.75% (1.125 vs 2.0 bytes/elem).
__device__ __forceinline__ void attention_decode_mma_q8_impl(
    const float *q, const kv_q8 *keys, const kv_q8 *values, float *partial, int heads,
    int kv_heads, int count, const int *selected_pages = nullptr, int budget_tokens = 0) {
#if __CUDA_ARCH__ >= 800
    constexpr int B = ATTENTION_ROW_BATCH;
    __shared__ __align__(16) unsigned short ks[B * FA_K_STRIDE];
    __shared__ __align__(16) unsigned short vs[B * FA_K_STRIDE];
    int kv_head = blockIdx.x, group = heads / kv_heads, lane = threadIdx.x;
    int g = lane / 4, t = lane % 4;
    int eff_count = (selected_pages != nullptr)
        ? quest_effective_count(count, budget_tokens)
        : count;
    int chunks = gridDim.y, index = blockIdx.y, chunk = attention_row_chunk(eff_count, chunks);
    int begin = index * chunk, end = min(eff_count, begin + chunk);
    if (begin >= end) return;
    const int *head_pages = (selected_pages != nullptr)
        ? (selected_pages + (u64)kv_head * (budget_tokens >> 6))
        : nullptr;
    const float qscale = 1.4426950408889634f * rsqrtf((float)FA_DIM);
    bool row = g < group;
    const float *query = q + (u64)(kv_head * group + (row ? g : 0)) * FA_DIM;
    unsigned int qf[FA_DIM / 16][2];
    #pragma unroll
    for (int s = 0; s < FA_DIM / 16; s++) {
        int d = 16 * s + 2 * t;
        float2 x = row ? *(const float2 *)(query + d) : make_float2(0.0f, 0.0f);
        float2 y = row ? *(const float2 *)(query + d + 8) : make_float2(0.0f, 0.0f);
        qf[s][0] = fa_pack(x.x * qscale, x.y * qscale);
        qf[s][1] = fa_pack(y.x * qscale, y.y * qscale);
    }
    float o[FA_DIM / 8][4];
    #pragma unroll
    for (int j = 0; j < FA_DIM / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float maximum = FA_NEG_INF, total = 0.0f;
    const kv_q8_raw8 zero_raw = {0u, 0u, 0u};
    int key_off = lane >> 4;
    int col8 = (lane & 15) << 3;

    for (int v_base = begin; v_base < end; v_base += B) {
        int n = min(B, end - v_base);
        int base = (head_pages != nullptr)
            ? (head_pages[v_base >> 6] * 64 + (v_base & 32))
            : v_base;
        {
            kv_q8_raw8 kr[B / 2], vr[B / 2];
            if (n == B) {
                #pragma unroll
                for (int u = 0; u < B / 2; u++) {
                    int key = 2 * u + key_off;
                    u64 elem_idx = ((u64)(base + key) * kv_heads + kv_head) * FA_DIM + col8;
                    kr[u] = kv_prefetch8_q8(keys, elem_idx);
                    vr[u] = kv_prefetch8_q8(values, elem_idx);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < B / 2; u++) {
                    int key = 2 * u + key_off;
                    int safe_key = key < n ? key : (n - 1);
                    u64 elem_idx = ((u64)(base + safe_key) * kv_heads + kv_head) * FA_DIM + col8;
                    kr[u] = kv_prefetch8_q8(keys, elem_idx);
                    vr[u] = kv_prefetch8_q8(values, elem_idx);
                }
                #pragma unroll
                for (int u = 0; u < B / 2; u++) {
                    if (2 * u + key_off >= n) {
                        kr[u] = zero_raw;
                        vr[u] = zero_raw;
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < B / 2; u++) {
                int key = 2 * u + key_off;
                *(uint4 *)&ks[key * FA_K_STRIDE + col8] = kv_unpack8_f16x2(kr[u]);
                *(uint4 *)&vs[key * FA_K_STRIDE + col8] = kv_unpack8_f16x2(vr[u]);
            }
        }
        __syncwarp();
        float s[B / 8][4];
        #pragma unroll
        for (int j = 0; j < B / 8; j++) {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
            const unsigned int *krow = (const unsigned int *)&ks[(8 * j + g) * FA_K_STRIDE];
            #pragma unroll
            for (int k = 0; k < FA_DIM / 16; k++) {
                unsigned int a[4] = {qf[k][0], 0u, qf[k][1], 0u};
                fa_mma(s[j], a, krow[8 * k + t], krow[8 * k + 4 + t]);
            }
        }
        float step = FA_NEG_INF;
        #pragma unroll
        for (int j = 0; j < B / 8; j++) {
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                if (8 * j + 2 * t + e >= n) s[j][e] = FA_NEG_INF;
                step = fmaxf(step, s[j][e]);
            }
        }
        step = fmaxf(step, __shfl_xor_sync(0xffffffff, step, 1));
        step = fmaxf(step, __shfl_xor_sync(0xffffffff, step, 2));
        float updated = fmaxf(maximum, step), rescale = exp2f(maximum - updated);
        maximum = updated;
        total *= rescale;
        #pragma unroll
        for (int j = 0; j < FA_DIM / 8; j++) {
            o[j][0] *= rescale;
            o[j][1] *= rescale;
        }
        #pragma unroll
        for (int j = 0; j < B / 8; j++) {
            s[j][0] = exp2f(s[j][0] - maximum);
            s[j][1] = exp2f(s[j][1] - maximum);
            total += s[j][0] + s[j][1];
        }
        #pragma unroll
        for (int k = 0; k < B / 16; k++) {
            unsigned int a[4] = {fa_pack(s[2 * k][0], s[2 * k][1]), 0u,
                                 fa_pack(s[2 * k + 1][0], s[2 * k + 1][1]), 0u};
            const unsigned short *vrow = &vs[(16 * k + lane % 16) * FA_K_STRIDE + 8 * (lane / 16)];
            #pragma unroll
            for (int j = 0; j < FA_DIM / 8; j += 2) {
                unsigned int b[4];
                fa_ldmatrix_x4_trans(b, vrow + 8 * j);
                fa_mma(o[j], a, b[0], b[1]);
                fa_mma(o[j + 1], a, b[2], b[3]);
            }
        }
        __syncwarp();
    }
    total += __shfl_xor_sync(0xffffffff, total, 1);
    total += __shfl_xor_sync(0xffffffff, total, 2);
    if (!row) return;
    float *out = partial + ((u64)(kv_head * group + g) * chunks + index) * (FA_DIM + 2);
    #pragma unroll
    for (int j = 0; j < FA_DIM / 8; j++)
        *(float2 *)(out + 8 * j + 2 * t) = make_float2(o[j][0], o[j][1]);
    if (t == 0) {
        out[FA_DIM] = maximum * 0.6931471805599453f;
        out[FA_DIM + 1] = total;
    }
#endif
}

extern "C" __global__ void __launch_bounds__(32)
attention_decode_mma_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                        float *partial, int dim, int heads, int kv_heads, int count) {
    attention_decode_mma_q8_impl(q, keys, values, partial, heads, kv_heads, count);
}

extern "C" __global__ void __launch_bounds__(32)
attention_decode_mma_decode_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                               float *partial, int dim, int heads, int kv_heads,
                               const int *control) {
    attention_decode_mma_q8_impl(q, keys, values, partial, heads, kv_heads, control[1] + 1);
}

extern "C" __global__ void __launch_bounds__(32)
attention_decode_mma_sparse_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                               float *partial, const int *selected_pages, int dim, int heads,
                               int kv_heads, int count, int budget_tokens) {
    attention_decode_mma_q8_impl(q, keys, values, partial, heads, kv_heads, count, selected_pages,
                                 budget_tokens);
}

extern "C" __global__ void __launch_bounds__(32)
attention_decode_mma_sparse_decode_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                                      float *partial, const int *selected_pages, int dim,
                                      int heads, int kv_heads, const int *control,
                                      int budget_tokens) {
    attention_decode_mma_q8_impl(q, keys, values, partial, heads, kv_heads, control[1] + 1,
                                 selected_pages, budget_tokens);
}

// Shared-Prefix Split-KV Tensor-Core FlashAttention (Stage 1) over Q8_0 KV cache (sm_80+):
// Grid = (kv_heads, chunks, ceil(tree_len * group / 64)), Block = 128 (4 warps = 64 query rows).
// Cooperatively prefetches & unpacks Q8_0 K and V ONCE per (kv_head, split) (17 KB static SMEM,
// only 4 kv_q8_raw8 structs per thread) and evaluates ALL R = tree_len * group query rows on Tensor Cores.
__device__ __forceinline__ void attention_tree_prefix_mma_q8_impl(
    const float *q, const kv_q8 *keys, const kv_q8 *values, float *partial, int heads,
    int kv_heads, int tree_len, int prefix_len, const int *selected_pages = nullptr,
    int budget_tokens = 0) {
#if __CUDA_ARCH__ >= 800
    if (prefix_len <= 0) return;
    constexpr int WARPS = 4, THREADS = 32 * WARPS, B = ATTENTION_ROW_BATCH;
    constexpr int PIECES = B * FA_DIM / 8 / THREADS;
    static_assert(PIECES * THREADS == B * FA_DIM / 8, "THREADS must divide Q8 tile");
    __shared__ __align__(16) unsigned short ks[B * FA_K_STRIDE];
    __shared__ __align__(16) unsigned short vs[B * FA_K_STRIDE];
    int kv_head = blockIdx.x, group = heads / kv_heads;
    int total_rows = tree_len * group;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int eff_prefix = (selected_pages != nullptr)
        ? quest_effective_count(prefix_len, budget_tokens)
        : prefix_len;
    int chunks = gridDim.y, index = blockIdx.y, chunk = attention_row_chunk(eff_prefix, chunks);
    int begin = index * chunk, end = min(eff_prefix, begin + chunk);
    if (begin >= end) return;
    const int *head_pages = (selected_pages != nullptr)
        ? (selected_pages + (u64)kv_head * (budget_tokens >> 6))
        : nullptr;

    int row_base = ((int)blockIdx.z * WARPS + warp) * 16;
    int r0 = row_base + g, r1 = row_base + 8 + g;
    bool valid0 = r0 < total_rows, valid1 = r1 < total_rows;
    const float qscale = 1.4426950408889634f * rsqrtf((float)FA_DIM);
    unsigned int qf[FA_DIM / 16][4];
    {
        const float *q0 = valid0
            ? (q + ((u64)(r0 / group) * heads + kv_head * group + (r0 % group)) * FA_DIM)
            : nullptr;
        const float *q1 = valid1
            ? (q + ((u64)(r1 / group) * heads + kv_head * group + (r1 % group)) * FA_DIM)
            : nullptr;
        #pragma unroll
        for (int s = 0; s < FA_DIM / 16; s++) {
            int d = 16 * s + 2 * t;
            float2 x0 = valid0 ? *(const float2 *)(q0 + d) : make_float2(0.0f, 0.0f);
            float2 x1 = valid1 ? *(const float2 *)(q1 + d) : make_float2(0.0f, 0.0f);
            float2 y0 = valid0 ? *(const float2 *)(q0 + d + 8) : make_float2(0.0f, 0.0f);
            float2 y1 = valid1 ? *(const float2 *)(q1 + d + 8) : make_float2(0.0f, 0.0f);
            qf[s][0] = fa_pack(x0.x * qscale, x0.y * qscale);
            qf[s][1] = fa_pack(x1.x * qscale, x1.y * qscale);
            qf[s][2] = fa_pack(y0.x * qscale, y0.y * qscale);
            qf[s][3] = fa_pack(y1.x * qscale, y1.y * qscale);
        }
    }
    float o[FA_DIM / 8][4];
    #pragma unroll
    for (int j = 0; j < FA_DIM / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float maximum[2] = {FA_NEG_INF, FA_NEG_INF}, total[2] = {0.0f, 0.0f};
    const kv_q8_raw8 zero_raw = {0u, 0u, 0u};

    for (int v_base = begin; v_base < end; v_base += B) {
        int n = min(B, end - v_base);
        int base = (head_pages != nullptr)
            ? (head_pages[v_base >> 6] * 64 + (v_base & 32))
            : v_base;
        {
            kv_q8_raw8 kr[PIECES], vr[PIECES];
            #pragma unroll
            for (int u = 0; u < PIECES; u++) {
                int idx = tid + u * THREADS;
                int key = idx / (FA_DIM / 8), col8 = (idx % (FA_DIM / 8)) * 8;
                if (key < n) {
                    u64 elem_idx = ((u64)(base + key) * kv_heads + kv_head) * FA_DIM + col8;
                    kr[u] = kv_prefetch8_q8(keys, elem_idx);
                    vr[u] = kv_prefetch8_q8(values, elem_idx);
                } else {
                    kr[u] = zero_raw;
                    vr[u] = zero_raw;
                }
            }
            #pragma unroll
            for (int u = 0; u < PIECES; u++) {
                int idx = tid + u * THREADS;
                int key = idx / (FA_DIM / 8), col8 = (idx % (FA_DIM / 8)) * 8;
                *(uint4 *)&ks[key * FA_K_STRIDE + col8] = kv_unpack8_f16x2(kr[u]);
                *(uint4 *)&vs[key * FA_K_STRIDE + col8] = kv_unpack8_f16x2(vr[u]);
            }
        }
        __syncthreads();
        if (row_base < total_rows) {
            float s[B / 8][4];
            #pragma unroll
            for (int j = 0; j < B / 8; j++) {
                s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
                const unsigned int *krow =
                    (const unsigned int *)&ks[(8 * j + g) * FA_K_STRIDE];
                #pragma unroll
                for (int k = 0; k < FA_DIM / 16; k++)
                    fa_mma(s[j], qf[k], krow[8 * k + t], krow[8 * k + 4 + t]);
            }
            float step[2] = {FA_NEG_INF, FA_NEG_INF};
            #pragma unroll
            for (int j = 0; j < B / 8; j++) {
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    if (8 * j + 2 * t + (e & 1) >= n) s[j][e] = FA_NEG_INF;
                    step[e >> 1] = fmaxf(step[e >> 1], s[j][e]);
                }
            }
            float rescale[2];
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                step[u] = fmaxf(step[u], __shfl_xor_sync(0xffffffffu, step[u], 1));
                step[u] = fmaxf(step[u], __shfl_xor_sync(0xffffffffu, step[u], 2));
                float updated = fmaxf(maximum[u], step[u]);
                rescale[u] = exp2f(maximum[u] - updated);
                maximum[u] = updated;
                total[u] *= rescale[u];
            }
            #pragma unroll
            for (int j = 0; j < FA_DIM / 8; j++) {
                o[j][0] *= rescale[0];
                o[j][1] *= rescale[0];
                o[j][2] *= rescale[1];
                o[j][3] *= rescale[1];
            }
            #pragma unroll
            for (int j = 0; j < B / 8; j++) {
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    s[j][e] = exp2f(s[j][e] - maximum[e >> 1]);
                    total[e >> 1] += s[j][e];
                }
            }
            #pragma unroll
            for (int k = 0; k < B / 16; k++) {
                unsigned int p[4] = {
                    fa_pack(s[2 * k][0], s[2 * k][1]),
                    fa_pack(s[2 * k][2], s[2 * k][3]),
                    fa_pack(s[2 * k + 1][0], s[2 * k + 1][1]),
                    fa_pack(s[2 * k + 1][2], s[2 * k + 1][3]),
                };
                const unsigned short *vrow =
                    &vs[(16 * k + (lane & 15)) * FA_K_STRIDE + 8 * (lane >> 4)];
                #pragma unroll
                for (int j = 0; j < FA_DIM / 8; j += 2) {
                    unsigned int b[4];
                    fa_ldmatrix_x4_trans(b, vrow + 8 * j);
                    fa_mma(o[j], p, b[0], b[1]);
                    fa_mma(o[j + 1], p, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int u = 0; u < 2; u++) {
        total[u] += __shfl_xor_sync(0xffffffffu, total[u], 1);
        total[u] += __shfl_xor_sync(0xffffffffu, total[u], 2);
    }
    if (valid0) {
        int tok0 = r0 / group, head0 = kv_head * group + (r0 % group);
        float *out0 = partial + (((u64)tok0 * heads + head0) * chunks + index) * (FA_DIM + 2);
        #pragma unroll
        for (int j = 0; j < FA_DIM / 8; j++)
            *(float2 *)(out0 + 8 * j + 2 * t) = make_float2(o[j][0], o[j][1]);
        if (t == 0) {
            out0[FA_DIM] = maximum[0] * 0.6931471805599453f;
            out0[FA_DIM + 1] = total[0];
        }
    }
    if (valid1) {
        int tok1 = r1 / group, head1 = kv_head * group + (r1 % group);
        float *out1 = partial + (((u64)tok1 * heads + head1) * chunks + index) * (FA_DIM + 2);
        #pragma unroll
        for (int j = 0; j < FA_DIM / 8; j++)
            *(float2 *)(out1 + 8 * j + 2 * t) = make_float2(o[j][2], o[j][3]);
        if (t == 0) {
            out1[FA_DIM] = maximum[1] * 0.6931471805599453f;
            out1[FA_DIM + 1] = total[1];
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_mma_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                             float *partial, int dim, int heads, int kv_heads, int tree_len,
                             int prefix_len) {
    attention_tree_prefix_mma_q8_impl(q, keys, values, partial, heads, kv_heads, tree_len,
                                      prefix_len);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_mma_graph_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                                   float *partial, int dim, int heads, int kv_heads, int tree_len,
                                   const int *control) {
    attention_tree_prefix_mma_q8_impl(q, keys, values, partial, heads, kv_heads, tree_len,
                                      control[1]);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_mma_sparse_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                                    float *partial, const int *selected_pages, int dim, int heads,
                                    int kv_heads, int tree_len, int prefix_len,
                                    int budget_tokens) {
    attention_tree_prefix_mma_q8_impl(q, keys, values, partial, heads, kv_heads, tree_len,
                                      prefix_len, selected_pages, budget_tokens);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_mma_sparse_graph_q8(const float *q, const kv_q8 *keys,
                                          const kv_q8 *values, float *partial,
                                          const int *selected_pages, int dim, int heads,
                                          int kv_heads, int tree_len, const int *control,
                                          int budget_tokens) {
    attention_tree_prefix_mma_q8_impl(q, keys, values, partial, heads, kv_heads, tree_len,
                                      control[1], selected_pages, budget_tokens);
}
#endif

#ifdef CUDA_KV_Q4
#define FA_FAST_KEYS_Q4 64

#if __CUDA_ARCH__ >= 800
struct kv_q4_raw8 {
    unsigned int hdr;    // raw 32-bit dual-subblock header (deferred prmt so __ldg pipelines!)
    unsigned int packed; // 8 interleaved even/odd 4-bit codes from qs[w]
};

__device__ __forceinline__ kv_q4_raw8 kv_prefetch8_q4(const kv_q4 *p, u64 elem_idx) {
    u64 blk = elem_idx >> 5;
    int w = (int)((elem_idx & 31) >> 3);
    return {__ldg(&p[blk].header), __ldg(&p[blk].qs[w])};
}

__device__ __forceinline__ unsigned int kv_q4_pair_f16x2(
    unsigned int shifted, unsigned int bias2, unsigned int d2) {
    unsigned int out;
    asm("{\n\t"
        ".reg .b32 p;\n\t"
        "lop3.b32 p, %1, 0x001e001e, 0x60006000, 0xea;\n\t"
        "sub.rn.f16x2 p, p, %2;\n\t"
        "mul.rn.f16x2 %0, p, %3;\n\t"
        "}"
        : "=r"(out)
        : "r"(shifted), "r"(bias2), "r"(d2));
    return out;
}

__device__ __forceinline__ uint4 kv_unpack8_q4_f16x2(kv_q4_raw8 raw, unsigned int prmt_sel) {
    unsigned int hz2;
    asm("prmt.b32 %0, %1, %1, %2;" : "=r"(hz2) : "r"(raw.hdr), "r"(prmt_sel));
    unsigned int d2 = hz2 & 0xffe0ffe0u;
    unsigned int bias2;
    asm("lop3.b32 %0, %1, 0x001f001f, 0x60006000, 0xea;" : "=r"(bias2) : "r"(hz2));
    return make_uint4(
        kv_q4_pair_f16x2(raw.packed << 1, bias2, d2),
        kv_q4_pair_f16x2(raw.packed >> 3, bias2, d2),
        kv_q4_pair_f16x2(raw.packed >> 7, bias2, d2),
        kv_q4_pair_f16x2(raw.packed >> 11, bias2, d2)
    );
}

// Applies W = H_32 / sqrt(32) * post_scale across the 4 threads `t = lane & 3` holding one
// m16n8k16 row's 32-element block: thread `t` holds indices `{2t, 2t+1, 8+2t, 9+2t, 16+2t,
// 17+2t, 24+2t, 25+2t}` (3 in-register butterfly stages + 2 shfl_xor stages, 0 SMEM).
__device__ __forceinline__ void fwht32_mma_thread4(float (&v)[8], float post_scale) {
    const int t = threadIdx.x & 3;
    #pragma unroll
    for (int k = 0; k < 8; k += 2) {
        float a = v[k], b = v[k + 1];
        v[k] = a + b;
        v[k + 1] = a - b;
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        float other = __shfl_xor_sync(0xffffffffu, v[k], 1);
        v[k] = (t & 1) ? (other - v[k]) : (v[k] + other);
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        float other = __shfl_xor_sync(0xffffffffu, v[k], 2);
        v[k] = (t & 2) ? (other - v[k]) : (v[k] + other);
    }
    #pragma unroll
    for (int base = 0; base < 8; base += 4) {
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            float a = v[base + r], b = v[base + 2 + r];
            v[base + r] = a + b;
            v[base + 2 + r] = a - b;
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        float a = v[k], b = v[k + 4];
        v[k] = (a + b) * post_scale;
        v[k + 4] = (a - b) * post_scale;
    }
}
#endif

template<int WARPS, int GROUP = 8, int DIM = FA_DIM>
__device__ __forceinline__ void attention_prefill_fast_q4_impl(
    const float *q, const kv_q4 *keys, const kv_q4 *values, float *output, int heads,
    int kv_heads, int tokens, int count) {
#if __CUDA_ARCH__ >= 800
    constexpr int THREADS = 32 * WARPS, K = FA_FAST_KEYS_Q4;
    constexpr bool SWIZZLE128 = (DIM == 128);
    constexpr int K_STRIDE = SWIZZLE128 ? DIM : (DIM + 8);
    static_assert(GROUP == 1 || GROUP == 2 || GROUP == 4 || GROUP == 8, "GROUP must divide 8");
    static_assert(DIM % 32 == 0, "Q4_0 KV cache requires DIM % 32 == 0");
    constexpr int TOKENS_PER_WARP = 16 / GROUP;
    constexpr int BLOCK_TOKENS = TOKENS_PER_WARP * WARPS;
    constexpr int PIECES = K * DIM / 8 / THREADS;
    static_assert(PIECES * THREADS == K * DIM / 8, "THREADS must divide the tile");
    __shared__ __align__(16) unsigned short ks[K * K_STRIDE];
    __shared__ __align__(16) unsigned short vs[K * K_STRIDE];
    int kv_head = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int group = lane / 4, thread = lane % 4;
    int first = (gridDim.y - 1 - blockIdx.y) * BLOCK_TOKENS;
    int token0 = first + TOKENS_PER_WARP * warp + group / GROUP;
    int token1 = token0 + 8 / GROUP;
    int limit0 = token0 < tokens ? count + token0 : 1;
    int limit1 = token1 < tokens ? count + token1 : 1;
    int min_limit = min(limit0, limit1);
    int warp_last = min(tokens - 1, first + TOKENS_PER_WARP * (warp + 1) - 1);
    int warp_limit = first + TOKENS_PER_WARP * warp < tokens ? count + warp_last : 1;
    int span = count + min(tokens - 1, first + BLOCK_TOKENS - 1);
    if (span <= 0) return;
    const float qscale_w = (1.4426950408889634f * 0.17677669529663689f) * rsqrtf((float)DIM);
    unsigned int qf[DIM / 16][4];
    {
        int head = kv_head * GROUP + group % GROUP;
        const float *q0 = q + ((u64)min(token0, tokens - 1) * heads + head) * DIM;
        const float *q1 = q + ((u64)min(token1, tokens - 1) * heads + head) * DIM;
        #pragma unroll
        for (int b = 0; b < DIM / 32; b++) {
            int d = 32 * b + 2 * thread;
            float2 a0 = *(const float2 *)(q0 + d), b0 = *(const float2 *)(q0 + d + 8);
            float2 c0 = *(const float2 *)(q0 + d + 16), d0 = *(const float2 *)(q0 + d + 24);
            float v0[8] = {a0.x, a0.y, b0.x, b0.y, c0.x, c0.y, d0.x, d0.y};
            fwht32_mma_thread4(v0, qscale_w);

            float2 a1 = *(const float2 *)(q1 + d), b1 = *(const float2 *)(q1 + d + 8);
            float2 c1 = *(const float2 *)(q1 + d + 16), d1 = *(const float2 *)(q1 + d + 24);
            float v1[8] = {a1.x, a1.y, b1.x, b1.y, c1.x, c1.y, d1.x, d1.y};
            fwht32_mma_thread4(v1, qscale_w);

            qf[2 * b][0] = fa_pack(v0[0], v0[1]);
            qf[2 * b][1] = fa_pack(v1[0], v1[1]);
            qf[2 * b][2] = fa_pack(v0[2], v0[3]);
            qf[2 * b][3] = fa_pack(v1[2], v1[3]);
            qf[2 * b + 1][0] = fa_pack(v0[4], v0[5]);
            qf[2 * b + 1][1] = fa_pack(v1[4], v1[5]);
            qf[2 * b + 1][2] = fa_pack(v0[6], v0[7]);
            qf[2 * b + 1][3] = fa_pack(v1[6], v1[7]);
        }
    }
    float o[DIM / 8][4];
    #pragma unroll
    for (int j = 0; j < DIM / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float maximum[2] = {FA_NEG_INF, FA_NEG_INF}, total[2] = {0.0f, 0.0f};
    const kv_q4_raw8 zero_raw = {0u, 0u};
    auto prefetch_plane = [&](kv_q4_raw8 (&reg)[PIECES], const kv_q4 *src, int base) {
        if (base + K <= span) {
            #pragma unroll
            for (int s = 0; s < PIECES; s++) {
                int i = tid + s * THREADS, key = i / (DIM / 8), c = i % (DIM / 8);
                u64 elem_idx = ((u64)(base + key) * kv_heads + kv_head) * DIM + 8 * c;
                reg[s] = kv_prefetch8_q4(src, elem_idx);
            }
        } else {
            int n = span - base;
            #pragma unroll
            for (int s = 0; s < PIECES; s++) {
                int i = tid + s * THREADS, key = i / (DIM / 8), c = i % (DIM / 8);
                if (key < n) {
                    u64 elem_idx = ((u64)(base + key) * kv_heads + kv_head) * DIM + 8 * c;
                    reg[s] = kv_prefetch8_q4(src, elem_idx);
                } else {
                    reg[s] = zero_raw;
                }
            }
        }
    };
    auto unpack_plane = [&](unsigned short *plane, const kv_q4_raw8 (&reg)[PIECES]) {
        #pragma unroll
        for (int s = 0; s < PIECES; s++) {
            int i = tid + s * THREADS, key = i / (DIM / 8), c = i % (DIM / 8);
            unsigned int prmt_sel = ((c & 3) < 2) ? 0x1010u : 0x3232u;
            int c_dst = SWIZZLE128 ? (c ^ (key & 7)) : c;
            *(uint4 *)&plane[key * K_STRIDE + 8 * c_dst] = kv_unpack8_q4_f16x2(reg[s], prmt_sel);
        }
    };
    {
        kv_q4_raw8 kr0[PIECES];
        prefetch_plane(kr0, keys, 0);
        unpack_plane(ks, kr0);
    }
    const int k_row_base = ((lane >> 4) << 3) | (lane & 7);
    const int k_col_bit = (lane >> 3) & 1;
    const int lane_swz = lane & 7;
    const int v_row_base = lane & 15;
    const int v_col_bit = lane >> 4;
    for (int base = 0; base < span; base += K) {
        __syncthreads();
        kv_q4_raw8 vr[PIECES];
        prefetch_plane(vr, values, base);
        unsigned int sh[K / 16][4];
        float tile_alpha[2] = {0.0f, 0.0f};
        if (base < warp_limit) {
            constexpr int HALF_STEPS = (DIM / 16 >= 2) ? (DIM / 16 / 2) : 1;
            float sf[K / 16][8] = {};
            #pragma unroll
            for (int h_step = 0; h_step < DIM / 16; h_step += HALF_STEPS) {
                unsigned int th[K / 16][4] = {};
                #pragma unroll
                for (int u = 0; u < HALF_STEPS; u++) {
                    int ku = h_step + u;
                    int c_k = SWIZZLE128 ? ((2 * ku + k_col_bit) ^ lane_swz) : (2 * ku + k_col_bit);
                    const unsigned short *kp = &ks[k_row_base * K_STRIDE + 8 * c_k];
                    #pragma unroll
                    for (int m = 0; m < K / 16; m++) {
                        unsigned int b[4];
                        fa_ldmatrix_x4(b, kp + 16 * m * K_STRIDE);
                        fa_mma_h(&th[m][0], qf[ku], b[0], b[1]);
                        fa_mma_h(&th[m][2], qf[ku], b[2], b[3]);
                    }
                }
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    float2 t0 = fa_unpack(th[m][0]), b0 = fa_unpack(th[m][1]);
                    float2 t1 = fa_unpack(th[m][2]), b1 = fa_unpack(th[m][3]);
                    sf[m][0] += t0.x; sf[m][1] += t0.y; sf[m][2] += b0.x; sf[m][3] += b0.y;
                    sf[m][4] += t1.x; sf[m][5] += t1.y; sf[m][6] += b1.x; sf[m][7] += b1.y;
                }
            }
            float step[2] = {FA_NEG_INF, FA_NEG_INF};
            if (base + K <= min_limit) {
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    step[0] = fmaxf(step[0], fmaxf(fmaxf(sf[m][0], sf[m][1]), fmaxf(sf[m][4], sf[m][5])));
                    step[1] = fmaxf(step[1], fmaxf(fmaxf(sf[m][2], sf[m][3]), fmaxf(sf[m][6], sf[m][7])));
                }
            } else {
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    int ka = base + 16 * m + 2 * thread, kb = ka + 8;
                    if (ka < limit0) step[0] = fmaxf(step[0], sf[m][0]);
                    if (ka + 1 < limit0) step[0] = fmaxf(step[0], sf[m][1]);
                    if (kb < limit0) step[0] = fmaxf(step[0], sf[m][4]);
                    if (kb + 1 < limit0) step[0] = fmaxf(step[0], sf[m][5]);
                    if (ka < limit1) step[1] = fmaxf(step[1], sf[m][2]);
                    if (ka + 1 < limit1) step[1] = fmaxf(step[1], sf[m][3]);
                    if (kb < limit1) step[1] = fmaxf(step[1], sf[m][6]);
                    if (kb + 1 < limit1) step[1] = fmaxf(step[1], sf[m][7]);
                }
            }
            float rescale[2], local_bias[2];
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                step[r] = fmaxf(step[r], __shfl_xor_sync(0xffffffff, step[r], 1));
                step[r] = fmaxf(step[r], __shfl_xor_sync(0xffffffff, step[r], 2));
                float updated = fmaxf(maximum[r], step[r]);
                rescale[r] = exp2f(maximum[r] - updated);
                maximum[r] = updated;
                total[r] *= rescale[r];
                float safe_step = (step[r] == FA_NEG_INF) ? updated : (step[r] + 1.0f);
                local_bias[r] = safe_step;
                tile_alpha[r] = (step[r] == FA_NEG_INF) ? 0.0f : exp2f(safe_step - updated);
            }
            #pragma unroll
            for (int j = 0; j < DIM / 8; j++) {
                o[j][0] *= rescale[0];
                o[j][1] *= rescale[0];
                o[j][2] *= rescale[1];
                o[j][3] *= rescale[1];
            }
            float tile_sum0 = 0.0f, tile_sum1 = 0.0f;
            if (base + K <= min_limit) {
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    float p00 = exp2f(sf[m][0] - local_bias[0]), p01 = exp2f(sf[m][1] - local_bias[0]);
                    float p10 = exp2f(sf[m][2] - local_bias[1]), p11 = exp2f(sf[m][3] - local_bias[1]);
                    float p20 = exp2f(sf[m][4] - local_bias[0]), p21 = exp2f(sf[m][5] - local_bias[0]);
                    float p30 = exp2f(sf[m][6] - local_bias[1]), p31 = exp2f(sf[m][7] - local_bias[1]);
                    tile_sum0 += (p00 + p01) + (p20 + p21);
                    tile_sum1 += (p10 + p11) + (p30 + p31);
                    sh[m][0] = fa_pack(p00, p01);
                    sh[m][1] = fa_pack(p10, p11);
                    sh[m][2] = fa_pack(p20, p21);
                    sh[m][3] = fa_pack(p30, p31);
                }
            } else {
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    int ka = base + 16 * m + 2 * thread, kb = ka + 8;
                    float p00 = ka < limit0 ? exp2f(sf[m][0] - local_bias[0]) : 0.0f;
                    float p01 = ka + 1 < limit0 ? exp2f(sf[m][1] - local_bias[0]) : 0.0f;
                    float p10 = ka < limit1 ? exp2f(sf[m][2] - local_bias[1]) : 0.0f;
                    float p11 = ka + 1 < limit1 ? exp2f(sf[m][3] - local_bias[1]) : 0.0f;
                    float p20 = kb < limit0 ? exp2f(sf[m][4] - local_bias[0]) : 0.0f;
                    float p21 = kb + 1 < limit0 ? exp2f(sf[m][5] - local_bias[0]) : 0.0f;
                    float p30 = kb < limit1 ? exp2f(sf[m][6] - local_bias[1]) : 0.0f;
                    float p31 = kb + 1 < limit1 ? exp2f(sf[m][7] - local_bias[1]) : 0.0f;
                    tile_sum0 += (p00 + p01) + (p20 + p21);
                    tile_sum1 += (p10 + p11) + (p30 + p31);
                    sh[m][0] = fa_pack(p00, p01);
                    sh[m][1] = fa_pack(p10, p11);
                    sh[m][2] = fa_pack(p20, p21);
                    sh[m][3] = fa_pack(p30, p31);
                }
            }
            total[0] = fmaf(tile_alpha[0], tile_sum0, total[0]);
            total[1] = fmaf(tile_alpha[1], tile_sum1, total[1]);
        }
        unpack_plane(vs, vr);
        __syncthreads();
        kv_q4_raw8 kr_next[PIECES];
        if (base + K < span) {
            prefetch_plane(kr_next, keys, base + K);
        }
        if (base < warp_limit) {
            #pragma unroll
            for (int j = 0; j < DIM / 8; j += 2) {
                int c_v = SWIZZLE128 ? ((j + v_col_bit) ^ lane_swz) : (j + v_col_bit);
                const unsigned short *vp = &vs[v_row_base * K_STRIDE + 8 * c_v];
                unsigned int h[2][2] = {{0u, 0u}, {0u, 0u}};
                #pragma unroll
                for (int m = 0; m < K / 16; m++) {
                    unsigned int b[4];
                    fa_ldmatrix_x4_trans(b, vp + 16 * m * K_STRIDE);
                    fa_mma_h(h[0], sh[m], b[0], b[1]);
                    fa_mma_h(h[1], sh[m], b[2], b[3]);
                }
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    float2 top = fa_unpack(h[u][0]), bottom = fa_unpack(h[u][1]);
                    o[j + u][0] = fmaf(tile_alpha[0], top.x, o[j + u][0]);
                    o[j + u][1] = fmaf(tile_alpha[0], top.y, o[j + u][1]);
                    o[j + u][2] = fmaf(tile_alpha[1], bottom.x, o[j + u][2]);
                    o[j + u][3] = fmaf(tile_alpha[1], bottom.y, o[j + u][3]);
                }
            }
        }
        if (base + K < span) {
            unpack_plane(ks, kr_next);
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        total[r] += __shfl_xor_sync(0xffffffff, total[r], 1);
        total[r] += __shfl_xor_sync(0xffffffff, total[r], 2);
    }
    int head = kv_head * GROUP + group % GROUP;
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int token = r ? token1 : token0;
        float inv_w = (token < tokens) ? (0.17677669529663689f / total[r]) : 0.0f;
        float *out = output + ((u64)token * heads + head) * DIM + 2 * thread;
        #pragma unroll
        for (int b = 0; b < DIM / 32; b++) {
            float vo[8] = {
                o[4 * b + 0][2 * r], o[4 * b + 0][2 * r + 1],
                o[4 * b + 1][2 * r], o[4 * b + 1][2 * r + 1],
                o[4 * b + 2][2 * r], o[4 * b + 2][2 * r + 1],
                o[4 * b + 3][2 * r], o[4 * b + 3][2 * r + 1],
            };
            fwht32_mma_thread4(vo, inv_w);
            if (token < tokens) {
                *(float2 *)(out + 32 * b) = make_float2(vo[0], vo[1]);
                *(float2 *)(out + 32 * b + 8) = make_float2(vo[2], vo[3]);
                *(float2 *)(out + 32 * b + 16) = make_float2(vo[4], vo[5]);
                *(float2 *)(out + 32 * b + 24) = make_float2(vo[6], vo[7]);
            }
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(256)
attention_prefill_mma_fast_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                              float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_fast_q4_impl<8, 8, 128>(q, keys, values, output, heads, kv_heads, tokens, count);
}

extern "C" __global__ void __launch_bounds__(128, 3)
attention_prefill_mma_fast4_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                               float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_fast_q4_impl<4, 8, 128>(q, keys, values, output, heads, kv_heads, tokens, count);
}

extern "C" __global__ void __launch_bounds__(128, 3)
attention_prefill_mma_fast_mha_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                                  float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_fast_q4_impl<4, 1, 128>(q, keys, values, output, heads, kv_heads, tokens, count);
}

extern "C" __global__ void __launch_bounds__(256)
attention_prefill_mma_fast_g4d128_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                                     float *output, int heads, int kv_heads, int tokens,
                                     int count) {
    attention_prefill_fast_q4_impl<8, 4, 128>(q, keys, values, output, heads, kv_heads, tokens, count);
}

extern "C" __global__ void __launch_bounds__(128, 3)
attention_prefill_mma_fast4_g4d128_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                                      float *output, int heads, int kv_heads, int tokens,
                                      int count) {
    attention_prefill_fast_q4_impl<4, 4, 128>(q, keys, values, output, heads, kv_heads, tokens, count);
}

extern "C" __global__ void __launch_bounds__(128)
attention_prefill_mma_fast_g4d64_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                                    float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_fast_q4_impl<4, 4, 64>(q, keys, values, output, heads, kv_heads, tokens, count);
}

extern "C" __global__ void __launch_bounds__(128)
attention_prefill_mma_fast_mha96_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                                    float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_fast_q4_impl<4, 1, 96>(q, keys, values, output, heads, kv_heads, tokens, count);
}

// GQA decode split pass on tensor cores over the 20-byte Hadamard Q4_0 cache (sm_80+).
// Uses a single 8.7 KB shared plane (`kvs`) + alternating K/V register prefetch (`rbuf`),
// overlapping global V loads with Q*K^T+softmax and global next-K loads with P*V while
// cutting GDDR7 KV traffic by 68.75% vs FP16 (0.625 vs 2.0 B/elem) and 44.4% vs Q8_0!
__device__ __forceinline__ void attention_decode_mma_q4_impl(
    const float *q, const kv_q4 *keys, const kv_q4 *values, float *partial, int heads,
    int kv_heads, int count, const int *selected_pages = nullptr, int budget_tokens = 0) {
#if __CUDA_ARCH__ >= 800
    constexpr int B = ATTENTION_ROW_BATCH;
    __shared__ __align__(16) unsigned short ks[B * FA_K_STRIDE];
    __shared__ __align__(16) unsigned short vs[B * FA_K_STRIDE];
    int kv_head = blockIdx.x, group = heads / kv_heads, lane = threadIdx.x;
    int g = lane / 4, t = lane % 4;
    int eff_count = (selected_pages != nullptr)
        ? quest_effective_count(count, budget_tokens)
        : count;
    int chunks = gridDim.y, index = blockIdx.y, chunk = attention_row_chunk(eff_count, chunks);
    int begin = index * chunk, end = min(eff_count, begin + chunk);
    if (begin >= end) return;
    const int *head_pages = (selected_pages != nullptr)
        ? (selected_pages + (u64)kv_head * (budget_tokens >> 6))
        : nullptr;
    const float qscale_w = (1.4426950408889634f * 0.17677669529663689f) * rsqrtf((float)FA_DIM);
    bool row = g < group;
    const float *query = q + (u64)(kv_head * group + (row ? g : 0)) * FA_DIM;
    unsigned int qf[FA_DIM / 16][2];
    #pragma unroll
    for (int b = 0; b < FA_DIM / 32; b++) {
        int d = 32 * b + 2 * t;
        float2 x = row ? *(const float2 *)(query + d) : make_float2(0.0f, 0.0f);
        float2 y = row ? *(const float2 *)(query + d + 8) : make_float2(0.0f, 0.0f);
        float2 z = row ? *(const float2 *)(query + d + 16) : make_float2(0.0f, 0.0f);
        float2 w = row ? *(const float2 *)(query + d + 24) : make_float2(0.0f, 0.0f);
        float vq[8] = {x.x, x.y, y.x, y.y, z.x, z.y, w.x, w.y};
        fwht32_mma_thread4(vq, qscale_w);
        qf[2 * b][0] = fa_pack(vq[0], vq[1]);
        qf[2 * b][1] = fa_pack(vq[2], vq[3]);
        qf[2 * b + 1][0] = fa_pack(vq[4], vq[5]);
        qf[2 * b + 1][1] = fa_pack(vq[6], vq[7]);
    }
    float o[FA_DIM / 8][4];
    #pragma unroll
    for (int j = 0; j < FA_DIM / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float maximum = FA_NEG_INF, total = 0.0f;
    const kv_q4_raw8 zero_raw = {0u, 0u};
    const int key_off = lane >> 4;
    const int col8 = (lane & 15) << 3;
    const unsigned int prmt_sel = ((lane & 3) < 2) ? 0x1010u : 0x3232u;

    for (int v_base = begin; v_base < end; v_base += B) {
        int n = min(B, end - v_base);
        int base = (head_pages != nullptr)
            ? (head_pages[v_base >> 6] * 64 + (v_base & 32))
            : v_base;
        if (n <= 16) {
            kv_q4_raw8 kr[B / 4], vr[B / 4];
            #pragma unroll
            for (int u = 0; u < B / 4; u++) {
                int key = 2 * u + key_off;
                int safe_key = key < n ? key : (n - 1);
                u64 elem_idx = ((u64)(base + safe_key) * kv_heads + kv_head) * FA_DIM + col8;
                kr[u] = kv_prefetch8_q4(keys, elem_idx);
                vr[u] = kv_prefetch8_q4(values, elem_idx);
            }
            #pragma unroll
            for (int u = 0; u < B / 4; u++) {
                if (2 * u + key_off >= n) {
                    kr[u] = zero_raw;
                    vr[u] = zero_raw;
                }
            }
            #pragma unroll
            for (int u = 0; u < B / 4; u++) {
                int key = 2 * u + key_off;
                *(uint4 *)&ks[key * FA_K_STRIDE + col8] = kv_unpack8_q4_f16x2(kr[u], prmt_sel);
                *(uint4 *)&vs[key * FA_K_STRIDE + col8] = kv_unpack8_q4_f16x2(vr[u], prmt_sel);
            }
            __syncwarp();
            float s[2][4];
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
                const unsigned int *krow = (const unsigned int *)&ks[(8 * j + g) * FA_K_STRIDE];
                #pragma unroll
                for (int k = 0; k < FA_DIM / 16; k++) {
                    unsigned int a[4] = {qf[k][0], 0u, qf[k][1], 0u};
                    fa_mma(s[j], a, krow[8 * k + t], krow[8 * k + 4 + t]);
                }
            }
            float step = FA_NEG_INF;
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    if (8 * j + 2 * t + e >= n) s[j][e] = FA_NEG_INF;
                    step = fmaxf(step, s[j][e]);
                }
            }
            step = fmaxf(step, __shfl_xor_sync(0xffffffff, step, 1));
            step = fmaxf(step, __shfl_xor_sync(0xffffffff, step, 2));
            float updated = fmaxf(maximum, step), rescale = exp2f(maximum - updated);
            maximum = updated;
            total *= rescale;
            #pragma unroll
            for (int j = 0; j < FA_DIM / 8; j++) {
                o[j][0] *= rescale;
                o[j][1] *= rescale;
            }
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                s[j][0] = exp2f(s[j][0] - maximum);
                s[j][1] = exp2f(s[j][1] - maximum);
                total += s[j][0] + s[j][1];
            }
            unsigned int a[4] = {fa_pack(s[0][0], s[0][1]), 0u,
                                 fa_pack(s[1][0], s[1][1]), 0u};
            const unsigned short *vrow = &vs[(lane % 16) * FA_K_STRIDE + 8 * (lane / 16)];
            #pragma unroll
            for (int j = 0; j < FA_DIM / 8; j += 2) {
                unsigned int b[4];
                fa_ldmatrix_x4_trans(b, vrow + 8 * j);
                fa_mma(o[j], a, b[0], b[1]);
                fa_mma(o[j + 1], a, b[2], b[3]);
            }
            __syncwarp();
            continue;
        }
        {
            kv_q4_raw8 kr[B / 2], vr[B / 2];
            if (n == B) {
                #pragma unroll
                for (int u = 0; u < B / 2; u++) {
                    int key = 2 * u + key_off;
                    u64 elem_idx = ((u64)(base + key) * kv_heads + kv_head) * FA_DIM + col8;
                    kr[u] = kv_prefetch8_q4(keys, elem_idx);
                    vr[u] = kv_prefetch8_q4(values, elem_idx);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < B / 2; u++) {
                    int key = 2 * u + key_off;
                    int safe_key = key < n ? key : (n - 1);
                    u64 elem_idx = ((u64)(base + safe_key) * kv_heads + kv_head) * FA_DIM + col8;
                    kr[u] = kv_prefetch8_q4(keys, elem_idx);
                    vr[u] = kv_prefetch8_q4(values, elem_idx);
                }
                #pragma unroll
                for (int u = 0; u < B / 2; u++) {
                    if (2 * u + key_off >= n) {
                        kr[u] = zero_raw;
                        vr[u] = zero_raw;
                    }
                }
            }
            #pragma unroll
            for (int u = 0; u < B / 2; u++) {
                int key = 2 * u + key_off;
                *(uint4 *)&ks[key * FA_K_STRIDE + col8] = kv_unpack8_q4_f16x2(kr[u], prmt_sel);
                *(uint4 *)&vs[key * FA_K_STRIDE + col8] = kv_unpack8_q4_f16x2(vr[u], prmt_sel);
            }
        }
        __syncwarp();
        float s[B / 8][4];
        #pragma unroll
        for (int j = 0; j < B / 8; j++) {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
            const unsigned int *krow = (const unsigned int *)&ks[(8 * j + g) * FA_K_STRIDE];
            #pragma unroll
            for (int k = 0; k < FA_DIM / 16; k++) {
                unsigned int a[4] = {qf[k][0], 0u, qf[k][1], 0u};
                fa_mma(s[j], a, krow[8 * k + t], krow[8 * k + 4 + t]);
            }
        }
        float step = FA_NEG_INF;
        #pragma unroll
        for (int j = 0; j < B / 8; j++) {
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                if (8 * j + 2 * t + e >= n) s[j][e] = FA_NEG_INF;
                step = fmaxf(step, s[j][e]);
            }
        }
        step = fmaxf(step, __shfl_xor_sync(0xffffffff, step, 1));
        step = fmaxf(step, __shfl_xor_sync(0xffffffff, step, 2));
        float updated = fmaxf(maximum, step), rescale = exp2f(maximum - updated);
        maximum = updated;
        total *= rescale;
        #pragma unroll
        for (int j = 0; j < FA_DIM / 8; j++) {
            o[j][0] *= rescale;
            o[j][1] *= rescale;
        }
        #pragma unroll
        for (int j = 0; j < B / 8; j++) {
            s[j][0] = exp2f(s[j][0] - maximum);
            s[j][1] = exp2f(s[j][1] - maximum);
            total += s[j][0] + s[j][1];
        }
        #pragma unroll
        for (int k = 0; k < B / 16; k++) {
            unsigned int a[4] = {fa_pack(s[2 * k][0], s[2 * k][1]), 0u,
                                 fa_pack(s[2 * k + 1][0], s[2 * k + 1][1]), 0u};
            const unsigned short *vrow = &vs[(16 * k + lane % 16) * FA_K_STRIDE + 8 * (lane / 16)];
            #pragma unroll
            for (int j = 0; j < FA_DIM / 8; j += 2) {
                unsigned int b[4];
                fa_ldmatrix_x4_trans(b, vrow + 8 * j);
                fa_mma(o[j], a, b[0], b[1]);
                fa_mma(o[j + 1], a, b[2], b[3]);
            }
        }
        __syncwarp();
    }
    total += __shfl_xor_sync(0xffffffff, total, 1);
    total += __shfl_xor_sync(0xffffffff, total, 2);
    if (!row) return;
    // Output remains in rotated W-space here and is un-rotated ONCE per head in
    // attention_combine_rows*_q4 / attention_combine_rows_o_prep_decode_q4!
    float *out = partial + ((u64)(kv_head * group + g) * chunks + index) * (FA_DIM + 2);
    #pragma unroll
    for (int j = 0; j < FA_DIM / 8; j++)
        *(float2 *)(out + 8 * j + 2 * t) = make_float2(o[j][0], o[j][1]);
    if (t == 0) {
        out[FA_DIM] = maximum * 0.6931471805599453f;
        out[FA_DIM + 1] = total;
    }
#endif
}

extern "C" __global__ void __launch_bounds__(32)
attention_decode_mma_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                        float *partial, int dim, int heads, int kv_heads, int count) {
    attention_decode_mma_q4_impl(q, keys, values, partial, heads, kv_heads, count);
}

extern "C" __global__ void __launch_bounds__(32)
attention_decode_mma_decode_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                               float *partial, int dim, int heads, int kv_heads,
                               const int *control) {
    attention_decode_mma_q4_impl(q, keys, values, partial, heads, kv_heads, control[1] + 1);
}

extern "C" __global__ void __launch_bounds__(32)
attention_decode_mma_sparse_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                               float *partial, const int *selected_pages, int dim, int heads,
                               int kv_heads, int count, int budget_tokens) {
    attention_decode_mma_q4_impl(q, keys, values, partial, heads, kv_heads, count, selected_pages,
                                 budget_tokens);
}

extern "C" __global__ void __launch_bounds__(32)
attention_decode_mma_sparse_decode_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                                      float *partial, const int *selected_pages, int dim,
                                      int heads, int kv_heads, const int *control,
                                      int budget_tokens) {
    attention_decode_mma_q4_impl(q, keys, values, partial, heads, kv_heads, control[1] + 1,
                                 selected_pages, budget_tokens);
}

// Shared-Prefix Split-KV Tensor-Core FlashAttention (Stage 1) over Hadamard Q4_0 KV cache (sm_80+):
// Grid = (kv_heads, chunks, ceil(tree_len * group / 64)), Block = 128 (4 warps = 64 query rows).
__device__ __forceinline__ void attention_tree_prefix_mma_q4_impl(
    const float *q, const kv_q4 *keys, const kv_q4 *values, float *partial, int heads,
    int kv_heads, int tree_len, int prefix_len, const int *selected_pages = nullptr,
    int budget_tokens = 0) {
#if __CUDA_ARCH__ >= 800
    if (prefix_len <= 0) return;
    constexpr int WARPS = 4, THREADS = 32 * WARPS, B = ATTENTION_ROW_BATCH;
    constexpr int PIECES = B * FA_DIM / 8 / THREADS;
    static_assert(PIECES * THREADS == B * FA_DIM / 8, "THREADS must divide Q4 tile");
    __shared__ __align__(16) unsigned short ks[B * FA_K_STRIDE];
    __shared__ __align__(16) unsigned short vs[B * FA_K_STRIDE];
    int kv_head = blockIdx.x, group = heads / kv_heads;
    int total_rows = tree_len * group;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;
    int eff_prefix = (selected_pages != nullptr)
        ? quest_effective_count(prefix_len, budget_tokens)
        : prefix_len;
    int chunks = gridDim.y, index = blockIdx.y, chunk = attention_row_chunk(eff_prefix, chunks);
    int begin = index * chunk, end = min(eff_prefix, begin + chunk);
    if (begin >= end) return;
    const int *head_pages = (selected_pages != nullptr)
        ? (selected_pages + (u64)kv_head * (budget_tokens >> 6))
        : nullptr;

    int row_base = ((int)blockIdx.z * WARPS + warp) * 16;
    int r0 = row_base + g, r1 = row_base + 8 + g;
    bool valid0 = r0 < total_rows, valid1 = r1 < total_rows;
    const float qscale_w = (1.4426950408889634f * 0.17677669529663689f) * rsqrtf((float)FA_DIM);
    unsigned int qf[FA_DIM / 16][4];
    {
        const float *q0 = valid0
            ? (q + ((u64)(r0 / group) * heads + kv_head * group + (r0 % group)) * FA_DIM)
            : nullptr;
        const float *q1 = valid1
            ? (q + ((u64)(r1 / group) * heads + kv_head * group + (r1 % group)) * FA_DIM)
            : nullptr;
        #pragma unroll
        for (int b = 0; b < FA_DIM / 32; b++) {
            int d = 32 * b + 2 * t;
            float2 a0 = valid0 ? *(const float2 *)(q0 + d) : make_float2(0.0f, 0.0f);
            float2 b0 = valid0 ? *(const float2 *)(q0 + d + 8) : make_float2(0.0f, 0.0f);
            float2 c0 = valid0 ? *(const float2 *)(q0 + d + 16) : make_float2(0.0f, 0.0f);
            float2 d0 = valid0 ? *(const float2 *)(q0 + d + 24) : make_float2(0.0f, 0.0f);
            float v0[8] = {a0.x, a0.y, b0.x, b0.y, c0.x, c0.y, d0.x, d0.y};
            fwht32_mma_thread4(v0, qscale_w);

            float2 a1 = valid1 ? *(const float2 *)(q1 + d) : make_float2(0.0f, 0.0f);
            float2 b1 = valid1 ? *(const float2 *)(q1 + d + 8) : make_float2(0.0f, 0.0f);
            float2 c1 = valid1 ? *(const float2 *)(q1 + d + 16) : make_float2(0.0f, 0.0f);
            float2 d1 = valid1 ? *(const float2 *)(q1 + d + 24) : make_float2(0.0f, 0.0f);
            float v1[8] = {a1.x, a1.y, b1.x, b1.y, c1.x, c1.y, d1.x, d1.y};
            fwht32_mma_thread4(v1, qscale_w);

            qf[2 * b][0] = fa_pack(v0[0], v0[1]);
            qf[2 * b][1] = fa_pack(v1[0], v1[1]);
            qf[2 * b][2] = fa_pack(v0[2], v0[3]);
            qf[2 * b][3] = fa_pack(v1[2], v1[3]);
            qf[2 * b + 1][0] = fa_pack(v0[4], v0[5]);
            qf[2 * b + 1][1] = fa_pack(v1[4], v1[5]);
            qf[2 * b + 1][2] = fa_pack(v0[6], v0[7]);
            qf[2 * b + 1][3] = fa_pack(v1[6], v1[7]);
        }
    }
    float o[FA_DIM / 8][4];
    #pragma unroll
    for (int j = 0; j < FA_DIM / 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    float maximum[2] = {FA_NEG_INF, FA_NEG_INF}, total[2] = {0.0f, 0.0f};
    const kv_q4_raw8 zero_raw = {0u, 0u};

    for (int v_base = begin; v_base < end; v_base += B) {
        int n = min(B, end - v_base);
        int base = (head_pages != nullptr)
            ? (head_pages[v_base >> 6] * 64 + (v_base & 32))
            : v_base;
        {
            kv_q4_raw8 kr[PIECES], vr[PIECES];
            #pragma unroll
            for (int u = 0; u < PIECES; u++) {
                int idx = tid + u * THREADS;
                int key = idx / (FA_DIM / 8), col8 = (idx % (FA_DIM / 8)) * 8;
                if (key < n) {
                    u64 elem_idx = ((u64)(base + key) * kv_heads + kv_head) * FA_DIM + col8;
                    kr[u] = kv_prefetch8_q4(keys, elem_idx);
                    vr[u] = kv_prefetch8_q4(values, elem_idx);
                } else {
                    kr[u] = zero_raw;
                    vr[u] = zero_raw;
                }
            }
            #pragma unroll
            for (int u = 0; u < PIECES; u++) {
                int idx = tid + u * THREADS;
                int key = idx / (FA_DIM / 8), col8 = (idx % (FA_DIM / 8)) * 8;
                unsigned int prmt_sel = (((col8 >> 3) & 3) < 2) ? 0x1010u : 0x3232u;
                *(uint4 *)&ks[key * FA_K_STRIDE + col8] = kv_unpack8_q4_f16x2(kr[u], prmt_sel);
                *(uint4 *)&vs[key * FA_K_STRIDE + col8] = kv_unpack8_q4_f16x2(vr[u], prmt_sel);
            }
        }
        __syncthreads();
        if (row_base < total_rows) {
            float s[B / 8][4];
            #pragma unroll
            for (int j = 0; j < B / 8; j++) {
                s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
                const unsigned int *krow =
                    (const unsigned int *)&ks[(8 * j + g) * FA_K_STRIDE];
                #pragma unroll
                for (int k = 0; k < FA_DIM / 16; k++)
                    fa_mma(s[j], qf[k], krow[8 * k + t], krow[8 * k + 4 + t]);
            }
            float step[2] = {FA_NEG_INF, FA_NEG_INF};
            #pragma unroll
            for (int j = 0; j < B / 8; j++) {
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    if (8 * j + 2 * t + (e & 1) >= n) s[j][e] = FA_NEG_INF;
                    step[e >> 1] = fmaxf(step[e >> 1], s[j][e]);
                }
            }
            float rescale[2];
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                step[u] = fmaxf(step[u], __shfl_xor_sync(0xffffffffu, step[u], 1));
                step[u] = fmaxf(step[u], __shfl_xor_sync(0xffffffffu, step[u], 2));
                float updated = fmaxf(maximum[u], step[u]);
                rescale[u] = exp2f(maximum[u] - updated);
                maximum[u] = updated;
                total[u] *= rescale[u];
            }
            #pragma unroll
            for (int j = 0; j < FA_DIM / 8; j++) {
                o[j][0] *= rescale[0];
                o[j][1] *= rescale[0];
                o[j][2] *= rescale[1];
                o[j][3] *= rescale[1];
            }
            #pragma unroll
            for (int j = 0; j < B / 8; j++) {
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    s[j][e] = exp2f(s[j][e] - maximum[e >> 1]);
                    total[e >> 1] += s[j][e];
                }
            }
            #pragma unroll
            for (int k = 0; k < B / 16; k++) {
                unsigned int p[4] = {
                    fa_pack(s[2 * k][0], s[2 * k][1]),
                    fa_pack(s[2 * k][2], s[2 * k][3]),
                    fa_pack(s[2 * k + 1][0], s[2 * k + 1][1]),
                    fa_pack(s[2 * k + 1][2], s[2 * k + 1][3]),
                };
                const unsigned short *vrow =
                    &vs[(16 * k + (lane & 15)) * FA_K_STRIDE + 8 * (lane >> 4)];
                #pragma unroll
                for (int j = 0; j < FA_DIM / 8; j += 2) {
                    unsigned int b[4];
                    fa_ldmatrix_x4_trans(b, vrow + 8 * j);
                    fa_mma(o[j], p, b[0], b[1]);
                    fa_mma(o[j + 1], p, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int u = 0; u < 2; u++) {
        total[u] += __shfl_xor_sync(0xffffffffu, total[u], 1);
        total[u] += __shfl_xor_sync(0xffffffffu, total[u], 2);
    }
    int tok0 = r0 / group, head0 = kv_head * group + (r0 % group);
    float *out0 = partial + (((u64)tok0 * heads + head0) * chunks + index) * (FA_DIM + 2);
    #pragma unroll
    for (int b = 0; b < FA_DIM / 32; b++) {
        float vo[8] = {
            o[4 * b + 0][0], o[4 * b + 0][1],
            o[4 * b + 1][0], o[4 * b + 1][1],
            o[4 * b + 2][0], o[4 * b + 2][1],
            o[4 * b + 3][0], o[4 * b + 3][1],
        };
        fwht32_mma_thread4(vo, 0.17677669529663689f);
        if (valid0) {
            *(float2 *)(out0 + 32 * b + 2 * t) = make_float2(vo[0], vo[1]);
            *(float2 *)(out0 + 32 * b + 8 + 2 * t) = make_float2(vo[2], vo[3]);
            *(float2 *)(out0 + 32 * b + 16 + 2 * t) = make_float2(vo[4], vo[5]);
            *(float2 *)(out0 + 32 * b + 24 + 2 * t) = make_float2(vo[6], vo[7]);
        }
    }
    if (valid0 && t == 0) {
        out0[FA_DIM] = maximum[0] * 0.6931471805599453f;
        out0[FA_DIM + 1] = total[0];
    }
    int tok1 = r1 / group, head1 = kv_head * group + (r1 % group);
    float *out1 = partial + (((u64)tok1 * heads + head1) * chunks + index) * (FA_DIM + 2);
    #pragma unroll
    for (int b = 0; b < FA_DIM / 32; b++) {
        float vo[8] = {
            o[4 * b + 0][2], o[4 * b + 0][3],
            o[4 * b + 1][2], o[4 * b + 1][3],
            o[4 * b + 2][2], o[4 * b + 2][3],
            o[4 * b + 3][2], o[4 * b + 3][3],
        };
        fwht32_mma_thread4(vo, 0.17677669529663689f);
        if (valid1) {
            *(float2 *)(out1 + 32 * b + 2 * t) = make_float2(vo[0], vo[1]);
            *(float2 *)(out1 + 32 * b + 8 + 2 * t) = make_float2(vo[2], vo[3]);
            *(float2 *)(out1 + 32 * b + 16 + 2 * t) = make_float2(vo[4], vo[5]);
            *(float2 *)(out1 + 32 * b + 24 + 2 * t) = make_float2(vo[6], vo[7]);
        }
    }
    if (valid1 && t == 0) {
        out1[FA_DIM] = maximum[1] * 0.6931471805599453f;
        out1[FA_DIM + 1] = total[1];
    }
#endif
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_mma_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                             float *partial, int dim, int heads, int kv_heads, int tree_len,
                             int prefix_len) {
    attention_tree_prefix_mma_q4_impl(q, keys, values, partial, heads, kv_heads, tree_len,
                                      prefix_len);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_mma_graph_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                                   float *partial, int dim, int heads, int kv_heads, int tree_len,
                                   const int *control) {
    attention_tree_prefix_mma_q4_impl(q, keys, values, partial, heads, kv_heads, tree_len,
                                      control[1]);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_mma_sparse_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                                    float *partial, const int *selected_pages, int dim, int heads,
                                    int kv_heads, int tree_len, int prefix_len,
                                    int budget_tokens) {
    attention_tree_prefix_mma_q4_impl(q, keys, values, partial, heads, kv_heads, tree_len,
                                      prefix_len, selected_pages, budget_tokens);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_mma_sparse_graph_q4(const float *q, const kv_q4 *keys,
                                          const kv_q4 *values, float *partial,
                                          const int *selected_pages, int dim, int heads,
                                          int kv_heads, int tree_len, const int *control,
                                          int budget_tokens) {
    attention_tree_prefix_mma_q4_impl(q, keys, values, partial, heads, kv_heads, tree_len,
                                      control[1], selected_pages, budget_tokens);
}
#endif
