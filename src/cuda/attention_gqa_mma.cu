// ---------------------------------------------------------------------------------
// Tensor-core causal prefill attention (FlashAttention-2 style) for an FP16 KV cache
// with GQA group GROUP (Gemma4Cuda, Qwen35Cuda). q/out: [token][heads][D] F32;
// keys/values: [slot][kv_heads][D] FP16 with slot = position % kv_cap (a ring for
// sliding-window layers; kv_cap >= positions for a plain cache). Query token t
// (position start_pos + t) attends keys [lo, start_pos + t] with lo = is_swa ?
// max(0, pos + 1 - window) : 0; logits are scaled by `scale` (applied to Q).
//
// grid = (ceil(count / (ROWS / GROUP)), kv_heads), block = 256 threads (8 warps).
// The block owns ROWS = 16 * RG MMA rows: row r -> token blockIdx.x * ROWS / GROUP +
// r / GROUP, head kv_head * GROUP + r % GROUP. Warp w = (row group w / DS, D slice
// w % DS) holds its 16 rows x 128 dims of Q (FP16 A fragments) and O (F32) in
// registers. Per 32-key tile: S partials over each warp's 128 dims (ldmatrix K) are
// summed through shared memory, the online softmax runs in registers, P feeds the
// PV MMA straight from registers and V is read with ldmatrix.trans (no transpose).
// cp.async prefetches V during S and the next K tile during softmax / PV.
// S = Q K^T and O += P V use mma.m16n8k16 (FP16 inputs, FP32 accumulation).
// ---------------------------------------------------------------------------------
#if defined(CUDA_KV_F16) && __CUDA_ARCH__ >= 800
#define GQA_FA_KEYS 32
#define GQA_FA_DW 128
#define GQA_FA_NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ unsigned int gqa_fa_pack(float lo, float hi) {
    unsigned int out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ void gqa_fa_mma(float c[4], unsigned int a0, unsigned int a1,
                                         unsigned int a2, unsigned int a3, unsigned int b0,
                                         unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gqa_fa_ldsm(unsigned int r[4], const unsigned short *p) {
    unsigned int a = (unsigned int)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ __forceinline__ void gqa_fa_ldsm_t(unsigned int r[4], const unsigned short *p) {
    unsigned int a = (unsigned int)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

// 16-byte global -> shared copy; zero-fills when !valid (src must still be mapped).
__device__ __forceinline__ void gqa_fa_cp16(unsigned short *dst, const void *src, bool valid) {
    unsigned int a = (unsigned int)__cvta_generic_to_shared(dst);
    int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a), "l"(src), "r"(n));
}

__device__ __forceinline__ void gqa_fa_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template<int N>
__device__ __forceinline__ void gqa_fa_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

template<int D>
struct GqaFaLayout {
    static constexpr int DS = D / GQA_FA_DW;           // warps sharing a row group
    static constexpr int RG = 8 / DS;                  // row groups of 16 rows
    static constexpr int ROWS = RG * 16;
    static constexpr int THREADS = 256;
    static constexpr int KS = D + 8;                   // K / V row stride (halves)
    static constexpr int PS = GQA_FA_KEYS + 4;         // partial-S row stride (floats)
    static constexpr int KV_BYTES = GQA_FA_KEYS * KS * 2;
    static constexpr int S_BYTES = RG * DS * 16 * PS * 4;
    static constexpr int BYTES = 2 * KV_BYTES + S_BYTES;
};

template<int D, int GROUP>
__device__ __forceinline__ void gqa_attend_prefill_mma_impl(
    const float *q, const kv_f16 *k_cache, const kv_f16 *v_cache, float *out, int heads,
    int kv_heads, int start_pos, int count, int kv_cap, int is_swa, int swa_window,
    float scale) {
    using L = GqaFaLayout<D>;
    constexpr int DS = L::DS, ROWS = L::ROWS, TOKENS = ROWS / GROUP, KT = GQA_FA_KEYS;
    constexpr int NK = GQA_FA_DW / 16;  // S k-steps per warp
    constexpr int NO = GQA_FA_DW / 8;   // O n-tiles per warp
    static_assert(ROWS % GROUP == 0, "row tiling");
    extern __shared__ __align__(16) unsigned char gqa_fa_raw[];
    unsigned short *ks = reinterpret_cast<unsigned short *>(gqa_fa_raw);
    unsigned short *vs = reinterpret_cast<unsigned short *>(gqa_fa_raw + L::KV_BYTES);
    float *sp = reinterpret_cast<float *>(gqa_fa_raw + 2 * L::KV_BYTES);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3;
    const int rg = warp / DS, ds = warp % DS;
    const int kv_head = blockIdx.y;
    const int first_token = blockIdx.x * TOKENS;
    const int kv_width = kv_heads * D;
    const int dim0 = ds * GQA_FA_DW;

    // This thread's two rows (g, g + 8 of the warp's row group).
    const int ra = rg * 16 + g, rb = ra + 8;
    const int tok_a = first_token + ra / GROUP, tok_b = first_token + rb / GROUP;
    const int head_a = kv_head * GROUP + ra % GROUP, head_b = kv_head * GROUP + rb % GROUP;
    const int pos_a = start_pos + tok_a, pos_b = start_pos + tok_b;
    const int lo_a = is_swa ? max(0, pos_a + 1 - swa_window) : 0;
    const int lo_b = is_swa ? max(0, pos_b + 1 - swa_window) : 0;

    // Q (scaled, FP16) as A fragments for the warp's 128 dims.
    unsigned int qa[NK][4];
    {
        const bool ok_a = tok_a < count, ok_b = tok_b < count;
        const float *qp_a = q + ((u64)(ok_a ? tok_a : 0) * heads + head_a) * D + dim0 + 2 * t4;
        const float *qp_b = q + ((u64)(ok_b ? tok_b : 0) * heads + head_b) * D + dim0 + 2 * t4;
        const float2 zero = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int kk = 0; kk < NK; kk++) {
            float2 a0 = ok_a ? *reinterpret_cast<const float2 *>(qp_a + kk * 16) : zero;
            float2 b0 = ok_b ? *reinterpret_cast<const float2 *>(qp_b + kk * 16) : zero;
            float2 a1 = ok_a ? *reinterpret_cast<const float2 *>(qp_a + kk * 16 + 8) : zero;
            float2 b1 = ok_b ? *reinterpret_cast<const float2 *>(qp_b + kk * 16 + 8) : zero;
            qa[kk][0] = gqa_fa_pack(a0.x * scale, a0.y * scale);
            qa[kk][1] = gqa_fa_pack(b0.x * scale, b0.y * scale);
            qa[kk][2] = gqa_fa_pack(a1.x * scale, a1.y * scale);
            qa[kk][3] = gqa_fa_pack(b1.x * scale, b1.y * scale);
        }
    }

    const int last_token = min(first_token + TOKENS - 1, count - 1);
    const int pos_first = start_pos + first_token;
    const int key_begin = is_swa ? max(0, pos_first + 1 - swa_window) : 0;
    const int key_end = start_pos + last_token + 1;

    // Stages keys [base, base + KT) of `src` into `dst`; keys >= key_end are zero.
    auto load_tile = [&](unsigned short *dst, const kv_f16 *src, int base) {
        constexpr int CH = D / 8;
        #pragma unroll
        for (int i = tid; i < KT * CH; i += L::THREADS) {
            int key = i / CH, c = 8 * (i % CH);
            int pos = base + key;
            bool ok = pos < key_end;
            const kv_f16 *s =
                src + (u64)((ok ? pos : base) % kv_cap) * kv_width + (u64)kv_head * D + c;
            gqa_fa_cp16(dst + key * L::KS + c, s, ok);
        }
    };

    float o[NO][4];
    #pragma unroll
    for (int n = 0; n < NO; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float m_a = GQA_FA_NEG_INF, m_b = GQA_FA_NEG_INF, l_a = 0.0f, l_b = 0.0f;
    float *my_sp = sp + (rg * DS + ds) * 16 * L::PS;
    const float *rg_sp = sp + rg * DS * 16 * L::PS;

    load_tile(ks, k_cache, key_begin);
    gqa_fa_commit();
    for (int base = key_begin; base < key_end; base += KT) {
        gqa_fa_wait<0>();
        __syncthreads();  // K(base) visible; every warp is done with the previous V
        load_tile(vs, v_cache, base);
        gqa_fa_commit();

        // Partial S over this warp's 128 dims: 16 rows x 32 keys.
        float s[4][4];
        #pragma unroll
        for (int j = 0; j < 4; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < NK; kk += 2) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                unsigned int b[4];
                gqa_fa_ldsm(b, ks + (j * 8 + (lane & 7)) * L::KS + dim0 + kk * 16 + (lane >> 3) * 8);
                gqa_fa_mma(s[j], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b[0], b[1]);
                gqa_fa_mma(s[j], qa[kk + 1][0], qa[kk + 1][1], qa[kk + 1][2], qa[kk + 1][3],
                           b[2], b[3]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            *reinterpret_cast<float2 *>(my_sp + g * L::PS + j * 8 + 2 * t4) =
                make_float2(s[j][0], s[j][1]);
            *reinterpret_cast<float2 *>(my_sp + (g + 8) * L::PS + j * 8 + 2 * t4) =
                make_float2(s[j][2], s[j][3]);
        }
        __syncthreads();  // partials visible; K buffer free
        if (base + KT < key_end) load_tile(ks, k_cache, base + KT);
        gqa_fa_commit();

        // Full S (same order in every warp of the row group), mask, online softmax.
        float mx_a = GQA_FA_NEG_INF, mx_b = GQA_FA_NEG_INF;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 sa = make_float2(0.0f, 0.0f), sb = make_float2(0.0f, 0.0f);
            #pragma unroll
            for (int d = 0; d < DS; d++) {
                const float *src = rg_sp + d * 16 * L::PS + j * 8 + 2 * t4;
                float2 x = *reinterpret_cast<const float2 *>(src + g * L::PS);
                float2 y = *reinterpret_cast<const float2 *>(src + (g + 8) * L::PS);
                sa.x += x.x;
                sa.y += x.y;
                sb.x += y.x;
                sb.y += y.y;
            }
            int kp = base + j * 8 + 2 * t4;
            s[j][0] = (kp >= lo_a && kp <= pos_a) ? sa.x : GQA_FA_NEG_INF;
            s[j][1] = (kp + 1 >= lo_a && kp + 1 <= pos_a) ? sa.y : GQA_FA_NEG_INF;
            s[j][2] = (kp >= lo_b && kp <= pos_b) ? sb.x : GQA_FA_NEG_INF;
            s[j][3] = (kp + 1 >= lo_b && kp + 1 <= pos_b) ? sb.y : GQA_FA_NEG_INF;
            mx_a = fmaxf(mx_a, fmaxf(s[j][0], s[j][1]));
            mx_b = fmaxf(mx_b, fmaxf(s[j][2], s[j][3]));
        }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffff, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffff, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffff, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffff, mx_b, 2));
        const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        const bool dead_a = mn_a == GQA_FA_NEG_INF, dead_b = mn_b == GQA_FA_NEG_INF;
        const float al_a = dead_a ? 1.0f : __expf(m_a - mn_a);
        const float al_b = dead_b ? 1.0f : __expf(m_b - mn_b);
        float sum_a = 0.0f, sum_b = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            s[j][0] = dead_a ? 0.0f : __expf(s[j][0] - mn_a);
            s[j][1] = dead_a ? 0.0f : __expf(s[j][1] - mn_a);
            s[j][2] = dead_b ? 0.0f : __expf(s[j][2] - mn_b);
            s[j][3] = dead_b ? 0.0f : __expf(s[j][3] - mn_b);
            sum_a += s[j][0] + s[j][1];
            sum_b += s[j][2] + s[j][3];
        }
        sum_a += __shfl_xor_sync(0xffffffff, sum_a, 1);
        sum_a += __shfl_xor_sync(0xffffffff, sum_a, 2);
        sum_b += __shfl_xor_sync(0xffffffff, sum_b, 1);
        sum_b += __shfl_xor_sync(0xffffffff, sum_b, 2);
        l_a = l_a * al_a + sum_a;
        l_b = l_b * al_b + sum_b;
        m_a = mn_a;
        m_b = mn_b;
        #pragma unroll
        for (int n = 0; n < NO; n++) {
            o[n][0] *= al_a;
            o[n][1] *= al_a;
            o[n][2] *= al_b;
            o[n][3] *= al_b;
        }
        unsigned int pa[2][4];
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            pa[kk][0] = gqa_fa_pack(s[2 * kk][0], s[2 * kk][1]);
            pa[kk][1] = gqa_fa_pack(s[2 * kk][2], s[2 * kk][3]);
            pa[kk][2] = gqa_fa_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            pa[kk][3] = gqa_fa_pack(s[2 * kk + 1][2], s[2 * kk + 1][3]);
        }

        gqa_fa_wait<1>();  // V(base) landed (the next K may still be in flight)
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            #pragma unroll
            for (int n = 0; n < NO; n += 2) {
                unsigned int b[4];
                gqa_fa_ldsm_t(b, vs + (kk * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * L::KS +
                                     dim0 + n * 8 + (lane >> 4) * 8);
                gqa_fa_mma(o[n], pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], b[0], b[1]);
                gqa_fa_mma(o[n + 1], pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], b[2], b[3]);
            }
        }
    }
    gqa_fa_wait<0>();

    const float inv_a = l_a > 0.0f ? 1.0f / l_a : 0.0f;
    const float inv_b = l_b > 0.0f ? 1.0f / l_b : 0.0f;
    if (tok_a < count) {
        float *dst = out + ((u64)tok_a * heads + head_a) * D + dim0 + 2 * t4;
        #pragma unroll
        for (int n = 0; n < NO; n++)
            *reinterpret_cast<float2 *>(dst + n * 8) = make_float2(o[n][0] * inv_a, o[n][1] * inv_a);
    }
    if (tok_b < count) {
        float *dst = out + ((u64)tok_b * heads + head_b) * D + dim0 + 2 * t4;
        #pragma unroll
        for (int n = 0; n < NO; n++)
            *reinterpret_cast<float2 *>(dst + n * 8) = make_float2(o[n][2] * inv_b, o[n][3] * inv_b);
    }
}
#endif

#ifdef CUDA_KV_F16
#if __CUDA_ARCH__ >= 800
#define GQA_FA_BODY(D, GROUP) \
    gqa_attend_prefill_mma_impl<D, GROUP>(q, k_cache, v_cache, out, heads, kv_heads, \
        start_pos, count, kv_cap, is_swa, swa_window, scale);
#else
#define GQA_FA_BODY(D, GROUP)
#endif
#define GQA_FA_KERNEL(Name, D, GROUP)                                                           \
extern "C" __global__ void __launch_bounds__(256, 1)                                            \
Name(const float *q, const kv_f16 *k_cache, const kv_f16 *v_cache, float *out, int heads,       \
     int kv_heads, int start_pos, int count, int kv_cap, int is_swa, int swa_window,           \
     float scale) {                                                                             \
    GQA_FA_BODY(D, GROUP)                                                                       \
}
// 256 threads; rows per block: D = 256 -> 64, D = 512 -> 32. Tokens per block = rows / GROUP.
GQA_FA_KERNEL(gqa_attend_prefill_mma_d256_g8, 256, 8)
GQA_FA_KERNEL(gqa_attend_prefill_mma_d512_g8, 512, 8)
GQA_FA_KERNEL(gqa_attend_prefill_mma_d256_g4, 256, 4)

// Dynamic shared bytes of the D = 256 and D = 512 kernels.
extern "C" __global__ void gqa_attend_prefill_mma_shared(int *bytes) {
#if __CUDA_ARCH__ >= 800
    bytes[0] = GqaFaLayout<256>::BYTES;
    bytes[1] = GqaFaLayout<512>::BYTES;
#endif
}
#endif
