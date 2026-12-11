// ---------------------------------------------------------------------------------
// Tensor-core causal prefill attention for an FP16 KV cache with GQA group GROUP
// (Gemma4Cuda, Qwen35Cuda). q/out: [token][heads][D] F32; keys/values:
// [slot][kv_heads][D] FP16 with slot = position % kv_cap (a ring for sliding-window
// layers; kv_cap >= positions for a plain cache). Query token t (position
// start_pos + t) attends keys [lo, start_pos + t] with lo = is_swa ?
// max(0, pos + 1 - window) : 0; logits are scaled by `scale` (applied to Q).
// grid = (ceil(count / (ROWS / GROUP)), kv_heads), block = ROWS * 8 threads.
// The block owns ROWS MMA rows: row r -> token blockIdx.x * ROWS / GROUP + r / GROUP,
// head kv_head * GROUP + r % GROUP. Warp w = (row group w / 4, quarter w % 4): it computes S
// for its 16 rows x 8 keys of each 32-key tile, and O for its 16 rows x D / 4 dims.
// S = Q K^T and O += P V use mma.m16n8k16 (FP16 inputs, FP32 accumulation).
// SharedKV stages V (transposed) into K's buffer after S, to fit the 99 KB
// per-block shared memory limit of sm_86/sm_89/sm_120 at D = 512.
// ---------------------------------------------------------------------------------
#if defined(CUDA_KV_F16) && __CUDA_ARCH__ >= 800
#define GQA_FA_KEYS 32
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

template<int D, int ROWS, bool SharedKV>
struct GqaFaLayout {
    static constexpr int QS = D + 8;               // Q / K row stride (halves)
    static constexpr int VS = GQA_FA_KEYS + 8;       // V^T / P row stride (halves)
    static constexpr int SS = GQA_FA_KEYS + 1;       // score row stride (floats)
    static constexpr int Q_BYTES = ROWS * QS * 2;
    static constexpr int K_ONLY = GQA_FA_KEYS * QS * 2;
    static constexpr int V_ONLY = D * VS * 2;
    static constexpr int K_BYTES = SharedKV ? (K_ONLY > V_ONLY ? K_ONLY : V_ONLY) : K_ONLY;
    static constexpr int V_BYTES = SharedKV ? 0 : V_ONLY;
    static constexpr int S_BYTES = ROWS * SS * 4;
    static constexpr int P_BYTES = ROWS * VS * 2;
    static constexpr int STAT_BYTES = 3 * ROWS * 4;
    static constexpr int BYTES = Q_BYTES + K_BYTES + V_BYTES + S_BYTES + P_BYTES + STAT_BYTES;
};

template<int D, int ROWS, bool SharedKV, int GROUP>
__device__ __forceinline__ void gqa_attend_prefill_mma_impl(
    const float *q, const kv_f16 *k_cache, const kv_f16 *v_cache, float *out, int heads,
    int kv_heads, int start_pos, int count, int kv_cap, int is_swa, int swa_window,
    float scale) {
    using L = GqaFaLayout<D, ROWS, SharedKV>;
    constexpr int THREADS = ROWS * 8, TOKENS = ROWS / GROUP;
    static_assert(ROWS % GROUP == 0 && ROWS % 16 == 0, "row tiling");
    extern __shared__ __align__(16) unsigned char gqa_fa_raw[];
    unsigned short *qs = reinterpret_cast<unsigned short *>(gqa_fa_raw);
    unsigned short *ks = reinterpret_cast<unsigned short *>(gqa_fa_raw + L::Q_BYTES);
    unsigned short *vt = SharedKV
        ? ks
        : reinterpret_cast<unsigned short *>(gqa_fa_raw + L::Q_BYTES + L::K_BYTES);
    float *ss = reinterpret_cast<float *>(gqa_fa_raw + L::Q_BYTES + L::K_BYTES + L::V_BYTES);
    unsigned short *ps = reinterpret_cast<unsigned short *>(
        gqa_fa_raw + L::Q_BYTES + L::K_BYTES + L::V_BYTES + L::S_BYTES);
    float *row_m = reinterpret_cast<float *>(
        gqa_fa_raw + L::Q_BYTES + L::K_BYTES + L::V_BYTES + L::S_BYTES + L::P_BYTES);
    float *row_l = row_m + ROWS;
    float *row_a = row_l + ROWS;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3;
    const int rg = warp >> 2, quarter = warp & 3;
    const int kv_head = blockIdx.y;
    const int first_token = blockIdx.x * TOKENS;
    const int kv_width = kv_heads * D;

    // Stage Q (F32 -> FP16) for the block's rows; rows past count are zero.
    for (int i = tid; i < ROWS * (D / 4); i += THREADS) {
        int r = i / (D / 4), c = 4 * (i % (D / 4));
        int token = first_token + r / GROUP, head = kv_head * GROUP + r % GROUP;
        float4 v = token < count
            ? *reinterpret_cast<const float4 *>(q + ((u64)token * heads + head) * D + c)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        v.x *= scale;
        v.y *= scale;
        v.z *= scale;
        v.w *= scale;
        unsigned int *dst = reinterpret_cast<unsigned int *>(&qs[r * L::QS + c]);
        dst[0] = gqa_fa_pack(v.x, v.y);
        dst[1] = gqa_fa_pack(v.z, v.w);
    }
    if (tid < ROWS) {
        row_m[tid] = GQA_FA_NEG_INF;
        row_l[tid] = 0.0f;
    }

    const int last_token = min(first_token + TOKENS - 1, count - 1);
    const int pos_first = start_pos + first_token;
    const int pos_last = start_pos + last_token;
    const int key_begin = is_swa ? max(0, pos_first + 1 - swa_window) : 0;
    const int key_end = pos_last + 1;

    constexpr int NT = D / 32;  // n-tiles of 8 dims per warp quarter
    float o[NT][4];
    #pragma unroll
    for (int j = 0; j < NT; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;

    // This thread's softmax row (8 threads per row, 4 keys each).
    const int srow = tid >> 3, ssub = tid & 7;
    const int srow_pos = start_pos + first_token + srow / GROUP;
    const int srow_lo = is_swa ? max(0, srow_pos + 1 - swa_window) : 0;

    for (int base = key_begin; base < key_end; base += GQA_FA_KEYS) {
        __syncthreads();  // previous tile fully consumed (and Q / stats staged)
        // Stage K rows (and, without SharedKV, V transposed); keys past key_end are zero.
        for (int i = tid; i < GQA_FA_KEYS * (D / 8); i += THREADS) {
            int key = i / (D / 8), c = 8 * (i % (D / 8));
            int pos = base + key;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = make_uint4(0u, 0u, 0u, 0u);
            u64 at = (u64)(pos % kv_cap) * kv_width + (u64)kv_head * D + c;
            if (pos < key_end) {
                kv = *reinterpret_cast<const uint4 *>(k_cache + at);
                if (!SharedKV) vv = *reinterpret_cast<const uint4 *>(v_cache + at);
            }
            *reinterpret_cast<uint4 *>(&ks[key * L::QS + c]) = kv;
            if (!SharedKV) {
                const unsigned short *vh = reinterpret_cast<const unsigned short *>(&vv);
                #pragma unroll
                for (int e = 0; e < 8; e++) vt[(c + e) * L::VS + key] = vh[e];
            }
        }
        __syncthreads();

        // S tile: rows rg*16.., keys quarter*8..
        {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const unsigned short *qa = qs + (rg * 16 + g) * L::QS + 2 * t4;
            const unsigned short *kb = ks + (quarter * 8 + g) * L::QS + 2 * t4;
            #pragma unroll 8
            for (int kd = 0; kd < D; kd += 16) {
                unsigned int a0 = *reinterpret_cast<const unsigned int *>(qa + kd);
                unsigned int a1 = *reinterpret_cast<const unsigned int *>(qa + 8 * L::QS + kd);
                unsigned int a2 = *reinterpret_cast<const unsigned int *>(qa + kd + 8);
                unsigned int a3 = *reinterpret_cast<const unsigned int *>(qa + 8 * L::QS + kd + 8);
                unsigned int b0 = *reinterpret_cast<const unsigned int *>(kb + kd);
                unsigned int b1 = *reinterpret_cast<const unsigned int *>(kb + kd + 8);
                gqa_fa_mma(s, a0, a1, a2, a3, b0, b1);
            }
            int r0 = rg * 16 + g, key0 = quarter * 8 + 2 * t4;
            ss[r0 * L::SS + key0] = s[0];
            ss[r0 * L::SS + key0 + 1] = s[1];
            ss[(r0 + 8) * L::SS + key0] = s[2];
            ss[(r0 + 8) * L::SS + key0 + 1] = s[3];
        }
        __syncthreads();

        if (SharedKV) {
            // K is consumed: stage V transposed into the same buffer.
            for (int i = tid; i < GQA_FA_KEYS * (D / 8); i += THREADS) {
                int key = i / (D / 8), c = 8 * (i % (D / 8));
                int pos = base + key;
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (pos < key_end) {
                    u64 at = (u64)(pos % kv_cap) * kv_width + (u64)kv_head * D + c;
                    vv = *reinterpret_cast<const uint4 *>(v_cache + at);
                }
                const unsigned short *vh = reinterpret_cast<const unsigned short *>(&vv);
                #pragma unroll
                for (int e = 0; e < 8; e++) vt[(c + e) * L::VS + key] = vh[e];
            }
        }

        // Online softmax for one row per 8 threads.
        {
            float v[4];
            float mx = GQA_FA_NEG_INF;
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int key = ssub * 4 + e, pos = base + key;
                bool ok = pos <= srow_pos && pos >= srow_lo;
                v[e] = ok ? ss[srow * L::SS + key] : GQA_FA_NEG_INF;
                mx = fmaxf(mx, v[e]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
            float m_old = row_m[srow];
            float m_new = fmaxf(m_old, mx);
            float alpha = 1.0f, sum = 0.0f;
            float p[4];
            if (m_new == GQA_FA_NEG_INF) {
                p[0] = p[1] = p[2] = p[3] = 0.0f;
            } else {
                alpha = m_old == GQA_FA_NEG_INF ? 0.0f : expf(m_old - m_new);
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    p[e] = v[e] == GQA_FA_NEG_INF ? 0.0f : expf(v[e] - m_new);
                    sum += p[e];
                }
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            sum += __shfl_xor_sync(0xffffffff, sum, 4);
            unsigned int *pd = reinterpret_cast<unsigned int *>(&ps[srow * L::VS + ssub * 4]);
            pd[0] = gqa_fa_pack(p[0], p[1]);
            pd[1] = gqa_fa_pack(p[2], p[3]);
            __syncwarp();
            if (ssub == 0) {
                row_m[srow] = m_new;
                row_l[srow] = row_l[srow] * alpha + sum;
                row_a[srow] = alpha;
            }
        }
        __syncthreads();

        // O = O * alpha + P V for rows rg*16.., dims quarter * D / 4 ..
        {
            float al0 = row_a[rg * 16 + g], al1 = row_a[rg * 16 + g + 8];
            #pragma unroll
            for (int j = 0; j < NT; j++) {
                o[j][0] *= al0;
                o[j][1] *= al0;
                o[j][2] *= al1;
                o[j][3] *= al1;
            }
            const unsigned short *pa = ps + (rg * 16 + g) * L::VS + 2 * t4;
            #pragma unroll
            for (int kk = 0; kk < GQA_FA_KEYS; kk += 16) {
                unsigned int a0 = *reinterpret_cast<const unsigned int *>(pa + kk);
                unsigned int a1 = *reinterpret_cast<const unsigned int *>(pa + 8 * L::VS + kk);
                unsigned int a2 = *reinterpret_cast<const unsigned int *>(pa + kk + 8);
                unsigned int a3 = *reinterpret_cast<const unsigned int *>(pa + 8 * L::VS + kk + 8);
                #pragma unroll
                for (int j = 0; j < NT; j++) {
                    int d = quarter * (D / 4) + j * 8 + g;
                    const unsigned short *vb = vt + d * L::VS + kk + 2 * t4;
                    unsigned int b0 = *reinterpret_cast<const unsigned int *>(vb);
                    unsigned int b1 = *reinterpret_cast<const unsigned int *>(vb + 8);
                    gqa_fa_mma(o[j], a0, a1, a2, a3, b0, b1);
                }
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int half = 0; half < 2; half++) {
        int r = rg * 16 + g + 8 * half;
        int token = first_token + r / GROUP, head = kv_head * GROUP + r % GROUP;
        if (token >= count) continue;
        float l = row_l[r];
        float inv = l > 0.0f ? 1.0f / l : 0.0f;
        float *dst = out + ((u64)token * heads + head) * D + quarter * (D / 4) + 2 * t4;
        #pragma unroll
        for (int j = 0; j < NT; j++) {
            *reinterpret_cast<float2 *>(dst + j * 8) =
                make_float2(o[j][2 * half] * inv, o[j][2 * half + 1] * inv);
        }
    }
}
#endif

#ifdef CUDA_KV_F16
#if __CUDA_ARCH__ >= 800
#define GQA_FA_BODY(D, ROWS, SHARED, GROUP) \
    gqa_attend_prefill_mma_impl<D, ROWS, SHARED, GROUP>(q, k_cache, v_cache, out, heads, \
        kv_heads, start_pos, count, kv_cap, is_swa, swa_window, scale);
#else
#define GQA_FA_BODY(D, ROWS, SHARED, GROUP)
#endif
#define GQA_FA_KERNEL(Name, D, ROWS, SHARED, GROUP)                                             \
extern "C" __global__ void __launch_bounds__(ROWS * 8, 1)                                       \
Name(const float *q, const kv_f16 *k_cache, const kv_f16 *v_cache, float *out, int heads,       \
     int kv_heads, int start_pos, int count, int kv_cap, int is_swa, int swa_window,           \
     float scale) {                                                                             \
    GQA_FA_BODY(D, ROWS, SHARED, GROUP)                                                         \
}
// Rows per block: D = 256 -> 64 rows (512 threads, 85.5 KB); D = 512 -> 32 rows
// (256 threads, shared K/V buffer, ~81 KB). Tokens per block = rows / GROUP.
GQA_FA_KERNEL(gqa_attend_prefill_mma_d256_g8, 256, 64, false, 8)
GQA_FA_KERNEL(gqa_attend_prefill_mma_d512_g8, 512, 32, true, 8)
GQA_FA_KERNEL(gqa_attend_prefill_mma_d256_g4, 256, 64, false, 4)

// Dynamic shared bytes of the D = 256 (64-row) and D = 512 (32-row) kernels.
extern "C" __global__ void gqa_attend_prefill_mma_shared(int *bytes) {
#if __CUDA_ARCH__ >= 800
    bytes[0] = GqaFaLayout<256, 64, false>::BYTES;
    bytes[1] = GqaFaLayout<512, 32, true>::BYTES;
#endif
}
#endif
