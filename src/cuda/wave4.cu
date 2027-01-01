// Native CUDA kernels for Cycle 19 Wave-4 architectures:
// 1. `nemotron_h` / `nemotron_h_moe` (Mamba-2 SSM conv+scan+grouped RMSNorm, NoPE GQA, ReLU^2 MoE)
// 2. `inkling2` / `inkling2_loop` (depth `mix`, low-rank loop `control`, dynamic/static `k=4` ShortConv,
//    QK/Rel L2 `clip`, `tau(pos)`, learned relative-pos + token-sink NoPE attention, Situ MoE)
// 3. `qwen4exp` (4-stream Low-Rank Hyper-Connections `hc_*`, PLE gated value + `k=4, dil=3` conv,
//    GQA-DeltaNet with `sigmoid(z)` gate, Query-Sparse Attention `QSA` Lightning Indexer)

#if defined(W4_KV_FMT_Q4)
typedef kv_q4 w4_kv_t;
#define W4_KV_BLOCK_QUANT 1
#define W4_KV_IS_Q4 1
#elif defined(W4_KV_FMT_Q8)
typedef kv_q8 w4_kv_t;
#define W4_KV_BLOCK_QUANT 1
#define W4_KV_IS_Q8 1
#elif defined(W4_KV_FMT_F16)
typedef kv_f16 w4_kv_t;
#else
typedef float w4_kv_t;
#endif

// ============================================================================
// Fast Vectorized Decode Matvec (`Q5_0` kind=6 & `IQ4_NL` kind=20 + all existing kinds)
// ============================================================================

__device__ __forceinline__ float q5_0_row_part(const u8 *w, const float *x, u64 offset,
                                               int width, int lane, int part, int warps) {
    int num_blocks = width >> 5;
    const u8 *row_ptr = w + (offset >> 5) * 22;
    int sub = lane >> 3;
    int group = lane & 7;
    int elem = group << 2;
    int nib_off = elem & 15;
    int nib_shift = (elem >= 16) ? 4 : 0;
    float acc = 0.0f;
    for (int b = part * 4 + sub; b < num_blocks; b += warps * 4) {
        const u8 *p = row_ptr + (u64)b * 22;
        float d = half_value(p);
        unsigned int high = (unsigned int)p[2] | ((unsigned int)p[3] << 8)
                          | ((unsigned int)p[4] << 16) | ((unsigned int)p[5] << 24);
        float4 xv = *(const float4 *)(x + (b << 5) + elem);
        int q0 = (((int)p[6 + nib_off] >> nib_shift) & 15) + (((int)(high >> (elem + 0)) & 1) << 4) - 16;
        int q1 = (((int)p[6 + nib_off + 1] >> nib_shift) & 15) + (((int)(high >> (elem + 1)) & 1) << 4) - 16;
        int q2 = (((int)p[6 + nib_off + 2] >> nib_shift) & 15) + (((int)(high >> (elem + 2)) & 1) << 4) - 16;
        int q3 = (((int)p[6 + nib_off + 3] >> nib_shift) & 15) + (((int)(high >> (elem + 3)) & 1) << 4) - 16;
        acc += d * ((float)q0 * xv.x + (float)q1 * xv.y + (float)q2 * xv.z + (float)q3 * xv.w);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float iq4_nl_row_part(const u8 *w, const float *x, u64 offset,
                                                 int width, int lane, int part, int warps) {
    constexpr signed char cb[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    int num_blocks = width >> 5;
    const u8 *row_ptr = w + (offset >> 5) * 18;
    int sub = lane >> 3;
    int group = lane & 7;
    int elem = group << 2;
    int nib_off = elem & 15;
    int nib_shift = (elem >= 16) ? 4 : 0;
    float acc = 0.0f;
    for (int b = part * 4 + sub; b < num_blocks; b += warps * 4) {
        const u8 *p = row_ptr + (u64)b * 18;
        float d = half_value(p);
        float4 xv = *(const float4 *)(x + (b << 5) + elem);
        int c0 = ((int)p[2 + nib_off] >> nib_shift) & 15;
        int c1 = ((int)p[2 + nib_off + 1] >> nib_shift) & 15;
        int c2 = ((int)p[2 + nib_off + 2] >> nib_shift) & 15;
        int c3 = ((int)p[2 + nib_off + 3] >> nib_shift) & 15;
        acc += d * ((float)cb[c0] * xv.x + (float)cb[c1] * xv.y + (float)cb[c2] * xv.z + (float)cb[c3] * xv.w);
    }
    return warp_sum(acc);
}

// Whether the CPU computes this expert: its entry is the shared zero slot, or null in the
// tables of the SSD tier.
__device__ __forceinline__ bool w4_expert_is_cold(const u8 *p, unsigned long long zero_dptr) {
    return p == nullptr || (unsigned long long)p == zero_dptr;
}

// Q8_0 row part for wave4 decode: like `q8_0_row_part`, with four blocks per lane
// in flight per step (independent loads before the multiply-adds), since a single
// 4-byte load per lane leaves the memory system half idle.
__device__ __forceinline__ float w4_q8_0_row_part(const u8 *w, const float *x, u64 offset,
                                                  int width, int lane, int part, int warps) {
    int num_blocks = width / 32;
    const u8 *row_ptr = w + (offset / 32) * 34;
    int sub = lane >> 3;
    int elem = (lane & 7) * 4;
    int stride = warps * 4;
    float acc = 0.0f;
    int b = part * 4 + sub;
    for (; b + 3 * stride < num_blocks; b += 4 * stride) {
        float d[4];
        unsigned int q[4];
        float4 xv[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const u8 *p = row_ptr + (u64)(b + u * stride) * 34;
            d[u] = half_value(p);
            q[u] = (unsigned int)*(const unsigned short *)(p + 2 + elem)
                | ((unsigned int)*(const unsigned short *)(p + 4 + elem) << 16);
            xv[u] = *(const float4 *)(x + (b + u * stride) * 32 + elem);
        }
#pragma unroll
        for (int u = 0; u < 4; u++) {
            acc += d[u] * ((float)(signed char)(q[u] & 0xff) * xv[u].x
                + (float)(signed char)((q[u] >> 8) & 0xff) * xv[u].y
                + (float)(signed char)((q[u] >> 16) & 0xff) * xv[u].z
                + (float)(signed char)(q[u] >> 24) * xv[u].w);
        }
    }
    for (; b < num_blocks; b += stride) {
        const u8 *p = row_ptr + (u64)b * 34;
        float d = half_value(p);
        unsigned short lo = *(const unsigned short *)(p + 2 + elem);
        unsigned short hi = *(const unsigned short *)(p + 4 + elem);
        float4 xv = *(const float4 *)(x + b * 32 + elem);
        acc += d * ((float)(signed char)(lo & 0xff) * xv.x + (float)(signed char)(lo >> 8) * xv.y
            + (float)(signed char)(hi & 0xff) * xv.z + (float)(signed char)(hi >> 8) * xv.w);
    }
    return warp_sum(acc);
}

// Decode 8 IQ4_XS 4-bit nibbles from `q` (low nibbles -> xa.{x,y,z,w}, high nibbles -> xb.{x,y,z,w})
// via register-only `__byte_perm` lookups into the 16-entry `kvalues_iq4nl` table
// (mirrors Atomic `src/kernels/cuda/iq_kernels.cu:67-92`).
__device__ __forceinline__ float iq4_xs_dot(unsigned int q, float4 xa, float4 xb) {
    constexpr unsigned int t0 = 0xbfad9881u, t1 = 0xf6eaddcfu, t2 = 0x26190d01u, t3 = 0x71594535u;
    unsigned int sel = 0x32103210u | ((q & 0x88888888u) >> 1);
    unsigned int lo0 = __byte_perm(t0, t1, q);
    unsigned int hi0 = __byte_perm(t2, t3, q);
    unsigned int tmp0 = __byte_perm(lo0, hi0, sel);
    unsigned int q16 = q >> 16;
    unsigned int lo1 = __byte_perm(t0, t1, q16);
    unsigned int hi1 = __byte_perm(t2, t3, q16);
    unsigned int tmp1 = __byte_perm(lo1, hi1, sel >> 16);
    unsigned int qa = __byte_perm(tmp0, tmp1, 0x6420);
    unsigned int qb = __byte_perm(tmp0, tmp1, 0x7531);
    return (float)(signed char)(qa & 0xffu) * xa.x
        + (float)(signed char)((qa >> 8) & 0xffu) * xa.y
        + (float)(signed char)((qa >> 16) & 0xffu) * xa.z
        + (float)(signed char)((qa >> 24) & 0xffu) * xa.w
        + (float)(signed char)(qb & 0xffu) * xb.x
        + (float)(signed char)((qb >> 8) & 0xffu) * xb.y
        + (float)(signed char)((qb >> 16) & 0xffu) * xb.z
        + (float)(signed char)((qb >> 24) & 0xffu) * xb.w;
}

// IQ4_XS row part (kind 23): one warp covers a 256-element super-block of 136 bytes
// (f16 d, 2-byte high scale bits, 4 bytes of low scale nibbles, 128 bytes of codes).
// Lane = (sub-block ib, quarter l): four code bytes give elements 4l..4l+3 (low
// nibbles) and 16+4l..16+4l+3 (high nibbles) of the 32-element sub-block.
__device__ __forceinline__ float iq4_xs_row_part(const u8 *w, const float *x, u64 offset,
                                                 int width, int lane, int part, int warps) {
    int nsb = width >> 8;
    const u8 *row = w + (offset >> 8) * 136;
    int ib = lane >> 2, l = lane & 3;
    float acc = 0.0f;
    for (int sb = part; sb < nsb; sb += warps) {
        const u8 *p = row + (u64)sb * 136;
        unsigned int q = *(const unsigned int *)(p + 8 + ib * 16 + l * 4);
        unsigned int scales_h = *(const unsigned short *)(p + 2);
        int lo = (p[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
        int hi = (scales_h >> (2 * ib)) & 3;
        float dl = half_value(p) * (float)((lo | (hi << 4)) - 32);
        const float *xs = x + ((u64)sb << 8) + ib * 32 + l * 4;
        float4 xa = *(const float4 *)xs, xb = *(const float4 *)(xs + 16);
        acc += dl * iq4_xs_dot(q, xa, xb);
    }
    return warp_sum(acc);
}

// IQ super-block row part (IQ2_XXS 16, IQ2_XS 17, IQ1_S 19, IQ3_S 21, IQ1_M 29):
// one warp covers a 256-element super-block, lane = 8-element group (ib, l), so
// each lane does one grid lookup and eight multiply-adds.
__device__ __forceinline__ float iq_row_part(const u8 *w, int kind, const float *x, u64 offset,
                                             int width, int lane, int part, int warps,
                                             const unsigned int *s_iq3s = nullptr) {
    int bs = kind == 16 ? 66 : kind == 17 ? 74 : kind == 19 ? 50 : kind == 21 ? 110 : 56;
    int nsb = width >> 8;
    const u8 *row = w + (offset >> 8) * bs;
    int ib = lane >> 2, l = lane & 3;
    const unsigned int *grid3 = s_iq3s ? s_iq3s : iq3s_grid;
    float acc = 0.0f;
    for (int sb = part; sb < nsb; sb += warps) {
        const u8 *p = row + (u64)sb * bs;
        const float *xs = x + ((u64)sb << 8) + ib * 32 + l * 8;
        float4 xa = *(const float4 *)xs, xb = *(const float4 *)(xs + 4);
        float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        float dot = 0.0f;
        if (kind == 19 || kind == 29) {
            float dl, delta;
            unsigned int idx;
            if (kind == 19) {
                unsigned int qh = iq_u16(p + 34 + 2 * ib);
                dl = half_value(p) * (float)(2 * ((qh >> 12) & 7) + 1);
                delta = (qh & 0x8000u) ? -0.125f : 0.125f;
                idx = (unsigned int)p[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8);
            } else {
                unsigned int s0 = iq_u16(p + 48), s1 = iq_u16(p + 50);
                unsigned int s2 = iq_u16(p + 52), s3 = iq_u16(p + 54);
                unsigned int dbits = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u)
                    | (s3 & 0xf000u);
                unsigned int sc = iq_u16(p + 48 + 2 * (ib >> 1));
                int shift = 6 * (ib & 1) + 3 * (l >> 1);
                dl = half_value_bits(dbits) * (float)(2 * ((sc >> shift) & 7) + 1);
                unsigned int qh = p[32 + 2 * ib + (l >> 1)];
                unsigned int hi = (l & 1) ? ((qh << 4) & 0x700u) : ((qh << 8) & 0x700u);
                idx = (unsigned int)p[4 * ib + l] | hi;
                delta = (qh & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
            }
            unsigned long long g = iq1s_grid[idx];
#pragma unroll
            for (int j = 0; j < 8; j++)
                dot += ((float)(signed char)((g >> (8 * j)) & 255u) + delta) * xv[j];
            acc += dl * dot;
            continue;
        }
        float db;
        unsigned int grid_lo, grid_hi, signs;
        if (kind == 16) {
            const u8 *q = p + 2 + 8 * ib;
            unsigned int aux1 = (unsigned int)q[4] | ((unsigned int)q[5] << 8)
                | ((unsigned int)q[6] << 16) | ((unsigned int)q[7] << 24);
            db = half_value(p) * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            unsigned long long g = iq2xxs_grid[q[l]];
            grid_lo = (unsigned int)g;
            grid_hi = (unsigned int)(g >> 32);
            signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
        } else if (kind == 17) {
            unsigned int sc = p[66 + ib];
            db = half_value(p) * (0.5f + (float)((sc >> (4 * (l >> 1))) & 15)) * 0.25f;
            unsigned int q = iq_u16(p + 2 + 2 * (4 * ib + l));
            unsigned long long g = iq2xs_grid[q & 511];
            grid_lo = (unsigned int)g;
            grid_hi = (unsigned int)(g >> 32);
            signs = ksigns_iq2xs[q >> 9];
        } else {
            unsigned int qs = *(const unsigned short *)(p + 2 + 8 * ib + 2 * l);
            unsigned int qh = p[66 + ib];
            signs = p[74 + 4 * ib + l];
            unsigned int sc = p[106 + (ib >> 1)];
            db = half_value(p) * (float)(1 + 2 * ((sc >> (4 * (ib & 1))) & 15));
            unsigned int i1 = (qs & 255u) | ((qh << (8 - 2 * l)) & 256u);
            unsigned int i2 = (qs >> 8) | ((qh << (7 - 2 * l)) & 256u);
            grid_lo = grid3[i1];
            grid_hi = grid3[i2];
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
            unsigned int g = ((j < 4 ? grid_lo : grid_hi) >> (8 * (j & 3))) & 255u;
            float v = (float)g * xv[j];
            dot += (signs & (1u << j)) ? -v : v;
        }
        acc += db * dot;
    }
    return warp_sum(acc);
}

// Warps per row for per-expert pointer launches, where some experts sit in
// device-mapped host memory: the more warps per row, the more PCIe reads in
// flight, which matters more there than the instruction cost of i-quants.
// Must match `expert_cache::offload_warps_per_row`.
__device__ __forceinline__ int w4_offload_warps_per_row(int kind, int rows, int selections,
                                                        int width) {
    if (q4k_wide(kind, width)) return matvec_warps_per_row(kind, rows, selections, width);
    // 1-2 bit i-quants carry few bytes per weight: decoding, not PCIe, limits them.
    if (kind == 16 || kind == 17 || kind == 19 || kind == 29)
        return matvec_warps_per_row(kind, rows, selections, width);
    int blocks = width / 256 > 0 ? width / 256 : 1, warps = 1;
    while (warps < 8 && warps < blocks && rows * selections * warps < 16384) warps *= 2;
    return warps;
}

// Dedicated fused gate+up+SwiGLU for IQ super-block kinds (16, 17, 19, 21, 23, 29)
// where `gate` and `up` have the same `kind`, `width % 256 == 0`, and `rows`:
// loads input `x` once per super-block and keeps register count low (~56 regs -> 4 CTAs/SM).
__device__ __forceinline__ void w4_iq_gate_up_rows_impl(
    const u8 *gate_dense, const u8 *up_dense, const u8 *const *gate_ptrs, const u8 *const *up_ptrs,
    int kind, const float *x, float *y, int width, int rows, const int *ids, int moe, int batched,
    unsigned long long zero_dptr = 0, int force_warps1 = 0) {
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32, selected = blockIdx.y;
    int warps = (gate_ptrs && !force_warps1)
                    ? w4_offload_warps_per_row(kind, rows, gridDim.y, width)
                    : matvec_warps_per_row(kind, rows, moe ? gridDim.y : 1, width);
    int part = warp % warps, row = blockIdx.x * (8 / warps) + warp / warps;
    if (zero_dptr && gate_ptrs && moe) {
        if (w4_expert_is_cold(gate_ptrs[ids[selected]], zero_dptr)) {
            if (part == 0 && lane == 0 && row < rows) y[(u64)selected * rows + row] = 0.0f;
            return;
        }
    }
    __shared__ unsigned int s_iq3s[512];
    __shared__ float partial[2][8];
    if (kind == 21) {
        s_iq3s[threadIdx.x] = iq3s_grid[threadIdx.x];
        s_iq3s[threadIdx.x + 256] = iq3s_grid[threadIdx.x + 256];
        __syncthreads();
    }
    float acc_g = 0.0f, acc_u = 0.0f;
    if (row < rows) {
        int expert = moe ? ids[selected] : 0;
        const u8 *gate = gate_ptrs ? gate_ptrs[expert] : gate_dense;
        const u8 *up = up_ptrs ? up_ptrs[expert] : up_dense;
        u64 offset = ((u64)(gate_ptrs ? 0 : expert) * rows + row) * width;
        const float *input = x + (batched > 0 ? (u64)(selected / batched) * width : 0);
        int nsb = width >> 8;
        int ib = lane >> 2, l = lane & 3;
        if (kind == 23) {
            const u8 *rg = gate + (offset >> 8) * 136;
            const u8 *ru = up + (offset >> 8) * 136;
            for (int sb = part; sb < nsb; sb += warps) {
                const float *xs = input + ((u64)sb << 8) + ib * 32 + l * 4;
                float4 xa = *(const float4 *)xs, xb = *(const float4 *)(xs + 16);
                const u8 *pg = rg + (u64)sb * 136;
                const u8 *pu = ru + (u64)sb * 136;
                unsigned int q_g = *(const unsigned int *)(pg + 8 + ib * 16 + l * 4);
                unsigned int q_u = *(const unsigned int *)(pu + 8 + ib * 16 + l * 4);
                unsigned int sh_g = *(const unsigned short *)(pg + 2);
                unsigned int sh_u = *(const unsigned short *)(pu + 2);
                int lo_g = (pg[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
                int lo_u = (pu[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
                int hi_g = (sh_g >> (2 * ib)) & 3;
                int hi_u = (sh_u >> (2 * ib)) & 3;
                float dl_g = half_value(pg) * (float)((lo_g | (hi_g << 4)) - 32);
                float dl_u = half_value(pu) * (float)((lo_u | (hi_u << 4)) - 32);
                acc_g += dl_g * iq4_xs_dot(q_g, xa, xb);
                acc_u += dl_u * iq4_xs_dot(q_u, xa, xb);
            }
        } else if (kind == 21) {
            const u8 *rg = gate + (offset >> 8) * 110;
            const u8 *ru = up + (offset >> 8) * 110;
            for (int sb = part; sb < nsb; sb += warps) {
                const float *xs = input + ((u64)sb << 8) + ib * 32 + l * 8;
                float4 xa = *(const float4 *)xs, xb = *(const float4 *)(xs + 4);
                float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                const u8 *pg = rg + (u64)sb * 110;
                const u8 *pu = ru + (u64)sb * 110;
                unsigned int qs_g = *(const unsigned short *)(pg + 2 + 8 * ib + 2 * l);
                unsigned int qs_u = *(const unsigned short *)(pu + 2 + 8 * ib + 2 * l);
                unsigned int qh_g = pg[66 + ib], qh_u = pu[66 + ib];
                unsigned int signs_g = pg[74 + 4 * ib + l], signs_u = pu[74 + 4 * ib + l];
                unsigned int sc_g = pg[106 + (ib >> 1)], sc_u = pu[106 + (ib >> 1)];
                float dg = half_value(pg), du = half_value(pu);
                float db_g = dg * (float)(1 + 2 * ((sc_g >> (4 * (ib & 1))) & 15));
                float db_u = du * (float)(1 + 2 * ((sc_u >> (4 * (ib & 1))) & 15));
                unsigned int gl_g = s_iq3s[(qs_g & 255u) | ((qh_g << (8 - 2 * l)) & 256u)];
                unsigned int gh_g = s_iq3s[(qs_g >> 8) | ((qh_g << (7 - 2 * l)) & 256u)];
                unsigned int gl_u = s_iq3s[(qs_u & 255u) | ((qh_u << (8 - 2 * l)) & 256u)];
                unsigned int gh_u = s_iq3s[(qs_u >> 8) | ((qh_u << (7 - 2 * l)) & 256u)];
                float dot_g = 0.0f, dot_u = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    unsigned int gg = ((j < 4 ? gl_g : gh_g) >> (8 * (j & 3))) & 255u;
                    float vg = (float)gg * xv[j];
                    dot_g += (signs_g & (1u << j)) ? -vg : vg;
                    unsigned int gu = ((j < 4 ? gl_u : gh_u) >> (8 * (j & 3))) & 255u;
                    float vu = (float)gu * xv[j];
                    dot_u += (signs_u & (1u << j)) ? -vu : vu;
                }
                acc_g += db_g * dot_g;
                acc_u += db_u * dot_u;
            }
        } else {
            int bs = kind == 16 ? 66 : kind == 17 ? 74 : kind == 19 ? 50 : 56;
            const u8 *rg = gate + (offset >> 8) * bs;
            const u8 *ru = up + (offset >> 8) * bs;
            for (int sb = part; sb < nsb; sb += warps) {
                const float *xs = input + ((u64)sb << 8) + ib * 32 + l * 8;
                float4 xa = *(const float4 *)xs, xb = *(const float4 *)(xs + 4);
                float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                for (int m = 0; m < 2; m++) {
                    const u8 *p = (m == 0 ? rg : ru) + (u64)sb * bs;
                    float dot = 0.0f;
                    if (kind == 19 || kind == 29) {
                        float dl, delta;
                        unsigned int idx;
                        if (kind == 19) {
                            unsigned int qh = iq_u16(p + 34 + 2 * ib);
                            dl = half_value(p) * (float)(2 * ((qh >> 12) & 7) + 1);
                            delta = (qh & 0x8000u) ? -0.125f : 0.125f;
                            idx = (unsigned int)p[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8);
                        } else {
                            unsigned int s0 = iq_u16(p + 48), s1 = iq_u16(p + 50);
                            unsigned int s2 = iq_u16(p + 52), s3 = iq_u16(p + 54);
                            unsigned int dbits = (s0 >> 12) | ((s1 >> 8) & 0x00f0u)
                                | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);
                            unsigned int sc = iq_u16(p + 48 + 2 * (ib >> 1));
                            int shift = 6 * (ib & 1) + 3 * (l >> 1);
                            dl = half_value_bits(dbits) * (float)(2 * ((sc >> shift) & 7) + 1);
                            unsigned int qh = p[32 + 2 * ib + (l >> 1)];
                            unsigned int hi = (l & 1) ? ((qh << 4) & 0x700u) : ((qh << 8) & 0x700u);
                            idx = (unsigned int)p[4 * ib + l] | hi;
                            delta = (qh & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
                        }
                        unsigned long long g = iq1s_grid[idx];
#pragma unroll
                        for (int j = 0; j < 8; j++)
                            dot += ((float)(signed char)((g >> (8 * j)) & 255u) + delta) * xv[j];
                        if (m == 0) acc_g += dl * dot; else acc_u += dl * dot;
                        continue;
                    }
                    float db;
                    unsigned int grid_lo, grid_hi, signs;
                    if (kind == 16) {
                        const u8 *q = p + 2 + 8 * ib;
                        unsigned int aux1 = (unsigned int)q[4] | ((unsigned int)q[5] << 8)
                            | ((unsigned int)q[6] << 16) | ((unsigned int)q[7] << 24);
                        db = half_value(p) * (0.5f + (float)(aux1 >> 28)) * 0.25f;
                        unsigned long long g = iq2xxs_grid[q[l]];
                        grid_lo = (unsigned int)g;
                        grid_hi = (unsigned int)(g >> 32);
                        signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
                    } else {
                        unsigned int sc = p[66 + ib];
                        db = half_value(p) * (0.5f + (float)((sc >> (4 * (l >> 1))) & 15)) * 0.25f;
                        unsigned int q = iq_u16(p + 2 + 2 * (4 * ib + l));
                        unsigned long long g = iq2xs_grid[q & 511];
                        grid_lo = (unsigned int)g;
                        grid_hi = (unsigned int)(g >> 32);
                        signs = ksigns_iq2xs[q >> 9];
                    }
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        unsigned int g = ((j < 4 ? grid_lo : grid_hi) >> (8 * (j & 3))) & 255u;
                        float v = (float)g * xv[j];
                        dot += (signs & (1u << j)) ? -v : v;
                    }
                    if (m == 0) acc_g += db * dot; else acc_u += db * dot;
                }
            }
        }
        acc_g = warp_sum(acc_g);
        acc_u = warp_sum(acc_u);
    }
    if (warps > 1) {
        if (lane == 0) {
            partial[0][warp] = acc_g;
            partial[1][warp] = acc_u;
        }
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) {
            acc_g += partial[0][warp + i];
            acc_u += partial[1][warp + i];
        }
    }
    if (lane == 0 && row < rows) y[(u64)selected * rows + row] = acc_g / (1.0f + expf(-acc_g)) * acc_u;
}

extern "C" __global__ void w4_iq_gate_up_rows(
    const u8 *gate, const u8 *up, int kind, const float *x, float *y,
    int width, int rows, const int *ids, int moe, int batched) {
    w4_iq_gate_up_rows_impl(gate, up, nullptr, nullptr, kind, x, y, width, rows, ids, moe, batched);
}

extern "C" __global__ void w4_iq_gate_up_rows_ptrs(
    const u8 *const *gate_ptrs, const u8 *const *up_ptrs, int kind, const float *x, float *y,
    int width, int rows, const int *ids, int batched) {
    w4_iq_gate_up_rows_impl(nullptr, nullptr, gate_ptrs, up_ptrs, kind, x, y, width, rows, ids, 1, batched, 0, 0);
}

extern "C" __global__ void w4_iq_gate_up_rows_ptrs_z(
    const u8 *const *gate_ptrs, const u8 *const *up_ptrs, int kind, const float *x, float *y,
    int width, int rows, const int *ids, int batched, unsigned long long zero_dptr,
    int force_warps1) {
    w4_iq_gate_up_rows_impl(nullptr, nullptr, gate_ptrs, up_ptrs, kind, x, y, width, rows, ids, 1,
                            batched, zero_dptr, force_warps1);
}

// Row part for the packed dense kinds of `matvec_packed_*_rows`, with the wave4
// Q8_0 path (four blocks in flight per lane) for kind 8.
__device__ __forceinline__ float w4_packed_row_part(const u8 *w, int kind, const float *x,
                                                    u64 offset, int width, int lane, int part,
                                                    int warps) {
    return kind == 8  ? w4_q8_0_row_part(w, x, offset, width, lane, part, warps)
         : kind == 42 ? q2_0_row_part(w, x, offset, width, lane, part, warps)
         : kind == 30 ? bf16_wide_row_part(w, x, offset, width, lane, part, warps)
         : kind == 1  ? f16_wide_row_part(w, x, offset, width, lane, part, warps)
         : kind == 12 ? packed_row_part<12>(w, x, offset, width, lane, part, warps)
         : kind == 13 ? q5k_wide_row_part(w, x, offset, width, lane, part, warps)
                      : packed_row_part<14>(w, x, offset, width, lane, part, warps);
}

// `matvec_packed_qkv_rows` with `w4_packed_row_part`. Supports `gridDim.y = count` columns.
extern "C" __global__ void w4_packed_qkv_rows(
    const u8 *wq, int q_kind, int q_rows, float *yq,
    const u8 *wk, int k_kind, int k_rows, float *yk,
    const u8 *wv, int v_kind, int v_rows, float *yv,
    const float *x, int width) {
    __shared__ float partial[8];
    int total = q_rows + k_rows + v_rows;
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32, col = blockIdx.y;
    int warps = matvec_warps_per_row(q_kind, total, 1, width);
    int part = warp % warps, row = blockIdx.x * (8 / warps) + warp / warps;
    x += (u64)col * width;
    const u8 *w = wq;
    int kind = q_kind, local = row;
    float *y = yq + (u64)col * q_rows;
    if (row >= q_rows + k_rows) {
        w = wv; kind = v_kind; y = yv + (u64)col * v_rows; local = row - q_rows - k_rows;
    } else if (row >= q_rows) {
        w = wk; kind = k_kind; y = yk + (u64)col * k_rows; local = row - q_rows;
    }
    float sum = 0.0f;
    if (row < total) sum = w4_packed_row_part(w, kind, x, (u64)local * width, width, lane, part, warps);
    if (warps > 1) {
        if (lane == 0) partial[warp] = sum;
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) sum += partial[warp + i];
    }
    if (lane == 0 && row < total) y[local] = sum;
}

// `matvec_packed_gate_up_rows` (gate/up plus SwiGLU) with `w4_packed_row_part`.
// `batched`: when `moe != 0`, `batched = k_used` shares each token's input across its
// `k_used` selections; when `moe == 0`, `gridDim.y = count` and `batched = 1` runs `count` columns.
__device__ __forceinline__ void w4_packed_gate_up_rows_impl(
    const u8 *gate_dense, const u8 *const *gate_ptrs, int gate_kind,
    const u8 *up_dense, const u8 *const *up_ptrs, int up_kind,
    const float *x, float *y, int width, int rows, const int *ids, int moe, int batched,
    unsigned long long zero_dptr = 0, int force_warps1 = 0) {
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32, selected = blockIdx.y;
    int warps = (gate_ptrs && !force_warps1)
                    ? w4_offload_warps_per_row(gate_kind, rows, gridDim.y, width)
                    : matvec_warps_per_row(gate_kind, rows, moe ? gridDim.y : 1, width);
    int part = warp % warps, row = blockIdx.x * (8 / warps) + warp / warps;
    if (zero_dptr && gate_ptrs && moe) {
        if (w4_expert_is_cold(gate_ptrs[ids[selected]], zero_dptr)) {
            if (part == 0 && lane == 0 && row < rows) y[(u64)selected * rows + row] = 0.0f;
            return;
        }
    }
    __shared__ float partial[2][8];
    float g = 0.0f, u = 0.0f;
    if (row < rows) {
        int expert = moe ? ids[selected] : 0;
        const u8 *gate = gate_ptrs ? gate_ptrs[expert] : gate_dense;
        const u8 *up = up_ptrs ? up_ptrs[expert] : up_dense;
        u64 offset = ((u64)(gate_ptrs ? 0 : expert) * rows + row) * width;
        const float *input = x + (batched > 0 ? (u64)(selected / batched) * width : 0);
        g = w4_packed_row_part(gate, gate_kind, input, offset, width, lane, part, warps);
        u = w4_packed_row_part(up, up_kind, input, offset, width, lane, part, warps);
    }
    if (warps > 1) {
        if (lane == 0) {
            partial[0][warp] = g;
            partial[1][warp] = u;
        }
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) {
            g += partial[0][warp + i];
            u += partial[1][warp + i];
        }
    }
    if (lane == 0 && row < rows) y[(u64)selected * rows + row] = g / (1.0f + expf(-g)) * u;
}

extern "C" __global__ void w4_packed_gate_up_rows(
    const u8 *gate, int gate_kind, const u8 *up, int up_kind, const float *x, float *y,
    int width, int rows, const int *ids, int moe, int batched) {
    w4_packed_gate_up_rows_impl(gate, nullptr, gate_kind, up, nullptr, up_kind, x, y, width, rows, ids, moe, batched);
}

extern "C" __global__ void w4_packed_gate_up_rows_ptrs(
    const u8 *const *gate_ptrs, int gate_kind, const u8 *const *up_ptrs, int up_kind,
    const float *x, float *y, int width, int rows, const int *ids, int batched) {
    w4_packed_gate_up_rows_impl(nullptr, gate_ptrs, gate_kind, nullptr, up_ptrs, up_kind, x, y, width, rows, ids, 1, batched, 0, 0);
}

extern "C" __global__ void w4_packed_gate_up_rows_ptrs_z(
    const u8 *const *gate_ptrs, int gate_kind, const u8 *const *up_ptrs, int up_kind,
    const float *x, float *y, int width, int rows, const int *ids, int batched,
    unsigned long long zero_dptr, int force_warps1) {
    w4_packed_gate_up_rows_impl(nullptr, gate_ptrs, gate_kind, nullptr, up_ptrs, up_kind, x, y,
                                width, rows, ids, 1, batched, zero_dptr, force_warps1);
}

__device__ __forceinline__ float w4_single_row_part(const u8 *w, int kind, const float *input,
                                                    u64 offset, int width, int lane, int part,
                                                    int warps,
                                                    const unsigned int *s_iq3s = nullptr) {
    if (kind == 12 && width % 256 == 0) {
        return q4k_wide_row_part(w, input, offset, width, lane, part, warps);
    } else if (kind == 13 && width % 256 == 0) {
        return q5k_wide_row_part(w, input, offset, width, lane, part, warps);
    } else if (kind == 14 && width % 256 == 0) {
        return q6k_wide_row_part(w, input, offset, width, lane, part, warps);
    } else if (kind == 6 && width % 32 == 0) {
        return q5_0_row_part(w, input, offset, width, lane, part, warps);
    } else if (kind == 8 && width % 32 == 0) {
        return w4_q8_0_row_part(w, input, offset, width, lane, part, warps);
    } else if (kind == 20 && width % 32 == 0) {
        return iq4_nl_row_part(w, input, offset, width, lane, part, warps);
    } else if (kind == 23 && width % 256 == 0) {
        return iq4_xs_row_part(w, input, offset, width, lane, part, warps);
    } else if (PALITO_IQ_KIND(kind) && width % 256 == 0) {
        return iq_row_part(w, kind, input, offset, width, lane, part, warps, s_iq3s);
    } else if (kind == 42 && width % 64 == 0) {
        return q2_0_row_part(w, input, offset, width, lane, part, warps);
    } else if (kind == 1 && width % 256 == 0) {
        return f16_wide_row_part(w, input, offset, width, lane, part, warps);
    } else if (kind == 0 && width % 128 == 0) {
        return f32_wide_row_part(w, input, offset, width, lane, part, warps);
    } else {
        switch (kind) {
#define W4_SCALAR_ROW(K) warp_scalar_row<K>(w, input, offset, width, lane, part, warps)
            case 0: return W4_SCALAR_ROW(0);
            case 1: return W4_SCALAR_ROW(1);
            case 2: return W4_SCALAR_ROW(2);
            case 3: return W4_SCALAR_ROW(3);
            case 6: return W4_SCALAR_ROW(6);
            case 7: return W4_SCALAR_ROW(7);
            case 8: return W4_SCALAR_ROW(8);
            case 10: return W4_SCALAR_ROW(10);
            case 11: return W4_SCALAR_ROW(11);
            case 12: return W4_SCALAR_ROW(12);
            case 13: return W4_SCALAR_ROW(13);
            case 14: return W4_SCALAR_ROW(14);
            case 20: return W4_SCALAR_ROW(20);
            case 23: return W4_SCALAR_ROW(23);
            case 16: return W4_SCALAR_ROW(16);
            case 17: return W4_SCALAR_ROW(17);
            case 19: return W4_SCALAR_ROW(19);
            case 21: return W4_SCALAR_ROW(21);
            case 29: return W4_SCALAR_ROW(29);
            case 30: return W4_SCALAR_ROW(30);
            case 39: return W4_SCALAR_ROW(39);
            case 42: return W4_SCALAR_ROW(42);
#undef W4_SCALAR_ROW
            default: return __int_as_float(0x7fffffff);
        }
    }
}

// `ptrs != nullptr`: per-expert base pointers (VRAM cache slot or device-mapped
// pinned host memory for offloaded experts); each expert's rows start at offset 0.
__device__ __forceinline__ void w4_matvec_impl(const u8 *w_dense, const u8 *const *ptrs, int kind,
                                               const float *x, float *y, int width, int rows,
                                               const int *ids, int moe, int batched,
                                               int ncols, unsigned long long zero_dptr = 0,
                                               int force_warps1 = 0) {
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32, selected = blockIdx.y;
    int warps = (ptrs && !force_warps1)
                    ? w4_offload_warps_per_row(kind, rows, gridDim.y, width)
                    : matvec_warps_per_row(kind, rows, gridDim.y, width);
    int col = blockIdx.x % ncols;
    int part = warp % warps, row = (blockIdx.x / ncols) * (8 / warps) + warp / warps;
    if (zero_dptr && ptrs && moe) {
        if (w4_expert_is_cold(ptrs[ids[selected]], zero_dptr)) {
            if (part == 0 && lane == 0 && row < rows) {
                y[(u64)col * rows + (u64)selected * rows + row] = 0.0f;
            }
            return;
        }
    }
    __shared__ unsigned int s_iq3s[512];
    __shared__ float partial[8];
    if (kind == 21 && width % 256 == 0) {
        s_iq3s[threadIdx.x] = iq3s_grid[threadIdx.x];
        s_iq3s[threadIdx.x + 256] = iq3s_grid[threadIdx.x + 256];
        __syncthreads();
    }
    // ncols > 1: `ncols` independent inputs share each row block; their blocks are
    // adjacent so the weights come from DRAM once and from L2 after that.
    x += (u64)col * width;
    y += (u64)col * rows;
    float sum = 0.0f;
    if (row < rows) {
        int expert = moe ? ids[selected] : 0;
        const u8 *w = ptrs ? ptrs[expert] : w_dense;
        u64 offset = ((u64)(ptrs ? 0 : expert) * rows + row) * width;
        // batched = 1: one input per selection; batched = n > 1: n consecutive selections
        // share an input (the experts of one token when several tokens go together).
        const float *input = x + (batched ? (u64)(selected / batched) * width : 0);
        sum = w4_single_row_part(w, kind, input, offset, width, lane, part, warps,
                                 kind == 21 ? s_iq3s : nullptr);
    }
    if (warps > 1) {
        if (lane == 0) partial[warp] = sum;
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) sum += partial[warp + i];
    }
    if (lane == 0 && row < rows) y[(u64)selected * rows + row] = sum;
}

extern "C" __global__ void w4_matvec_fast(const u8 *w, int kind, const float *x, float *y,
                                          int width, int rows, const int *ids,
                                          int moe, int batched) {
    w4_matvec_impl(w, nullptr, kind, x, y, width, rows, ids, moe, batched, 1);
}

// `w4_matvec_fast` over `ncols` inputs `x[ncols][width]` -> `y[ncols][rows]`, each
// column with exactly the single-input reduction order. Grid.x = row blocks * ncols.
extern "C" __global__ void w4_matvec_cols(const u8 *w, int kind, const float *x, float *y,
                                          int width, int rows, int ncols) {
    w4_matvec_impl(w, nullptr, kind, x, y, width, rows, nullptr, 0, 0, ncols);
}

extern "C" __global__ void w4_matvec_fast_ptrs(const u8 *const *ptrs, int kind, const float *x,
                                               float *y, int width, int rows, const int *ids,
                                               int moe, int batched) {
    w4_matvec_impl(nullptr, ptrs, kind, x, y, width, rows, ids, moe, batched, 1, 0, 0);
}

extern "C" __global__ void w4_matvec_fast_ptrs_z(const u8 *const *ptrs, int kind, const float *x,
                                                 float *y, int width, int rows, const int *ids,
                                                 int moe, int batched,
                                                 unsigned long long zero_dptr,
                                                 int force_warps1) {
    w4_matvec_impl(nullptr, ptrs, kind, x, y, width, rows, ids, moe, batched, 1, zero_dptr,
                   force_warps1);
}

// ============================================================================
// GPU-to-CPU Doorbell for Zero-Slot Cold MoE Experts
// ============================================================================

#define W4_BELL_MAX_JOBS 64

struct W4BellHeader {
    unsigned int ring;
    unsigned int ack;
    unsigned int abort;
    int layer;
    int n_jobs;
    int rows;
    int e[W4_BELL_MAX_JOBS];
    int row[W4_BELL_MAX_JOBS];
    float w[W4_BELL_MAX_JOBS];
};

__device__ __forceinline__ unsigned int w4_bell_peek(const unsigned int *p) {
    unsigned int v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void w4_bell_poke(unsigned int *p, unsigned int v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

extern "C" __global__ void w4_bell_ring(const u8 *const *__restrict__ zptrs,
                                        unsigned long long zero_dptr,
                                        const int *__restrict__ ids,
                                        const float *__restrict__ w,
                                        int n_expert, int k_used, int layer,
                                        const float *__restrict__ x,
                                        unsigned long long hx_dptr,
                                        int width, int rows,
                                        unsigned long long bell_dptr,
                                        unsigned int *__restrict__ seq,
                                        const int *__restrict__ on_cpu) {
    // `on_cpu`: whether each selection is the CPU's, or null for every expert outside VRAM.
    W4BellHeader *bell = (W4BellHeader *)bell_dptr;
    float *hx = (float *)hx_dptr;
    __shared__ int s_jobs, s_job[256];
    const int tid = threadIdx.x, n_sel = rows * k_used;
    // All selections at once; only jobs are worth a look at the host's memory.
    for (int base = 0; base < n_sel; base += 256) {
        int mine = 0;
        const int k = base + tid;
        if (k < n_sel) {
            const int e = ids[k];
            mine = e >= 0 && e < n_expert
                && (on_cpu ? on_cpu[k] != 0 : w4_expert_is_cold(zptrs[e], zero_dptr));
        }
        s_job[tid] = mine;
        __syncthreads();
        if (tid == 0) {
            int j = base == 0 ? 0 : s_jobs;
            for (int i = 0; i < 256 && base + i < n_sel; ++i) {
                if (!s_job[i] || j >= W4_BELL_MAX_JOBS) continue;
                bell->e[j] = ids[base + i];
                bell->row[j] = (base + i) / k_used;
                bell->w[j] = w[base + i];
                ++j;
            }
            s_jobs = j;
        }
        __syncthreads();
    }
    if (tid == 0 && s_jobs > 0 && w4_bell_peek(&bell->abort)) s_jobs = 0;
    __syncthreads();
    if (s_jobs == 0) {
        if (threadIdx.x == 0) seq[1] = 0;
        return;
    }
    int total = rows * width;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        hx[i] = x[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        bell->layer = layer;
        bell->n_jobs = s_jobs;
        bell->rows = rows;
        __threadfence_system();
        unsigned int s = ++seq[0];
        if (s == 0) s = ++seq[0];
        w4_bell_poke(&bell->ring, s);
        __threadfence_system();
        seq[1] = s;
    }
}

extern "C" __global__ void w4_bell_add(unsigned long long bell_dptr,
                                       const unsigned int *__restrict__ seq,
                                       unsigned long long hy_dptr,
                                       float *__restrict__ acc,
                                       int total) {
    unsigned int s = seq[1];
    if (s == 0) return;
    const W4BellHeader *bell = (const W4BellHeader *)bell_dptr;
    const float *hy = (const float *)hy_dptr;
    if (threadIdx.x == 0) {
        while ((int)(w4_bell_peek(&bell->ack) - s) < 0 && !w4_bell_peek(&bell->abort)) {
            asm volatile("nanosleep.u32 64;");
        }
    }
    __syncthreads();
    __threadfence_system();
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        acc[i] += *(volatile const float *)(hy + i);
    }
}

// ============================================================================
// GPU-to-Host Ring / Wait for Tiered SSD -> Pinned-RAM MoE Experts
// ============================================================================
//
// Memory-ordering contract (one writer, one reader per buffer):
// - Ring (GPU -> Host):
//     1. `w4_tier_ring` writes unique cold expert IDs into `miss_list[0..n_miss]`
//        and sets `hdr->layer`, `hdr->n_miss`.
//     2. `__threadfence_system()` flushes those writes to host-visible memory.
//     3. `w4_bell_poke(&hdr->ring, s)` (`st.release.sys.global.u32`) + `__threadfence_system()`
//        publishes the monotonic sequence number `s` (never 0).
//     4. Host polls `hdr->ring` via volatile load, executes `fence(Acquire)`, then
//        volatile-reads `hdr->layer`, `hdr->n_miss`, and `miss_list[0..n_miss]`.
// - Ack (Host -> GPU):
//     1. Host drops its previous layer's `Lease` (safe: same CUDA stream, in-order),
//        acquires the new experts in `RamTier`, writes each expert's pinned-RAM slot
//        device address (or `fallback_dptr` on error) to `miss_dptrs[0..n_miss]` via
//        volatile writes, sets `hdr->status`, and stores the new `Lease`.
//     2. Host executes `fence(Release)` and volatile-writes `hdr->ack = s`.
//     3. `w4_tier_wait` polls `w4_bell_peek(&hdr->ack)` (`ld.acquire.sys.global.u32`)
//        until `(int)(ack - s) >= 0` or `w4_bell_peek(&hdr->abort) != 0`, executes
//        `__threadfence_system()`, and volatile-reads `miss_dptrs[0..n_miss]` into
//        device pointer tables `eff0..2`.
// - Abort / Zero-miss safety:
//     `w4_tier_wait` initializes every cold (`base0[e] == nullptr`) entry of `eff0..2`
//     to `fallback_dptr + off_t` before checking `seq[1]` or spinning, so no downstream
//     `*_ptrs` kernel can ever dereference NULL or invalid memory even if aborted before
//     `w4_tier_ring` or mid-spin.

#define W4_TIER_MAX_EXPERTS 4096

struct W4TierHeader {
    unsigned int ring;
    unsigned int ack;
    unsigned int abort;
    int layer;
    int n_miss;
    unsigned int status;
};

extern "C" __global__ void w4_tier_ring(const u8 *const *__restrict__ base_ptrs,
                                        const int *__restrict__ ids,
                                        int n_sel, int n_expert, int layer,
                                        unsigned long long hdr_dptr,
                                        unsigned long long miss_list_dptr,
                                        unsigned int *__restrict__ seq) {
    W4TierHeader *hdr = (W4TierHeader *)hdr_dptr;
    int *miss_list = (int *)miss_list_dptr;
    __shared__ unsigned int s_miss_bits[W4_TIER_MAX_EXPERTS / 32];
    __shared__ int s_abort;

    int n_words = (n_expert + 31) >> 5;
    for (int w = threadIdx.x; w < n_words; w += blockDim.x) {
        s_miss_bits[w] = 0u;
    }
    if (threadIdx.x == 0) {
        s_abort = w4_bell_peek(&hdr->abort) != 0u ? 1 : 0;
    }
    __syncthreads();
    if (s_abort) {
        if (threadIdx.x == 0) seq[1] = 0u;
        return;
    }

    for (int k = threadIdx.x; k < n_sel; k += blockDim.x) {
        int e = ids[k];
        if (e >= 0 && e < n_expert && base_ptrs[e] == nullptr) {
            atomicOr(&s_miss_bits[e >> 5], 1u << (e & 31));
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n_miss = 0;
        for (int w = 0; w < n_words; ++w) {
            unsigned int bits = s_miss_bits[w];
            while (bits) {
                int b = __ffs(bits) - 1;
                bits &= bits - 1u;
                miss_list[n_miss++] = (w << 5) + b;
            }
        }
        if (n_miss == 0) {
            seq[1] = 0u;
        } else {
            hdr->layer = layer;
            hdr->n_miss = n_miss;
            __threadfence_system();
            unsigned int s = ++seq[0];
            if (s == 0u) s = ++seq[0];
            w4_bell_poke(&hdr->ring, s);
            __threadfence_system();
            seq[1] = s;
        }
    }
}

extern "C" __global__ void w4_tier_wait(unsigned long long hdr_dptr,
                                        unsigned long long miss_list_dptr,
                                        unsigned long long miss_dptrs_dptr,
                                        const unsigned int *__restrict__ seq,
                                        unsigned long long fallback_dptr,
                                        const u8 *const *__restrict__ base0,
                                        const u8 *const *__restrict__ base1,
                                        const u8 *const *__restrict__ base2,
                                        unsigned long long *__restrict__ eff0,
                                        unsigned long long *__restrict__ eff1,
                                        unsigned long long *__restrict__ eff2,
                                        unsigned long long off0,
                                        unsigned long long off1,
                                        unsigned long long off2,
                                        int n_tensors,
                                        int n_expert) {
    // Always populate `eff0..2` first: VRAM-resident experts keep their VRAM slot address;
    // cold experts start at `fallback_dptr + off_t` so aborting never exposes NULL.
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        unsigned long long p0 = (unsigned long long)base0[e];
        if (p0 != 0ull) {
            eff0[e] = p0;
            eff1[e] = (unsigned long long)base1[e];
            if (n_tensors >= 3) {
                eff2[e] = (unsigned long long)base2[e];
            }
        } else {
            eff0[e] = fallback_dptr + off0;
            eff1[e] = fallback_dptr + off1;
            if (n_tensors >= 3) {
                eff2[e] = fallback_dptr + off2;
            }
        }
    }

    unsigned int s = seq[1];
    if (s == 0u) {
        return;
    }

    const W4TierHeader *hdr = (const W4TierHeader *)hdr_dptr;
    __shared__ int s_aborted;
    __shared__ int s_n_miss;
    if (threadIdx.x == 0) {
        int aborted = 0;
        while ((int)(w4_bell_peek(&hdr->ack) - s) < 0) {
            if (w4_bell_peek(&hdr->abort) != 0u) {
                aborted = 1;
                break;
            }
            asm volatile("nanosleep.u32 64;");
        }
        s_aborted = aborted;
        s_n_miss = aborted ? 0 : *(volatile const int *)&hdr->n_miss;
    }
    __syncthreads();
    if (s_aborted) {
        return;
    }
    __threadfence_system();

    int n_miss = s_n_miss;
    const int *miss_list = (const int *)miss_list_dptr;
    const unsigned long long *miss_dptrs = (const unsigned long long *)miss_dptrs_dptr;
    for (int i = threadIdx.x; i < n_miss; i += blockDim.x) {
        int e = *(volatile const int *)(miss_list + i);
        unsigned long long slot_dptr = *(volatile const unsigned long long *)(miss_dptrs + i);
        if (e >= 0 && e < n_expert && slot_dptr != 0ull) {
            eff0[e] = slot_dptr + off0;
            eff1[e] = slot_dptr + off1;
            if (n_tensors >= 3) {
                eff2[e] = slot_dptr + off2;
            }
        }
    }
}

// Q4_K block of `q4k_wide_block` against NC inputs (x + c * stride): each weight is
// decoded once and every column gets exactly the single-input operations.
template <int NC>
__device__ __forceinline__ void q4k_wide_block_n(const u8 *p, const float *x, int stride, int sub,
                                                 float (*parts)[8]) {
    uint4 qv = __ldg((const uint4 *)(p + 16 + sub * 16));
    unsigned int dd = __ldg((const unsigned int *)p);
    float d = half_value_bits(dd & 0xffff), dm = half_value_bits(dd >> 16);
    const unsigned int *sw = (const unsigned int *)(p + 4);
    unsigned int s0 = __ldg(sw), s1 = __ldg(sw + 1), s2 = __ldg(sw + 2);
    unsigned int qw[4] = {qv.x, qv.y, qv.z, qv.w};
    int pair = sub >> 1;
#pragma unroll
    for (int half = 0; half < 2; half++) {
        int group = 2 * pair + half, shift = 8 * (group & 3);
        unsigned int lo = (s0 >> shift) & 255, mid = (s1 >> shift) & 255;
        unsigned int hi = (s2 >> shift) & 255;
        int scale = group < 4 ? lo & 63 : (hi & 15) | ((lo >> 6) << 4);
        int minimum = group < 4 ? mid & 63 : (hi >> 4) | ((mid >> 6) << 4);
        float ds = d * (float)scale, ms = dm * (float)minimum;
        int xo = 32 * group + (sub & 1) * 16;
#pragma unroll
        for (int word = 0; word < 4; word++) {
            float decoded[4];
#pragma unroll
            for (int b = 0; b < 4; b++)
                decoded[b] = ds * small_uint_float((qw[word] >> (8 * b + 4 * half)) & 15) - ms;
#pragma unroll
            for (int c = 0; c < NC; c++) {
                float4 xv = __ldg((const float4 *)(x + (u64)c * stride + xo + 4 * word));
                float xs[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int b = 0; b < 4; b++) parts[c][half * 4 + b] += decoded[b] * xs[b];
            }
        }
    }
}

// `w4_matvec_fast` for Q4_K rows over NC inputs x[NC][width] -> y[NC][rows],
// weights read and decoded once; bit-identical to NC single launches.
template <int NC>
__device__ __forceinline__ void w4_matvec_q4k_cols_impl(const u8 *w, const float *x, float *y,
                                                        int width, int rows) {
    __shared__ float partial[8][4];
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    int warps = matvec_warps_per_row(12, rows, 1, width);
    int part = warp % warps, row = blockIdx.x * (8 / warps) + warp / warps;
    float sum[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) sum[c] = 0.0f;
    if (row < rows) {
        u64 offset = (u64)row * width;
        if (width == 256) {
            if (part == 0) {
                const u8 *p = w + (offset / 256) * 144;
                int g = (lane / 8) * 2, col = (lane & 7) * 4;
                unsigned int q = *(const unsigned int *)(p + 16 + (g / 2) * 32 + col);
                unsigned int dd = *(const unsigned int *)p;
                float d = half_value_bits(dd & 0xffff), dm = half_value_bits(dd >> 16);
                const unsigned int *sw = (const unsigned int *)(p + 4);
                unsigned int s0 = sw[0], s1 = sw[1], s2 = sw[2];
                float dec[2][4];
#pragma unroll
                for (int half = 0; half < 2; half++) {
                    int group = g + half, shift = 8 * (group & 3);
                    unsigned int lo = (s0 >> shift) & 255, mid = (s1 >> shift) & 255;
                    unsigned int hi = (s2 >> shift) & 255;
                    int scale = group < 4 ? lo & 63 : (hi & 15) | ((lo >> 6) << 4);
                    int minimum = group < 4 ? mid & 63 : (hi >> 4) | ((mid >> 6) << 4);
                    float ds = d * (float)scale, ms = dm * (float)minimum;
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        dec[half][j] = ds * small_uint_float((q >> (j * 8 + half * 4)) & 15) - ms;
                }
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    float parts[8] = {};
#pragma unroll
                    for (int half = 0; half < 2; half++) {
                        float4 xv = *(const float4 *)(x + (u64)c * 256 + (g + half) * 32 + col);
                        float xs[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                        for (int j = 0; j < 4; j++) parts[half * 4 + j] += dec[half][j] * xs[j];
                    }
                    sum[c] = warp_sum(fold_parts(parts));
                }
            }
        } else if (width == 512) {
            if (part == 0) {
                int blk = lane >> 4, sub = lane & 15, pair = sub >> 2, col8 = (sub & 3) << 3;
                int first = blk << 8;
                const u8 *p = w + ((offset + first) >> 8) * 144;
                unsigned int dd = __ldg((const unsigned int *)p);
                float d = half_value_bits(dd & 0xffffu), dm = half_value_bits(dd >> 16);
                const unsigned int *sw = (const unsigned int *)(p + 4);
                unsigned int s0 = __ldg(sw), s1 = __ldg(sw + 1), s2 = __ldg(sw + 2);
                uint2 qv = __ldg((const uint2 *)(p + 16 + (pair << 5) + col8));
                float acc[NC] = {};
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    int group = 2 * pair + half, shift = 8 * (group & 3);
                    unsigned int lo = (s0 >> shift) & 255u, mid = (s1 >> shift) & 255u,
                                 hi = (s2 >> shift) & 255u;
                    int scale = group < 4 ? (int)(lo & 63u) : (int)((hi & 15u) | ((lo >> 6) << 4));
                    int minimum = group < 4 ? (int)(mid & 63u) : (int)((hi >> 4) | ((mid >> 6) << 4));
                    float ds = d * (float)scale, ms = dm * (float)minimum;
                    int nsh = half << 2;
                    float w0 = ds * small_uint_float((qv.x >> (0 + nsh)) & 15u) - ms;
                    float w1 = ds * small_uint_float((qv.x >> (8 + nsh)) & 15u) - ms;
                    float w2 = ds * small_uint_float((qv.x >> (16 + nsh)) & 15u) - ms;
                    float w3 = ds * small_uint_float((qv.x >> (24 + nsh)) & 15u) - ms;
                    float w4 = ds * small_uint_float((qv.y >> (0 + nsh)) & 15u) - ms;
                    float w5 = ds * small_uint_float((qv.y >> (8 + nsh)) & 15u) - ms;
                    float w6 = ds * small_uint_float((qv.y >> (16 + nsh)) & 15u) - ms;
                    float w7 = ds * small_uint_float((qv.y >> (24 + nsh)) & 15u) - ms;
                    int xo = first + 32 * group + col8;
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        float4 xa = __ldg((const float4 *)(x + (u64)c * 512 + xo));
                        float4 xc = __ldg((const float4 *)(x + (u64)c * 512 + xo + 4));
                        acc[c] += w0 * xa.x;
                        acc[c] += w1 * xa.y;
                        acc[c] += w2 * xa.z;
                        acc[c] += w3 * xa.w;
                        acc[c] += w4 * xc.x;
                        acc[c] += w5 * xc.y;
                        acc[c] += w6 * xc.z;
                        acc[c] += w7 * xc.w;
                    }
                }
#pragma unroll
                for (int c = 0; c < NC; ++c) sum[c] = warp_sum(acc[c]);
            }
        } else {
            float parts[NC][8];
#pragma unroll
            for (int c = 0; c < NC; c++)
#pragma unroll
                for (int i = 0; i < 8; i++) parts[c][i] = 0.0f;
            for (int first = (part * 4 + (lane >> 3)) * 256; first < width; first += warps * 1024)
                q4k_wide_block_n<NC>(w + ((offset + first) / 256) * 144, x + first, width, lane & 7, parts);
#pragma unroll
            for (int c = 0; c < NC; c++) sum[c] = warp_sum(fold_parts(parts[c]));
        }
    }
    if (warps > 1) {
        if (lane == 0)
#pragma unroll
            for (int c = 0; c < NC; c++) partial[warp][c] = sum[c];
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++)
#pragma unroll
            for (int c = 0; c < NC; c++) sum[c] += partial[warp + i][c];
    }
    if (lane == 0 && row < rows)
#pragma unroll
        for (int c = 0; c < NC; c++) y[(u64)c * rows + row] = sum[c];
}

extern "C" __global__ void w4_matvec_q4k_cols(const u8 *w, const float *x, float *y, int width,
                                              int rows, int ncols) {
    switch (ncols) {
        case 2: w4_matvec_q4k_cols_impl<2>(w, x, y, width, rows); break;
        case 3: w4_matvec_q4k_cols_impl<3>(w, x, y, width, rows); break;
        default:
            w4_matvec_q4k_cols_impl<2>(w, x, y, width, rows);
            if (matvec_warps_per_row(12, rows, 1, width) > 1) __syncthreads();
            w4_matvec_q4k_cols_impl<2>(w, x + (u64)2 * width, y + (u64)2 * rows, width, rows);
            break;
    }
}

// MTP input rows: out[t][s] = [e_norm[t] ; h_norm[t][s]] (2 * width).
// Grid: (ceil(2 * width / 256), hc, tokens), Block: 256
extern "C" __global__ void w4_mtp_concat(const float *e, const float *h, float *out,
                                         int width, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * width) return;
    u64 row = (u64)blockIdx.z * hc + blockIdx.y;
    out[row * 2 * width + i] = i < width ? e[(u64)blockIdx.z * width + i]
                                         : h[row * width + (i - width)];
}

// Routing histogram for the expert cache: counts[ids[i]] += 1.
extern "C" __global__ void w4_expert_count(const int *ids, int n, unsigned int *counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&counts[ids[i]], 1u);
}

// ============================================================================
// Shared Elementwise / Norm / Router / Argmax Kernels
// ============================================================================

extern "C" __global__ void w4_add_inplace(float *dst, const float *src, int total) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) dst[i] += src[i];
}

extern "C" __global__ void w4_add_row_bias(float *x, const float *bias, int width, int count) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (c < width && t < count) {
        x[(u64)t * width + c] += bias[c];
    }
}

extern "C" __global__ void w4_rms_norm(const float *x, const u8 *w_bytes, float *y, int width,
                                       float eps) {
    u64 off = (u64)blockIdx.x * width;
    x += off;
    y += off;
    const float *w = reinterpret_cast<const float *>(w_bytes);
    float sq = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float v = x[i];
        sq += v * v;
    }
    float inv = rsqrtf(sum_block(sq) / (float)width + eps);
    for (int i = threadIdx.x; i < width; i += 256) {
        y[i] = x[i] * inv * w[i];
    }
}

extern "C" __global__ void w4_add_rms_norm(float *x, const float *sub, const u8 *w_bytes,
                                           float *normed, int width, float eps) {
    u64 off = (u64)blockIdx.x * width;
    x += off;
    sub += off;
    normed += off;
    const float *w = reinterpret_cast<const float *>(w_bytes);
    float sq = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float nx = x[i] + sub[i];
        x[i] = nx;
        sq += nx * nx;
    }
    float inv = rsqrtf(sum_block(sq) / (float)width + eps);
    for (int i = threadIdx.x; i < width; i += 256) {
        normed[i] = x[i] * inv * w[i];
    }
}

extern "C" __global__ void w4_sigmoid_mul(float *x, const float *gate, int total) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) {
        x[i] *= 1.0f / (1.0f + expf(-gate[i]));
    }
}

extern "C" __global__ void w4_swiglu(float *gate, const float *up, int total) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) {
        float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

extern "C" __global__ void w4_fused_swiglu(const float *gate_up, float *acts, int n_ff_exp,
                                           int k_used) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int slot = blockIdx.y;
    if (i < n_ff_exp && slot < k_used) {
        const float *src = gate_up + (u64)slot * (2 * n_ff_exp);
        float g = src[i];
        acts[(u64)slot * n_ff_exp + i] = (g / (1.0f + expf(-g))) * src[n_ff_exp + i];
    }
}

extern "C" __global__ void w4_relu_sqr_inplace(float *x, int total) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) {
        float v = fmaxf(x[i], 0.0f);
        x[i] = v * v;
    }
}

// MoE router supporting both clamp-min (`norm_eps == 0 -> max(sum, 6.103515625e-5)`)
// and additive eps (`norm_eps > 0 -> sum + norm_eps`, as in Inkling2 `1e-20f`).
extern "C" __global__ void w4_moe_router_topk(const float *logits, const float *bias, int has_bias,
                                              int *selected_ids, float *selected_weights,
                                              int n_expert, int k_used, int gating_func,
                                              int norm_w, float w_scale, float norm_eps) {
    int lane = threadIdx.x & 31;
    const float *row = logits + (u64)blockIdx.x * n_expert;
    int *out_ids = selected_ids + (u64)blockIdx.x * k_used;
    float *out_w = selected_weights + (u64)blockIdx.x * k_used;

    const float neg_inf = -__int_as_float(0x7f800000);
    float vals[16];
    float sels[16];
    int n_local = 0;
    float max_l = neg_inf;

    // `vals`/`sels` are indexed only by unrolled constants so they stay in
    // registers (a runtime index would put them in local memory).
    if (n_expert <= 512) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            int e = lane + (j << 5);
            float v = e < n_expert ? __ldg(row + e) : neg_inf;
            vals[j] = v;
            if (v > max_l) max_l = v;
        }
        n_local = (n_expert - lane + 31) >> 5;
    } else {
        for (int e = lane; e < n_expert; e += 32) {
            float v = __ldg(row + e);
            if (v > max_l) max_l = v;
            ++n_local;
        }
    }

    float inv_all = 1.0f;
    if (gating_func == 1) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, off));
        }
        float sum_all = 0.0f;
        if (n_expert <= 512) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j < n_local) {
                    float p = expf(vals[j] - max_l);
                    vals[j] = p;
                    sum_all += p;
                }
            }
        } else {
            for (int e = lane; e < n_expert; e += 32) {
                sum_all += expf(__ldg(row + e) - max_l);
            }
        }
        sum_all = warp_sum(sum_all);
        inv_all = 1.0f / sum_all;
    }

    if (n_expert <= 512) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (j >= n_local) { sels[j] = neg_inf; continue; }
            int e = lane + (j << 5);
            float prob = (gating_func == 2) ? (1.0f / (1.0f + expf(-vals[j])))
                                            : (vals[j] * inv_all);
            vals[j] = prob;
            sels[j] = has_bias ? (prob + __ldg(bias + e)) : prob;
        }
        // Each lane keeps its best remaining candidate as a 64-bit key: the
        // order-preserving bits of `sel` above, 1023 - expert below, so the warp
        // max picks the highest score and, on ties, the lowest expert id (as before).
        // Only the lane that just lost its best rescans.
        unsigned int used_mask = 0u;
        auto order_bits = [](float f) {
            unsigned int u = __float_as_uint(f);
            return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        };
        auto lane_best = [&](unsigned long long &key, float &prob) {
            key = 0ull;
            prob = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j >= n_local || (used_mask & (1u << j))) continue;
                int e = lane + (j << 5);
                unsigned long long kk = ((unsigned long long)order_bits(sels[j]) << 32)
                    | (unsigned long long)(1023 - e);
                if (kk > key) {
                    key = kk;
                    prob = vals[j];
                }
            }
        };
        unsigned long long my_key;
        float my_prob;
        lane_best(my_key, my_prob);
        float sum_sel = 0.0f;
        for (int k = 0; k < k_used; ++k) {
            unsigned long long best = my_key;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                unsigned long long o = __shfl_xor_sync(0xffffffffu, best, off);
                best = o > best ? o : best;
            }
            int b_id = 1023 - (int)(best & 0xffffffffu);
            float b_prob = __shfl_sync(0xffffffffu, my_prob, b_id & 31);
            if ((b_id & 31) == lane) {
                used_mask |= (1u << (b_id >> 5));
                lane_best(my_key, my_prob);
            }
            if (lane == 0) {
                out_ids[k] = b_id;
                out_w[k] = b_prob;
            }
            sum_sel += b_prob;
        }
        float denom = (norm_eps > 0.0f) ? (sum_sel + norm_eps) : fmaxf(sum_sel, 6.103515625e-5f);
        float factor = norm_w ? (w_scale / denom) : w_scale;
        __syncwarp();
        for (int k = lane; k < k_used; k += 32) {
            out_w[k] *= factor;
        }
        return;
    }

    float sum_sel = 0.0f;
    for (int k = 0; k < k_used; ++k) {
        int b_id = -1;
        float b_sel = neg_inf;
        float b_prob = 0.0f;
        for (int e = lane; e < n_expert; e += 32) {
            bool seen = false;
            for (int prev = 0; prev < k; ++prev) {
                if (out_ids[prev] == e) { seen = true; break; }
            }
            if (seen) continue;
            float v = __ldg(row + e);
            float prob = (gating_func == 2) ? (1.0f / (1.0f + expf(-v)))
                                            : (expf(v - max_l) * inv_all);
            float sel = has_bias ? (prob + __ldg(bias + e)) : prob;
            if (b_id < 0 || sel > b_sel) { b_sel = sel; b_prob = prob; b_id = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o_sel = __shfl_xor_sync(0xffffffffu, b_sel, off);
            float o_prob = __shfl_xor_sync(0xffffffffu, b_prob, off);
            int o_id = __shfl_xor_sync(0xffffffffu, b_id, off);
            if (o_id >= 0 && (b_id < 0 || o_sel > b_sel || (o_sel == b_sel && o_id < b_id))) {
                b_sel = o_sel;
                b_prob = o_prob;
                b_id = o_id;
            }
        }
        if (lane == 0) {
            out_ids[k] = b_id;
            out_w[k] = b_prob;
        }
        __syncwarp();
        sum_sel += b_prob;
    }
    float denom = (norm_eps > 0.0f) ? (sum_sel + norm_eps) : fmaxf(sum_sel, 6.103515625e-5f);
    float factor = norm_w ? (w_scale / denom) : w_scale;
    for (int k = lane; k < k_used; k += 32) {
        out_w[k] *= factor;
    }
}

extern "C" __global__ void w4_moe_combine(const float *downs, const float *selected_weights,
                                          const float *shexp_out, const float *shexp_gate,
                                          int has_shexp, int has_shexp_gate, float *out,
                                          int width, int k_used) {
    int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= width) return;
    int t = blockIdx.y;
    downs += (u64)t * k_used * width;
    selected_weights += (u64)t * k_used;
    if (has_shexp) {
        shexp_out += (u64)t * width;
        if (has_shexp_gate) shexp_gate += t;
    }
    out += (u64)t * width;
    float acc = 0.0f;
    if (has_shexp) {
        float sg = has_shexp_gate ? (1.0f / (1.0f + expf(-shexp_gate[0]))) : 1.0f;
        acc = sg * shexp_out[d];
    }
    for (int slot = 0; slot < k_used; ++slot) {
        acc += selected_weights[slot] * downs[(u64)slot * width + d];
    }
    out[d] = acc;
}

extern "C" __global__ void w4_softcap_inplace(float *logits, int vocab, float softcap) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < vocab && softcap > 0.0f) {
        logits[i] = softcap * tanhf(logits[i] / softcap);
    }
}

extern "C" __global__ void w4_argmax_stage1(const float *logits, int vocab, float *part_scores,
                                            int *part_ids) {
    __shared__ float sv[256];
    __shared__ int si[256];
    int tid = threadIdx.x;
    int blocks = gridDim.x;
    int row = blockIdx.y;
    logits += (u64)row * vocab;
    part_scores += (u64)row * blocks;
    part_ids += (u64)row * blocks;
    float best_v = -__int_as_float(0x7f800000);
    int best_i = -1;
    for (int idx = blockIdx.x * 256 + tid; idx < vocab; idx += blocks * 256) {
        float v = logits[idx];
        if (best_i < 0 || v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = sv[tid + stride];
            int oi = si[tid + stride];
            if (oi >= 0 && (si[tid] < 0 || ov > sv[tid] || (ov == sv[tid] && oi < si[tid]))) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        part_scores[blockIdx.x] = sv[0];
        part_ids[blockIdx.x] = si[0];
    }
}

extern "C" __global__ void w4_argmax_stage2(const float *part_scores, const int *part_ids,
                                            int n_parts, int *out_token) {
    __shared__ float sv[256];
    __shared__ int si[256];
    int tid = threadIdx.x;
    int row = blockIdx.y;
    part_scores += (u64)row * n_parts;
    part_ids += (u64)row * n_parts;
    out_token += row;
    float best_v = -__int_as_float(0x7f800000);
    int best_i = -1;
    for (int i = tid; i < n_parts; i += 256) {
        float v = part_scores[i];
        int id = part_ids[i];
        if (id >= 0 && (best_i < 0 || v > best_v || (v == best_v && id < best_i))) {
            best_v = v;
            best_i = id;
        }
    }
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float ov = sv[tid + stride];
            int oi = si[tid + stride];
            if (oi >= 0 && (si[tid] < 0 || ov > sv[tid] || (ov == sv[tid] && oi < si[tid]))) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_token[0] = si[0];
    }
}

// Single-block top-1 argmax + softmax probability over `vocab` logits (`out_tok_prob[0]` = token id,
// `out_tok_prob[1]` = `__float_as_int(prob)`), mirroring Atomic's `likeliest_kernel`
// (`engine/src/poly/kernels.cu:3265-3303`).
extern "C" __global__ void w4_likeliest(const float *__restrict__ x, int n,
                                        int *__restrict__ out_tok_prob) {
    __shared__ float sv[256];
    __shared__ int si[256];
    int tid = threadIdx.x;
    int n4 = (((u64)x & 15u) == 0) ? (n / 4) : 0;
    const float4 *__restrict__ x4 = (const float4 *)x;
    float m = -__int_as_float(0x7f800000);
#pragma unroll 4
    for (int i = tid; i < n4; i += 256) {
        float4 v = x4[i];
        m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    for (int i = 4 * n4 + tid; i < n; i += 256) {
        m = fmaxf(m, x[i]);
    }
    sv[tid] = m;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sv[tid] = fmaxf(sv[tid], sv[tid + stride]);
        }
        __syncthreads();
    }
    m = sv[0];
    int at = n;
    float sum = 0.0f;
#pragma unroll 4
    for (int i = tid; i < n4; i += 256) {
        float4 v = x4[i];
        int base = 4 * i;
        if (v.x == m) at = min(at, base);
        if (v.x > m - 20.0f) sum += expf(v.x - m);
        if (v.y == m) at = min(at, base + 1);
        if (v.y > m - 20.0f) sum += expf(v.y - m);
        if (v.z == m) at = min(at, base + 2);
        if (v.z > m - 20.0f) sum += expf(v.z - m);
        if (v.w == m) at = min(at, base + 3);
        if (v.w > m - 20.0f) sum += expf(v.w - m);
    }
    for (int i = 4 * n4 + tid; i < n; i += 256) {
        float v = x[i];
        if (v == m) at = min(at, i);
        if (v > m - 20.0f) sum += expf(v - m);
    }
    sv[tid] = sum;
    si[tid] = at;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sv[tid] += sv[tid + stride];
            si[tid] = min(si[tid], si[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        float tot = sv[0];
        float prob = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 0.0f;
        out_tok_prob[0] = si[0] < n ? si[0] : -1;
        out_tok_prob[1] = __float_as_int(prob);
    }
}

// ============================================================================
// Architecture 1: Nemotron-H Mamba-2 + NoPE GQA Kernels
// ============================================================================

// Extracts `xBC` from `zxBCdt` `[count, d_in_proj]`, runs causal depthwise `d_conv` Conv1d
// + optional bias + SiLU into `xbc_out` `[count, conv_dim]`, and updates `conv_hist`
// `[conv_dim, d_conv - 1]`.
// Grid: (ceil(conv_dim / 256), 1, 1), Block: 256
extern "C" __global__ void w4_mamba2_conv_silu(
    const float *zxBCdt, float *xbc_out, float *conv_hist, const float *conv_w,
    const float *conv_b, int has_bias, int d_inner, int conv_dim, int d_in_proj,
    int d_conv, int count) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= conv_dim) return;
    int hist_len = d_conv - 1;
    float *h = conv_hist + (u64)c * hist_len;
    const float *w = conv_w + (u64)c * d_conv;
    float bias = has_bias ? conv_b[c] : 0.0f;

    for (int t = 0; t < count; ++t) {
        float xin = zxBCdt[(u64)t * d_in_proj + d_inner + c];
        float sum = 0.0f;
        for (int k = 0; k < hist_len; ++k) {
            sum += h[k] * w[k];
        }
        sum += xin * w[hist_len] + bias;
        for (int k = 0; k + 1 < hist_len; ++k) {
            h[k] = h[k + 1];
        }
        h[hist_len - 1] = xin;
        xbc_out[(u64)t * conv_dim + c] = sum / (1.0f + expf(-sum));
    }
}

// Parallel Mamba-2 SSM recurrent scan + skip `D` + `silu(z)` gate (`ssm-scan.cu` + `mamba-base.cpp`).
// 8 warps per CTA (256 threads); each warp owns 1 channel `ch` (`0..d_inner`) and strides
// `s = lane, lane + 32, ... < d_state` (`d_state <= 256`, `d_state % 32 == 0` or general).
// Grid: (ceil(d_inner / 8), 1, 1), Block: 256
extern "C" __global__ void w4_mamba2_scan(
    const float *zxBCdt, const float *xbc, float *ssm_state, const float *dt_bias,
    const float *ssm_a, const float *ssm_d, float *y_out, int d_inner, int d_state,
    int n_head, int n_group, int conv_dim, int d_in_proj, int count) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int ch = blockIdx.x * 8 + warp;
    if (ch >= d_inner) return;

    int head_dim = d_inner / n_head;
    int h = ch / head_dim;
    int heads_per_group = n_head / n_group;
    int g = h / heads_per_group;

    float a_val = ssm_a[h];
    float d_val = ssm_d[h];
    float dt_b = dt_bias[h];
    float *st_base = ssm_state + (u64)ch * d_state;

    // Cache up to 8 state elements per lane in registers when `d_state <= 256`
    float s_reg[8];
    int n_chunks = (d_state + 31) >> 5;
    if (n_chunks <= 8) {
        for (int j = 0; j < n_chunks; ++j) {
            int s = (j << 5) + lane;
            s_reg[j] = (s < d_state) ? st_base[s] : 0.0f;
        }
        for (int t = 0; t < count; ++t) {
            const float *in_row = zxBCdt + (u64)t * d_in_proj;
            const float *xbc_row = xbc + (u64)t * conv_dim;
            float u = in_row[d_inner + conv_dim + h] + dt_b;
            float dt_sp = (u <= 20.0f) ? log1pf(expf(u)) : u;
            float da = expf(dt_sp * a_val);
            float x_val = xbc_row[ch];
            float x_dt = x_val * dt_sp;
            const float *b_g = xbc_row + d_inner + (u64)g * d_state;
            const float *c_g = xbc_row + d_inner + (u64)(n_group + g) * d_state;

            float part = 0.0f;
            for (int j = 0; j < n_chunks; ++j) {
                int s = (j << 5) + lane;
                if (s < d_state) {
                    s_reg[j] = s_reg[j] * da + b_g[s] * x_dt;
                    part += s_reg[j] * c_g[s];
                }
            }
            float acc = warp_sum(part);
            if (lane == 0) {
                float z_val = in_row[ch];
                float z_silu = z_val / (1.0f + expf(-z_val));
                y_out[(u64)t * d_inner + ch] = z_silu * (acc + x_val * d_val);
            }
        }
        for (int j = 0; j < n_chunks; ++j) {
            int s = (j << 5) + lane;
            if (s < d_state) st_base[s] = s_reg[j];
        }
    } else {
        for (int t = 0; t < count; ++t) {
            const float *in_row = zxBCdt + (u64)t * d_in_proj;
            const float *xbc_row = xbc + (u64)t * conv_dim;
            float u = in_row[d_inner + conv_dim + h] + dt_b;
            float dt_sp = (u <= 20.0f) ? log1pf(expf(u)) : u;
            float da = expf(dt_sp * a_val);
            float x_val = xbc_row[ch];
            float x_dt = x_val * dt_sp;
            const float *b_g = xbc_row + d_inner + (u64)g * d_state;
            const float *c_g = xbc_row + d_inner + (u64)(n_group + g) * d_state;
            float part = 0.0f;
            for (int s = lane; s < d_state; s += 32) {
                float ns = st_base[s] * da + b_g[s] * x_dt;
                st_base[s] = ns;
                part += ns * c_g[s];
            }
            float acc = warp_sum(part);
            if (lane == 0) {
                float z_val = in_row[ch];
                float z_silu = z_val / (1.0f + expf(-z_val));
                y_out[(u64)t * d_inner + ch] = z_silu * (acc + x_val * d_val);
            }
        }
    }
}

// Grouped RMSNorm over `[n_group, group_dim]` per token (`d_inner = n_group * group_dim`).
// Grid: (n_group, count, 1), Block: 256
extern "C" __global__ void w4_grouped_rms_norm_inplace(float *y, const float *norm_w,
                                                       int group_dim, int n_group, float eps) {
    int g = blockIdx.x;
    int t = blockIdx.y;
    u64 d_inner = (u64)n_group * group_dim;
    float *grp = y + (u64)t * d_inner + (u64)g * group_dim;
    const float *gw = norm_w + (u64)g * group_dim;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < group_dim; i += 256) {
        float v = grp[i];
        sq += v * v;
    }
    float inv = rsqrtf(sum_block(sq) / (float)group_dim + eps);
    for (int i = threadIdx.x; i < group_dim; i += 256) {
        grp[i] = grp[i] * inv * gw[i];
    }
}

// Copy K/V batch `[count, kv_w]` into KV cache at `start_pos`.
__device__ __forceinline__ void w4_store_kv_nope_impl(const float *k_in, const float *v_in,
                                                      w4_kv_t *k_cache, w4_kv_t *v_cache,
                                                      int kv_w, int start_pos, int count) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (t >= count) return;
#if defined(W4_KV_BLOCK_QUANT)
    int lane = threadIdx.x & 31;
    int blk_in_row = (blockIdx.x * 256 + (threadIdx.x & ~31)) >> 5;
    if ((blk_in_row << 5) >= kv_w) return;
    u64 src = (u64)t * kv_w + c;
    u64 dst_blk = (((u64)(start_pos + t) * kv_w) >> 5) + blk_in_row;
    float kv = k_in[src];
    float vv = v_in[src];
#if defined(W4_KV_IS_Q8)
    kv_store_q8_warp(k_cache, dst_blk, kv, lane);
    kv_store_q8_warp(v_cache, dst_blk, vv, lane);
#else
    kv_store_q4_warp(k_cache, dst_blk, kv, lane);
    kv_store_q4_warp(v_cache, dst_blk, vv, lane);
#endif
#else
    if (c < kv_w) {
        u64 dst = (u64)(start_pos + t) * kv_w + c;
        u64 src = (u64)t * kv_w + c;
        kv_store(k_cache, dst, k_in[src]);
        kv_store(v_cache, dst, v_in[src]);
    }
#endif
}

extern "C" __global__ void w4_store_kv_nope(const float *k_in, const float *v_in,
                                            w4_kv_t *k_cache, w4_kv_t *v_cache,
                                            int kv_w, int start_pos, int count) {
    w4_store_kv_nope_impl(k_in, v_in, k_cache, v_cache, kv_w, start_pos, count);
}

// CudaGraph decode variants (`*_graph`): the launch parameters are frozen at capture, so the
// position comes from `pos` in device memory, uploaded before each replay.
// Grid: (ceil(kv_w / 256), 1, 1), Block: 256
extern "C" __global__ void w4_store_kv_nope_graph(const float *k_in, const float *v_in,
                                                  w4_kv_t *k_cache, w4_kv_t *v_cache,
                                                  int kv_w, const int *pos) {
    w4_store_kv_nope_impl(k_in, v_in, k_cache, v_cache, kv_w, *pos, 1);
}

// Splits of one decode step over `pos + 1` keys: `decode_splits` in nemotron_h.rs.
__device__ __forceinline__ int w4_decode_splits(int pos, int max_splits) {
    return min((pos + 16) / 16, max_splits);
}

// Batched causal NoPE GQA attention (`head_dim <= 256`).
// Grid: (heads, count, 1), Block: 256
extern "C" __global__ void w4_nope_attend_batch(const float *q, const w4_kv_t *k_cache,
                                                const w4_kv_t *v_cache, float *out,
                                                int heads, int kv_heads, int head_dim,
                                                int start_pos) {
    __shared__ float sh_q[256];
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][64];

    int h = blockIdx.x;
    int t = blockIdx.y;
    int pos = start_pos + t;
    int kv_head = h / (heads / kv_heads);
    int kv_w = kv_heads * head_dim;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    float scale = rsqrtf((float)head_dim);

    const float *qh = q + ((u64)t * heads + h) * head_dim;
#if defined(W4_KV_IS_Q4)
    int n_blks = head_dim >> 5;
    for (int b = warp; b < n_blks; b += 8) {
        int d = (b << 5) + lane;
        sh_q[d] = fwht32_unit(qh[d] * scale);
    }
#else
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        sh_q[d] = qh[d] * scale;
    }
#endif
    __syncthreads();

    int end = pos + 1;
    float acc[8] = {};
    int chunks32 = (head_dim + 31) >> 5;
    float m_i = -__int_as_float(0x7f800000);
    float l_i = 0.0f;

    for (int tk = warp; tk < end; tk += 8) {
        u64 kv_base = (u64)tk * kv_w + kv_head * head_dim;
        float dot = 0.0f;
        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) dot += sh_q[d] * kv_load(k_cache, kv_base + d);
        }
        dot = warp_sum(dot);
        float m_new = fmaxf(m_i, dot);
        float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) acc[c] = acc[c] * alpha + p * kv_load(v_cache, kv_base + d);
        }
    }

    if (lane == 0) {
        sh_m[warp] = m_i;
        sh_l[warp] = l_i;
    }
    __syncthreads();

    float m_max = -__int_as_float(0x7f800000);
    for (int w = 0; w < 8; ++w) {
        if (sh_l[w] > 0.0f) m_max = fmaxf(m_max, sh_m[w]);
    }
    float l_sum = 0.0f;
    float w_scale[8];
    for (int w = 0; w < 8; ++w) {
        w_scale[w] = (sh_l[w] > 0.0f) ? expf(sh_m[w] - m_max) : 0.0f;
        l_sum += sh_l[w] * w_scale[w];
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    float *out_h = out + ((u64)t * heads + h) * head_dim;
    for (int base = 0; base < head_dim; base += 64) {
        int c0 = base >> 5;
        sh_o[warp][lane] = (base + lane < head_dim) ? (acc[c0] * w_scale[warp]) : 0.0f;
        sh_o[warp][32 + lane] =
            (base + 32 + lane < head_dim) ? (acc[c0 + 1] * w_scale[warp]) : 0.0f;
        __syncthreads();
        if (threadIdx.x < 64 && base + (int)threadIdx.x < head_dim) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += sh_o[w][threadIdx.x];
            s *= inv_l;
#if defined(W4_KV_IS_Q4)
            s = fwht32_unit(s);
#endif
            out_h[base + threadIdx.x] = s;
        }
        __syncthreads();
    }
}

// Split-K decode for NoPE / QSA dense attention (`count == 1` or `gridDim.z == count`).
// With `sel_counts`, row t attends the `sel_counts[t]` tokens listed at `sel + t * sel_stride`
// instead of every token up to `pos`.
// Grid: (heads, num_splits, count), Block: 256
__device__ __forceinline__ void w4_attend_split_decode_impl(
    const float *q, const w4_kv_t *k_cache, const w4_kv_t *v_cache, float *partials, int heads,
    int kv_heads, int head_dim, int pos, int num_splits, const int *sel = nullptr,
    const int *sel_counts = nullptr, int sel_stride = 0) {
    __shared__ float sh_q[256];
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][64];

    int h = blockIdx.x;
    int split = blockIdx.y;
    int r = blockIdx.z;
    if (gridDim.z > 1) {
        pos += r;
        num_splits = w4_decode_splits(pos, 128);
        if (split >= num_splits) return;
        q += (u64)r * heads * head_dim;
        partials += (u64)r * heads * 128 * (head_dim + 2);
    }
    int kv_head = h / (heads / kv_heads);
    int kv_w = kv_heads * head_dim;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    float scale = rsqrtf((float)head_dim);

    int end_all = sel_counts ? sel_counts[r] : pos + 1;
    if (sel_counts) sel += (u64)r * sel_stride;
    int chunk = (end_all + num_splits - 1) / num_splits;
    int s_start = split * chunk;
    int s_end = min(end_all, s_start + chunk);

    float *part_dst = partials + ((u64)h * num_splits + split) * (head_dim + 2);
    if (s_start >= s_end) {
        if (threadIdx.x == 0) {
            part_dst[head_dim] = -__int_as_float(0x7f800000);
            part_dst[head_dim + 1] = 0.0f;
        }
        return;
    }

    const float *qh = q + (u64)h * head_dim;
#if defined(W4_KV_IS_Q4)
    int n_blks = head_dim >> 5;
    for (int b = warp; b < n_blks; b += 8) {
        int d = (b << 5) + lane;
        sh_q[d] = fwht32_unit(qh[d] * scale);
    }
#else
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        sh_q[d] = qh[d] * scale;
    }
#endif
    __syncthreads();

    float acc[8] = {};
    int chunks32 = (head_dim + 31) >> 5;
    float m_i = -__int_as_float(0x7f800000);
    float l_i = 0.0f;

    for (int tk = s_start + warp; tk < s_end; tk += 8) {
        u64 kv_base = (u64)(sel_counts ? sel[tk] : tk) * kv_w + kv_head * head_dim;
        float dot = 0.0f;
        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) dot += sh_q[d] * kv_load(k_cache, kv_base + d);
        }
        dot = warp_sum(dot);
        float m_new = fmaxf(m_i, dot);
        float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) acc[c] = acc[c] * alpha + p * kv_load(v_cache, kv_base + d);
        }
    }

    if (lane == 0) {
        sh_m[warp] = m_i;
        sh_l[warp] = l_i;
    }
    __syncthreads();

    float m_max = -__int_as_float(0x7f800000);
    for (int w = 0; w < 8; ++w) {
        if (sh_l[w] > 0.0f) m_max = fmaxf(m_max, sh_m[w]);
    }
    float l_sum = 0.0f;
    float w_scale[8];
    for (int w = 0; w < 8; ++w) {
        w_scale[w] = (sh_l[w] > 0.0f) ? expf(sh_m[w] - m_max) : 0.0f;
        l_sum += sh_l[w] * w_scale[w];
    }

    if (threadIdx.x == 0) {
        part_dst[head_dim] = m_max;
        part_dst[head_dim + 1] = l_sum;
    }

    for (int base = 0; base < head_dim; base += 64) {
        int c0 = base >> 5;
        sh_o[warp][lane] = (base + lane < head_dim) ? (acc[c0] * w_scale[warp]) : 0.0f;
        sh_o[warp][32 + lane] =
            (base + 32 + lane < head_dim) ? (acc[c0 + 1] * w_scale[warp]) : 0.0f;
        __syncthreads();
        if (threadIdx.x < 64 && base + (int)threadIdx.x < head_dim) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += sh_o[w][threadIdx.x];
#if defined(W4_KV_IS_Q4)
            s = fwht32_unit(s);
#endif
            part_dst[base + threadIdx.x] = s;
        }
        __syncthreads();
    }
}

extern "C" __global__ void w4_attend_split_decode(const float *q, const w4_kv_t *k_cache,
                                                  const w4_kv_t *v_cache, float *partials,
                                                  int heads, int kv_heads, int head_dim,
                                                  int pos, int num_splits) {
    w4_attend_split_decode_impl(q, k_cache, v_cache, partials, heads, kv_heads, head_dim, pos,
                                num_splits);
}

// Indexed sparse attention for decode; `w4_attend_combine_decode` finishes it, as in the dense case.
extern "C" __global__ void w4_qsa_attend_split(const float *q, const w4_kv_t *k_cache,
                                               const w4_kv_t *v_cache, float *partials, int heads,
                                               int kv_heads, int head_dim, int pos, int num_splits,
                                               const int *sel, const int *sel_counts,
                                               int sel_stride) {
    w4_attend_split_decode_impl(q, k_cache, v_cache, partials, heads, kv_heads, head_dim, pos,
                                num_splits, sel, sel_counts, sel_stride);
}

// Grid: (heads, max_splits, 1), Block: 256. Blocks past the live split count return at once, so
// the partials and their layout are those of w4_attend_split_decode.
extern "C" __global__ void w4_attend_split_decode_graph(const float *q, const w4_kv_t *k_cache,
                                                        const w4_kv_t *v_cache, float *partials,
                                                        int heads, int kv_heads, int head_dim,
                                                        const int *pos, int max_splits) {
    int num_splits = w4_decode_splits(*pos, max_splits);
    if (blockIdx.y >= num_splits) return;
    w4_attend_split_decode_impl(q, k_cache, v_cache, partials, heads, kv_heads, head_dim, *pos,
                                num_splits);
}

// Split-K combine with optional constant `zero_sink` (`has_zero_sink != 0` adds `exp(0 - m_max)`
// for Inkling-2's token-dependent sink trick!).
// Grid: (heads, count, 1), Block: 256
__device__ __forceinline__ void w4_attend_combine_decode_impl(const float *partials, float *out,
                                                              int head_dim, int num_splits,
                                                              int has_zero_sink) {
    __shared__ float sh_m[256];
    __shared__ float sh_l[256];
    __shared__ float sh_w[256];

    int h = blockIdx.x;
    int r = blockIdx.y;
    int tid = threadIdx.x;
    if (num_splits < 0) {
        int pos_r = (-num_splits - 1) + r;
        num_splits = w4_decode_splits(pos_r, 128);
        partials += (u64)r * gridDim.x * 128 * (head_dim + 2);
        out += (u64)r * gridDim.x * head_dim;
    }
    const float *h_part = partials + (u64)h * num_splits * (head_dim + 2);

    float m_s = -__int_as_float(0x7f800000);
    float l_s = 0.0f;
    if (tid < num_splits) {
        m_s = h_part[(u64)tid * (head_dim + 2) + head_dim];
        l_s = h_part[(u64)tid * (head_dim + 2) + head_dim + 1];
    }
    sh_m[tid] = m_s;
    sh_l[tid] = l_s;
    __syncthreads();

    if (tid == 0) {
        float m_max = has_zero_sink ? 0.0f : -__int_as_float(0x7f800000);
        for (int s = 0; s < num_splits; ++s) {
            if (sh_l[s] > 0.0f) m_max = fmaxf(m_max, sh_m[s]);
        }
        float l_tot = has_zero_sink ? expf(-m_max) : 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float ws = (sh_l[s] > 0.0f) ? expf(sh_m[s] - m_max) : 0.0f;
            sh_w[s] = ws;
            l_tot += sh_l[s] * ws;
        }
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            sh_w[s] *= inv_l;
        }
    }
    __syncthreads();

    float *out_h = out + (u64)h * head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float ws = sh_w[s];
            if (ws > 0.0f) acc += ws * h_part[(u64)s * (head_dim + 2) + d];
        }
        out_h[d] = acc;
    }
}

extern "C" __global__ void w4_attend_combine_decode(const float *partials, float *out,
                                                    int head_dim, int num_splits,
                                                    int has_zero_sink) {
    w4_attend_combine_decode_impl(partials, out, head_dim, num_splits, has_zero_sink);
}

// Grid: (heads, 1, 1), Block: 256
extern "C" __global__ void w4_attend_combine_decode_graph(const float *partials, float *out,
                                                          int head_dim, const int *pos,
                                                          int max_splits) {
    w4_attend_combine_decode_impl(partials, out, head_dim, w4_decode_splits(*pos, max_splits), 0);
}

// ============================================================================
// Architecture 2: Inkling-2 Loop Kernels
// ============================================================================

// Normalizes `src` `[count, width]` into row `depth_slot` of `depth_stack`
// `[max_depth, count, width]` with parameterless RMSNorm (`1e-6f`).
// Grid: (count, 1, 1), Block: 256
extern "C" __global__ void w4_inkling_norm_into_stack(const float *src, float *stack_dst,
                                                      int width, float eps) {
    int t = blockIdx.x;
    src += (u64)t * width;
    stack_dst += (u64)t * width;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float v = src[i];
        sq += v * v;
    }
    float inv = rsqrtf(sum_block(sq) / (float)width + eps);
    for (int i = threadIdx.x; i < width; i += 256) {
        stack_dst[i] = src[i] * inv;
    }
}

// Depth-attention `mix` (`inkling2.cpp:193-208`):
// `bank_norm` holds `n_bank` normalized block tensors in forward push order `[b_0, ..., b_{n_bank-1}]`,
// each of shape `[capacity * width]` (stride `bank_stride`), and `cur_norm` holds `rms_norm(cur, 1e-6)`
// `[count, width]`.
// Depth order in `inkling2.cpp::mix_stack`: `[b_{n_bank-1}, ..., b_0, cur_norm]`.
// Writes `n_queries` mixed outputs into `out_all` at stride `out_query_stride` (`[n_queries, count, width]`).
// Grid: (count, n_queries, 1), Block: 256 (`n_bank + 1 <= 16`)
extern "C" __global__ void w4_inkling_mix(
    const float *bank_norm, int n_bank, int bank_stride, const float *cur_norm,
    const float *query, float *out_all, int out_query_stride, int width) {
    __shared__ float sh_alpha[16];
    int t = blockIdx.x;
    int q = blockIdx.y;
    const float *q_vec = query + (u64)q * width;
    int depth = n_bank + 1;
    float inv_sqrt_w = rsqrtf((float)width);

    float scores[16];
    for (int r = 0; r < depth; ++r) {
        const float *s_row = (r < n_bank)
            ? (bank_norm + (u64)(n_bank - 1 - r) * bank_stride + (u64)t * width)
            : (cur_norm + (u64)t * width);
        float part = 0.0f;
        for (int i = threadIdx.x; i < width; i += 256) {
            part += s_row[i] * q_vec[i];
        }
        scores[r] = sum_block(part) * inv_sqrt_w;
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float max_s = scores[0];
        for (int r = 1; r < depth; ++r) max_s = fmaxf(max_s, scores[r]);
        float sum_e = 0.0f;
        for (int r = 0; r < depth; ++r) {
            float e = expf(scores[r] - max_s);
            sh_alpha[r] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / sum_e;
        for (int r = 0; r < depth; ++r) sh_alpha[r] *= inv_e;
    }
    __syncthreads();

    float *dst = out_all + (u64)q * out_query_stride + (u64)t * width;
    for (int i = threadIdx.x; i < width; i += 256) {
        float acc = 0.0f;
        for (int r = 0; r < depth; ++r) {
            const float *s_row = (r < n_bank)
                ? (bank_norm + (u64)(n_bank - 1 - r) * bank_stride + (u64)t * width)
                : (cur_norm + (u64)t * width);
            acc += sh_alpha[r] * s_row[i];
        }
        dst[i] = acc;
    }
}

// Prepares `[rms_norm(cur, 1e-6); rms_norm(msg, 1e-6)]` `[count, 2 * width]` for `ctrl_down`.
// Grid: (count, 2, 1), Block: 256
extern "C" __global__ void w4_inkling_ctrl_prep(const float *cur, const float *msg,
                                                float *gate_in, int width) {
    int t = blockIdx.x;
    int which = blockIdx.y;
    const float *src = (which == 0 ? cur : msg) + (u64)t * width;
    float *dst = gate_in + (u64)t * (2 * width) + (u64)which * width;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float v = src[i];
        sq += v * v;
    }
    float inv = rsqrtf(sum_block(sq) / (float)width + 1e-6f);
    for (int i = threadIdx.x; i < width; i += 256) {
        dst[i] = src[i] * inv;
    }
}

// Applies `(cur - tanh(forget) * cur) + tanh(gain) * msg` in place on `cur`.
extern "C" __global__ void w4_inkling_ctrl_apply(float *cur, const float *msg, const float *gain,
                                                 const float *forget, int total) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) {
        float c = cur[i];
        float g = tanhf(gain[i]);
        float f = tanhf(forget[i]);
        cur[i] = (c - f * c) + g * msg[i];
    }
}

// Causal ShortConv (`inkling2.cpp:212-261`) with optional head-wise dynamic taps.
// Grid: (ceil(channels / 256), 1, 1), Block: 256
extern "C" __global__ void w4_inkling_shortconv(
    const float *cur, const float *weight, const float *dyn_taps, int has_dyn, int n_heads,
    float *conv_hist, int ch_offset, float *out, int channels, int n_conv, int count) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= channels) return;

    int hist_len = n_conv - 1;
    float *h = conv_hist + (u64)(ch_offset + c) * hist_len;
    const float *w = weight + (u64)c * n_conv;
    float scale = rsqrtf((float)((has_dyn ? 2 : 1) * n_conv + 1));
    int kh = has_dyn ? (c / (channels / n_heads)) : 0;

    for (int t = 0; t < count; ++t) {
        float x_cur = cur[(u64)t * channels + c];
        float acc = 0.0f;
        for (int k = 0; k < hist_len; ++k) {
            float val = (t + k < hist_len)
                ? h[t + k]
                : cur[(u64)(t + k - hist_len) * channels + c];
            acc += val * w[k];
        }
        acc += x_cur * w[hist_len];

        if (has_dyn) {
            const float *taps = dyn_taps + (u64)t * (n_heads * n_conv) + kh * n_conv;
            for (int lag = 0; lag < n_conv; ++lag) {
                float val = (lag == 0)
                    ? x_cur
                    : ((t >= lag) ? cur[(u64)(t - lag) * channels + c] : h[hist_len - (lag - t)]);
                acc += val * taps[lag];
            }
        }
        out[(u64)t * channels + c] = (x_cur + acc) * scale;
    }

    // Commit last `hist_len` inputs into `h` (using registers first so reads don't alias writes)
    float next_h[64];
    for (int k = 0; k < hist_len; ++k) {
        next_h[k] = (count + k < hist_len)
            ? h[count + k]
            : cur[(u64)(count + k - hist_len) * channels + c];
    }
    for (int k = 0; k < hist_len; ++k) {
        h[k] = next_h[k];
    }
}

// Q/K/V/R head preparation for Inkling-2:
// - `item in 0..heads`: `Q` clip(`q_clip`, `qk_clip`) * `tau`, `R` clip(`rel_clip`, `rel_clip_val`) * `tau`
// - `item in heads..heads + kv_heads`: `K` clip(None, `qk_clip`) -> `k_cache`, `V` unit_rms_norm(`eps`) -> `v_cache`
// Grid: (heads + kv_heads, count, 1), Block: 256 (`head_dim <= 256`, `n_rel <= 256`)
extern "C" __global__ void w4_inkling_qkrv_prep(
    float *q, const float *k_in, const float *v_in, float *r, const float *q_clip_w,
    const float *rel_clip_w, w4_kv_t *k_cache, w4_kv_t *v_cache, int start_pos, int heads,
    int kv_heads, int head_dim, int n_rel, int is_swa, int log_floor, float log_alpha,
    float qk_clip, float rel_clip, float eps) {
    int item = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int pos = start_pos + t;

    float tau = 1.0f;
    if (!is_swa) {
        float ratio = fmaxf(1.0f, (float)(pos + 1) / (float)log_floor);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    if (item < heads) {
        // 1. Q head clip + tau
        float *qh = q + ((u64)t * heads + item) * head_dim;
        const float *qc = q_clip_w + (u64)item * head_dim;
        float qv = (tid < head_dim) ? (qh[tid] * qc[tid]) : 0.0f;
        float q_l2 = sqrtf(sum_block(qv * qv));
        float q_fac = (qk_clip / fmaxf(q_l2, qk_clip)) * tau;
        if (tid < head_dim) qh[tid] = qv * q_fac;
        __syncthreads();

        // 2. R head clip + tau
        float *rh = r + ((u64)t * heads + item) * n_rel;
        const float *rc = rel_clip_w + (u64)item * n_rel;
        float rv = (tid < n_rel) ? (rh[tid] * rc[tid]) : 0.0f;
        float r_l2 = sqrtf(sum_block(rv * rv));
        float r_fac = (rel_clip / fmaxf(r_l2, rel_clip)) * tau;
        if (tid < n_rel) rh[tid] = rv * r_fac;
    } else {
        int kh = item - heads;
        int kv_w = kv_heads * head_dim;
        const float *kin = k_in + (u64)t * kv_w + kh * head_dim;
        const float *vin = v_in + (u64)t * kv_w + kh * head_dim;
        u64 kv_off = (u64)pos * kv_w + kh * head_dim;

        float kv = (tid < head_dim) ? kin[tid] : 0.0f;
        float k_l2 = sqrtf(sum_block(kv * kv));
        float k_fac = qk_clip / fmaxf(k_l2, qk_clip);
        float k_out = kv * k_fac;
        __syncthreads();

        float vv = (tid < head_dim) ? vin[tid] : 0.0f;
        float v_inv = rsqrtf(sum_block(vv * vv) / (float)head_dim + eps);
        float v_out = vv * v_inv;
#if defined(W4_KV_BLOCK_QUANT)
        int lane = tid & 31;
        int warp = tid >> 5;
        int n_blks = head_dim >> 5;
        if (warp < n_blks) {
            u64 dst_blk = (kv_off >> 5) + warp;
#if defined(W4_KV_IS_Q8)
            kv_store_q8_warp(k_cache, dst_blk, k_out, lane);
            kv_store_q8_warp(v_cache, dst_blk, v_out, lane);
#else
            kv_store_q4_warp(k_cache, dst_blk, k_out, lane);
            kv_store_q4_warp(v_cache, dst_blk, v_out, lane);
#endif
        }
#else
        if (tid < head_dim) {
            kv_store(k_cache, kv_off + tid, k_out);
            kv_store(v_cache, kv_off + tid, v_out);
        }
#endif
    }
}

// Batched Inkling-2 relative-position + token-sink NoPE GQA attention (`inkling2.cpp:367-389`).
// Grid: (heads, count, 1), Block: 256 (`head_dim <= 256`, `n_rel <= 64`)
extern "C" __global__ void w4_inkling_attend_batch(
    const float *q, const float *r, const float *sinks, const float *rel_bias,
    const w4_kv_t *k_cache, const w4_kv_t *v_cache, float *out, int heads, int kv_heads,
    int head_dim, int n_rel, int extent, int start_pos, int is_swa, int swa_window) {
    __shared__ float sh_q[256];
    __shared__ float sh_r[64];
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][64];

    int h = blockIdx.x;
    int t = blockIdx.y;
    int pos = start_pos + t;
    int kv_head = h / (heads / kv_heads);
    int kv_w = kv_heads * head_dim;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    float scale = rsqrtf((float)head_dim);

    const float *qh = q + ((u64)t * heads + h) * head_dim;
    const float *rh = r + ((u64)t * heads + h) * n_rel;
    float sink_h = sinks[(u64)t * heads + h];

#if defined(W4_KV_IS_Q4)
    int n_blks = head_dim >> 5;
    for (int b = warp; b < n_blks; b += 8) {
        int d = (b << 5) + lane;
        sh_q[d] = fwht32_unit(qh[d] * scale);
    }
#else
    for (int d = threadIdx.x; d < head_dim; d += 256) sh_q[d] = qh[d] * scale;
#endif
    if (threadIdx.x < n_rel) sh_r[threadIdx.x] = rh[threadIdx.x];
    __syncthreads();

    int end = pos + 1;
    int start = is_swa ? max(0, end - swa_window) : 0;

    float acc[8] = {};
    int chunks32 = (head_dim + 31) >> 5;
    float m_i = -__int_as_float(0x7f800000);
    float l_i = 0.0f;

    for (int tk = start + warp; tk < end; tk += 8) {
        u64 kv_base = (u64)tk * kv_w + kv_head * head_dim;
        float dot = 0.0f;
        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) dot += sh_q[d] * kv_load(k_cache, kv_base + d);
        }
        dot = warp_sum(dot);

        int dist = pos - tk;
        float rel_b = 0.0f;
        if (dist < extent) {
            const float *rb = rel_bias + (u64)dist * n_rel;
            float rpart = (lane < n_rel) ? (rb[lane] * sh_r[lane]) : 0.0f;
            rel_b = warp_sum(rpart);
        }
        float sc = dot + rel_b - sink_h;

        float m_new = fmaxf(m_i, sc);
        float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
        float p = expf(sc - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) acc[c] = acc[c] * alpha + p * kv_load(v_cache, kv_base + d);
        }
    }

    if (lane == 0) {
        sh_m[warp] = m_i;
        sh_l[warp] = l_i;
    }
    __syncthreads();

    // Zero sink in softmax denominator (`exp(0.0 - m_max)`)
    float m_max = 0.0f;
    for (int w = 0; w < 8; ++w) {
        if (sh_l[w] > 0.0f) m_max = fmaxf(m_max, sh_m[w]);
    }
    float l_sum = expf(-m_max);
    float w_scale[8];
    for (int w = 0; w < 8; ++w) {
        w_scale[w] = (sh_l[w] > 0.0f) ? expf(sh_m[w] - m_max) : 0.0f;
        l_sum += sh_l[w] * w_scale[w];
    }
    float inv_l = 1.0f / l_sum;

    float *out_h = out + ((u64)t * heads + h) * head_dim;
    for (int base = 0; base < head_dim; base += 64) {
        int c0 = base >> 5;
        sh_o[warp][lane] = (base + lane < head_dim) ? (acc[c0] * w_scale[warp]) : 0.0f;
        sh_o[warp][32 + lane] =
            (base + 32 + lane < head_dim) ? (acc[c0 + 1] * w_scale[warp]) : 0.0f;
        __syncthreads();
        if (threadIdx.x < 64 && base + (int)threadIdx.x < head_dim) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += sh_o[w][threadIdx.x];
            s *= inv_l;
#if defined(W4_KV_IS_Q4)
            s = fwht32_unit(s);
#endif
            out_h[base + threadIdx.x] = s;
        }
        __syncthreads();
    }
}

// Split-K single-token decode for Inkling-2 (`count == 1`), paired with `w4_attend_combine_decode(..., has_zero_sink=1)`.
// Grid: (heads, num_splits, 1), Block: 256
extern "C" __global__ void w4_inkling_attend_split_decode(
    const float *q, const float *r, const float *sinks, const float *rel_bias,
    const w4_kv_t *k_cache, const w4_kv_t *v_cache, float *partials, int heads, int kv_heads,
    int head_dim, int n_rel, int extent, int pos, int is_swa, int swa_window, int num_splits) {
    __shared__ float sh_q[256];
    __shared__ float sh_r[64];
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][64];

    int h = blockIdx.x;
    int split = blockIdx.y;
    int kv_head = h / (heads / kv_heads);
    int kv_w = kv_heads * head_dim;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    float scale = rsqrtf((float)head_dim);

    int end_all = pos + 1;
    int start_all = is_swa ? max(0, end_all - swa_window) : 0;
    int total_len = end_all - start_all;
    int chunk = (total_len + num_splits - 1) / num_splits;
    int s_start = start_all + split * chunk;
    int s_end = min(end_all, s_start + chunk);

    float *part_dst = partials + ((u64)h * num_splits + split) * (head_dim + 2);
    if (s_start >= s_end) {
        if (threadIdx.x == 0) {
            part_dst[head_dim] = -__int_as_float(0x7f800000);
            part_dst[head_dim + 1] = 0.0f;
        }
        return;
    }

    const float *qh = q + (u64)h * head_dim;
    const float *rh = r + (u64)h * n_rel;
    float sink_h = sinks[h];
#if defined(W4_KV_IS_Q4)
    int n_blks = head_dim >> 5;
    for (int b = warp; b < n_blks; b += 8) {
        int d = (b << 5) + lane;
        sh_q[d] = fwht32_unit(qh[d] * scale);
    }
#else
    for (int d = threadIdx.x; d < head_dim; d += 256) sh_q[d] = qh[d] * scale;
#endif
    if (threadIdx.x < n_rel) sh_r[threadIdx.x] = rh[threadIdx.x];
    __syncthreads();

    float acc[8] = {};
    int chunks32 = (head_dim + 31) >> 5;
    float m_i = -__int_as_float(0x7f800000);
    float l_i = 0.0f;

    for (int tk = s_start + warp; tk < s_end; tk += 8) {
        u64 kv_base = (u64)tk * kv_w + kv_head * head_dim;
        float dot = 0.0f;
        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) dot += sh_q[d] * kv_load(k_cache, kv_base + d);
        }
        dot = warp_sum(dot);

        int dist = pos - tk;
        float rel_b = 0.0f;
        if (dist < extent) {
            const float *rb = rel_bias + (u64)dist * n_rel;
            float rpart = (lane < n_rel) ? (rb[lane] * sh_r[lane]) : 0.0f;
            rel_b = warp_sum(rpart);
        }
        float sc = dot + rel_b - sink_h;

        float m_new = fmaxf(m_i, sc);
        float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
        float p = expf(sc - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) acc[c] = acc[c] * alpha + p * kv_load(v_cache, kv_base + d);
        }
    }

    if (lane == 0) {
        sh_m[warp] = m_i;
        sh_l[warp] = l_i;
    }
    __syncthreads();

    float m_max = -__int_as_float(0x7f800000);
    for (int w = 0; w < 8; ++w) {
        if (sh_l[w] > 0.0f) m_max = fmaxf(m_max, sh_m[w]);
    }
    float l_sum = 0.0f;
    float w_scale[8];
    for (int w = 0; w < 8; ++w) {
        w_scale[w] = (sh_l[w] > 0.0f) ? expf(sh_m[w] - m_max) : 0.0f;
        l_sum += sh_l[w] * w_scale[w];
    }

    if (threadIdx.x == 0) {
        part_dst[head_dim] = m_max;
        part_dst[head_dim + 1] = l_sum;
    }

    for (int base = 0; base < head_dim; base += 64) {
        int c0 = base >> 5;
        sh_o[warp][lane] = (base + lane < head_dim) ? (acc[c0] * w_scale[warp]) : 0.0f;
        sh_o[warp][32 + lane] =
            (base + 32 + lane < head_dim) ? (acc[c0 + 1] * w_scale[warp]) : 0.0f;
        __syncthreads();
        if (threadIdx.x < 64 && base + (int)threadIdx.x < head_dim) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += sh_o[w][threadIdx.x];
#if defined(W4_KV_IS_Q4)
            s = fwht32_unit(s);
#endif
            part_dst[base + threadIdx.x] = s;
        }
        __syncthreads();
    }
}

// Situ activation on fused `[k_used, 2 * n_ff_exp]` (`llama-graph.cpp:2688-2699`):
// `situ(gate, up) = beta * tanhf(gate / beta) * sigmoid(gate) * (lb > 0 ? lb * tanhf(up / lb) : up)`.
// Grid: (ceil(n_ff_exp / 256), k_used, 1), Block: 256
extern "C" __global__ void w4_situ_fused_gate_up(const float *gate_up, float *acts, int n_ff_exp,
                                                 int k_used, float beta, float lb) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int slot = blockIdx.y;
    if (i < n_ff_exp && slot < k_used) {
        const float *src = gate_up + (u64)slot * (2 * n_ff_exp);
        float g = src[i];
        float u = src[n_ff_exp + i];
        float g_act = beta * tanhf(g / beta) / (1.0f + expf(-g));
        float u_act = (lb > 0.0f) ? (lb * tanhf(u / lb)) : u;
        acts[(u64)slot * n_ff_exp + i] = g_act * u_act;
    }
}

// ============================================================================
// Architecture 3: Qwen4-Exp Hyper-Connections + PLE + GQA-DeltaNet + QSA Kernels
// ============================================================================

// Replicates `emb` `[count, width]` across `hc` streams into `res_hc` `[count, hc * width]`.
// Grid: (ceil(width / 256), hc, count), Block: 256
extern "C" __global__ void w4_hc_init_repeat(const float *emb, float *res_hc, int width, int hc) {
    int d = blockIdx.x * 256 + threadIdx.x;
    int c = blockIdx.y;
    int t = blockIdx.z;
    if (d < width) {
        res_hc[((u64)t * hc + c) * width + d] = emb[(u64)t * width + d];
    }
}

// Grouped RMSNorm over `[count, hc, width]` with `gamma` `[hc * width]`.
// Grid: (hc, count, 1), Block: 256
extern "C" __global__ void w4_hc_grouped_rms_norm(const float *src, const float *gamma, float *dst,
                                                  int width, int hc, float eps) {
    int c = blockIdx.x;
    int t = blockIdx.y;
    u64 off = ((u64)t * hc + c) * width;
    const float *s = src + off;
    const float *g = gamma + (u64)c * width;
    float *d = dst + off;
    if ((width & 1023) == 0 && width <= 4096) {
        // One pass: up to four float4 per thread stay in registers, and the
        // block sum is two warp shuffles instead of an 8-step shared tree.
        __shared__ float warp_sums[8];
        int n4 = width >> 10;
        float4 v[4];
        float sq = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            if (k < n4) {
                v[k] = *(const float4 *)(s + (k * 256 + threadIdx.x) * 4);
                sq += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
            }
        }
        sq = warp_sum(sq);
        if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = sq;
        __syncthreads();
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; w++) total += warp_sums[w];
        float inv = rsqrtf(total / (float)width + eps);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            if (k < n4) {
                int i = (k * 256 + threadIdx.x) * 4;
                float4 gv = *(const float4 *)(g + i);
                *(float4 *)(d + i) = make_float4(v[k].x * inv * gv.x, v[k].y * inv * gv.y,
                                                 v[k].z * inv * gv.z, v[k].w * inv * gv.w);
            }
        }
        return;
    }
    float sq = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float v = s[i];
        sq += v * v;
    }
    float inv = rsqrtf(sum_block(sq) / (float)width + eps);
    for (int i = threadIdx.x; i < width; i += 256) {
        d[i] = s[i] * inv * g[i];
    }
}

// Splits merged `lo_inject` `[count, hc_lr + hc]` into `lo = silu(lo_raw / hc)` `[count, hc_lr]`
// and `inject = inj_raw / hc` `[count, hc]`.
// Grid: (ceil((hc_lr + hc) / 256), count, 1), Block: 256
extern "C" __global__ void w4_hc_split_lo_inject(const float *lo_inject, float *lo, float *inject,
                                                 int hc_lr, int hc) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    int stride = hc_lr + hc;
    if (col >= stride) return;
    float inv_hc = 1.0f / (float)hc;
    float v = lo_inject[(u64)t * stride + col] * inv_hc;
    if (col < hc_lr) {
        lo[(u64)t * hc_lr + col] = v / (1.0f + expf(-v));
    } else {
        inject[(u64)t * hc + (col - hc_lr)] = v;
    }
}

extern "C" __global__ void w4_hc_scale_silu(float *lo, int total, float scale) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) {
        float v = lo[i] * scale;
        lo[i] = v / (1.0f + expf(-v));
    }
}

extern "C" __global__ void w4_hc_scale_only(float *x, int total, float scale) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) x[i] *= scale;
}

// Collapses `xn` `[count, hc, width]` and `gate` `[count, hc, width]` into `mixed` `[count, width]`:
// `mixed[t, d] = (1 / hc) * sum_c xn[t, c, d] * sigmoid(gate[t, c, d])`.
// Grid: (ceil(width / 256), count, 1), Block: 256
extern "C" __global__ void w4_hc_pre_mix(const float *xn, const float *gate, float *mixed,
                                         int width, int hc) {
    int d = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (d >= width) return;
    u64 base = (u64)t * hc * width + d;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        float xv = xn[base + (u64)c * width];
        float gv = gate[base + (u64)c * width];
        acc += xv / (1.0f + expf(-gv));
    }
    mixed[(u64)t * width + d] = acc / (float)hc;
}

// Scatters `block_out` `[count, width]` into `res_hc` `[count, hc, width]`:
// `res_hc[t, c, d] += block_out[t, d] * (2 * sigmoid(inject[t, c]))`.
// Grid: (ceil(width / 256), hc, count), Block: 256
extern "C" __global__ void w4_hc_post_combine(float *res_hc, const float *block_out,
                                              const float *inject, int width, int hc) {
    int d = blockIdx.x * 256 + threadIdx.x;
    int c = blockIdx.y;
    int t = blockIdx.z;
    if (d >= width) return;
    float w_c = 2.0f / (1.0f + expf(-inject[(u64)t * hc + c]));
    res_hc[((u64)t * hc + c) * width + d] += block_out[(u64)t * width + d] * w_c;
}

// Qwen4 PLE signed-sqrt sigmoid gate (`qwen4exp.cpp:1199-1214`):
// Grid: (hc, count, 1), Block: 256
extern "C" __global__ void w4_ple_gate_value(const float *key_n, const float *query_n,
                                             const float *value, float *gated, int width, int hc) {
    int c = blockIdx.x;
    int t = blockIdx.y;
    u64 off = ((u64)t * hc + c) * width;
    const float *kn = key_n + off;
    const float *qn = query_n + off;
    const float *vt = value + (u64)t * width;
    float *gd = gated + off;

    float part = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        part += kn[i] * qn[i];
    }
    float s = sum_block(part) * rsqrtf((float)width);
    float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    float gate = 1.0f / (1.0f + expf(-(sgn * mag)));

    for (int i = threadIdx.x; i < width; i += 256) {
        gd[i] = vt[i] * gate;
    }
}

// Qwen4 PLE causal dilated depthwise Conv1d (`kern = 4, dil = ngram_size = 3, hist_cols = 9`)
// + SiLU + `res_hc += gated + conv_out` (`qwen4exp.cpp:1226-1255`).
// When `snap_stride > 0`, writes post-row `t` (`t + 1 < count`) history to `snap_hist + t * snap_stride`.
// Grid: (ceil(hc_dim / 256), 1, 1), Block: 256
extern "C" __global__ void w4_ple_dilated_conv_add(
    float *res_hc, const float *gated, const float *norm_conv, const float *conv_w,
    float *conv_hist, int hc_dim, int kern, int dil, int count,
    float *snap_hist, u64 snap_stride) {
    int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= hc_dim) return;

    int hist_cols = (kern - 1) * dil;
    float *h = conv_hist + (u64)ch * hist_cols;
    const float *w = conv_w + (u64)ch * kern;

    for (int t = 0; t < count; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < kern; ++k) {
            int lag = (kern - 1 - k) * dil;
            float xv = (t >= lag)
                ? norm_conv[(u64)(t - lag) * hc_dim + ch]
                : h[hist_cols - (lag - t)];
            acc += xv * w[k];
        }
        float conv_silu = acc / (1.0f + expf(-acc));
        u64 idx = (u64)t * hc_dim + ch;
        res_hc[idx] += gated[idx] + conv_silu;
        if (snap_stride > 0 && t + 1 < count) {
            float *sp = snap_hist + (u64)t * snap_stride + (u64)ch * hist_cols;
            int step = t + 1;
            for (int k = 0; k < hist_cols; ++k) {
                sp[k] = (step + k < hist_cols)
                    ? h[step + k]
                    : norm_conv[(u64)(step + k - hist_cols) * hc_dim + ch];
            }
        }
    }

    float next_h[64];
    for (int k = 0; k < hist_cols; ++k) {
        next_h[k] = (count + k < hist_cols)
            ? h[count + k]
            : norm_conv[(u64)(count + k - hist_cols) * hc_dim + ch];
    }
    for (int k = 0; k < hist_cols; ++k) {
        h[k] = next_h[k];
    }
}

// Unpacks merged `qkvz` `[count, conv_ch + inner]` into `qkv` and `z`.
extern "C" __global__ void w4_gdn_unpack_qkvz(const float *qkvz, float *qkv, float *z,
                                              int conv_ch, int inner, int count) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    int stride = conv_ch + inner;
    if (col >= stride || t >= count) return;
    float v = qkvz[(u64)t * stride + col];
    if (col < conv_ch) {
        qkv[(u64)t * conv_ch + col] = v;
    } else {
        z[(u64)t * inner + (col - conv_ch)] = v;
    }
}

// Computes GDN `decay = exp(softplus(alpha + dt_bias) * ssm_a)` and `beta = sigmoid(beta_raw)`
// from either merged `ba` `[count, 2 * v_heads]` (`is_merged != 0`) or split `beta_in` / `alpha_in`.
// Grid: (count, 1, 1), Block: 64 (`v_heads <= 64`)
extern "C" __global__ void w4_gdn_gates(
    const float *ba_or_beta, const float *alpha_split, int is_merged,
    const float *dt_bias, const float *ssm_a, float *decay_out, float *beta_out, int v_heads) {
    int h = threadIdx.x;
    int t = blockIdx.x;
    if (h >= v_heads) return;
    float b_raw = is_merged ? ba_or_beta[(u64)t * (2 * v_heads) + h]
                            : ba_or_beta[(u64)t * v_heads + h];
    float a_raw = is_merged ? ba_or_beta[(u64)t * (2 * v_heads) + v_heads + h]
                            : alpha_split[(u64)t * v_heads + h];
    float x = a_raw + dt_bias[h];
    float sp = (x > 20.0f) ? x : log1pf(expf(x));
    decay_out[(u64)t * v_heads + h] = expf(sp * ssm_a[h]);
    beta_out[(u64)t * v_heads + h] = 1.0f / (1.0f + expf(-b_raw));
}

// Generalized GDN causal Conv1d + SiLU + per-head L2 norm on Q and K (`2 * k_heads` heads of `state_dim`).
// Grid: (2 * k_heads + v_heads, 1, 1), Block: 256 (`state_dim <= 256`)
extern "C" __global__ void w4_gdn_conv_l2(
    float *qkv, float *conv_hist, const float *conv_w, int k_heads, int v_heads,
    int state_dim, int kern, int count, float eps,
    float *snap_hist, u64 snap_stride) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    int conv_ch = (2 * k_heads + v_heads) * state_dim;
    int ch = b * state_dim + d;
    int hist_len = kern - 1;
    float *hp = (d < state_dim) ? (conv_hist + (u64)ch * hist_len) : nullptr;
    const float *wp = (d < state_dim) ? (conv_w + (u64)ch * kern) : nullptr;

    for (int t = 0; t < count; ++t) {
        float val = 0.0f;
        if (d < state_dim) {
            u64 idx = (u64)t * conv_ch + ch;
            float xin = qkv[idx];
            float sum = 0.0f;
            for (int k = 0; k < hist_len; ++k) sum += hp[k] * wp[k];
            sum += xin * wp[hist_len];
            for (int k = 0; k + 1 < hist_len; ++k) hp[k] = hp[k + 1];
            hp[hist_len - 1] = xin;
            if (snap_stride > 0 && t + 1 < count) {
                float *sp = snap_hist + (u64)t * snap_stride + (u64)ch * hist_len;
                for (int k = 0; k < hist_len; ++k) sp[k] = hp[k];
            }
            val = sum / (1.0f + expf(-sum));
        }
        if (b < 2 * k_heads) {
            float sq = sum_block(val * val);
            val *= rsqrtf(sq + eps);
            __syncthreads();
        }
        if (d < state_dim) {
            qkv[(u64)t * conv_ch + ch] = val;
        }
    }
}

// Fast parallel GQA-DeltaNet recurrent update (`kh = h % k_heads`) supporting both single-step
// and multi-token batches!
// Grid: (v_heads, ceil(state_dim / 16), 1), Block: 128 (`tx = tid & 15` = 16 V-cols, `ty = tid >> 4` = 8 K-row groups)
extern "C" __global__ void __launch_bounds__(128) w4_gdn_update(
    const float *qkv, const float *decay, const float *beta, float *state, float *output,
    int k_heads, int v_heads, int state_dim, int count,
    float *snap_state, u64 snap_stride) {
    __shared__ float sq[256];
    __shared__ float sk[256];
    __shared__ float s_red[8][16];

    int h = blockIdx.x;
    int bp = blockIdx.y;
    int tid = threadIdx.x;
    int tx = tid & 15;
    int ty = tid >> 4;
    int j = bp * 16 + tx;
    int kh = h % k_heads;
    int d_qk = k_heads * state_dim;
    int inner = v_heads * state_dim;
    int conv_ch = 2 * d_qk + inner;
    float inv_sqrt_s = rsqrtf((float)state_dim);

    // `state` layout per V-head `h`: `[j_col (state_dim), i_row (state_dim)]` (row-major `j * state_dim + i`)
    float *st_row = (j < state_dim)
        ? (state + ((u64)h * state_dim + j) * state_dim)
        : nullptr;

    for (int t = 0; t < count; ++t) {
        const float *qkv_t = qkv + (u64)t * conv_ch;
        for (int i = tid; i < state_dim; i += 128) {
            sq[i] = qkv_t[kh * state_dim + i];
            sk[i] = qkv_t[d_qk + kh * state_dim + i];
        }
        float d_val = decay[(u64)t * v_heads + h];
        float b_val = beta[(u64)t * v_heads + h];
        float vj = (j < state_dim) ? qkv_t[2 * d_qk + h * state_dim + j] : 0.0f;
        __syncthreads();

        float pred_part = 0.0f;
        if (j < state_dim) {
            for (int i = ty; i < state_dim; i += 8) {
                float sv = st_row[i] * d_val;
                st_row[i] = sv;
                pred_part += sv * sk[i];
            }
        }
        s_red[ty][tx] = pred_part;
        __syncthreads();

        float predicted = s_red[0][tx] + s_red[1][tx] + s_red[2][tx] + s_red[3][tx]
                        + s_red[4][tx] + s_red[5][tx] + s_red[6][tx] + s_red[7][tx];
        float delta = (vj - predicted) * b_val;

        float mix_part = 0.0f;
        if (j < state_dim) {
            float *snap_row = (snap_stride > 0 && t + 1 < count)
                ? (snap_state + (u64)t * snap_stride + ((u64)h * state_dim + j) * state_dim)
                : nullptr;
            for (int i = ty; i < state_dim; i += 8) {
                float sv = st_row[i] + delta * sk[i];
                st_row[i] = sv;
                if (snap_row) snap_row[i] = sv;
                mix_part += sv * sq[i];
            }
        }
        s_red[ty][tx] = mix_part;
        __syncthreads();

        if (ty == 0 && j < state_dim) {
            float mixed = s_red[0][tx] + s_red[1][tx] + s_red[2][tx] + s_red[3][tx]
                        + s_red[4][tx] + s_red[5][tx] + s_red[6][tx] + s_red[7][tx];
            output[(u64)t * inner + h * state_dim + j] = mixed * inv_sqrt_s;
        }
        __syncthreads();
    }
}

// `w4_gdn_update` for state_dim % 32 == 0 and <= 128: each warp owns four V
// columns j, each lane the rows i = lane + 32m, so the state is read once into
// registers with coalesced loads, updated, and written once; reductions over i
// are warp shuffles. Same grid (v_heads, ceil(state_dim / 16)), block 128.
extern "C" __global__ void __launch_bounds__(128) w4_gdn_update_regs(
    const float *qkv, const float *decay, const float *beta, float *state, float *output,
    int k_heads, int v_heads, int state_dim, int count,
    float *snap_state, u64 snap_stride) {
    __shared__ float sq[128];
    __shared__ float sk[128];
    int h = blockIdx.x;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int kh = h % k_heads;
    int d_qk = k_heads * state_dim;
    int inner = v_heads * state_dim;
    int conv_ch = 2 * d_qk + inner;
    int m_rows = state_dim >> 5;
    float inv_sqrt_s = rsqrtf((float)state_dim);
    float st[4][4];
    int j0 = blockIdx.y * 16 + warp * 4;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        int j = j0 + c;
#pragma unroll
        for (int m = 0; m < 4; m++)
            st[c][m] = (j < state_dim && m < m_rows)
                ? state[((u64)h * state_dim + j) * state_dim + lane + 32 * m] : 0.0f;
    }
    for (int t = 0; t < count; ++t) {
        const float *qkv_t = qkv + (u64)t * conv_ch;
        for (int i = threadIdx.x; i < state_dim; i += 128) {
            sq[i] = qkv_t[kh * state_dim + i];
            sk[i] = qkv_t[d_qk + kh * state_dim + i];
        }
        float d_val = decay[(u64)t * v_heads + h];
        float b_val = beta[(u64)t * v_heads + h];
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int j = j0 + c;
            float pred = 0.0f;
#pragma unroll
            for (int m = 0; m < 4; m++) {
                if (m < m_rows) {
                    st[c][m] *= d_val;
                    pred += st[c][m] * sk[lane + 32 * m];
                }
            }
            pred = warp_sum(pred);
            float vj = j < state_dim ? qkv_t[2 * d_qk + h * state_dim + j] : 0.0f;
            float delta = (vj - pred) * b_val;
            float mix = 0.0f;
#pragma unroll
            for (int m = 0; m < 4; m++) {
                if (m < m_rows) {
                    st[c][m] += delta * sk[lane + 32 * m];
                    mix += st[c][m] * sq[lane + 32 * m];
                }
            }
            mix = warp_sum(mix);
            if (lane == 0 && j < state_dim) output[(u64)t * inner + h * state_dim + j] = mix * inv_sqrt_s;
        }
        if (snap_stride > 0 && snap_stride != ~0ULL && t + 1 < count) {
            float *snap_t = snap_state + (u64)t * snap_stride;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                int j = j0 + c;
#pragma unroll
                for (int m = 0; m < 4; m++)
                    if (j < state_dim && m < m_rows)
                        snap_t[((u64)h * state_dim + j) * state_dim + lane + 32 * m] = st[c][m];
            }
        }
        __syncthreads();
    }
    if (snap_stride != ~0ULL) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            int j = j0 + c;
#pragma unroll
            for (int m = 0; m < 4; m++)
                if (j < state_dim && m < m_rows)
                    state[((u64)h * state_dim + j) * state_dim + lane + 32 * m] = st[c][m];
        }
    }
}

// Commits `evaluated` verified GDN rows (`0..evaluated`) from the read-only verify
// stash (`ro_qkv`, `ro_decay`, `ro_beta`) into `states` across all `num_gdn_layers`
// in a single launch (`blockIdx.z = g_idx`).
// Grid: (v_heads, ceil(state_dim / 16), num_gdn_layers), Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128) w4_gdn_commit_ro(
    const float *ro_qkv, const float *ro_decay, const float *ro_beta,
    float *states, int k_heads, int v_heads, int state_dim,
    int evaluated, int stride_rows) {
    __shared__ float sk[128];
    __shared__ float sv[16];

    int h = blockIdx.x;
    int g_idx = blockIdx.z;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int j0 = (int)blockIdx.y * 16 + warp * 4;
    int kh = h % k_heads;
    int conv_ch = (2 * k_heads + v_heads) * state_dim;
    int m_rows = state_dim >> 5;

    const float *qkv = ro_qkv + (u64)g_idx * stride_rows * conv_ch;
    const float *decay = ro_decay + (u64)g_idx * stride_rows * v_heads;
    const float *beta = ro_beta + (u64)g_idx * stride_rows * v_heads;
    float *state = states + (u64)g_idx * v_heads * state_dim * state_dim;

    float st[4][4];
#pragma unroll
    for (int c = 0; c < 4; c++) {
        int j = j0 + c;
#pragma unroll
        for (int m = 0; m < 4; m++)
            st[c][m] = (j < state_dim && m < m_rows)
                ? state[((u64)h * state_dim + j) * state_dim + lane + 32 * m]
                : 0.0f;
    }

    for (int t = 0; t < evaluated; ++t) {
        const float *row = qkv + (u64)t * conv_ch;
        const float *k_ptr = row + (k_heads + kh) * state_dim;
        const float *v_ptr = row + (2 * k_heads + h) * state_dim;
        if (tid < state_dim) sk[tid] = k_ptr[tid];
        if (tid < 16) {
            int j = (int)blockIdx.y * 16 + tid;
            sv[tid] = (j < state_dim) ? v_ptr[j] : 0.0f;
        }
        __syncthreads();

        float dec = decay[(u64)t * v_heads + h];
        float bet = beta[(u64)t * v_heads + h];

#pragma unroll
        for (int c = 0; c < 4; c++) {
            float res = 0.0f;
#pragma unroll
            for (int m = 0; m < 4; m++) {
                if (m < m_rows) {
                    float k_val = sk[lane + 32 * m];
                    st[c][m] *= dec;
                    res += st[c][m] * k_val;
                }
            }
            res = warp_sum(res);
            float delta = (sv[warp * 4 + c] - res) * bet;
#pragma unroll
            for (int m = 0; m < 4; m++) {
                if (m < m_rows) {
                    st[c][m] += delta * sk[lane + 32 * m];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < 4; c++) {
        int j = j0 + c;
#pragma unroll
        for (int m = 0; m < 4; m++)
            if (j < state_dim && m < m_rows)
                state[((u64)h * state_dim + j) * state_dim + lane + 32 * m] = st[c][m];
    }
}

// Qwen4 GDN RMSNorm + **sigmoid** output gate (`qwen4exp.cpp:732`).
// Grid: (v_heads * count, 1, 1), Block: 256 (`state_dim <= 256`)
extern "C" __global__ void w4_gdn_norm_sigmoid_gate(float *x, const u8 *norm_w_bytes,
                                                    const float *z, int state_dim, float eps) {
    u64 off = (u64)blockIdx.x * state_dim;
    x += off;
    z += off;
    const float *w = reinterpret_cast<const float *>(norm_w_bytes);
    int i = threadIdx.x;
    float v = (i < state_dim) ? x[i] : 0.0f;
    float inv = rsqrtf(sum_block(v * v) / (float)state_dim + eps);
    if (i < state_dim) {
        float g = z[i];
        x[i] = (v * inv * w[i]) / (1.0f + expf(-g));
    }
}

// Qwen4 QSA main attention prep: unpacks interleaved `[Q_h (head_dim) | Gate_h (head_dim)]`,
// applies QK-RMSNorm + NeoX partial RoPE (`rotary_dim`), and stores K/V into cache!
// Grid: (heads + kv_heads, count, 1), Block: 256 (`head_dim <= 256`)
extern "C" __global__ void w4_qwen4_dense_prep(
    const float *qg, const float *k_in, const float *v_in,
    const u8 *q_norm_bytes, const u8 *k_norm_bytes,
    float *q_out, float *g_out, w4_kv_t *k_cache, w4_kv_t *v_cache,
    int start_pos, int heads, int kv_heads, int head_dim, int rotary_dim,
    float eps, float rope_base) {
    __shared__ float rot_buf[256];
    int item = blockIdx.x;
    int t = blockIdx.y;
    int i = threadIdx.x;
    int cur_pos = start_pos + t;
    int half_rot = rotary_dim >> 1;

    if (item < heads) {
        u64 qg_base = ((u64)t * heads + item) * (2 * head_dim);
        u64 qo_base = ((u64)t * heads + item) * head_dim;
        float v = 0.0f;
        if (i < head_dim) {
            v = qg[qg_base + i];
            g_out[qo_base + i] = qg[qg_base + head_dim + i];
        }
        float inv = rsqrtf(sum_block(v * v) / (float)head_dim + eps);
        if (i < head_dim) {
            v *= inv * reinterpret_cast<const float *>(q_norm_bytes)[i];
            if (i < rotary_dim) rot_buf[i] = v;
        }
        __syncthreads();
        if (i < half_rot) {
            float angle = (float)cur_pos * powf(rope_base, -(float)(2 * i) / (float)rotary_dim);
            float s = sinf(angle), c = cosf(angle);
            float u0 = rot_buf[i], v0 = rot_buf[i + half_rot];
            rot_buf[i] = u0 * c - v0 * s;
            rot_buf[i + half_rot] = u0 * s + v0 * c;
        }
        __syncthreads();
        if (i < head_dim) {
            q_out[qo_base + i] = (i < rotary_dim) ? rot_buf[i] : v;
        }
    } else {
        int kh = item - heads;
        int kv_w = kv_heads * head_dim;
        u64 in_base = (u64)t * kv_w + kh * head_dim;
        u64 kv_base = (u64)cur_pos * kv_w + kh * head_dim;
        float v = 0.0f;
        float vv_in = 0.0f;
        if (i < head_dim) {
            vv_in = v_in[in_base + i];
            v = k_in[in_base + i];
        }
        float inv = rsqrtf(sum_block(v * v) / (float)head_dim + eps);
        if (i < head_dim) {
            v *= inv * reinterpret_cast<const float *>(k_norm_bytes)[i];
            if (i < rotary_dim) rot_buf[i] = v;
        }
        __syncthreads();
        if (i < half_rot) {
            float angle = (float)cur_pos * powf(rope_base, -(float)(2 * i) / (float)rotary_dim);
            float s = sinf(angle), c = cosf(angle);
            float u0 = rot_buf[i], v0 = rot_buf[i + half_rot];
            rot_buf[i] = u0 * c - v0 * s;
            rot_buf[i + half_rot] = u0 * s + v0 * c;
        }
        __syncthreads();
        float k_out = (i < rotary_dim) ? rot_buf[i] : v;
#if defined(W4_KV_BLOCK_QUANT)
        int lane = i & 31;
        int warp = i >> 5;
        int n_blks = head_dim >> 5;
        if (warp < n_blks) {
            u64 dst_blk = (kv_base >> 5) + warp;
#if defined(W4_KV_IS_Q8)
            kv_store_q8_warp(k_cache, dst_blk, k_out, lane);
            kv_store_q8_warp(v_cache, dst_blk, vv_in, lane);
#else
            kv_store_q4_warp(k_cache, dst_blk, k_out, lane);
            kv_store_q4_warp(v_cache, dst_blk, vv_in, lane);
#endif
        }
#else
        if (i < head_dim) {
            kv_store(k_cache, kv_base + i, k_out);
            kv_store(v_cache, kv_base + i, vv_in);
        }
#endif
    }
}

// Stores `k_raw` `[count, idx_dim]` into `idx_k_raw_cache` at `start_pos`, then for every
// newly completed `kpool` block `p_idx` in `[start_pos, start_pos + count)` computes:
// `mean(k_raw) -> rms_norm(idx_k_norm) -> NeoX RoPE(p_idx * kpool)` into `idx_k_pooled[p_idx]`.
// Grid: (count, 1, 1), Block: 256 (`idx_dim <= 256`)
extern "C" __global__ void w4_qsa_store_raw_k(const float *k_raw_batch, float *idx_k_raw_cache,
                                              int idx_dim, int start_pos, int raw_ring) {
    int t = blockIdx.x;
    int i = threadIdx.x;
    if (i < idx_dim) {
        int slot = (start_pos + t) & (raw_ring - 1);
        idx_k_raw_cache[(u64)slot * idx_dim + i] = k_raw_batch[(u64)t * idx_dim + i];
    }
}

// Pools newly completed blocks `[first_pool .. first_pool + num_new_pools)`.
// Grid: (num_new_pools, 1, 1), Block: 256 (`idx_dim <= 256`)
extern "C" __global__ void w4_qsa_build_pools(
    const float *idx_k_raw_cache, const u8 *idx_k_norm_bytes, float *idx_k_pooled,
    int first_pool, int kpool, int idx_dim, int rotary_dim, float eps, float rope_base,
    int raw_ring) {
    __shared__ float rot_buf[256];
    int p_idx = first_pool + blockIdx.x;
    int i = threadIdx.x;
    int first_pos = p_idx * kpool;
    int half_rot = rotary_dim >> 1;

    float mean_v = 0.0f;
    if (i < idx_dim) {
        for (int m = 0; m < kpool; ++m) {
            int slot = (first_pos + m) & (raw_ring - 1);
            mean_v += idx_k_raw_cache[(u64)slot * idx_dim + i];
        }
        mean_v /= (float)kpool;
    }
    float inv = rsqrtf(sum_block(mean_v * mean_v) / (float)idx_dim + eps);
    if (i < idx_dim) {
        mean_v *= inv * reinterpret_cast<const float *>(idx_k_norm_bytes)[i];
        if (i < rotary_dim) rot_buf[i] = mean_v;
    }
    __syncthreads();
    if (i < half_rot) {
        float angle = (float)first_pos * powf(rope_base, -(float)(2 * i) / (float)rotary_dim);
        float s = sinf(angle), c = cosf(angle);
        float u0 = rot_buf[i], v0 = rot_buf[i + half_rot];
        rot_buf[i] = u0 * c - v0 * s;
        rot_buf[i + half_rot] = u0 * s + v0 * c;
    }
    __syncthreads();
    if (i < idx_dim) {
        idx_k_pooled[(u64)p_idx * idx_dim + i] = (i < rotary_dim) ? rot_buf[i] : mean_v;
    }
}

// Prepares QSA indexer queries `idx_q` `[count, idx_heads, idx_dim]`: RMSNorm + NeoX RoPE(`cur_pos`).
// Grid: (idx_heads, count, 1), Block: 256
extern "C" __global__ void w4_qsa_prep_q(
    float *idx_q, const u8 *idx_q_norm_bytes, int start_pos, int idx_heads, int idx_dim,
    int rotary_dim, float eps, float rope_base) {
    __shared__ float rot_buf[256];
    int h = blockIdx.x;
    int t = blockIdx.y;
    int i = threadIdx.x;
    int cur_pos = start_pos + t;
    int half_rot = rotary_dim >> 1;

    float *qh = idx_q + ((u64)t * idx_heads + h) * idx_dim;
    float v = (i < idx_dim) ? qh[i] : 0.0f;
    float inv = rsqrtf(sum_block(v * v) / (float)idx_dim + eps);
    if (i < idx_dim) {
        v *= inv * reinterpret_cast<const float *>(idx_q_norm_bytes)[i];
        if (i < rotary_dim) rot_buf[i] = v;
    }
    __syncthreads();
    if (i < half_rot) {
        float angle = (float)cur_pos * powf(rope_base, -(float)(2 * i) / (float)rotary_dim);
        float s = sinf(angle), c = cosf(angle);
        float u0 = rot_buf[i], v0 = rot_buf[i + half_rot];
        rot_buf[i] = u0 * c - v0 * s;
        rot_buf[i + half_rot] = u0 * s + v0 * c;
    }
    __syncthreads();
    if (i < idx_dim) {
        qh[i] = (i < rotary_dim) ? rot_buf[i] : v;
    }
}

// Scores visible pools `0..n_pool_max` for each query token `t` (`ggml_lightning_indexer`):
// `score[t, pi] = (1/sqrt(idx_dim)) * sum_h max(dot(q_idx[t, h], k_pool[pi]), 0)` if `pi < (pos + 1)/kpool` else `-inf`.
// Grid: (ceil(n_pool_max / 8), count, 1), Block: 256 (8 warps = 8 pools per CTA)
extern "C" __global__ void w4_qsa_score_pools(
    const float *idx_q, const float *idx_k_pooled, float *pool_scores,
    int start_pos, int kpool, int idx_heads, int idx_dim, int n_pool_max) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int pi = blockIdx.x * 8 + warp;
    int t = blockIdx.y;
    if (pi >= n_pool_max) return;

    int n_vis = start_pos + t + 1;
    int n_pool_vis = n_vis / kpool;
    if (pi >= n_pool_vis) {
        if (lane == 0) pool_scores[(u64)t * n_pool_max + pi] = -__int_as_float(0x7f800000);
        return;
    }

    const float *kp = idx_k_pooled + (u64)pi * idx_dim;
    float inv_sqrt = rsqrtf((float)idx_dim);
    float total_sc = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float *qh = idx_q + ((u64)t * idx_heads + h) * idx_dim;
        float part = 0.0f;
        for (int d = lane; d < idx_dim; d += 32) {
            part += qh[d] * kp[d];
        }
        float dot = warp_sum(part);
        if (dot > 0.0f) total_sc += dot * inv_sqrt;
    }
    if (lane == 0) {
        pool_scores[(u64)t * n_pool_max + pi] = total_sc;
    }
}

// Monotonic map from float to unsigned: a > b iff key(a) > key(b), and -0 equals +0.
__device__ __forceinline__ unsigned int w4_score_key(float v) {
    unsigned int bits = (unsigned int)__float_as_int(v == 0.0f ? 0.0f : v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Turns each thread's `sh[tid]` into the sum over the threads before it; returns the total.
__device__ __forceinline__ int w4_block_prefix_sum(int *sh, int tid) {
    int own = sh[tid];
    for (int stride = 1; stride < 256; stride <<= 1) {
        __syncthreads();
        int add = tid >= stride ? sh[tid - stride] : 0;
        __syncthreads();
        sh[tid] += add;
    }
    __syncthreads();
    int total = sh[255];
    __syncthreads();
    sh[tid] -= own;
    __syncthreads();
    return total;
}

// Selects top `min(n_pool_vis, max_pools)` pools (ties go to the lower pool; written in ascending
// order for exact CPU summation order) + incomplete tail `[n_pool_vis * kpool .. n_vis)` into
// `sel_indices[t * sel_stride ..]` and writes `sel_counts[t]`.
// Bisects the 32 bits of the score of the last pool that gets in, so the cost does not grow with
// `max_pools`. Each thread owns one contiguous run of pools, which keeps the output in order.
// Grid: (count, 1, 1), Block: 256
extern "C" __global__ void w4_qsa_select_tokens(
    const float *pool_scores, int *sel_indices, int *sel_counts, int start_pos, int kpool,
    int max_pools, int n_pool_max, int sel_stride) {
    __shared__ int sh[256];

    int t = blockIdx.x;
    int tid = threadIdx.x;
    int n_vis = start_pos + t + 1;
    int n_pool_vis = n_vis / kpool;
    int *out_sel = sel_indices + (u64)t * sel_stride;

    if (n_pool_vis <= max_pools) {
        for (int tk = tid; tk < n_vis; tk += 256) {
            out_sel[tk] = tk;
        }
        if (tid == 0) sel_counts[t] = n_vis;
        return;
    }

    const float *scores = pool_scores + (u64)t * n_pool_max;
    int run = (n_pool_vis + 255) / 256;
    int first = min(tid * run, n_pool_vis);
    int last = min(first + run, n_pool_vis);

    // Largest key that at least `max_pools` pools reach.
    unsigned int cut = 0;
    for (int bit = 31; bit >= 0; --bit) {
        unsigned int candidate = cut | (1u << bit);
        int n = 0;
        for (int pi = first; pi < last; ++pi) n += w4_score_key(scores[pi]) >= candidate;
        int lane = tid & 31;
        n = (int)warp_sum((float)n);
        if (lane == 0) sh[tid >> 5] = n;
        __syncthreads();
        int reached = 0;
        for (int w = 0; w < 8; ++w) reached += sh[w];
        if (reached >= max_pools) cut = candidate;
        __syncthreads();
    }

    int above = 0, equal = 0;
    for (int pi = first; pi < last; ++pi) {
        unsigned int key = w4_score_key(scores[pi]);
        above += key > cut;
        equal += key == cut;
    }
    sh[tid] = above;
    int ties = max_pools - w4_block_prefix_sum(sh, tid);
    sh[tid] = equal;
    w4_block_prefix_sum(sh, tid);
    // Pools at the cut score this thread may take: those among the first `ties` of the block.
    int take = min(max(ties - sh[tid], 0), equal);
    __syncthreads();
    sh[tid] = above + take;
    w4_block_prefix_sum(sh, tid);

    int *out = out_sel + (u64)sh[tid] * kpool;
    for (int pi = first; pi < last; ++pi) {
        unsigned int key = w4_score_key(scores[pi]);
        if (key < cut || (key == cut && take-- <= 0)) continue;
        for (int i = 0; i < kpool; ++i) *out++ = pi * kpool + i;
    }
    int pool_toks = max_pools * kpool;
    int n_tail = n_vis % kpool;
    if (tid < n_tail) out_sel[pool_toks + tid] = n_pool_vis * kpool + tid;
    if (tid == 0) sel_counts[t] = pool_toks + n_tail;
}

// Indexed sparse GQA attention over `sel_indices[t * sel_stride .. + sel_counts[t]]`.
// Grid: (heads, count, 1), Block: 256 (`head_dim <= 256`)
extern "C" __global__ void w4_qsa_attend_indexed(
    const float *q, const w4_kv_t *k_cache, const w4_kv_t *v_cache,
    const int *sel_indices, const int *sel_counts, int sel_stride,
    float *out, int heads, int kv_heads, int head_dim) {
    __shared__ float sh_q[256];
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][64];

    int h = blockIdx.x;
    int t = blockIdx.y;
    int kv_head = h / (heads / kv_heads);
    int kv_w = kv_heads * head_dim;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    float scale = rsqrtf((float)head_dim);

    const float *qh = q + ((u64)t * heads + h) * head_dim;
#if defined(W4_KV_IS_Q4)
    int n_blks = head_dim >> 5;
    for (int b = warp; b < n_blks; b += 8) {
        int d = (b << 5) + lane;
        sh_q[d] = fwht32_unit(qh[d] * scale);
    }
#else
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        sh_q[d] = qh[d] * scale;
    }
#endif
    __syncthreads();

    int n_sel = sel_counts[t];
    const int *sel = sel_indices + (u64)t * sel_stride;

    float acc[8] = {};
    int chunks32 = (head_dim + 31) >> 5;
    float m_i = -__int_as_float(0x7f800000);
    float l_i = 0.0f;

    for (int si_idx = warp; si_idx < n_sel; si_idx += 8) {
        int tk = sel[si_idx];
        u64 kv_base = (u64)tk * kv_w + kv_head * head_dim;
        float dot = 0.0f;
        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) dot += sh_q[d] * kv_load(k_cache, kv_base + d);
        }
        dot = warp_sum(dot);
        float m_new = fmaxf(m_i, dot);
        float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) acc[c] = acc[c] * alpha + p * kv_load(v_cache, kv_base + d);
        }
    }

    if (lane == 0) {
        sh_m[warp] = m_i;
        sh_l[warp] = l_i;
    }
    __syncthreads();

    float m_max = -__int_as_float(0x7f800000);
    for (int w = 0; w < 8; ++w) {
        if (sh_l[w] > 0.0f) m_max = fmaxf(m_max, sh_m[w]);
    }
    float l_sum = 0.0f;
    float w_scale[8];
    for (int w = 0; w < 8; ++w) {
        w_scale[w] = (sh_l[w] > 0.0f) ? expf(sh_m[w] - m_max) : 0.0f;
        l_sum += sh_l[w] * w_scale[w];
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    float *out_h = out + ((u64)t * heads + h) * head_dim;
    for (int base = 0; base < head_dim; base += 64) {
        int c0 = base >> 5;
        sh_o[warp][lane] = (base + lane < head_dim) ? (acc[c0] * w_scale[warp]) : 0.0f;
        sh_o[warp][32 + lane] =
            (base + 32 + lane < head_dim) ? (acc[c0 + 1] * w_scale[warp]) : 0.0f;
        __syncthreads();
        if (threadIdx.x < 64 && base + (int)threadIdx.x < head_dim) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += sh_o[w][threadIdx.x];
            s *= inv_l;
#if defined(W4_KV_IS_Q4)
            s = fwht32_unit(s);
#endif
            out_h[base + threadIdx.x] = s;
        }
        __syncthreads();
    }
}
