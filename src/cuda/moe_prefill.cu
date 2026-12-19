// High-occupancy, zero-spill, XOR-swizzled INT8 Tensor-Core grouped & dense prefill
// kernels for MoE (Q4_K / Q6_K) and dense projections in int8-fast mode.
//
// Key properties vs legacy mmq_c1_pipe*:
// - Static shared memory <= 38 KB for ALL tile sizes (BN = 32 / 64 / 128):
//   - Q4_K BN=32:  17.2 KB -> 3-4 CTAs/SM (24-32 warps/SM)
//   - Q4_K BN=64:  22.5 KB -> 3 CTAs/SM   (24 warps/SM)
//   - Q4_K BN=128: 33.0 KB -> 2 CTAs/SM   (16 warps/SM, vs 96 KB dyn SMEM / 1 CTA/SM!)
//   - Q6_K BN=32:  23.3 KB -> 3 CTAs/SM   (24 warps/SM)
//   - Q6_K BN=64:  28.2 KB -> 3 CTAs/SM   (24 warps/SM)
//   - Q6_K BN=128: 38.9 KB -> 2 CTAs/SM   (16 warps/SM)
// - XOR-swizzled w & x shared memory -> zero ldmatrix bank conflicts.
// - Precomputed float2 xds = {d, d * sum_q} in SMEM -> zero int->float in MMA inner loop.
// - Fused Gate+Up single-launch variants eliminate inter-projection GPU drain barriers
//   and improve L2 activation reuse across concurrent gate & up CTAs.
// - 2-region (64, 32) expert grouping (group_experts_mixed64) for medium batches
//   (avg 24..59 tokens/expert, e.g. n = 512 on 128-expert top-8 MoE).

#if __CUDA_ARCH__ >= 800

template<int BN>
struct __align__(16) MoeQ4V2Shared {
    unsigned int w[2][128][8];       // 8,192 B (XOR-swizzled Q4_K nibbles, KS=64)
    uint4 header[2][128];            // 4,096 B (raw 16-byte Q4_K super-block headers)
    unsigned int x[2][BN][16];       // BN * 128 B (XOR-swizzled s8 activations, KS=64)
    float2 xds[2][BN][2];            // BN * 32 B ({scale, scale * sum_q} for g=0,1)
    int destination[BN], source[BN]; // BN * 8 B
};

template<int BN, bool GateUp>
__device__ __forceinline__ void moe_q4_v2_impl(
    const u8 *w_gate, const u8 *w_up, const signed char *values, const float *scales,
    const int *sums, float *out_gate, float *out_up, int width, int rows, int tokens,
    const int *groups, int used, int grouped, int assignment_major, int *status,
    MoeQ4V2Shared<BN> &sh) {
    constexpr int WM = (BN == 128) ? 4 : 2;
    constexpr int WN = (BN == 32) ? 2 : 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, thread = lane & 3;

    const u8 *weights = w_gate;
    float *output = out_gate;
    int rx = (int)blockIdx.x;
    if constexpr (GateUp) {
        const int row_tiles = (rows + 127) >> 7;
        if (rx >= row_tiles) {
            rx -= row_tiles;
            weights = w_up;
            output = out_up;
        }
    }

    int expert = 0;
    int first_row = rx * 128;
    int first_tok = (int)blockIdx.y * BN;
    if (grouped) {
        expert = groups[(u64)blockIdx.y * (BN + 1)];
        if (expert < 0) return;
    } else if constexpr (!GateUp) {
        const int m_tiles = (int)gridDim.x, n_tiles = (int)gridDim.y;
        const int bid = (int)blockIdx.y * m_tiles + rx;
        const int group_blocks = 8 * n_tiles;
        const int group_id = bid / group_blocks;
        const int first_m = group_id * 8;
        const int gs = min(m_tiles - first_m, 8);
        const int rem = bid - group_id * group_blocks;
        first_row = (first_m + (rem % gs)) * 128;
        first_tok = (rem / gs) * BN;
    }

    for (int t = tid; t < BN; t += 256) {
        int assignment;
        if (grouped) {
            assignment = groups[(u64)blockIdx.y * (BN + 1) + 1 + t];
        } else {
            int tok = first_tok + t;
            assignment = (tok < tokens) ? tok : -1;
        }
        sh.destination[t] = assignment;
        sh.source[t] = (grouped && !assignment_major && assignment >= 0)
            ? (assignment / used) : assignment;
    }

    const int warp_row = (BN == 128) ? (warp & 1) * 64 : (warp >> 1) * 32;
    const int warp_token = (BN == 128) ? (warp >> 1) * 32
                         : (BN == 64)  ? (warp & 1) * 32
                                       : (warp & 1) * 16;

    float acc[WM][WN][4];
    #pragma unroll
    for (int m = 0; m < WM; m++)
        #pragma unroll
        for (int n = 0; n < WN; n++)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    __syncthreads();

    auto issue = [&](int stage, int k) {
        {
            int w_row = tid >> 1, w_c16 = tid & 1;
            bool w_valid = (first_row + w_row) < rows;
            const u8 *p = weights + ((((u64)expert * (u64)rows + (u64)(first_row + (w_valid ? w_row : 0))) * (u64)width + (u64)k) >> 8) * 144;
            int w_swz = (w_c16 ^ ((w_row >> 2) & 1)) * 4;
            mmq_copy(&sh.w[stage][w_row][w_swz], p + 16 + ((k & 255) >> 1) + w_c16 * 16, w_valid, 16);
        }
        if (tid < 128) {
            bool hdr_valid = (first_row + tid) < rows;
            const u8 *p = weights + ((((u64)expert * (u64)rows + (u64)(first_row + (hdr_valid ? tid : 0))) * (u64)width + (u64)k) >> 8) * 144;
            mmq_copy(&sh.header[stage][tid], p, hdr_valid, 16);
        }
        if constexpr (BN == 32) {
            if (tid < 128) {
                int t = tid >> 2, c16 = tid & 3;
                int s = sh.source[t];
                bool ok = (s >= 0);
                int swz = c16 ^ ((t >> 1) & 3);
                mmq_copy(&sh.x[stage][t][swz * 4],
                         values + (u64)(ok ? s : 0) * (u64)width + k + c16 * 16, ok, 16);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < (BN * 4) / 256; j++) {
                int i = tid + j * 256, t = i >> 2, c16 = i & 3;
                int s = sh.source[t];
                bool ok = (s >= 0);
                int swz = c16 ^ ((t >> 1) & 3);
                mmq_copy(&sh.x[stage][t][swz * 4],
                         values + (u64)(ok ? s : 0) * (u64)width + k + c16 * 16, ok, 16);
            }
        }
        for (int t = tid; t < BN; t += 256) {
            int s = sh.source[t];
            if (s >= 0) {
                u64 off = ((u64)s * (u64)width + (u64)k) >> 5;
                float2 sc = *reinterpret_cast<const float2 *>(scales + off);
                int2 sm = *reinterpret_cast<const int2 *>(sums + off);
                sh.xds[stage][t][0] = make_float2(sc.x, sc.x * (float)sm.x);
                sh.xds[stage][t][1] = make_float2(sc.y, sc.y * (float)sm.y);
            } else {
                sh.xds[stage][t][0] = make_float2(0.0f, 0.0f);
                sh.xds[stage][t][1] = make_float2(0.0f, 0.0f);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    const int k_span = width / (int)gridDim.z;
    int k = (int)blockIdx.z * k_span;
    const int k_end = k + k_span;
    if (gridDim.z > 1) {
        output += (u64)blockIdx.z * (u64)tokens * (u64)rows;
    }

    int stage = 0;
    issue(0, k);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    for (; k < k_end; k += 64, stage ^= 1) {
        const bool more = (k + 64) < k_end;
        if (more) issue(stage ^ 1, k + 64);

        #pragma unroll 1
        for (int g = 0; g < 2; g++) {
            const int gi = ((k & 255) >> 5) + g;
            const int shift = g * 4, sh8 = 8 * (gi & 3);
            unsigned int bx[WN / 2][4];
            #pragma unroll
            for (int nh = 0; nh < WN / 2; nh++) {
                int tb = warp_token + nh * 16;
                int t_ld = tb + (lane >> 4) * 8 + (lane & 7);
                int x_c16 = (g * 2 + ((lane >> 3) & 1)) ^ ((t_ld >> 1) & 3);
                mmq_ldmatrix4(bx[nh], &sh.x[stage][t_ld][x_c16 * 4]);
            }
            #pragma unroll
            for (int m = 0; m < WM; m++) {
                unsigned int a[4];
                int r_ld = warp_row + m * 16 + (lane & 15);
                int swz = (lane >> 4) ^ ((r_ld >> 2) & 1);
                mmq_ldmatrix4(a, &sh.w[stage][r_ld][swz * 4]);
                #pragma unroll
                for (int i = 0; i < 4; i++) a[i] = (a[i] >> shift) & 0x0f0f0f0fu;
                float coef[2], mins[2];
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    uint4 hdr = sh.header[stage][warp_row + m * 16 + h * 8 + group];
                    int b_lo = (int)((hdr.y >> sh8) & 255u);
                    int b_mi = (int)((hdr.z >> sh8) & 255u);
                    int b_hi = (int)((hdr.w >> sh8) & 255u);
                    int sc = gi < 4 ? (b_lo & 63) : ((b_hi & 15) | ((b_lo >> 6) << 4));
                    int mn = gi < 4 ? (b_mi & 63) : ((b_hi >> 4) | ((b_mi >> 6) << 4));
                    coef[h] = half_value_bits(hdr.x & 0xffffu) * (float)sc;
                    mins[h] = -half_value_bits(hdr.x >> 16) * (float)mn;
                }
                #pragma unroll
                for (int nh = 0; nh < WN / 2; nh++) {
                    int tb = warp_token + nh * 16;
                    #pragma unroll
                    for (int u = 0; u < 2; u++) {
                        int n = nh * 2 + u;
                        int t0 = tb + u * 8 + thread * 2;
                        float2 ds0 = sh.xds[stage][t0][g];
                        float2 ds1 = sh.xds[stage][t0 + 1][g];
                        int dot[4] = {0, 0, 0, 0};
                        residual_mma_group<12>(a[0], a[1], a[2], a[3], bx[nh][2 * u], bx[nh][2 * u + 1], dot);
                        acc[m][n][0] = fmaf(coef[0], (float)dot[0] * ds0.x, fmaf(mins[0], ds0.y, acc[m][n][0]));
                        acc[m][n][1] = fmaf(coef[0], (float)dot[1] * ds1.x, fmaf(mins[0], ds1.y, acc[m][n][1]));
                        acc[m][n][2] = fmaf(coef[1], (float)dot[2] * ds0.x, fmaf(mins[1], ds0.y, acc[m][n][2]));
                        acc[m][n][3] = fmaf(coef[1], (float)dot[3] * ds1.x, fmaf(mins[1], ds1.y, acc[m][n][3]));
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
                int row = first_row + warp_row + m * 16 + group + (i >> 1) * 8;
                int assignment = sh.destination[warp_token + n * 8 + thread * 2 + (i & 1)];
                if (row < rows && assignment >= 0) {
                    float result = acc[m][n][i];
                    if (!isfinite(result)) atomicOr(status, 4);
                    output[(u64)assignment * (u64)rows + row] = result;
                }
            }
}

template<int BN>
struct __align__(16) MoeQ6V2Shared {
    unsigned int wq[2][128][16];     // 16,384 B (XOR-swizzled unpacked s8 Q6_K weights)
    unsigned int xq[2][BN][16];      // BN * 128 B (XOR-swizzled s8 activations)
    unsigned int hdr[2][128][2];     // 2,048 B ({f16 d, s8 sc0, s8 sc1})
    float xs[2][BN][2];              // BN * 16 B
    int destination[BN], source[BN]; // BN * 8 B
};

template<int BN, bool GateUp>
__device__ __forceinline__ void moe_q6_v2_impl(
    const u8 *w_gate, const u8 *w_up, const signed char *values, const float *scales,
    float *out_gate, float *out_up, int width, int rows, int tokens,
    const int *groups, int used, int grouped, int assignment_major, int *status,
    MoeQ6V2Shared<BN> &sh) {
    constexpr int WM = (BN == 128) ? 4 : 2;
    constexpr int WN = (BN == 32) ? 2 : 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, thread = lane & 3;

    const u8 *weights = w_gate;
    float *output = out_gate;
    int rx = (int)blockIdx.x;
    if constexpr (GateUp) {
        const int row_tiles = (rows + 127) >> 7;
        if (rx >= row_tiles) {
            rx -= row_tiles;
            weights = w_up;
            output = out_up;
        }
    }

    int expert = 0;
    int first_row = rx * 128;
    int first_tok = (int)blockIdx.y * BN;
    if (grouped) {
        expert = groups[(u64)blockIdx.y * (BN + 1)];
        if (expert < 0) return;
    } else if constexpr (!GateUp) {
        const int m_tiles = (int)gridDim.x, n_tiles = (int)gridDim.y;
        const int bid = (int)blockIdx.y * m_tiles + rx;
        const int group_blocks = 8 * n_tiles;
        const int group_id = bid / group_blocks;
        const int first_m = group_id * 8;
        const int gs = min(m_tiles - first_m, 8);
        const int rem = bid - group_id * group_blocks;
        first_row = (first_m + (rem % gs)) * 128;
        first_tok = (rem / gs) * BN;
    }

    for (int t = tid; t < BN; t += 256) {
        int assignment;
        if (grouped) {
            assignment = groups[(u64)blockIdx.y * (BN + 1) + 1 + t];
        } else {
            int tok = first_tok + t;
            assignment = (tok < tokens) ? tok : -1;
        }
        sh.destination[t] = assignment;
        sh.source[t] = (grouped && !assignment_major && assignment >= 0)
            ? (assignment / used) : assignment;
    }

    const int warp_row = (BN == 128) ? (warp & 1) * 64 : (warp >> 1) * 32;
    const int warp_token = (BN == 128) ? (warp >> 1) * 32
                         : (BN == 64)  ? (warp & 1) * 32
                                       : (warp & 1) * 16;

    float acc[WM][WN][4];
    #pragma unroll
    for (int m = 0; m < WM; m++)
        #pragma unroll
        for (int n = 0; n < WN; n++)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    __syncthreads();

    const int w_row = tid >> 1, w_half = tid & 1;

    auto issue_x = [&](int stage, int k) {
        if constexpr (BN == 32) {
            if (tid < 128) {
                int t = tid >> 2, c16 = tid & 3;
                int s = sh.source[t];
                bool ok = (s >= 0);
                int swz = c16 ^ ((t >> 1) & 3);
                mmq_copy(&sh.xq[stage][t][swz * 4],
                         values + (u64)(ok ? s : 0) * (u64)width + k + c16 * 16, ok, 16);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < (BN * 4) / 256; j++) {
                int i = tid + j * 256, t = i >> 2, c16 = i & 3;
                int s = sh.source[t];
                bool ok = (s >= 0);
                int swz = c16 ^ ((t >> 1) & 3);
                mmq_copy(&sh.xq[stage][t][swz * 4],
                         values + (u64)(ok ? s : 0) * (u64)width + k + c16 * 16, ok, 16);
            }
        }
        for (int t = tid; t < BN; t += 256) {
            int s = sh.source[t];
            if (s >= 0) {
                float2 sc = *reinterpret_cast<const float2 *>(scales + (((u64)s * (u64)width + (u64)k) >> 5));
                sh.xs[stage][t][0] = sc.x;
                sh.xs[stage][t][1] = sc.y;
            } else {
                sh.xs[stage][t][0] = 0.0f;
                sh.xs[stage][t][1] = 0.0f;
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    auto fetch_and_store_w = [&](int stage, int k) {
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
        if (first_row + w_row < rows) {
            const u8 *p = weights + ((((u64)expert * (u64)rows + (u64)(first_row + w_row)) * (u64)width + (u64)k) >> 8) * 210;
            int sub = k & 255, ph = sub >> 7, col0 = w_half * 16;
            uint4 w_hi = mmq_load_u4_align2(p + 128 + ph * 32 + col0);
            uint4 w_lo0 = mmq_load_u4_align2(p + ph * 64 + col0);
            *reinterpret_cast<uint4 *>(&sh.wq[stage][w_row][(w_half ^ rswz) * 4]) = pack4(w_lo0, w_hi, lsh, hsh0);
            uint4 w_lo1 = mmq_load_u4_align2(p + ph * 64 + 32 + col0);
            *reinterpret_cast<uint4 *>(&sh.wq[stage][w_row][((2 + w_half) ^ rswz) * 4]) = pack4(w_lo1, w_hi, lsh, hsh1);
            sh.hdr[stage][w_row][w_half] = (unsigned int)(*(const unsigned short *)(p + 208))
                 | ((unsigned int)(*(const unsigned short *)(p + 192 + (sub >> 4) + 2 * w_half)) << 16);
        } else {
            uint4 z = make_uint4(0xe0e0e0e0u, 0xe0e0e0e0u, 0xe0e0e0e0u, 0xe0e0e0e0u);
            *reinterpret_cast<uint4 *>(&sh.wq[stage][w_row][(w_half ^ rswz) * 4]) = z;
            *reinterpret_cast<uint4 *>(&sh.wq[stage][w_row][((2 + w_half) ^ rswz) * 4]) = z;
            sh.hdr[stage][w_row][w_half] = 0u;
        }
    };

    const int k_span = width / (int)gridDim.z;
    int k = (int)blockIdx.z * k_span;
    const int k_end = k + k_span;
    if (gridDim.z > 1) {
        output += (u64)blockIdx.z * (u64)tokens * (u64)rows;
    }

    int stage = 0;
    issue_x(0, k);
    fetch_and_store_w(0, k);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    for (; k < k_end; k += 64, stage ^= 1) {
        const bool more = (k + 64) < k_end;
        if (more) {
            issue_x(stage ^ 1, k + 64);
            fetch_and_store_w(stage ^ 1, k + 64);
        }

        #pragma unroll 1
        for (int g = 0; g < 2; g++) {
            unsigned int bx[WN / 2][4];
            #pragma unroll
            for (int nh = 0; nh < WN / 2; nh++) {
                int tb = warp_token + nh * 16;
                int t_ld = tb + (lane >> 4) * 8 + (lane & 7);
                int x_c16 = (g * 2 + ((lane >> 3) & 1)) ^ ((t_ld >> 1) & 3);
                mmq_ldmatrix4(bx[nh], &sh.xq[stage][t_ld][x_c16 * 4]);
            }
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
                for (int nh = 0; nh < WN / 2; nh++) {
                    int tb = warp_token + nh * 16;
                    #pragma unroll
                    for (int u = 0; u < 2; u++) {
                        int n = nh * 2 + u;
                        int t0 = tb + u * 8 + thread * 2;
                        float s0 = sh.xs[stage][t0][g], s1 = sh.xs[stage][t0 + 1][g];
                        unsigned int b0 = bx[nh][2 * u], b1 = bx[nh][2 * u + 1];
                        int dot0[4] = {0, 0, 0, 0}, dot1[4] = {0, 0, 0, 0};
                        residual_mma_group<14>(a_both[0], a_both[1], 0u, 0u, b0, 0u, dot0);
                        residual_mma_group<14>(a_both[2], a_both[3], 0u, 0u, b1, 0u, dot1);
                        int id0 = sc00 * dot0[0] + sc01 * dot1[0];
                        int id1 = sc00 * dot0[1] + sc01 * dot1[1];
                        int id2 = sc10 * dot0[2] + sc11 * dot1[2];
                        int id3 = sc10 * dot0[3] + sc11 * dot1[3];
                        acc[m][n][0] = fmaf(d0, (float)id0 * s0, acc[m][n][0]);
                        acc[m][n][1] = fmaf(d0, (float)id1 * s1, acc[m][n][1]);
                        acc[m][n][2] = fmaf(d1, (float)id2 * s0, acc[m][n][2]);
                        acc[m][n][3] = fmaf(d1, (float)id3 * s1, acc[m][n][3]);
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
                int row = first_row + warp_row + m * 16 + group + (i >> 1) * 8;
                int assignment = sh.destination[warp_token + n * 8 + thread * 2 + (i & 1)];
                if (row < rows && assignment >= 0) {
                    float result = acc[m][n][i];
                    if (!isfinite(result)) atomicOr(status, 4);
                    output[(u64)assignment * (u64)rows + row] = result;
                }
            }
}

#endif // __CUDA_ARCH__ >= 800

#define MOE_Q4_V2_KERNEL(Name, BN, Blocks) \
extern "C" __global__ void __launch_bounds__(256, Blocks) \
Name(const u8 *weights, const signed char *values, const float *scales, const int *sums, \
     float *output, int width, int rows, int tokens, const int *groups, int used, \
     int grouped, int assignment_major, int *status) { \
    __shared__ __align__(16) MoeQ4V2Shared<BN> sh; \
    moe_q4_v2_impl<BN, false>(weights, nullptr, values, scales, sums, output, nullptr, \
        width, rows, tokens, groups, used, grouped, assignment_major, status, sh); \
}

#define MOE_Q4_V2_GATE_UP_KERNEL(Name, BN, Blocks) \
extern "C" __global__ void __launch_bounds__(256, Blocks) \
Name(const u8 *w_gate, const u8 *w_up, const signed char *values, const float *scales, \
     const int *sums, float *out_gate, float *out_up, int width, int rows, int tokens, \
     const int *groups, int used, int grouped, int assignment_major, int *status) { \
    __shared__ __align__(16) MoeQ4V2Shared<BN> sh; \
    moe_q4_v2_impl<BN, true>(w_gate, w_up, values, scales, sums, out_gate, out_up, \
        width, rows, tokens, groups, used, grouped, assignment_major, status, sh); \
}

#define MOE_Q6_V2_KERNEL(Name, BN, Blocks) \
extern "C" __global__ void __launch_bounds__(256, Blocks) \
Name(const u8 *weights, const signed char *values, const float *scales, \
     float *output, int width, int rows, int tokens, const int *groups, int used, \
     int grouped, int assignment_major, int *status) { \
    __shared__ __align__(16) MoeQ6V2Shared<BN> sh; \
    moe_q6_v2_impl<BN, false>(weights, nullptr, values, scales, output, nullptr, \
        width, rows, tokens, groups, used, grouped, assignment_major, status, sh); \
}

#define MOE_Q6_V2_GATE_UP_KERNEL(Name, BN, Blocks) \
extern "C" __global__ void __launch_bounds__(256, Blocks) \
Name(const u8 *w_gate, const u8 *w_up, const signed char *values, const float *scales, \
     float *out_gate, float *out_up, int width, int rows, int tokens, \
     const int *groups, int used, int grouped, int assignment_major, int *status) { \
    __shared__ __align__(16) MoeQ6V2Shared<BN> sh; \
    moe_q6_v2_impl<BN, true>(w_gate, w_up, values, scales, out_gate, out_up, \
        width, rows, tokens, groups, used, grouped, assignment_major, status, sh); \
}

#if __CUDA_ARCH__ >= 800
MOE_Q4_V2_KERNEL(moe_q4_v2_32, 32, 3)
MOE_Q4_V2_KERNEL(moe_q4_v2_64, 64, 3)
MOE_Q4_V2_KERNEL(moe_q4_v2_128, 128, 2)
MOE_Q4_V2_GATE_UP_KERNEL(moe_q4_v2_gate_up_32, 32, 3)
MOE_Q4_V2_GATE_UP_KERNEL(moe_q4_v2_gate_up_64, 64, 3)
MOE_Q4_V2_GATE_UP_KERNEL(moe_q4_v2_gate_up_128, 128, 2)

MOE_Q6_V2_KERNEL(moe_q6_v2_32, 32, 3)
MOE_Q6_V2_KERNEL(moe_q6_v2_64, 64, 2)
MOE_Q6_V2_KERNEL(moe_q6_v2_128, 128, 2)
MOE_Q6_V2_GATE_UP_KERNEL(moe_q6_v2_gate_up_32, 32, 3)
MOE_Q6_V2_GATE_UP_KERNEL(moe_q6_v2_gate_up_64, 64, 2)
MOE_Q6_V2_GATE_UP_KERNEL(moe_q6_v2_gate_up_128, 128, 2)
#else
#define MOE_V2_STUB_Q4(Name) \
extern "C" __global__ void Name(const u8 *, const signed char *, const float *, const int *, \
    float *, int, int, int, const int *, int, int, int, int *status) { \
    if (threadIdx.x == 0) atomicOr(status, 16); \
}
#define MOE_V2_STUB_Q4_GU(Name) \
extern "C" __global__ void Name(const u8 *, const u8 *, const signed char *, const float *, const int *, \
    float *, float *, int, int, int, const int *, int, int, int, int *status) { \
    if (threadIdx.x == 0) atomicOr(status, 16); \
}
#define MOE_V2_STUB_Q6(Name) \
extern "C" __global__ void Name(const u8 *, const signed char *, const float *, \
    float *, int, int, int, const int *, int, int, int, int *status) { \
    if (threadIdx.x == 0) atomicOr(status, 16); \
}
#define MOE_V2_STUB_Q6_GU(Name) \
extern "C" __global__ void Name(const u8 *, const u8 *, const signed char *, const float *, \
    float *, float *, int, int, int, const int *, int, int, int, int *status) { \
    if (threadIdx.x == 0) atomicOr(status, 16); \
}
MOE_V2_STUB_Q4(moe_q4_v2_32)
MOE_V2_STUB_Q4(moe_q4_v2_64)
MOE_V2_STUB_Q4(moe_q4_v2_128)
MOE_V2_STUB_Q4_GU(moe_q4_v2_gate_up_32)
MOE_V2_STUB_Q4_GU(moe_q4_v2_gate_up_64)
MOE_V2_STUB_Q4_GU(moe_q4_v2_gate_up_128)
MOE_V2_STUB_Q6(moe_q6_v2_32)
MOE_V2_STUB_Q6(moe_q6_v2_64)
MOE_V2_STUB_Q6(moe_q6_v2_128)
MOE_V2_STUB_Q6_GU(moe_q6_v2_gate_up_32)
MOE_V2_STUB_Q6_GU(moe_q6_v2_gate_up_64)
MOE_V2_STUB_Q6_GU(moe_q6_v2_gate_up_128)
#endif

// 2-region (64, 32) expert grouping for medium batches (experts <= 256):
// Each expert's c assignments fill c / 64 tiles of 64; remainder r = c % 64 takes
// another 64-tile if r > small (32), else one 32-tile if r > 0.
// Two descriptor regions in order: [slots64 * 65] then [slots32 * 33].
#define MOE_GROUP_MAX_EXPERTS 256
extern "C" __global__ void __launch_bounds__(1024)
group_experts_mixed64(const int *ids, int *groups, int experts, int used, int tokens,
                      int slots64, int slots32, int small) {
    constexpr int WARPS = 32;
    __shared__ int counts[MOE_GROUP_MAX_EXPERTS], running[MOE_GROUP_MAX_EXPERTS];
    __shared__ int offset64[MOE_GROUP_MAX_EXPERTS], offset32[MOE_GROUP_MAX_EXPERTS];
    __shared__ int whole64[MOE_GROUP_MAX_EXPERTS];
    __shared__ int warp_counts[WARPS][MOE_GROUP_MAX_EXPERTS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int assignments = tokens * used;
    int *region32 = groups + slots64 * 65;
    const int total = slots64 * 65 + slots32 * 33;
    for (int i = tid; i < total; i += 1024) groups[i] = -1;
    for (int e = tid; e < experts; e += 1024) {
        counts[e] = 0;
        running[e] = 0;
    }
    __syncthreads();
    for (int i = tid; i < assignments; i += 1024) {
        int e = ids[i];
        if (e >= 0 && e < experts) atomicAdd(&counts[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int a = 0, b = 0;
        for (int e = 0; e < experts; e++) {
            int c = counts[e];
            int r = c & 63;
            int full = (c >> 6) + (r > small ? 1 : 0);
            bool has32 = (r > 0 && r <= small);
            whole64[e] = full;
            offset64[e] = a;
            offset32[e] = has32 ? b : -1;
            a += full;
            b += has32 ? 1 : 0;
        }
    }
    for (int first = 0; first < assignments; first += 1024) {
        for (int i = tid; i < WARPS * experts; i += 1024)
            warp_counts[i / experts][i % experts] = 0;
        __syncthreads();
        int i = first + tid;
        int e = (i < assignments) ? ids[i] : -1;
        bool valid = (e >= 0 && e < experts);
        unsigned int same = __match_any_sync(0xffffffffu, valid ? e : -1);
        int rank = __popc(same & ((1u << lane) - 1));
        if (valid && rank == 0) warp_counts[warp][e] = __popc(same);
        __syncthreads();
        for (int x = tid; x < experts; x += 1024) {
            int sum = running[x];
            #pragma unroll 4
            for (int w = 0; w < WARPS; w++) {
                int cnt = warp_counts[w][x];
                warp_counts[w][x] = sum;
                sum += cnt;
            }
            running[x] = sum;
        }
        __syncthreads();
        if (valid) {
            int selected = warp_counts[warp][e] + rank;
            int rest = selected - whole64[e] * 64;
            int *slot;
            if (rest < 0) {
                slot = groups + (offset64[e] + (selected >> 6)) * 65;
                slot[1 + (selected & 63)] = i;
            } else {
                slot = region32 + offset32[e] * 33;
                slot[1 + rest] = i;
            }
            slot[0] = e;
        }
        __syncthreads();
    }
}
