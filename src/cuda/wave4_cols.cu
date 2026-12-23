// Multi-column register-decoded trunk matvecs for Wave-4 verification (NC = 2..4).
// Every kernel reads and decodes each weight block ONCE for all NC columns and
// preserves the exact single-input FP32 arithmetic and reduction order of
// `w4_matvec_fast` (`fmad=false`), so greedy outputs are bit-identical.
// Grid: matvec_grid(matmul, kind, rows, 1, width)  (NO `* ncols` multiplier).

// ----------------------------------------------------------------------------
// Q8_0 (kind = 8, width % 32 == 0) — bit-exact FP32 multi-column
// Mirrors `w4_q8_0_row_part` (wave4.cu:80-119): 8 lanes/block, 4-block unroll.
// ----------------------------------------------------------------------------
template <int NC>
__device__ __forceinline__ void w4_q8_0_row_part_n(const u8 *__restrict__ w,
                                                   const float *__restrict__ x,
                                                   u64 offset, int width, int lane, int part,
                                                   int warps, float (&acc)[NC]) {
#pragma unroll
    for (int c = 0; c < NC; c++) acc[c] = 0.0f;
    const int num_blocks = width >> 5;
    const u8 *row_ptr = w + (offset >> 5) * 34;
    const int sub = lane >> 3;
    const int elem = (lane & 7) << 2;
    const int stride = warps << 2;
    int b = (part << 2) + sub;

    for (; b + 3 * stride < num_blocks; b += 4 * stride) {
        float d[4];
        unsigned int q[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const u8 *p = row_ptr + (u64)(b + u * stride) * 34;
            d[u] = half_value_bits(__ldg((const unsigned short *)p));
            unsigned short lo = __ldg((const unsigned short *)(p + 2 + elem));
            unsigned short hi = __ldg((const unsigned short *)(p + 4 + elem));
            q[u] = (unsigned int)lo | ((unsigned int)hi << 16);
        }
#pragma unroll
        for (int u = 0; u < 4; u++) {
            float w0 = (float)(signed char)(q[u] & 0xffu);
            float w1 = (float)(signed char)((q[u] >> 8) & 0xffu);
            float w2 = (float)(signed char)((q[u] >> 16) & 0xffu);
            float w3 = (float)(signed char)(q[u] >> 24);
            float du = d[u];
            int xb = ((b + u * stride) << 5) + elem;
#pragma unroll
            for (int c = 0; c < NC; c++) {
                float4 xv = __ldg((const float4 *)(x + (u64)c * width + xb));
                acc[c] += du * (w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w);
            }
        }
    }
    for (; b < num_blocks; b += stride) {
        const u8 *p = row_ptr + (u64)b * 34;
        float d = half_value_bits(__ldg((const unsigned short *)p));
        unsigned short lo = __ldg((const unsigned short *)(p + 2 + elem));
        unsigned short hi = __ldg((const unsigned short *)(p + 4 + elem));
        float w0 = (float)(signed char)(lo & 0xffu);
        float w1 = (float)(signed char)(lo >> 8);
        float w2 = (float)(signed char)(hi & 0xffu);
        float w3 = (float)(signed char)(hi >> 8);
        int xb = (b << 5) + elem;
#pragma unroll
        for (int c = 0; c < NC; c++) {
            float4 xv = __ldg((const float4 *)(x + (u64)c * width + xb));
            acc[c] += d * (w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; c++) acc[c] = warp_sum(acc[c]);
}

template <int NC>
__device__ __forceinline__ void w4_matvec_q8_0_cols_impl(const u8 *__restrict__ w,
                                                         const float *__restrict__ x,
                                                         float *__restrict__ y,
                                                         int width, int rows) {
    __shared__ float partial[8][NC];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = matvec_warps_per_row(8, rows, 1, width);
    const int part = warp % warps;
    const int row = (int)blockIdx.x * (8 / warps) + warp / warps;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) acc[c] = 0.0f;

    if (row < rows) {
        const int num_blocks = width >> 5;
        const u8 *row_ptr = w + (u64)row * (u64)num_blocks * 34;
        const int sub = lane >> 3;
        const int elem = (lane & 7) << 2;
        const int stride = warps << 2;
        int b = (part << 2) + sub;

        for (; b + 3 * stride < num_blocks; b += 4 * stride) {
            float d[4];
            unsigned int q[4];
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const u8 *p = row_ptr + (u64)(b + u * stride) * 34;
                d[u] = half_value_bits(__ldg((const unsigned short *)p));
                unsigned short lo = __ldg((const unsigned short *)(p + 2 + elem));
                unsigned short hi = __ldg((const unsigned short *)(p + 4 + elem));
                q[u] = (unsigned int)lo | ((unsigned int)hi << 16);
            }
#pragma unroll
            for (int u = 0; u < 4; u++) {
                float w0 = (float)(signed char)(q[u] & 0xffu);
                float w1 = (float)(signed char)((q[u] >> 8) & 0xffu);
                float w2 = (float)(signed char)((q[u] >> 16) & 0xffu);
                float w3 = (float)(signed char)(q[u] >> 24);
                float du = d[u];
                int xb = ((b + u * stride) << 5) + elem;
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    float4 xv = __ldg((const float4 *)(x + (u64)c * width + xb));
                    acc[c] += du * (w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w);
                }
            }
        }
        for (; b < num_blocks; b += stride) {
            const u8 *p = row_ptr + (u64)b * 34;
            float d = half_value_bits(__ldg((const unsigned short *)p));
            unsigned short lo = __ldg((const unsigned short *)(p + 2 + elem));
            unsigned short hi = __ldg((const unsigned short *)(p + 4 + elem));
            float w0 = (float)(signed char)(lo & 0xffu);
            float w1 = (float)(signed char)(lo >> 8);
            float w2 = (float)(signed char)(hi & 0xffu);
            float w3 = (float)(signed char)(hi >> 8);
            int xb = (b << 5) + elem;
#pragma unroll
            for (int c = 0; c < NC; c++) {
                float4 xv = __ldg((const float4 *)(x + (u64)c * width + xb));
                acc[c] += d * (w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; c++) acc[c] = warp_sum(acc[c]);
    }

    if (warps > 1) {
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; c++) partial[warp][c] = acc[c];
        }
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) {
#pragma unroll
            for (int c = 0; c < NC; c++) acc[c] += partial[warp + i][c];
        }
    }
    if (lane == 0 && row < rows) {
#pragma unroll
        for (int c = 0; c < NC; c++) y[(u64)c * rows + row] = acc[c];
    }
}

extern "C" __global__ void __launch_bounds__(256)
w4_matvec_q8_0_c2(const u8 *__restrict__ w, const float *__restrict__ x,
                  float *__restrict__ y, int width, int rows, int /*ncols*/) {
    w4_matvec_q8_0_cols_impl<2>(w, x, y, width, rows);
}

extern "C" __global__ void __launch_bounds__(256)
w4_matvec_q8_0_c3(const u8 *__restrict__ w, const float *__restrict__ x,
                  float *__restrict__ y, int width, int rows, int /*ncols*/) {
    w4_matvec_q8_0_cols_impl<3>(w, x, y, width, rows);
}

extern "C" __global__ void __launch_bounds__(256)
w4_matvec_q8_0_c4(const u8 *__restrict__ w, const float *__restrict__ x,
                  float *__restrict__ y, int width, int rows, int /*ncols*/) {
    w4_matvec_q8_0_cols_impl<4>(w, x, y, width, rows);
}

// ----------------------------------------------------------------------------
// Packed QKV Q8_0 (NC = 2, 3, 4) — bit-exact FP32, single weight read.
// Plain `__launch_bounds__(256)` keeps <=64 regs / 0 spills on sm_120 without
// inflating register allocation on sm_80/sm_89.
// Grid: matvec_grid(matmul, 8, q_rows + k_rows + v_rows, 1, width).
// ----------------------------------------------------------------------------
template <int NC>
__device__ __forceinline__ void w4_packed_qkv_q8_0_cols_impl(
    const u8 *__restrict__ wq, int q_rows, float *__restrict__ yq,
    const u8 *__restrict__ wk, int k_rows, float *__restrict__ yk,
    const u8 *__restrict__ wv, int v_rows, float *__restrict__ yv,
    const float *__restrict__ x, int width) {
    __shared__ float partial[8][NC];
    const int total = q_rows + k_rows + v_rows;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = matvec_warps_per_row(8, total, 1, width);
    const int part = warp % warps;
    const int row = (int)blockIdx.x * (8 / warps) + warp / warps;

    const u8 *w = wq;
    float *y = yq;
    int local = row;
    int rows_out = q_rows;
    if (row >= q_rows + k_rows) {
        w = wv;
        y = yv;
        local = row - q_rows - k_rows;
        rows_out = v_rows;
    } else if (row >= q_rows) {
        w = wk;
        y = yk;
        local = row - q_rows;
        rows_out = k_rows;
    }

    float acc[NC];
    if (row < total) {
        w4_q8_0_row_part_n<NC>(w, x, (u64)local * width, width, lane, part, warps, acc);
    } else {
#pragma unroll
        for (int c = 0; c < NC; c++) acc[c] = 0.0f;
    }

    if (warps > 1) {
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; c++) partial[warp][c] = acc[c];
        }
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) {
#pragma unroll
            for (int c = 0; c < NC; c++) acc[c] += partial[warp + i][c];
        }
    }
    if (lane == 0 && row < total) {
#pragma unroll
        for (int c = 0; c < NC; c++) y[(u64)c * rows_out + local] = acc[c];
    }
}

extern "C" __global__ void __launch_bounds__(256)
w4_packed_qkv_q8_0_c2(const u8 *__restrict__ wq, int q_rows, float *__restrict__ yq,
                      const u8 *__restrict__ wk, int k_rows, float *__restrict__ yk,
                      const u8 *__restrict__ wv, int v_rows, float *__restrict__ yv,
                      const float *__restrict__ x, int width) {
    w4_packed_qkv_q8_0_cols_impl<2>(wq, q_rows, yq, wk, k_rows, yk, wv, v_rows, yv, x, width);
}

extern "C" __global__ void __launch_bounds__(256)
w4_packed_qkv_q8_0_c3(const u8 *__restrict__ wq, int q_rows, float *__restrict__ yq,
                      const u8 *__restrict__ wk, int k_rows, float *__restrict__ yk,
                      const u8 *__restrict__ wv, int v_rows, float *__restrict__ yv,
                      const float *__restrict__ x, int width) {
    w4_packed_qkv_q8_0_cols_impl<3>(wq, q_rows, yq, wk, k_rows, yk, wv, v_rows, yv, x, width);
}

extern "C" __global__ void __launch_bounds__(256)
w4_packed_qkv_q8_0_c4(const u8 *__restrict__ wq, int q_rows, float *__restrict__ yq,
                      const u8 *__restrict__ wk, int k_rows, float *__restrict__ yk,
                      const u8 *__restrict__ wv, int v_rows, float *__restrict__ yv,
                      const float *__restrict__ x, int width) {
    w4_packed_qkv_q8_0_cols_impl<4>(wq, q_rows, yq, wk, k_rows, yk, wv, v_rows, yv, x, width);
}

// ----------------------------------------------------------------------------
// Packed Gate/Up + SwiGLU Q8_0 (NC = 2, 3, 4) — bit-exact FP32, single weight read.
// Reads `gate` then `up` so `x` stays L1-hot and prefetch registers stay low.
// Plain `__launch_bounds__(256)` keeps <=64 regs / 0 spills on sm_120 without
// inflating register allocation on sm_80/sm_89.
// Grid: matvec_grid(matmul, 8, rows, 1, width).
// ----------------------------------------------------------------------------
template <int NC>
__device__ __forceinline__ void w4_packed_gate_up_q8_0_cols_impl(
    const u8 *__restrict__ gate, const u8 *__restrict__ up,
    const float *__restrict__ x, float *__restrict__ y, int width, int rows) {
    __shared__ float partial[2][8][NC];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = matvec_warps_per_row(8, rows, 1, width);
    const int part = warp % warps;
    const int row = (int)blockIdx.x * (8 / warps) + warp / warps;

    float g[NC], u[NC];
    if (row < rows) {
        u64 offset = (u64)row * width;
        w4_q8_0_row_part_n<NC>(gate, x, offset, width, lane, part, warps, g);
        w4_q8_0_row_part_n<NC>(up, x, offset, width, lane, part, warps, u);
    } else {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            g[c] = 0.0f;
            u[c] = 0.0f;
        }
    }

    if (warps > 1) {
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; c++) {
                partial[0][warp][c] = g[c];
                partial[1][warp][c] = u[c];
            }
        }
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) {
#pragma unroll
            for (int c = 0; c < NC; c++) {
                g[c] += partial[0][warp + i][c];
                u[c] += partial[1][warp + i][c];
            }
        }
    }
    if (lane == 0 && row < rows) {
#pragma unroll
        for (int c = 0; c < NC; c++) y[(u64)c * rows + row] = g[c] / (1.0f + expf(-g[c])) * u[c];
    }
}

extern "C" __global__ void __launch_bounds__(256)
w4_packed_gate_up_q8_0_c2(const u8 *__restrict__ gate, const u8 *__restrict__ up,
                          const float *__restrict__ x, float *__restrict__ y,
                          int width, int rows) {
    w4_packed_gate_up_q8_0_cols_impl<2>(gate, up, x, y, width, rows);
}

extern "C" __global__ void __launch_bounds__(256)
w4_packed_gate_up_q8_0_c3(const u8 *__restrict__ gate, const u8 *__restrict__ up,
                          const float *__restrict__ x, float *__restrict__ y,
                          int width, int rows) {
    w4_packed_gate_up_q8_0_cols_impl<3>(gate, up, x, y, width, rows);
}

extern "C" __global__ void __launch_bounds__(256)
w4_packed_gate_up_q8_0_c4(const u8 *__restrict__ gate, const u8 *__restrict__ up,
                          const float *__restrict__ x, float *__restrict__ y,
                          int width, int rows) {
    w4_packed_gate_up_q8_0_cols_impl<4>(gate, up, x, y, width, rows);
}

// ----------------------------------------------------------------------------
// Q4_K (kind = 12, width % 256 == 0) — single-pass NC = 2, 3, 4 (bit-exact FP32)
// Separate entry points avoid NC=4 inflating register count for NC=2,3!
// Eliminates the two-pass NC=2 fallback in wave4.cu:990-992 for NC=4 (notably
// output.weight 2048x248320 = 286 MB > 96 MB L2).
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256)
w4_matvec_q4k_c2(const u8 *__restrict__ w, const float *__restrict__ x,
                 float *__restrict__ y, int width, int rows, int /*ncols*/) {
    w4_matvec_q4k_cols_impl<2>(w, x, y, width, rows);
}

extern "C" __global__ void __launch_bounds__(256)
w4_matvec_q4k_c3(const u8 *__restrict__ w, const float *__restrict__ x,
                 float *__restrict__ y, int width, int rows, int /*ncols*/) {
    w4_matvec_q4k_cols_impl<3>(w, x, y, width, rows);
}

extern "C" __global__ void __launch_bounds__(256)
w4_matvec_q4k_c4(const u8 *__restrict__ w, const float *__restrict__ x,
                 float *__restrict__ y, int width, int rows, int /*ncols*/) {
    w4_matvec_q4k_cols_impl<4>(w, x, y, width, rows);
}

// ----------------------------------------------------------------------------
// Q5_K (kind = 13, width % 256 == 0) — bit-exact FP32 multi-column
// Mirrors `q5k_wide_block` / `q5k_wide_row_part` (kernels.cu:1425-1466).
// ----------------------------------------------------------------------------
template <int NC>
__device__ __forceinline__ void q5k_wide_block_n(const u8 *__restrict__ p,
                                                 const float *__restrict__ x,
                                                 int stride, int sub,
                                                 float (*parts)[8]) {
    uint4 qv = __ldg((const uint4 *)(p + 48 + sub * 16));
    uint4 qhv = __ldg((const uint4 *)(p + 16 + (sub & 1) * 16));
    unsigned int dd = __ldg((const unsigned int *)p);
    float d = half_value_bits(dd & 0xffffu), dm = half_value_bits(dd >> 16);
    const unsigned int *sw = (const unsigned int *)(p + 4);
    unsigned int s0 = __ldg(sw), s1 = __ldg(sw + 1), s2 = __ldg(sw + 2);
    unsigned int qw[4] = {qv.x, qv.y, qv.z, qv.w};
    unsigned int qhw[4] = {qhv.x, qhv.y, qhv.z, qhv.w};
    int pair = sub >> 1;
#pragma unroll
    for (int half = 0; half < 2; half++) {
        int group = 2 * pair + half, shift = 8 * (group & 3);
        unsigned int lo = (s0 >> shift) & 255u, mid = (s1 >> shift) & 255u;
        unsigned int hi = (s2 >> shift) & 255u;
        int scale = group < 4 ? (int)(lo & 63u) : (int)((hi & 15u) | ((lo >> 6) << 4));
        int minimum = group < 4 ? (int)(mid & 63u) : (int)((hi >> 4) | ((mid >> 6) << 4));
        float ds = d * (float)scale, ms = dm * (float)minimum;
        int xo = 32 * group + (sub & 1) * 16;
#pragma unroll
        for (int word = 0; word < 4; word++) {
            float decoded[4];
#pragma unroll
            for (int b = 0; b < 4; b++) {
                unsigned int q = ((qw[word] >> (8 * b + 4 * half)) & 15u)
                    | ((((qhw[word] >> (8 * b)) >> group) & 1u) << 4);
                decoded[b] = ds * small_uint_float(q) - ms;
            }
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

template <int NC>
__device__ __forceinline__ void w4_matvec_q5k_cols_impl(const u8 *__restrict__ w,
                                                        const float *__restrict__ x,
                                                        float *__restrict__ y,
                                                        int width, int rows) {
    __shared__ float partial[8][NC];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = matvec_warps_per_row(13, rows, 1, width);
    const int part = warp % warps;
    const int row = (int)blockIdx.x * (8 / warps) + warp / warps;

    float sum[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) sum[c] = 0.0f;

    if (row < rows) {
        u64 offset = (u64)row * width;
        float parts[NC][8];
#pragma unroll
        for (int c = 0; c < NC; c++)
#pragma unroll
            for (int i = 0; i < 8; i++) parts[c][i] = 0.0f;
        for (int first = (part * 4 + (lane >> 3)) * 256; first < width; first += warps * 1024) {
            q5k_wide_block_n<NC>(w + ((offset + first) / 256) * 176, x + first, width, lane & 7,
                                 parts);
        }
#pragma unroll
        for (int c = 0; c < NC; c++) sum[c] = warp_sum(fold_parts(parts[c]));
    }

    if (warps > 1) {
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; c++) partial[warp][c] = sum[c];
        }
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) {
#pragma unroll
            for (int c = 0; c < NC; c++) sum[c] += partial[warp + i][c];
        }
    }
    if (lane == 0 && row < rows) {
#pragma unroll
        for (int c = 0; c < NC; c++) y[(u64)c * rows + row] = sum[c];
    }
}

extern "C" __global__ void __launch_bounds__(256)
w4_matvec_q5k_c2(const u8 *__restrict__ w, const float *__restrict__ x,
                 float *__restrict__ y, int width, int rows, int /*ncols*/) {
    w4_matvec_q5k_cols_impl<2>(w, x, y, width, rows);
}

extern "C" __global__ void __launch_bounds__(256)
w4_matvec_q5k_c3(const u8 *__restrict__ w, const float *__restrict__ x,
                 float *__restrict__ y, int width, int rows, int /*ncols*/) {
    w4_matvec_q5k_cols_impl<3>(w, x, y, width, rows);
}

extern "C" __global__ void __launch_bounds__(256)
w4_matvec_q5k_c4(const u8 *__restrict__ w, const float *__restrict__ x,
                 float *__restrict__ y, int width, int rows, int /*ncols*/) {
    w4_matvec_q5k_cols_impl<4>(w, x, y, width, rows);
}

// ----------------------------------------------------------------------------
// Q6_K (kind = 14, width % 256 == 0) — bit-exact FP32 multi-column
// Mirrors `q6k_wide_block` / `q6k_wide_row_part` (kernels.cu:1480-1580).
// ----------------------------------------------------------------------------
template <int NC>
__device__ __forceinline__ void q6k_wide_block_n(const u8 *__restrict__ p,
                                                 const float *__restrict__ x,
                                                 int stride, int sub,
                                                 float (*parts)[8]) {
    float d = half_value_bits(__ldg((const unsigned short *)(p + 208)));
    int h = sub >> 3, col = (sub & 7) * 4;
    unsigned int lo0 = q6k_load_u32_branchless(p + h * 64 + col);
    unsigned int lo1 = q6k_load_u32_branchless(p + h * 64 + 32 + col);
    unsigned int hi = q6k_load_u32_branchless(p + 128 + h * 32 + col);
    unsigned int sc_lo = q6k_load_u32_branchless(p + 192 + h * 8);
    unsigned int sc_hi = q6k_load_u32_branchless(p + 196 + h * 8);
    int sub_sc = col >> 4;
#pragma unroll
    for (int quarter = 0; quarter < 4; quarter++) {
        unsigned int low = (quarter & 1) ? lo1 : lo0;
        unsigned int scw = (quarter < 2) ? sc_lo : sc_hi;
        int ssh = (((quarter & 1) * 2) + sub_sc) * 8;
        float ds = d * (float)(signed char)(scw >> ssh);
        int lshift = (quarter >> 1) * 4;
        int hshift = quarter * 2;
        unsigned int u6 = ((low >> lshift) & 0x0f0f0f0fu) | (((hi >> hshift) & 0x03030303u) << 4);
        float decoded[4];
#pragma unroll
        for (int b = 0; b < 4; b++) {
            decoded[b] = ds * (small_uint_float((u6 >> (8 * b)) & 0x3fu) - 32.0f);
        }
        int xo = h * 128 + quarter * 32 + col;
#pragma unroll
        for (int c = 0; c < NC; c++) {
            float4 xv = __ldg((const float4 *)(x + (u64)c * stride + xo));
            float xs[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
            for (int b = 0; b < 4; b++) parts[c][(quarter & 1) * 4 + b] += decoded[b] * xs[b];
        }
    }
}

template <int NC>
__device__ __forceinline__ void w4_matvec_q6k_cols_impl(const u8 *__restrict__ w,
                                                        const float *__restrict__ x,
                                                        float *__restrict__ y,
                                                        int width, int rows) {
    __shared__ float partial[8][NC];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = matvec_warps_per_row(14, rows, 1, width);
    const int part = warp % warps;
    const int row = (int)blockIdx.x * (8 / warps) + warp / warps;

    float sum[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) sum[c] = 0.0f;

    if (row < rows) {
        u64 offset = (u64)row * width;
        float parts[NC][8];
#pragma unroll
        for (int c = 0; c < NC; c++)
#pragma unroll
            for (int i = 0; i < 8; i++) parts[c][i] = 0.0f;
        for (int first = (part * 2 + (lane >> 4)) * 256; first < width; first += warps * 512) {
            q6k_wide_block_n<NC>(w + ((offset + first) / 256) * 210, x + first, width, lane & 15,
                                 parts);
        }
#pragma unroll
        for (int c = 0; c < NC; c++) sum[c] = warp_sum(fold_parts(parts[c]));
    }

    if (warps > 1) {
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; c++) partial[warp][c] = sum[c];
        }
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) {
#pragma unroll
            for (int c = 0; c < NC; c++) sum[c] += partial[warp + i][c];
        }
    }
    if (lane == 0 && row < rows) {
#pragma unroll
        for (int c = 0; c < NC; c++) y[(u64)c * rows + row] = sum[c];
    }
}

extern "C" __global__ void __launch_bounds__(256)
w4_matvec_q6k_c2(const u8 *__restrict__ w, const float *__restrict__ x,
                 float *__restrict__ y, int width, int rows, int /*ncols*/) {
    w4_matvec_q6k_cols_impl<2>(w, x, y, width, rows);
}

extern "C" __global__ void __launch_bounds__(256)
w4_matvec_q6k_c3(const u8 *__restrict__ w, const float *__restrict__ x,
                 float *__restrict__ y, int width, int rows, int /*ncols*/) {
    w4_matvec_q6k_cols_impl<3>(w, x, y, width, rows);
}

extern "C" __global__ void __launch_bounds__(256)
w4_matvec_q6k_c4(const u8 *__restrict__ w, const float *__restrict__ x,
                 float *__restrict__ y, int width, int rows, int /*ncols*/) {
    w4_matvec_q6k_cols_impl<4>(w, x, y, width, rows);
}

// ----------------------------------------------------------------------------
// BF16 (kind = 30, width % 256 == 0) — bit-exact FP32 multi-column
// Matches `w4_single_row_part` (which falls through to `warp_scalar_row<30>`
// in wave4.cu:626): coalesced u16 weight load decoded once for all NC columns.
// ----------------------------------------------------------------------------
template <int NC>
__device__ __forceinline__ void w4_matvec_bf16_cols_impl(const u8 *__restrict__ w,
                                                         const float *__restrict__ x,
                                                         float *__restrict__ y,
                                                         int width, int rows) {
    __shared__ float partial[8][NC];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = matvec_warps_per_row(30, rows, 1, width);
    const int part = warp % warps;
    const int row = (int)blockIdx.x * (8 / warps) + warp / warps;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) acc[c] = 0.0f;

    if (row < rows) {
        const unsigned short *row_ptr = (const unsigned short *)(w + (u64)row * width * 2);
        for (int i = part * 32 + lane; i < width; i += warps * 32) {
            float wv = __uint_as_float(((unsigned int)__ldg(row_ptr + i)) << 16);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                acc[c] += wv * __ldg(x + (u64)c * width + i);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; c++) acc[c] = warp_sum(acc[c]);
    }

    if (warps > 1) {
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; c++) partial[warp][c] = acc[c];
        }
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) {
#pragma unroll
            for (int c = 0; c < NC; c++) acc[c] += partial[warp + i][c];
        }
    }
    if (lane == 0 && row < rows) {
#pragma unroll
        for (int c = 0; c < NC; c++) y[(u64)c * rows + row] = acc[c];
    }
}

extern "C" __global__ void __launch_bounds__(256)
w4_matvec_bf16_cols(const u8 *__restrict__ w, const float *__restrict__ x,
                    float *__restrict__ y, int width, int rows, int ncols) {
    switch (ncols) {
        case 2: w4_matvec_bf16_cols_impl<2>(w, x, y, width, rows); break;
        case 3: w4_matvec_bf16_cols_impl<3>(w, x, y, width, rows); break;
        default: w4_matvec_bf16_cols_impl<4>(w, x, y, width, rows); break;
    }
}

// ----------------------------------------------------------------------------
// F16 (kind = 1, width % 256 == 0) — bit-exact FP32 multi-column
// Mirrors `f16_wide_row_part` (kernels.cu:2211-2222).
// ----------------------------------------------------------------------------
template <int NC>
__device__ __forceinline__ void w4_matvec_f16_cols_impl(const u8 *__restrict__ w,
                                                        const float *__restrict__ x,
                                                        float *__restrict__ y,
                                                        int width, int rows) {
    __shared__ float partial[8][NC];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = matvec_warps_per_row(1, rows, 1, width);
    const int part = warp % warps;
    const int row = (int)blockIdx.x * (8 / warps) + warp / warps;

    float sum[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) sum[c] = 0.0f;

    if (row < rows) {
        const uint4 *row_ptr = (const uint4 *)(w + (u64)row * width * 2);
        float acc0[NC], acc1[NC];
#pragma unroll
        for (int c = 0; c < NC; c++) {
            acc0[c] = 0.0f;
            acc1[c] = 0.0f;
        }
        for (int i = part * 256 + lane * 8; i < width; i += warps * 256) {
            uint4 packed = __ldg(row_ptr + (i >> 3));
            float w0, w1, w2, w3, w4, w5, w6, w7;
            f16_pair_to_f32(packed.x, w0, w1);
            f16_pair_to_f32(packed.y, w2, w3);
            f16_pair_to_f32(packed.z, w4, w5);
            f16_pair_to_f32(packed.w, w6, w7);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const float *xc = x + (u64)c * width + i;
                float4 xa = __ldg((const float4 *)xc);
                float4 xb = __ldg((const float4 *)(xc + 4));
                acc0[c] = fmaf(w0, xa.x, acc0[c]);
                acc1[c] = fmaf(w1, xa.y, acc1[c]);
                acc0[c] = fmaf(w2, xa.z, acc0[c]);
                acc1[c] = fmaf(w3, xa.w, acc1[c]);
                acc0[c] = fmaf(w4, xb.x, acc0[c]);
                acc1[c] = fmaf(w5, xb.y, acc1[c]);
                acc0[c] = fmaf(w6, xb.z, acc0[c]);
                acc1[c] = fmaf(w7, xb.w, acc1[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; c++) sum[c] = warp_sum(acc0[c] + acc1[c]);
    }

    if (warps > 1) {
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; c++) partial[warp][c] = sum[c];
        }
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) {
#pragma unroll
            for (int c = 0; c < NC; c++) sum[c] += partial[warp + i][c];
        }
    }
    if (lane == 0 && row < rows) {
#pragma unroll
        for (int c = 0; c < NC; c++) y[(u64)c * rows + row] = sum[c];
    }
}

extern "C" __global__ void __launch_bounds__(256)
w4_matvec_f16_cols(const u8 *__restrict__ w, const float *__restrict__ x,
                   float *__restrict__ y, int width, int rows, int ncols) {
    switch (ncols) {
        case 2: w4_matvec_f16_cols_impl<2>(w, x, y, width, rows); break;
        case 3: w4_matvec_f16_cols_impl<3>(w, x, y, width, rows); break;
        default: w4_matvec_f16_cols_impl<4>(w, x, y, width, rows); break;
    }
}

// ----------------------------------------------------------------------------
// F32 (kind = 0, width % 128 == 0) — bit-exact FP32 multi-column
// Mirrors `f32_wide_row_part` (kernels.cu:2534-2549).
// ----------------------------------------------------------------------------
template <int NC>
__device__ __forceinline__ void w4_matvec_f32_cols_impl(const u8 *__restrict__ w,
                                                        const float *__restrict__ x,
                                                        float *__restrict__ y,
                                                        int width, int rows) {
    __shared__ float partial[8][NC];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = matvec_warps_per_row(0, rows, 1, width);
    const int part = warp % warps;
    const int row = (int)blockIdx.x * (8 / warps) + warp / warps;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) acc[c] = 0.0f;

    if (row < rows) {
        const float4 *row_ptr = (const float4 *)((const float *)w + (u64)row * width);
        const int n4 = width >> 2;
        for (int i = part * 32 + lane; i < n4; i += warps * 32) {
            float4 wv = __ldg(row_ptr + i);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                float4 iv = __ldg((const float4 *)(x + (u64)c * width) + i);
                acc[c] = fmaf(wv.x, iv.x, acc[c]);
                acc[c] = fmaf(wv.y, iv.y, acc[c]);
                acc[c] = fmaf(wv.z, iv.z, acc[c]);
                acc[c] = fmaf(wv.w, iv.w, acc[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; c++) acc[c] = warp_sum(acc[c]);
    }

    if (warps > 1) {
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < NC; c++) partial[warp][c] = acc[c];
        }
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) {
#pragma unroll
            for (int c = 0; c < NC; c++) acc[c] += partial[warp + i][c];
        }
    }
    if (lane == 0 && row < rows) {
#pragma unroll
        for (int c = 0; c < NC; c++) y[(u64)c * rows + row] = acc[c];
    }
}

extern "C" __global__ void __launch_bounds__(256)
w4_matvec_f32_cols(const u8 *__restrict__ w, const float *__restrict__ x,
                   float *__restrict__ y, int width, int rows, int ncols) {
    switch (ncols) {
        case 2: w4_matvec_f32_cols_impl<2>(w, x, y, width, rows); break;
        case 3: w4_matvec_f32_cols_impl<3>(w, x, y, width, rows); break;
        default: w4_matvec_f32_cols_impl<4>(w, x, y, width, rows); break;
    }
}
