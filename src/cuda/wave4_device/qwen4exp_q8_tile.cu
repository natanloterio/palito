// Q8_0 (kind 8) prefill matmul for large matrices and many tokens.
//
// A block computes TILE rows x TILE tokens and reads every weight and input once, into shared
// memory. Each thread owns 4 rows x 4 tokens and adds the products from left to right.
//
// NOT bit-exact with `prefill_matmul_8` / `q4e_q8_0_c8_4r`, which add in another order. Keeping
// their order costs about 40% of the time on the largest matrix.
//
// Rows and tokens past the end repeat the last one, so the loop does not branch on them; their
// sums are not written.
// Grid: (ceil(tokens / TILE), ceil(rows / TILE), 1), Block: (256, 1, 1). width % 32 == 0.

extern "C" __global__ void __launch_bounds__(256) q4e_q8_0_tiled(
    const u8 *__restrict__ w, const float *__restrict__ x, float *__restrict__ y,
    int width, int rows, int tokens) {
    constexpr int TILE = 64;
    // Tokens and rows loaded by one thread: 8 warps x 32 elements share the 32 columns.
    constexpr int LOADS = TILE / 8;
    __shared__ __align__(16) float sx[32][TILE];
    __shared__ __align__(16) float sw[32][TILE];
    const int elem = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t0 = (int)blockIdx.x * TILE, r0 = (int)blockIdx.y * TILE;
    const int my_rows = (threadIdx.x & 15) * 4, my_tokens = (threadIdx.x >> 4) * 4;
    const int blocks = width >> 5;

    float next_x[LOADS], next_d[LOADS];
    int next_q[LOADS];
    auto fetch = [&](int b) {
#pragma unroll
        for (int k = 0; k < LOADS; ++k) {
            const int t = min(t0 + warp + k * 8, tokens - 1);
            const int r = min(r0 + warp + k * 8, rows - 1);
            next_x[k] = __ldg(x + (u64)t * width + b * 32 + elem);
            const u8 *p = w + ((u64)r * blocks + b) * 34;
            next_d[k] = q4e_half_to_f32(__ldg((const unsigned short *)p));
            next_q[k] = (int)__ldg((const signed char *)(p + 2 + elem));
        }
    };

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i >> 2][i & 3] = 0.0f;

    fetch(0);
    for (int b = 0; b < blocks; ++b) {
#pragma unroll
        for (int k = 0; k < LOADS; ++k) {
            sx[elem][warp + k * 8] = next_x[k];
            sw[elem][warp + k * 8] = next_d[k] * (float)next_q[k];
        }
        // The next columns load while these are computed.
        if (b + 1 < blocks) fetch(b + 1);
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 32; ++e) {
            const float4 wv = *(const float4 *)&sw[e][my_rows];
            const float4 xv = *(const float4 *)&sx[e][my_tokens];
            const float wr[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc[r][0] = fmaf(wr[r], xv.x, acc[r][0]);
                acc[r][1] = fmaf(wr[r], xv.y, acc[r][1]);
                acc[r][2] = fmaf(wr[r], xv.z, acc[r][2]);
                acc[r][3] = fmaf(wr[r], xv.w, acc[r][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int r = r0 + my_rows + (i >> 2), t = t0 + my_tokens + (i & 3);
        if (r < rows && t < tokens) y[(u64)t * rows + r] = acc[i >> 2][i & 3];
    }
}
