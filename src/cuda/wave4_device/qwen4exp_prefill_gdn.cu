// Recurrent (GQA-DeltaNet) kernels for prompts, state_dim == 128 and no snapshots. They read 8
// tokens at a time, so a block waits for memory once per 8 tokens instead of several times per
// token.
#define Q4E_GDN_STEP 8

template<int N>
__device__ __forceinline__ void q4e_warp_sums(float (&v)[N]) {
#pragma unroll
    for (int stride = 16; stride > 0; stride /= 2)
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] += __shfl_xor_sync(0xffffffff, v[i], stride);
}

// `w4_gdn_conv_l2` with a convolution kernel of 4; the norms add in another order.
// Grid: (2 * k_heads + v_heads, 1, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) q4e_gdn_conv(
    float *qkv, float *conv_hist, const float *conv_w, int k_heads, int v_heads, int count,
    float eps) {
    constexpr int DIM = 128, STEP = Q4E_GDN_STEP;
    __shared__ float part[4][STEP];
    const int head = blockIdx.x, d = threadIdx.x, warp = d >> 5, lane = d & 31;
    const int conv_ch = (2 * k_heads + v_heads) * DIM;
    const int ch = head * DIM + d;
    const bool normalized = head < 2 * k_heads;
    float *hp = conv_hist + (u64)ch * 3;
    const float *wp = conv_w + (u64)ch * 4;
    const float w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
    float h0 = hp[0], h1 = hp[1], h2 = hp[2];

    for (int t0 = 0; t0 < count; t0 += STEP) {
        float x[STEP], val[STEP], sq[STEP];
#pragma unroll
        for (int i = 0; i < STEP; ++i)
            x[i] = t0 + i < count ? qkv[(u64)(t0 + i) * conv_ch + ch] : 0.0f;
#pragma unroll
        for (int i = 0; i < STEP; ++i) {
            float sum = 0.0f;
            sum += h0 * w0;
            sum += h1 * w1;
            sum += h2 * w2;
            sum += x[i] * w3;
            if (t0 + i < count) {
                h0 = h1;
                h1 = h2;
                h2 = x[i];
            }
            val[i] = sum / (1.0f + expf(-sum));
            sq[i] = val[i] * val[i];
        }
        if (normalized) {
            q4e_warp_sums(sq);
            if (lane < STEP) {
#pragma unroll
                for (int i = 0; i < STEP; ++i)
                    if (lane == i) part[warp][i] = sq[i];
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < STEP; ++i)
                val[i] *= rsqrtf(part[0][i] + part[1][i] + part[2][i] + part[3][i] + eps);
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < STEP; ++i)
            if (t0 + i < count) qkv[(u64)(t0 + i) * conv_ch + ch] = val[i];
    }
    hp[0] = h0;
    hp[1] = h1;
    hp[2] = h2;
}

// Leaves the same state as `w4_gdn_update_regs`, bit by bit. The output can differ in its last bit,
// because the compiler folds 1 / sqrt(DIM). Each warp owns four V columns, each lane 4 of the 128 rows.
// Grid: (v_heads, 128 / 16, 1), Block: 128.
extern "C" __global__ void __launch_bounds__(128) q4e_gdn_update(
    const float *qkv, const float *decay, const float *beta, float *state, float *output,
    int k_heads, int v_heads, int count) {
    constexpr int DIM = 128, STEP = Q4E_GDN_STEP;
    __shared__ float sq[STEP][DIM];
    __shared__ float sk[STEP][DIM];
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kh = h % k_heads, d_qk = k_heads * DIM, inner = v_heads * DIM;
    const int conv_ch = 2 * d_qk + inner;
    const int j0 = blockIdx.y * 16 + warp * 4;
    const float inv_sqrt_s = rsqrtf((float)DIM);
    float *own = state + ((u64)h * DIM + j0) * DIM + lane;
    float st[4][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) st[i >> 2][i & 3] = own[(i >> 2) * DIM + 32 * (i & 3)];

    for (int t0 = 0; t0 < count; t0 += STEP) {
        const int steps = min(STEP, count - t0);
        float nq[STEP], nk[STEP], nd[STEP], nb[STEP], nv[STEP];
#pragma unroll
        for (int i = 0; i < STEP; ++i) {
            const int t = min(t0 + i, count - 1);
            const float *row = qkv + (u64)t * conv_ch;
            nq[i] = row[kh * DIM + tid];
            nk[i] = row[d_qk + kh * DIM + tid];
            nd[i] = decay[(u64)t * v_heads + h];
            nb[i] = beta[(u64)t * v_heads + h];
            // Lanes 0-3 of a warp hold the inputs of its four columns.
            nv[i] = row[2 * d_qk + h * DIM + j0 + (lane & 3)];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < STEP; ++i) {
            sq[i][tid] = nq[i];
            sk[i][tid] = nk[i];
        }
        __syncthreads();
        for (int i = 0; i < steps; ++i) {
            float k[4], pred[4], mix[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) k[m] = sk[i][lane + 32 * m];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                pred[c] = 0.0f;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    st[c][m] *= nd[i];
                    pred[c] += st[c][m] * k[m];
                }
            }
            q4e_warp_sums(pred);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float v = __shfl_sync(0xffffffff, nv[i], c);
                const float delta = (v - pred[c]) * nb[i];
                mix[c] = 0.0f;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    st[c][m] += delta * k[m];
                    mix[c] += st[c][m] * sq[i][lane + 32 * m];
                }
            }
            q4e_warp_sums(mix);
            if (lane < 4)
                output[(u64)(t0 + i) * inner + h * DIM + j0 + lane] =
                    (lane == 0 ? mix[0] : lane == 1 ? mix[1] : lane == 2 ? mix[2] : mix[3])
                    * inv_sqrt_s;
        }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) own[(i >> 2) * DIM + 32 * (i & 3)] = st[i >> 2][i & 3];
}
