// Q, K, and V are the convolved projections, with Q and K already L2-normalized.
// One thread owns each state row, so no synchronization is needed between rows.
template<bool Transposed>
__device__ __forceinline__ void qwen35_update(const float *qkv, const float *decay,
                                             const float *beta, float *state, float *output) {
    constexpr int dim = 128;
    constexpr int inner = 16 * dim;
    int h = blockIdx.x;
    int j = Transposed ? blockIdx.y * blockDim.x + threadIdx.x : threadIdx.x;
    const float *q = qkv + h * dim;
    const float *k = q + inner;
    const float *v = k + inner;
    float *row = state + h * dim * dim + (Transposed ? j : j * dim);
    constexpr int stride = Transposed ? dim : 1;

    float predicted = 0.0f;
    for (int i = 0; i < dim; ++i) {
        row[i * stride] *= decay[h];
        predicted += row[i * stride] * k[i];
    }

    float delta = (v[j] - predicted) * beta[h];
    float mixed = 0.0f;
    for (int i = 0; i < dim; ++i) {
        row[i * stride] += delta * k[i];
        mixed += row[i * stride] * q[i];
    }
    output[h * dim + j] = mixed / sqrtf(float(dim));
}

extern "C" __global__ void qwen35_delta_step(const float *qkv, const float *decay,
                                             const float *beta, float *state, float *output) {
    qwen35_update<false>(qkv, decay, beta, state, output);
}

#ifdef QWEN35_HYBRID
    extern "C" __global__ void qwen35_delta_batch(const float *qkv, const float *decay,
          const float *beta, float *state, float *output, int tokens) {
        // Adjacent lanes own adjacent state elements at each reduction index.
        for (int t = 0; t < tokens; ++t)
            qwen35_update<true>(qkv + t * 6144, decay + t * 16, beta + t * 16,
                               state, output + t * 2048);
    }

    extern "C" __global__ void qwen35_delta_panel(const float *qkv, const float *decay,
          const float *beta, float *state, float *output, int tokens) {
        constexpr int dim = 128, inner = 2048, lanes = 32;
        const int h = blockIdx.x, j = blockIdx.y * lanes + threadIdx.x;
        float *global_row = state + h * dim * dim + j;
        float panel[dim];
        #pragma unroll
        for (int i = 0; i < dim; ++i)
            panel[i] = global_row[i * dim];
        for (int t = 0; t < tokens; ++t) {
            const float *q = qkv + t * 3 * inner + h * dim;
            const float *k = q + inner;
            const float d = decay[t * 16 + h];
            float predicted = 0.0f;
            #pragma unroll
            for (int i = 0; i < dim; ++i) {
                panel[i] *= d;
                predicted += panel[i] * k[i];
            }
            const float delta = (k[inner + j] - predicted) * beta[t * 16 + h];
            float mixed = 0.0f;
            #pragma unroll
            for (int i = 0; i < dim; ++i) {
                panel[i] += delta * k[i];
                mixed += panel[i] * q[i];
            }
            output[t * inner + h * dim + j] = mixed / sqrtf(float(dim));
        }
        #pragma unroll
        for (int i = 0; i < dim; ++i)
            global_row[i * dim] = panel[i];
    }

    extern "C" __global__ void qwen35_conv(float *qkv, float *history, const u8 *weights, int tokens) {
        constexpr int channels = 6144;
        int channel = blockIdx.x * blockDim.x + threadIdx.x;
        if (channel >= channels) return;
        const float *w = reinterpret_cast<const float *>(weights) + channel * 4;
        float *h = history + channel * 3;
        for (int t = 0; t < tokens; ++t) {
            float &value = qkv[t * channels + channel];
            float x = value;
            float y = h[0] * w[0] + h[1] * w[1] + h[2] * w[2] + x * w[3];
            h[0] = h[1];
            h[1] = h[2];
            h[2] = x;
            value = y / (1.0f + expf(-y));
        }
    }

    extern "C" __global__ void qwen35_l2(float *qkv, float epsilon) {
        float *head = qkv + blockIdx.y * 6144 + blockIdx.x * 128;
        int i = threadIdx.x;
        float x = head[i];
        head[i] = x / sqrtf(sum_block(x * x) + epsilon);
    }

    // Fused causal Conv1D (k=4) + SiLU + per-head L2 norm on Q and K (grid=(48,1,1), block=128).
    // Bit-for-bit identical to qwen35_conv + qwen35_l2 while keeping history[3] in registers
    // and eliminating the global memory roundtrip for Q and K.
    extern "C" __global__ void __launch_bounds__(128)
    qwen35_conv_l2(float *qkv, float *history, const u8 *weights, int tokens, float epsilon) {
        int b = blockIdx.x; // 0..47 (0..15: Q heads, 16..31: K heads, 32..47: V heads)
        int i = threadIdx.x; // 0..127
        int channel = b * 128 + i;
        float4 wf = reinterpret_cast<const float4 *>(weights)[channel];
        float *hp = history + channel * 3;
        float h0 = hp[0], h1 = hp[1], h2 = hp[2];
        for (int t = 0; t < tokens; ++t) {
            u64 idx = (u64)t * 6144 + channel;
            float x = qkv[idx];
            float y = h0 * wf.x + h1 * wf.y + h2 * wf.z + x * wf.w;
            h0 = h1;
            h1 = h2;
            h2 = x;
            float val = y / (1.0f + expf(-y));
            if (b < 32) {
                float sq_sum = sum_block(val * val);
                __syncthreads();
                val = val / sqrtf(sq_sum + epsilon);
            }
            qkv[idx] = val;
        }
        hp[0] = h0;
        hp[1] = h1;
        hp[2] = h2;
    }

    extern "C" __global__ void qwen35_delta_gates(float *alpha, float *beta,
                                                  const u8 *dt, const u8 *a) {
        int i = threadIdx.x;
        alpha += blockIdx.x * 16;
        beta += blockIdx.x * 16;
        float x = alpha[i] + reinterpret_cast<const float *>(dt)[i];
        float softplus = x > 20.0f ? x : log1pf(expf(x));
        alpha[i] = expf(softplus * reinterpret_cast<const float *>(a)[i]);
        beta[i] = 1.0f / (1.0f + expf(-beta[i]));
    }

    // Mode-selectable DeltaNet gates: when `log_space != 0`, stores pre-exp `log_alpha <= 0`
    // directly so WY chunkwise prefix sums never suffer 0/0 underflow when exp(g_tau) -> 0.
    extern "C" __global__ void qwen35_delta_gates_mode(float *alpha, float *beta,
                                                       const u8 *dt, const u8 *a, int log_space) {
        int i = threadIdx.x;
        alpha += (u64)blockIdx.x * 16;
        beta += (u64)blockIdx.x * 16;
        float x = alpha[i] + reinterpret_cast<const float *>(dt)[i];
        float softplus = x > 20.0f ? x : log1pf(expf(x));
        float log_a = softplus * reinterpret_cast<const float *>(a)[i];
        alpha[i] = log_space ? log_a : expf(log_a);
        beta[i] = 1.0f / (1.0f + expf(-beta[i]));
    }

    // High-occupancy single-token DeltaNet step (grid=(16, 8, 1) = 128 CTAs, block=128):
    // Each CTA owns 16 value columns (`j = bp*16 + tx`, `tx = tid & 15`) and splits the
    // 128 key rows across 8 row-groups (`ty = tid >> 4`), holding `s_reg[16]` in registers
    // so `state` is read ONCE and written ONCE (halving HBM traffic across 8x more SMs!).
    extern "C" __global__ void __launch_bounds__(128)
    qwen35_delta_step_fast(const float *qkv, const float *decay, const float *beta,
                           float *state, float *output) {
        __shared__ float sq[128];
        __shared__ float sk[128];
        __shared__ float s_red[8][16];

        const int h = blockIdx.x;
        const int bp = blockIdx.y;
        const int tid = threadIdx.x;
        const int tx = tid & 15;
        const int ty = tid >> 4;
        const int j = bp * 16 + tx;
        const int i_base = ty * 16;

        sq[tid] = qkv[h * 128 + tid];
        sk[tid] = qkv[2048 + h * 128 + tid];
        const float d = decay[h];
        const float b = beta[h];
        const float vj = qkv[4096 + h * 128 + j];
        __syncthreads();

        float *state_base = state + h * 16384 + j;
        float s_reg[16];
        float pred_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int i = i_base + r;
            float sv = state_base[i * 128] * d;
            s_reg[r] = sv;
            pred_part += sv * sk[i];
        }
        s_red[ty][tx] = pred_part;
        __syncthreads();

        float predicted = s_red[0][tx] + s_red[1][tx] + s_red[2][tx] + s_red[3][tx]
                        + s_red[4][tx] + s_red[5][tx] + s_red[6][tx] + s_red[7][tx];
        float delta = (vj - predicted) * b;

        float mix_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int i = i_base + r;
            float sv = s_reg[r] + delta * sk[i];
            state_base[i * 128] = sv;
            mix_part += sv * sq[i];
        }
        s_red[ty][tx] = mix_part;
        __syncthreads();

        if (ty == 0) {
            float mixed = s_red[0][tx] + s_red[1][tx] + s_red[2][tx] + s_red[3][tx]
                        + s_red[4][tx] + s_red[5][tx] + s_red[6][tx] + s_red[7][tx];
            output[h * 128 + j] = mixed / sqrtf(128.0f);
        }
    }

    // Phase 1 of Exact WY Chunkwise-Parallel Gated-DeltaNet (C = 64, d = 128):
    // Embarrassingly parallel across all `(head, chunk)` pairs: grid=(16, num_chunks, 1), block=256.
    // Computes log-space prefix decays `g[0..64)` (`Gamma_{t,tau} = exp(g_t - g_tau)` with zero
    // underflow division), 64x64 Gram matrices `KK^T` and `QK^T`, causal `A`, and solves the
    // unit lower-triangular systems `(I + L) U = diag(beta) V` and `(I + L) W = diag(beta*exp(g)) K`
    // via warp-specialized parallel forward substitution with zero local-memory spills.
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_delta_wy_prep(const float *qkv, const float *log_alpha, const float *beta,
                         float *wy_u, float *wy_w, float *wy_a, float *wy_g,
                         int tokens, int num_chunks) {
        __shared__ __align__(16) float s_a[64][68];
        __shared__ __align__(16) float s_b[64][68];
        __shared__ float s_g[64];
        __shared__ float s_beta[64];

        const int h = blockIdx.x;
        const int chunk = blockIdx.y;
        const int tid = threadIdx.x;
        const int t0 = chunk * 64;
        const int clen = min(64, max(0, tokens - t0));
        const u64 hc = (u64)h * num_chunks + chunk;

        if (tid < 32) {
            float la0 = (tid < clen) ? log_alpha[(u64)(t0 + tid) * 16 + h] : 0.0f;
            float b0 = (tid < clen) ? beta[(u64)(t0 + tid) * 16 + h] : 0.0f;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float prev = __shfl_up_sync(0xffffffffu, la0, off);
                if (tid >= off) la0 += prev;
            }
            float base_g = __shfl_sync(0xffffffffu, la0, 31);
            int t2 = tid + 32;
            float la1 = (t2 < clen) ? log_alpha[(u64)(t0 + t2) * 16 + h] : 0.0f;
            float b1 = (t2 < clen) ? beta[(u64)(t0 + t2) * 16 + h] : 0.0f;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float prev = __shfl_up_sync(0xffffffffu, la1, off);
                if (tid >= off) la1 += prev;
            }
            la1 += base_g;
            s_g[tid] = la0;
            s_g[t2] = la1;
            s_beta[tid] = b0;
            s_beta[t2] = b1;
            wy_g[hc * 64 + tid] = la0;
            wy_g[hc * 64 + t2] = la1;
        }
        __syncthreads();

        const int ty = tid >> 4;
        const int tx = tid & 15;
        float kkt[4][4] = {};
        float qkt[4][4] = {};

        for (int db = 0; db < 128; db += 64) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int idx4 = tid + m * 256;
                int r = idx4 >> 4;
                int c4 = (idx4 & 15) << 2;
                if (r < clen) {
                    const float *p = qkv + (u64)(t0 + r) * 6144 + h * 128 + db + c4;
                    *(float4 *)&s_b[r][c4] = *(const float4 *)p;
                    *(float4 *)&s_a[r][c4] = *(const float4 *)(p + 2048);
                } else {
                    *(float4 *)&s_b[r][c4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    *(float4 *)&s_a[r][c4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            __syncthreads();

            #pragma unroll 8
            for (int k = 0; k < 64; ++k) {
                float kr[4], qr[4], kc[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kr[i] = s_a[ty * 4 + i][k];
                    qr[i] = s_b[ty * 4 + i][k];
                    kc[i] = s_a[tx * 4 + i][k];
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        kkt[i][j] += kr[i] * kc[j];
                        qkt[i][j] += qr[i] * kc[j];
                    }
                }
            }
            __syncthreads();
        }

        float *out_a = wy_a + hc * 4096;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = ty * 4 + i;
            float gr = s_g[r];
            float br = s_beta[r];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c = tx * 4 + j;
                float gamma_rc = (r < clen && c <= r) ? expf(gr - s_g[c]) : 0.0f;
                out_a[r * 64 + c] = gamma_rc * qkt[i][j];
                s_a[r][c] = (r < clen && c < r) ? (br * gamma_rc * kkt[i][j]) : 0.0f;
            }
        }
        __syncthreads();

        // Warp-specialized forward substitution: each warp independently solves 8 columns
        // (`c8 = lane & 7`) with 4-way K-reduction (`p4 = lane >> 3`) per step.
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int c8 = lane & 7;
        const int p4 = lane >> 3;
        const int local_col = warp * 8 + c8; // 0..63

        for (int pass = 0; pass < 4; ++pass) {
            const bool is_u = (pass < 2);
            const int d_col = (pass & 1) * 64 + local_col;
            float *dst = (is_u ? wy_u : wy_w) + hc * 8192;
            const int qkv_off = (is_u ? 4096 : 2048) + h * 128 + d_col;

            for (int t = 0; t < clen; ++t) {
                float acc = 0.0f;
                for (int tau = p4; tau < t; tau += 4) {
                    acc += s_a[t][tau] * s_b[tau][local_col];
                }
                acc += __shfl_down_sync(0xffffffffu, acc, 16);
                acc += __shfl_down_sync(0xffffffffu, acc, 8);
                if (p4 == 0) {
                    float scale = is_u ? s_beta[t] : (s_beta[t] * expf(s_g[t]));
                    float rhs = scale * qkv[(u64)(t0 + t) * 6144 + qkv_off];
                    float val = rhs - acc;
                    s_b[t][local_col] = val;
                    dst[t * 128 + d_col] = val;
                }
                __syncwarp();
            }
            if (p4 == 0) {
                for (int t = clen; t < 64; ++t) {
                    dst[t * 128 + d_col] = 0.0f;
                }
            }
            __syncthreads();
        }
    }

    // Phase 2 of Exact WY Chunkwise-Parallel Gated-DeltaNet (C = 64, d = 128, B_v = 16):
    // Grid=(16, 8, 1) (128 independent CTAs across heads x value-panels), Block=128.
    // Holds key-major state panel `M[:, j_base..j_base+16)` in registers across all chunks
    // and advances state + emits outputs via chunk-level matrix products (`AI > 40 FLOP/B`).
    extern "C" __global__ void __launch_bounds__(128)
    qwen35_delta_wy_sweep(const float *qkv, const float *wy_u, const float *wy_w,
                          const float *wy_a, const float *wy_g, float *state,
                          float *output, int tokens, int num_chunks) {
        __shared__ __align__(16) float s_M[128][20];
        __shared__ __align__(16) float s_Delta[64][20];
        __shared__ __align__(16) float s_work[4608];
        __shared__ float s_g[64];

        const int h = blockIdx.x;
        const int bp = blockIdx.y;
        const int j_base = bp * 16;
        const int tid = threadIdx.x;
        const int ty = tid >> 2; // 0..31
        const int tx = tid & 3;  // 0..3 (4 float columns each)

        float4 m_reg[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i_row = ty * 4 + r;
            m_reg[r] = *(const float4 *)(state + (u64)h * 16384 + i_row * 128 + j_base + tx * 4);
        }

        for (int chunk = 0; chunk < num_chunks; ++chunk) {
            const int t0 = chunk * 64;
            const int clen = min(64, max(0, tokens - t0));
            const u64 hc = (u64)h * num_chunks + chunk;

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                *(float4 *)&s_M[ty * 4 + r][tx * 4] = m_reg[r];
            }
            if (tid < 64) s_g[tid] = wy_g[hc * 64 + tid];
            __syncthreads();

            float4 p_acc[2] = {make_float4(0.0f, 0.0f, 0.0f, 0.0f),
                               make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
            float4 o_acc[2] = {make_float4(0.0f, 0.0f, 0.0f, 0.0f),
                               make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
            float (*s_wq)[64][36] = reinterpret_cast<float (*)[64][36]>(s_work);

            for (int kb = 0; kb < 128; kb += 32) {
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    int idx4 = tid + m * 128;
                    int t_idx = idx4 >> 3;
                    int c4 = (idx4 & 7) << 2;
                    float4 wv = *(const float4 *)(wy_w + hc * 8192 + t_idx * 128 + kb + c4);
                    float4 qv = (t_idx < clen)
                        ? *(const float4 *)(qkv + (u64)(t0 + t_idx) * 6144 + h * 128 + kb + c4)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float gt = (t_idx < clen) ? expf(s_g[t_idx]) : 0.0f;
                    qv.x *= gt; qv.y *= gt; qv.z *= gt; qv.w *= gt;
                    *(float4 *)&s_wq[0][t_idx][c4] = wv;
                    *(float4 *)&s_wq[1][t_idx][c4] = qv;
                }
                __syncthreads();

                #pragma unroll
                for (int k = 0; k < 32; ++k) {
                    float4 mv = *(const float4 *)&s_M[kb + k][tx * 4];
                    float w0 = s_wq[0][ty * 2][k],     w1 = s_wq[0][ty * 2 + 1][k];
                    float q0 = s_wq[1][ty * 2][k],     q1 = s_wq[1][ty * 2 + 1][k];
                    p_acc[0].x += w0 * mv.x; p_acc[0].y += w0 * mv.y; p_acc[0].z += w0 * mv.z; p_acc[0].w += w0 * mv.w;
                    p_acc[1].x += w1 * mv.x; p_acc[1].y += w1 * mv.y; p_acc[1].z += w1 * mv.z; p_acc[1].w += w1 * mv.w;
                    o_acc[0].x += q0 * mv.x; o_acc[0].y += q0 * mv.y; o_acc[0].z += q0 * mv.z; o_acc[0].w += q0 * mv.w;
                    o_acc[1].x += q1 * mv.x; o_acc[1].y += q1 * mv.y; o_acc[1].z += q1 * mv.z; o_acc[1].w += q1 * mv.w;
                }
                __syncthreads();
            }

            float (*s_A)[68] = reinterpret_cast<float (*)[68]>(s_work);
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                int t_idx = ty * 2 + u;
                float4 uv = *(const float4 *)(wy_u + hc * 8192 + t_idx * 128 + j_base + tx * 4);
                float4 dv = make_float4(uv.x - p_acc[u].x, uv.y - p_acc[u].y,
                                        uv.z - p_acc[u].z, uv.w - p_acc[u].w);
                *(float4 *)&s_Delta[t_idx][tx * 4] = dv;
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                int idx4 = tid + m * 128;
                int r = idx4 >> 4;
                int c4 = (idx4 & 15) << 2;
                *(float4 *)&s_A[r][c4] = *(const float4 *)(wy_a + hc * 4096 + r * 64 + c4);
            }
            __syncthreads();

            int max_tau = min(clen - 1, ty * 2 + 1);
            for (int tau = 0; tau <= max_tau; ++tau) {
                float4 dv = *(const float4 *)&s_Delta[tau][tx * 4];
                float a0 = s_A[ty * 2][tau];
                float a1 = s_A[ty * 2 + 1][tau];
                o_acc[0].x += a0 * dv.x; o_acc[0].y += a0 * dv.y; o_acc[0].z += a0 * dv.z; o_acc[0].w += a0 * dv.w;
                o_acc[1].x += a1 * dv.x; o_acc[1].y += a1 * dv.y; o_acc[1].z += a1 * dv.z; o_acc[1].w += a1 * dv.w;
            }
            const float inv_sqrt_d = 1.0f / sqrtf(128.0f);
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                int t_idx = ty * 2 + u;
                if (t_idx < clen) {
                    float4 out_v = make_float4(o_acc[u].x * inv_sqrt_d, o_acc[u].y * inv_sqrt_d,
                                               o_acc[u].z * inv_sqrt_d, o_acc[u].w * inv_sqrt_d);
                    *(float4 *)(output + (u64)(t0 + t_idx) * 2048 + h * 128 + j_base + tx * 4) = out_v;
                }
            }
            __syncthreads();

            if (clen > 0) {
                float g_last = s_g[clen - 1];
                float chunk_decay = expf(g_last);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    m_reg[r].x *= chunk_decay; m_reg[r].y *= chunk_decay;
                    m_reg[r].z *= chunk_decay; m_reg[r].w *= chunk_decay;
                }
                float (*s_K)[132] = reinterpret_cast<float (*)[132]>(s_work);
                for (int tb = 0; tb < clen; tb += 32) {
                    int sub_len = min(32, clen - tb);
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        int idx4 = tid + m * 128;
                        int tr = idx4 >> 5;
                        int c4 = (idx4 & 31) << 2;
                        float4 kv = (tr < sub_len)
                            ? *(const float4 *)(qkv + (u64)(t0 + tb + tr) * 6144 + 2048 + h * 128 + c4)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        float k_scale = (tr < sub_len) ? expf(g_last - s_g[tb + tr]) : 0.0f;
                        kv.x *= k_scale; kv.y *= k_scale; kv.z *= k_scale; kv.w *= k_scale;
                        *(float4 *)&s_K[tr][c4] = kv;
                    }
                    __syncthreads();
                    for (int tr = 0; tr < sub_len; ++tr) {
                        float4 kv = *(const float4 *)&s_K[tr][ty * 4];
                        float4 dv = *(const float4 *)&s_Delta[tb + tr][tx * 4];
                        m_reg[0].x += kv.x * dv.x; m_reg[0].y += kv.x * dv.y; m_reg[0].z += kv.x * dv.z; m_reg[0].w += kv.x * dv.w;
                        m_reg[1].x += kv.y * dv.x; m_reg[1].y += kv.y * dv.y; m_reg[1].z += kv.y * dv.z; m_reg[1].w += kv.y * dv.w;
                        m_reg[2].x += kv.z * dv.x; m_reg[2].y += kv.z * dv.y; m_reg[2].z += kv.z * dv.z; m_reg[2].w += kv.z * dv.w;
                        m_reg[3].x += kv.w * dv.x; m_reg[3].y += kv.w * dv.y; m_reg[3].z += kv.w * dv.z; m_reg[3].w += kv.w * dv.w;
                    }
                    __syncthreads();
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i_row = ty * 4 + r;
            *(float4 *)(state + (u64)h * 16384 + i_row * 128 + j_base + tx * 4) = m_reg[r];
        }
    }

    extern "C" __global__ void qwen35_split_qg(const float *qg, float *q, float *g) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        int j = (i / 256) * 512 + i % 256;
        q[blockIdx.y * 2048 + i] = qg[blockIdx.y * 4096 + j];
        g[blockIdx.y * 2048 + i] = qg[blockIdx.y * 4096 + j + 256];
    }

    // Fuses qwen35_split_qg + head_norm(Q) + rotary_partial_neox(Q) + head_norm(K)
    // + rotary_partial_neox(K) + cache_kv(K, V) in 1 launch: grid=(10, n, 1), block=256.
    // Bit-for-bit IEEE-754 identical to the 6 unfused launches.
    __device__ __forceinline__ void qwen35_dense_prep_impl(
        const float *qg, const float *k_in, const float *v_in,
        const u8 *q_norm, const u8 *k_norm,
        float *q_out, float *g_out, float *keys, float *values,
        int position, float epsilon, float base) {
        __shared__ float rot_buf[64];
        int item = blockIdx.x; // 0..7: Q heads, 8..9: KV heads
        int tok = blockIdx.y;
        int i = threadIdx.x;   // 0..255
        int cur_pos = position + tok;

        if (item < 8) {
            u64 qg_base = ((u64)tok * 8 + item) * 512;
            u64 qo_base = ((u64)tok * 8 + item) * 256;
            float v = qg[qg_base + i];
            g_out[qo_base + i] = qg[qg_base + 256 + i];
            float inv = 1.0f / sqrtf(sum_block(v * v) / 256.0f + epsilon);
            v *= inv * reinterpret_cast<const float *>(q_norm)[i];
            if (i < 64) rot_buf[i] = v;
            __syncthreads();
            if (i < 32) {
                float angle = (float)cur_pos * powf(base, -(float)(2 * i) / 64.0f);
                float s = sinf(angle), c = cosf(angle);
                float u0 = rot_buf[i], v0 = rot_buf[i + 32];
                rot_buf[i] = u0 * c - v0 * s;
                rot_buf[i + 32] = u0 * s + v0 * c;
            }
            __syncthreads();
            if (i < 64) v = rot_buf[i];
            q_out[qo_base + i] = v;
        } else {
            int kh = item - 8;
            u64 in_base = ((u64)tok * 2 + kh) * 256;
            u64 kv_base = ((u64)cur_pos * 2 + kh) * 256;
            values[kv_base + i] = v_in[in_base + i];
            float v = k_in[in_base + i];
            float inv = 1.0f / sqrtf(sum_block(v * v) / 256.0f + epsilon);
            v *= inv * reinterpret_cast<const float *>(k_norm)[i];
            if (i < 64) rot_buf[i] = v;
            __syncthreads();
            if (i < 32) {
                float angle = (float)cur_pos * powf(base, -(float)(2 * i) / 64.0f);
                float s = sinf(angle), c = cosf(angle);
                float u0 = rot_buf[i], v0 = rot_buf[i + 32];
                rot_buf[i] = u0 * c - v0 * s;
                rot_buf[i + 32] = u0 * s + v0 * c;
            }
            __syncthreads();
            if (i < 64) v = rot_buf[i];
            keys[kv_base + i] = v;
        }
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_dense_prep(const float *qg, const float *k_in, const float *v_in,
                      const u8 *q_norm, const u8 *k_norm,
                      float *q_out, float *g_out, float *keys, float *values,
                      int position, float epsilon, float base) {
        qwen35_dense_prep_impl(qg, k_in, v_in, q_norm, k_norm, q_out, g_out, keys, values,
                               position, epsilon, base);
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_dense_prep_decode(const float *qg, const float *k_in, const float *v_in,
                             const u8 *q_norm, const u8 *k_norm,
                             float *q_out, float *g_out, float *keys, float *values,
                             const int *control, float epsilon, float base) {
        qwen35_dense_prep_impl(qg, k_in, v_in, q_norm, k_norm, q_out, g_out, keys, values,
                               control[1], epsilon, base);
    }

    // Parallel Causal FlashAttention for Qwen3.5 Dense Hybrid layers (HEADS=8, KV_HEADS=2, dim=256).
    // Grid: (2, ceil(tokens / 2), 1), Block: 256 threads (8 warps = 2 tokens x 4 GQA heads).
    // Replaces the O(T) host-launch loop above pos+n > 1024 with 1 parallel online-softmax launch.
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_attention_flash256(const float *q, const float *keys, const float *values,
                              float *output, int tokens, int first_count) {
        __shared__ __align__(16) float s_kv[32][260];
        const int kv_head = blockIdx.x;
        const int first_tok = blockIdx.y * 2;
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int local_tok = warp >> 2;
        const int g_idx = warp & 3;
        const int head = kv_head * 4 + g_idx;
        const int tok = first_tok + local_tok;
        const bool active = (tok < tokens);
        const int limit = active ? (first_count + tok) : 0;
        const int span = first_count + min(tokens - 1, first_tok + 1);

        float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            const float *qp = q + ((u64)tok * 8 + head) * 256 + lane * 8;
            q0 = *(const float4 *)qp;
            q1 = *(const float4 *)(qp + 4);
        }

        float m_max = -__int_as_float(0x7f800000);
        float l_sum = 0.0f;
        float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int base = 0; base < span; base += 32) {
            int n = min(32, span - base);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                int idx4 = tid + m * 256;
                int k_row = idx4 >> 6;
                int c4 = (idx4 & 63) << 2;
                float4 kv = (k_row < n)
                    ? *(const float4 *)(keys + ((u64)(base + k_row) * 2 + kv_head) * 256 + c4)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *(float4 *)&s_kv[k_row][c4] = kv;
            }
            __syncthreads();

            float p_lane = 0.0f;
            if (active && base < limit) {
                int keys_here = min(n, limit - base);
                float mine = -__int_as_float(0x7f800000);
                for (int u = 0; u < keys_here; ++u) {
                    float4 k0 = *(const float4 *)&s_kv[u][lane * 8];
                    float4 k1 = *(const float4 *)&s_kv[u][lane * 8 + 4];
                    float dot = q0.x * k0.x + q0.y * k0.y + q0.z * k0.z + q0.w * k0.w
                              + q1.x * k1.x + q1.y * k1.y + q1.z * k1.z + q1.w * k1.w;
                    dot = warp_sum(dot);
                    if (lane == u) mine = dot * 0.0625f;
                }
                float step_max = mine;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    step_max = fmaxf(step_max, __shfl_xor_sync(0xffffffffu, step_max, off));
                float m_new = fmaxf(m_max, step_max);
                float rescale = expf(m_max - m_new);
                p_lane = (lane < keys_here) ? expf(mine - m_new) : 0.0f;
                l_sum = l_sum * rescale + warp_sum(p_lane);
                acc0.x *= rescale; acc0.y *= rescale; acc0.z *= rescale; acc0.w *= rescale;
                acc1.x *= rescale; acc1.y *= rescale; acc1.z *= rescale; acc1.w *= rescale;
                m_max = m_new;
            }
            __syncthreads();

            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                int idx4 = tid + m * 256;
                int k_row = idx4 >> 6;
                int c4 = (idx4 & 63) << 2;
                float4 vv = (k_row < n)
                    ? *(const float4 *)(values + ((u64)(base + k_row) * 2 + kv_head) * 256 + c4)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *(float4 *)&s_kv[k_row][c4] = vv;
            }
            __syncthreads();

            if (active && base < limit) {
                int keys_here = min(n, limit - base);
                for (int u = 0; u < keys_here; ++u) {
                    float pu = __shfl_sync(0xffffffffu, p_lane, u);
                    float4 v0 = *(const float4 *)&s_kv[u][lane * 8];
                    float4 v1 = *(const float4 *)&s_kv[u][lane * 8 + 4];
                    acc0.x += pu * v0.x; acc0.y += pu * v0.y; acc0.z += pu * v0.z; acc0.w += pu * v0.w;
                    acc1.x += pu * v1.x; acc1.y += pu * v1.y; acc1.z += pu * v1.z; acc1.w += pu * v1.w;
                }
            }
            __syncthreads();
        }

        if (active) {
            float inv_l = 1.0f / l_sum;
            float *op = output + ((u64)tok * 8 + head) * 256 + lane * 8;
            *(float4 *)op = make_float4(acc0.x * inv_l, acc0.y * inv_l, acc0.z * inv_l, acc0.w * inv_l);
            *(float4 *)(op + 4) = make_float4(acc1.x * inv_l, acc1.y * inv_l, acc1.z * inv_l, acc1.w * inv_l);
        }
    }

    extern "C" __global__ void qwen35_gate(float *x, const float *gate, int silu) {
        int i = blockIdx.y * 2048 + blockIdx.x * blockDim.x + threadIdx.x;
        float g = gate[i];
        x[i] *= (silu ? g : 1.0f) / (1.0f + expf(-g));
    }

    extern "C" __global__ void qwen35_delta_norm(float *x, const u8 *weights, float epsilon) {
        x += blockIdx.x * 128;
        int i = threadIdx.x;
        float v = x[i];
        float rms = sqrtf(sum_block(v * v) / 128.0f + epsilon);
        x[i] = v / rms * reinterpret_cast<const float *>(weights)[i];
    }

    // Fused qwen35_delta_norm + SiLU gate (grid=(16 * tokens, 1, 1), block=128).
    // Bit-for-bit IEEE-754 identical to qwen35_delta_norm + qwen35_gate(silu=1).
    extern "C" __global__ void __launch_bounds__(128)
    qwen35_delta_norm_gate(float *x, const u8 *weights, const float *gate, float epsilon) {
        u64 off = (u64)blockIdx.x * 128;
        x += off;
        gate += off;
        int i = threadIdx.x;
        float v = x[i];
        float rms = sqrtf(sum_block(v * v) / 128.0f + epsilon);
        v = v / rms * reinterpret_cast<const float *>(weights)[i];
        float g = gate[i];
        x[i] = v * (g / (1.0f + expf(-g)));
    }

    // Fused residual + RMSNorm (grid=(tokens, 1, 1), block=256).
    // Bit-for-bit IEEE-754 identical to residual + normalize.
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_residual_norm(float *x, const float *projected, const u8 *w,
                         float *norm_out, int width, float epsilon) {
        u64 off = (u64)blockIdx.x * width;
        x += off;
        projected += off;
        norm_out += off;
        const int tid = threadIdx.x;
        if ((width & 3) == 0 && width <= 4096) {
            const int n4 = width >> 2;
            float4 *x4 = reinterpret_cast<float4 *>(x);
            const float4 *p4 = reinterpret_cast<const float4 *>(projected);
            const float4 *w4 = reinterpret_cast<const float4 *>(w);
            float4 *o4 = reinterpret_cast<float4 *>(norm_out);
            float4 buf[4];
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int i = tid + k * 256;
                if (i < n4) {
                    float4 vx = x4[i], vp = p4[i];
                    float4 v = make_float4(vx.x + vp.x, vx.y + vp.y, vx.z + vp.z, vx.w + vp.w);
                    x4[i] = v;
                    buf[k] = v;
                    sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                }
            }
            float inv = 1.0f / sqrtf(sum_block(sum) / (float)width + epsilon);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int i = tid + k * 256;
                if (i < n4) {
                    float4 v = buf[k], vw = w4[i];
                    o4[i] = make_float4(v.x * inv * vw.x, v.y * inv * vw.y,
                                        v.z * inv * vw.z, v.w * inv * vw.w);
                }
            }
            return;
        }
        float sum = 0.0f;
        for (int i = tid; i < width; i += 256) {
            float v = x[i] + projected[i];
            x[i] = v;
            sum += v * v;
        }
        float inv = 1.0f / sqrtf(sum_block(sum) / (float)width + epsilon);
        for (int i = tid; i < width; i += 256) {
            norm_out[i] = x[i] * inv * reinterpret_cast<const float *>(w)[i];
        }
    }

    // Fused single-token DeltaNet input projections + gates for f32-tiled / int8-fast decode:
    // Computes `qkv` (6144 rows Q5_K), `z` (2048 rows Q4_K), `alpha` (16 rows Q8_0 + softplus*a),
    // and `beta` (16 rows Q8_0 + sigmoid) in ONE launch: grid=(1028, 1, 1), block=256.
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_packed_delta_proj(
        const u8 *wqkv, const u8 *wz, const u8 *walpha, const u8 *wbeta,
        const u8 *dt, const u8 *ssm_a, const float *x,
        float *yqkv, float *yz, float *yalpha, float *ybeta, int width) {
        int lane = threadIdx.x & 31;
        int warp = threadIdx.x >> 5;
        int row = blockIdx.x * 8 + warp;
        if (row < 6144) {
            float sum = q5k_wide_row_part(wqkv, x, (u64)row * width, width, lane, 0, 1);
            if (lane == 0) yqkv[row] = sum;
        } else if (row < 8192) {
            int r = row - 6144;
            float sum = q4k_wide_row_part(wz, x, (u64)r * width, width, lane, 0, 1);
            if (lane == 0) yz[r] = sum;
        } else if (row < 8208) {
            int r = row - 8192;
            float sum = q8_0_row_part(walpha, x, (u64)r * width, width, lane, 0, 1);
            if (lane == 0) {
                float v = sum + reinterpret_cast<const float *>(dt)[r];
                float sp = v > 20.0f ? v : log1pf(expf(v));
                yalpha[r] = expf(sp * reinterpret_cast<const float *>(ssm_a)[r]);
            }
        } else if (row < 8224) {
            int r = row - 8208;
            float sum = q8_0_row_part(wbeta, x, (u64)r * width, width, lane, 0, 1);
            if (lane == 0) {
                ybeta[r] = 1.0f / (1.0f + expf(-sum));
            }
        }
    }

    // Fused prefill alpha (16 rows Q8_0) + beta (16 rows Q8_0) + DeltaNet gates (log or exp):
    // Grid: (4, ceil(tokens / 8), 1), Block: 256 (8 warps = 8 rows per block across 8 tokens).
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_alpha_beta_prefill(
        const u8 *walpha, const u8 *wbeta, const u8 *dt, const u8 *ssm_a,
        const float *x, float *yalpha, float *ybeta,
        int width, int tokens, int log_space) {
        int lane = threadIdx.x & 31;
        int warp = threadIdx.x >> 5;
        int row32 = blockIdx.x * 8 + warp; // 0..31 (0..15: alpha, 16..31: beta)
        int t0 = blockIdx.y * 8;
        int t_cnt = min(8, tokens - t0);
        if (row32 >= 32 || t_cnt <= 0) return;

        bool is_beta = (row32 >= 16);
        int r = row32 & 15;
        const u8 *w = is_beta ? wbeta : walpha;
        int num_blocks = width >> 5;
        const u8 *row_ptr = w + (u64)r * num_blocks * 34;
        int sub = lane >> 3;
        int elem = (lane & 7) << 2;

        float acc[8] = {};
        for (int b = sub; b < num_blocks; b += 4) {
            const u8 *p = row_ptr + (u64)b * 34;
            float d = half_value(p);
            unsigned short lo = *(const unsigned short *)(p + 2 + elem);
            unsigned short hi = *(const unsigned short *)(p + 4 + elem);
            float w0 = d * (float)(signed char)(lo & 0xff);
            float w1 = d * (float)(signed char)(lo >> 8);
            float w2 = d * (float)(signed char)(hi & 0xff);
            float w3 = d * (float)(signed char)(hi >> 8);
            int xcol = b * 32 + elem;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < t_cnt) {
                    float4 xv = __ldg((const float4 *)(x + (u64)(t0 + t) * width + xcol));
                    acc[t] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
                }
            }
        }
        float dt_r = is_beta ? 0.0f : reinterpret_cast<const float *>(dt)[r];
        float a_r = is_beta ? 0.0f : reinterpret_cast<const float *>(ssm_a)[r];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < t_cnt) {
                float sum = warp_sum(acc[t]);
                if (lane == 0) {
                    u64 idx = (u64)(t0 + t) * 16 + r;
                    if (is_beta) {
                        ybeta[idx] = 1.0f / (1.0f + expf(-sum));
                    } else {
                        float v = sum + dt_r;
                        float sp = v > 20.0f ? v : log1pf(expf(v));
                        float la = sp * a_r;
                        yalpha[idx] = log_space ? la : expf(la);
                    }
                }
            }
        }
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_hadamard(const float *src, float *dst, const u8 *signs_bytes,
                    int width, int has_signs, int block_size, int inverse,
                    int perm_hd, int perm_nk, int perm_rep) {
        __shared__ float smem[4096];
        const int blk = blockIdx.x;
        const int tok = blockIdx.y;
        const int tid = threadIdx.x;
        const int col_base = blk * block_size;
        const float *signs = has_signs ? reinterpret_cast<const float *>(signs_bytes) : nullptr;

        for (int i = tid; i < block_size; i += 256) {
            int col = col_base + i;
            int src_col = col;
            if (perm_rep > 1) {
                int d = col % perm_hd;
                int rk = col / perm_hd;
                int r = rk % perm_rep;
                int k = rk / perm_rep;
                src_col = (r * perm_nk + k) * perm_hd + d;
            }
            float val = src[(u64)tok * width + src_col];
            if (!inverse && signs != nullptr) {
                val *= signs[col];
            }
            smem[i] = val;
        }
        __syncthreads();

        const int half_blk = block_size >> 1;
        for (int len = 1; len < block_size; len <<= 1) {
            const int mask = len - 1;
            for (int pair = tid; pair < half_blk; pair += 256) {
                int j = ((pair & ~mask) << 1) | (pair & mask);
                float a = smem[j];
                float b = smem[j + len];
                smem[j] = a + b;
                smem[j + len] = a - b;
            }
            __syncthreads();
        }

        const float scale = rsqrtf((float)block_size);
        for (int i = tid; i < block_size; i += 256) {
            int col = col_base + i;
            float val = smem[i] * scale;
            if (inverse && signs != nullptr) {
                val *= signs[col];
            }
            dst[(u64)tok * width + col] = val;
        }
    }

    // Fused (optional sigmoid gate +) prism.hadamard forward rotation + Q8_1 quantization:
    // Grid: (width / block_size, tokens, 1), Block: 256 (`block_size >= 32` power of 2).
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_hadamard_q8_1(const float *src, const float *gate_ptr, int apply_sigmoid_gate,
                         float *dst_f32, int write_f32, dp4a_q8_1 *dst_q8,
                         const u8 *signs_bytes, int width, int has_signs, int block_size,
                         int perm_hd, int perm_nk, int perm_rep) {
        __shared__ float smem[4096];
        const int blk = blockIdx.x;
        const int tok = blockIdx.y;
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int col_base = blk * block_size;
        const float *signs = has_signs ? reinterpret_cast<const float *>(signs_bytes) : nullptr;

        for (int i = tid; i < block_size; i += 256) {
            int col = col_base + i;
            int src_col = col;
            if (perm_rep > 1) {
                int d = col % perm_hd;
                int rk = col / perm_hd;
                int r = rk % perm_rep;
                int k = rk / perm_rep;
                src_col = (r * perm_nk + k) * perm_hd + d;
            }
            u64 s_idx = (u64)tok * width + src_col;
            float val = src[s_idx];
            if (apply_sigmoid_gate) {
                float g = gate_ptr[s_idx];
                val *= 1.0f / (1.0f + expf(-g));
            }
            if (signs != nullptr) {
                val *= signs[col];
            }
            smem[i] = val;
        }
        __syncthreads();

        const int half_blk = block_size >> 1;
        for (int len = 1; len < block_size; len <<= 1) {
            const int mask = len - 1;
            for (int pair = tid; pair < half_blk; pair += 256) {
                int j = ((pair & ~mask) << 1) | (pair & mask);
                float a = smem[j];
                float b = smem[j + len];
                smem[j] = a + b;
                smem[j + len] = a - b;
            }
            __syncthreads();
        }

        const float scale = rsqrtf((float)block_size);
        const int n_q8 = block_size >> 5;
        const u64 tok_q8_base = (u64)tok * (width >> 5) + (col_base >> 5);
        for (int b = warp; b < n_q8; b += 8) {
            int local_i = (b << 5) + lane;
            float val = smem[local_i] * scale;
            if (write_f32) {
                dst_f32[(u64)tok * width + col_base + local_i] = val;
            }
            store_dp4a_q8_1_warp(dst_q8, tok_q8_base + b, val, lane, nullptr);
        }
    }

    // Fused Dense attention sigmoid/SiLU gate + Q8_1 quantization (when `!output_rot`):
    // Grid: (ceil(row_width / 256), tokens, 1), Block: 256 (`row_width % 32 == 0`).
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_gate_quantize_q8_1(float *x, const float *gate, dp4a_q8_1 *dst_q8,
                              int row_width, int silu) {
        int col = blockIdx.x * 256 + threadIdx.x;
        int lane = threadIdx.x & 31;
        int blk_in_row = (blockIdx.x * 256 + (threadIdx.x & ~31)) >> 5;
        if ((blk_in_row << 5) >= row_width) return;
        float val = 0.0f;
        if (col < row_width) {
            u64 idx = (u64)blockIdx.y * row_width + col;
            float g = gate[idx];
            val = x[idx] * ((silu ? g : 1.0f) / (1.0f + expf(-g)));
            x[idx] = val;
        }
        u64 q8_blk = (u64)blockIdx.y * (row_width >> 5) + blk_in_row;
        store_dp4a_q8_1_warp(dst_q8, q8_blk, val, lane, nullptr);
    }

    // Fused per-head DeltaNet RMSNorm + SiLU(gate) + Q8_1 quantization (when `!ssm_out_rot`, `state_dim % 32 == 0`):
    // Grid: (v_heads * tokens, 1, 1), Block: min(256, state_dim).
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_delta_norm_gate_q8_1(float *x, const u8 *weights, const float *gate,
                                dp4a_q8_1 *dst_q8, int state_dim, float epsilon) {
        u64 off = (u64)blockIdx.x * state_dim;
        x += off;
        gate += off;
        dst_q8 += (u64)blockIdx.x * (state_dim >> 5);
        int tid = threadIdx.x;
        int lane = tid & 31;
        int warp = tid >> 5;
        float sq = 0.0f;
        for (int i = tid; i < state_dim; i += blockDim.x) {
            float v = x[i];
            sq += v * v;
        }
        float inv = 1.0f / sqrtf(sum_block(sq) / (float)state_dim + epsilon);
        const float *w = reinterpret_cast<const float *>(weights);
        for (int base = warp * 32; base < state_dim; base += blockDim.x) {
            int i = base + lane;
            float v = x[i] * inv * w[i];
            float g = gate[i];
            float val = v * (g / (1.0f + expf(-g)));
            x[i] = val;
            store_dp4a_q8_1_warp(dst_q8, (u64)(base >> 5), val, lane, nullptr);
        }
    }

    // Fused per-head DeltaNet RMSNorm + SiLU(gate) + Hadamard + Q8_1 quantization
    // (`perm_rep <= 1`, `state_dim % 32 == 0`, `block_size >= state_dim`, `block_size % state_dim == 0`):
    // Grid: (inner / block_size, tokens, 1), Block: 256.
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_delta_norm_gate_hadamard_q8_1(
        const float *attended, const u8 *norm_bytes, const float *gate_ptr,
        float *dst_f32, int write_f32, dp4a_q8_1 *dst_q8,
        const u8 *signs_bytes, int inner, int state_dim,
        int has_signs, int block_size, float epsilon) {
        __shared__ float smem[4096];
        const int blk = blockIdx.x;
        const int tok = blockIdx.y;
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int col_base = blk * block_size;
        const int heads_in_blk = block_size / state_dim;
        const float *att_tok = attended + (u64)tok * inner + col_base;
        const float *gate_tok = gate_ptr + (u64)tok * inner + col_base;
        const float *nw = reinterpret_cast<const float *>(norm_bytes);
        const float *signs = has_signs
            ? reinterpret_cast<const float *>(signs_bytes) + col_base
            : nullptr;

        for (int lh = warp; lh < heads_in_blk; lh += 8) {
            int h_off = lh * state_dim;
            float sq = 0.0f;
            for (int i = lane; i < state_dim; i += 32) {
                float v = att_tok[h_off + i];
                sq += v * v;
            }
            sq = warp_sum(sq);
            float inv = 1.0f / sqrtf(sq / (float)state_dim + epsilon);
            for (int i = lane; i < state_dim; i += 32) {
                float v = att_tok[h_off + i] * inv * nw[i];
                float g = gate_tok[h_off + i];
                float val = v * (g / (1.0f + expf(-g)));
                if (signs != nullptr) val *= signs[h_off + i];
                smem[h_off + i] = val;
            }
        }
        __syncthreads();

        const int half_blk = block_size >> 1;
        for (int len = 1; len < block_size; len <<= 1) {
            const int mask = len - 1;
            for (int pair = tid; pair < half_blk; pair += 256) {
                int j = ((pair & ~mask) << 1) | (pair & mask);
                float a = smem[j];
                float b = smem[j + len];
                smem[j] = a + b;
                smem[j + len] = a - b;
            }
            __syncthreads();
        }

        const float scale = rsqrtf((float)block_size);
        const int n_q8 = block_size >> 5;
        const u64 tok_q8_base = (u64)tok * (inner >> 5) + (col_base >> 5);
        for (int b = warp; b < n_q8; b += 8) {
            int local_i = (b << 5) + lane;
            float val = smem[local_i] * scale;
            if (write_f32) {
                dst_f32[(u64)tok * inner + col_base + local_i] = val;
            }
            store_dp4a_q8_1_warp(dst_q8, tok_q8_base + b, val, lane, nullptr);
        }
    }

    // Fused residual + RMSNorm + Q8_1 quantization (no Hadamard, `width % 32 == 0`):
    // Grid: (tokens, 1, 1), Block: 256.
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_residual_norm_q8_1(float *x, const float *projected, const u8 *w,
                              float *norm_out, dp4a_q8_1 *norm_q8,
                              int width, float epsilon) {
        u64 off = (u64)blockIdx.x * width;
        x += off;
        projected += off;
        norm_out += off;
        norm_q8 += (u64)blockIdx.x * (width >> 5);
        int tid = threadIdx.x;
        if ((width & 31) == 0 && width <= 4096) {
            const int n4 = width >> 2;
            const int s_lane = tid & 7;
            float4 *x4 = reinterpret_cast<float4 *>(x);
            const float4 *p4 = reinterpret_cast<const float4 *>(projected);
            const float4 *w4 = reinterpret_cast<const float4 *>(w);
            float4 *o4 = reinterpret_cast<float4 *>(norm_out);
            float4 buf[4];
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int i = tid + k * 256;
                if (i < n4) {
                    float4 vx = x4[i], vp = p4[i];
                    float4 v = make_float4(vx.x + vp.x, vx.y + vp.y, vx.z + vp.z, vx.w + vp.w);
                    x4[i] = v;
                    buf[k] = v;
                    sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                }
            }
            float inv = 1.0f / sqrtf(sum_block(sum) / (float)width + epsilon);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int i = tid + k * 256;
                if (i < n4) {
                    float4 v = buf[k], vw = w4[i];
                    float4 nv = make_float4(v.x * inv * vw.x, v.y * inv * vw.y,
                                            v.z * inv * vw.z, v.w * inv * vw.w);
                    o4[i] = nv;
                    float amax = fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)),
                                       fmaxf(fabsf(nv.z), fabsf(nv.w)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    float d = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
                    float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
                    int q0 = max(-127, min(127, __float2int_rn(nv.x * inv_d)));
                    int q1 = max(-127, min(127, __float2int_rn(nv.y * inv_d)));
                    int q2 = max(-127, min(127, __float2int_rn(nv.z * inv_d)));
                    int q3 = max(-127, min(127, __float2int_rn(nv.w * inv_d)));
                    int blk = i >> 3;
                    norm_q8[blk].qs4[s_lane] = (int)(((unsigned int)(q0 & 0xff))
                                                   | ((unsigned int)(q1 & 0xff) << 8)
                                                   | ((unsigned int)(q2 & 0xff) << 16)
                                                   | ((unsigned int)(q3 & 0xff) << 24));
                    int sq = q0 + q1 + q2 + q3;
                    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
                    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
                    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
                    if (s_lane == 0) {
                        norm_q8[blk].d = d;
                        norm_q8[blk].sum_q = sq;
                    }
                }
            }
            return;
        }
        int lane = tid & 31;
        int warp = tid >> 5;
        float sum = 0.0f;
        for (int i = tid; i < width; i += 256) {
            float v = x[i] + projected[i];
            x[i] = v;
            sum += v * v;
        }
        float inv = 1.0f / sqrtf(sum_block(sum) / (float)width + epsilon);
        const float *wf = reinterpret_cast<const float *>(w);
        for (int base = warp * 32; base < width; base += 256) {
            int i = base + lane;
            float val = x[i] * inv * wf[i];
            norm_out[i] = val;
            store_dp4a_q8_1_warp(norm_q8, (u64)(base >> 5), val, lane, nullptr);
        }
    }

    // Single-CTA fused (optional residual +) RMSNorm + Hadamard + Q8_1 quantization
    // for `width <= 4096`, `block_size >= 32`, `width % block_size == 0`:
    // Grid: (tokens, 1, 1), Block: 256. Eliminates 2 kernel launches + global memory roundtrips!
    template<bool HasResidual>
    __device__ __forceinline__ void qwen35_norm_hadamard_q8_1_impl(
        float *x, const float *projected, const u8 *w,
        float *norm_out, dp4a_q8_1 *norm_q8, int write_norm_q8,
        float *rot_f32, int write_rot_f32, dp4a_q8_1 *rot_q8,
        const u8 *signs_bytes, int width, int has_signs, int block_size, float epsilon) {
        __shared__ float smem[4096];
        u64 off = (u64)blockIdx.x * width;
        x += off;
        if constexpr (HasResidual) projected += off;
        norm_out += off;
        if (write_rot_f32) rot_f32 += off;
        u64 tok_q8 = (u64)blockIdx.x * (width >> 5);
        if (write_norm_q8) norm_q8 += tok_q8;
        rot_q8 += tok_q8;

        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        float sum = 0.0f;
        for (int i = tid; i < width; i += 256) {
            float v = x[i];
            if constexpr (HasResidual) {
                v += projected[i];
                x[i] = v;
            }
            sum += v * v;
        }
        float inv = 1.0f / sqrtf(sum_block(sum) / (float)width + epsilon);
        const float *wf = reinterpret_cast<const float *>(w);
        const float *signs = has_signs ? reinterpret_cast<const float *>(signs_bytes) : nullptr;

        for (int base = warp * 32; base < width; base += 256) {
            int i = base + lane;
            float nval = x[i] * inv * wf[i];
            norm_out[i] = nval;
            if (write_norm_q8) {
                store_dp4a_q8_1_warp(norm_q8, (u64)(base >> 5), nval, lane, nullptr);
            }
            smem[i] = (signs != nullptr) ? (nval * signs[i]) : nval;
        }
        __syncthreads();

        const int half_w = width >> 1;
        for (int len = 1; len < block_size; len <<= 1) {
            const int mask = len - 1;
            for (int pair = tid; pair < half_w; pair += 256) {
                int j = ((pair & ~mask) << 1) | (pair & mask);
                float a = smem[j];
                float b = smem[j + len];
                smem[j] = a + b;
                smem[j + len] = a - b;
            }
            __syncthreads();
        }

        const float scale = rsqrtf((float)block_size);
        for (int base = warp * 32; base < width; base += 256) {
            int i = base + lane;
            float hval = smem[i] * scale;
            if (write_rot_f32) rot_f32[i] = hval;
            store_dp4a_q8_1_warp(rot_q8, (u64)(base >> 5), hval, lane, nullptr);
        }
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_norm_hadamard_q8_1(
        float *x, const u8 *w,
        float *norm_out, dp4a_q8_1 *norm_q8, int write_norm_q8,
        float *rot_f32, int write_rot_f32, dp4a_q8_1 *rot_q8,
        const u8 *signs_bytes, int width, int has_signs, int block_size, float epsilon) {
        qwen35_norm_hadamard_q8_1_impl<false>(
            x, nullptr, w, norm_out, norm_q8, write_norm_q8,
            rot_f32, write_rot_f32, rot_q8, signs_bytes, width, has_signs, block_size, epsilon);
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_residual_norm_hadamard_q8_1(
        float *x, const float *projected, const u8 *w,
        float *norm_out, dp4a_q8_1 *norm_q8, int write_norm_q8,
        float *rot_f32, int write_rot_f32, dp4a_q8_1 *rot_q8,
        const u8 *signs_bytes, int width, int has_signs, int block_size, float epsilon) {
        qwen35_norm_hadamard_q8_1_impl<true>(
            x, projected, w, norm_out, norm_q8, write_norm_q8,
            rot_f32, write_rot_f32, rot_q8, signs_bytes, width, has_signs, block_size, epsilon);
    }

    __device__ __forceinline__ float qwen35_f32_row_part_any(
        const u8 *w, int kind, const float *x, u64 offset, int width, int lane) {
        if (kind == 42 && width % 64 == 0) return q2_0_row_part(w, x, offset, width, lane, 0, 1);
        if (kind == 8 && width % 32 == 0) return q8_0_row_part(w, x, offset, width, lane, 0, 1);
        if (kind == 12 && width % 256 == 0) return q4k_wide_row_part(w, x, offset, width, lane, 0, 1);
        if (kind == 13 && width % 256 == 0) return q5k_wide_row_part(w, x, offset, width, lane, 0, 1);
        if (kind == 14 && width % 256 == 0) return q6k_wide_row_part(w, x, offset, width, lane, 0, 1);
        if (kind == 30 && width % 8 == 0) return bf16_wide_row_part(w, x, offset, width, lane, 0, 1);
        if (kind == 1 && width % 256 == 0) return f16_wide_row_part(w, x, offset, width, lane, 0, 1);
        if (kind == 0 && width % 128 == 0) return f32_wide_row_part(w, x, offset, width, lane, 0, 1);
        switch (kind) {
            case 0: return warp_scalar_row<0>(w, x, offset, width, lane, 0, 1);
            case 1: return warp_scalar_row<1>(w, x, offset, width, lane, 0, 1);
            case 30: return warp_scalar_row<30>(w, x, offset, width, lane, 0, 1);
            default: return __int_as_float(0x7fffffff);
        }
    }

    // Generalized fused DeltaNet single-token projections + softplus/sigmoid gates:
    // Fuses `qkv` (`channels` rows) + `z` (`inner` rows) + `alpha` (`v_heads` rows + dt/ssm_a)
    // + `beta` (`v_heads` rows + sigmoid) in ONE launch across ANY width % 64 == 0, ANY mixed
    // quantization kinds (Q2_0, Q8_0, Q4_K, Q5_K, Q6_K, F32, BF16, F16), and ANY per-tensor
    // Hadamard rotation flags! Stages `s_x` in shared memory when all 8 warps in the CTA share
    // the same Q8_1 activation buffer (`width <= 10,240`).
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_packed_delta_proj_v2(
        const u8 *wqkv, int qkv_kind, int qkv_rot,
        const u8 *wz, int z_kind, int z_rot,
        const u8 *walpha, int alpha_kind, int alpha_rot,
        const u8 *wbeta, int beta_kind, int beta_rot,
        const u8 *dt, const u8 *ssm_a,
        const float *x_norm_f32, const dp4a_q8_1 *x_norm_q8,
        const float *x_rot_f32, const dp4a_q8_1 *x_rot_q8,
        float *yqkv, float *yz, float *yalpha, float *ybeta,
        int width, int channels, int inner, int v_heads, int use_q8) {
        __shared__ __align__(16) dp4a_q8_1 s_x[320];
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int base_row = blockIdx.x * 8;
        const int row = base_row + warp;
        const int total = channels + inner + 2 * v_heads;

        const dp4a_q8_1 *staged_q8 = nullptr;
        int staged_rot = -1;
        if (use_q8 && width <= 10240 && (width & 31) == 0) {
            bool qkv_q8 = (qkv_kind == 42) || (qkv_kind == 8 && width >= 256);
            bool z_q8 = (z_kind == 42) || (z_kind == 8 && width >= 256);
            if (base_row + 8 <= channels && qkv_q8) {
                staged_rot = qkv_rot;
            } else if (base_row >= channels && base_row + 8 <= channels + inner && z_q8) {
                staged_rot = z_rot;
            } else if (base_row + 8 <= channels + inner && qkv_rot == z_rot && (qkv_q8 || z_q8)) {
                staged_rot = qkv_rot;
            }
            if (staged_rot >= 0) {
                const dp4a_q8_1 *src_q8 = staged_rot ? x_rot_q8 : x_norm_q8;
                int n_u2 = (width >> 5) * 5;
                const uint2 *src2 = reinterpret_cast<const uint2 *>(src_q8);
                uint2 *dst2 = reinterpret_cast<uint2 *>(s_x);
                for (int i = threadIdx.x; i < n_u2; i += 256) {
                    dst2[i] = __ldg(src2 + i);
                }
                __syncthreads();
                staged_q8 = s_x;
            }
        }

        if (row >= total) return;

        const u8 *w = wqkv;
        int kind = qkv_kind;
        int is_rot = qkv_rot;
        int local = row;
        int seg = 0; // 0: qkv, 1: z, 2: alpha, 3: beta
        if (row >= channels + inner + v_heads) {
            w = wbeta; kind = beta_kind; is_rot = beta_rot;
            local = row - (channels + inner + v_heads); seg = 3;
        } else if (row >= channels + inner) {
            w = walpha; kind = alpha_kind; is_rot = alpha_rot;
            local = row - (channels + inner); seg = 2;
        } else if (row >= channels) {
            w = wz; kind = z_kind; is_rot = z_rot;
            local = row - channels; seg = 1;
        }

        const float *in_f32 = is_rot ? x_rot_f32 : x_norm_f32;
        float sum;
        if (use_q8) {
            const dp4a_q8_1 *in_q8 = (staged_rot == is_rot && staged_q8 != nullptr)
                ? staged_q8
                : (is_rot ? x_rot_q8 : x_norm_q8);
            sum = mixed_q8_1_row_part(w, kind, in_f32, in_q8, (u64)local * width, width, lane, 0, 1);
        } else {
            sum = qwen35_f32_row_part_any(w, kind, in_f32, (u64)local * width, width, lane);
        }

        if (lane == 0) {
            if (seg == 0) {
                yqkv[local] = sum;
            } else if (seg == 1) {
                yz[local] = sum;
            } else if (seg == 2) {
                float v = sum + reinterpret_cast<const float *>(dt)[local];
                float sp = v > 20.0f ? v : log1pf(expf(v));
                yalpha[local] = expf(sp * reinterpret_cast<const float *>(ssm_a)[local]);
            } else {
                ybeta[local] = 1.0f / (1.0f + expf(-sum));
            }
        }
    }

    // Multi-token Q2_0 / Q8_0 x Q8_1 prefill tile kernel (`1 <= t_cnt <= 8` per blockIdx.y):
    // Grid: (ceil(rows / 8), ceil(tokens / 8), 1), Block: 256 (8 warps = 8 rows x 8 tokens).
    // Reads each Q2_0 / Q8_0 weight block ONCE across up to 8 prompt tokens using hardware dp4a!
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_matvec_q8_1_tile8(
        const u8 *w, int kind, const dp4a_q8_1 *x_q8, float *y,
        int width, int rows, int tokens) {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int row = blockIdx.x * 8 + warp;
        const int t0 = blockIdx.y * 8;
        const int t_cnt = min(8, tokens - t0);
        if (row >= rows || t_cnt <= 0) return;

        const int q8_stride = width >> 5;
        const dp4a_q8_1 *x_base = x_q8 + (u64)t0 * q8_stride;
        float acc[8] = {};

        if (kind == 42) {
            const int num_blocks = width >> 6;
            const u8 *row_ptr = w + ((u64)row * num_blocks) * 18;
            const int sub = lane >> 3;
            const int l8 = lane & 7;
            const int half = l8 >> 2;
            const int pair = l8 & 3;
            for (int b = sub; b < num_blocks; b += 4) {
                const u8 *p = row_ptr + (u64)b * 18;
                float d_w = half_value_bits(__ldg((const unsigned short *)p));
                unsigned int qs16 = __ldg((const unsigned short *)(p + 2 + 2 * l8));
                unsigned int q0 = qs16 & 0xffu;
                unsigned int q1 = qs16 >> 8;
                unsigned int u4_lo = (q0 | (q0 << 6) | (q0 << 12) | (q0 << 18)) & 0x03030303u;
                unsigned int u4_hi = (q1 | (q1 << 6) | (q1 << 12) | (q1 << 18)) & 0x03030303u;
                int x_blk = 2 * b + half;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < t_cnt) {
                        const dp4a_q8_1 &xb = x_base[(u64)t * q8_stride + x_blk];
                        int2 xv = *(const int2 *)&xb.qs4[2 * pair];
                        int dot = palito_dp4a_u8s8(u4_lo, xv.x, 0);
                        dot = palito_dp4a_u8s8(u4_hi, xv.y, dot);
                        int diff = dot - (pair == 0 ? xb.sum_q : 0);
                        acc[t] += (d_w * xb.d) * (float)diff;
                    }
                }
            }
        } else {
            const int num_blocks = width >> 5;
            const u8 *row_ptr = w + ((u64)row * num_blocks) * 34;
            const int sub = lane >> 2;
            const int pair = lane & 3;
            const int elem = pair << 3;
            for (int b = sub; b < num_blocks; b += 8) {
                const u8 *p = row_ptr + (u64)b * 34;
                float d_w = half_value_bits(__ldg((const unsigned short *)p));
                const unsigned short *wp = (const unsigned short *)(p + 2 + elem);
                int w_lo = (int)((unsigned int)__ldg(wp) | ((unsigned int)__ldg(wp + 1) << 16));
                int w_hi = (int)((unsigned int)__ldg(wp + 2) | ((unsigned int)__ldg(wp + 3) << 16));
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < t_cnt) {
                        const dp4a_q8_1 &xb = x_base[(u64)t * q8_stride + b];
                        int2 xv = *(const int2 *)&xb.qs4[2 * pair];
                        int dot = palito_dp4a_s8(w_lo, xv.x, 0);
                        dot = palito_dp4a_s8(w_hi, xv.y, dot);
                        acc[t] += (d_w * xb.d) * (float)dot;
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < t_cnt) {
                float sum = warp_sum(acc[t]);
                if (lane == 0) {
                    y[(u64)(t0 + t) * rows + row] = sum;
                }
            }
        }
    }

    // Fused multi-token gate + up + SwiGLU prefill tile kernel (`1 <= t_cnt <= 8` per blockIdx.y)
    // for Q2_0 (kind 42) and Q8_0 (kind 8) when `gate_kind == up_kind`:
    // Grid: (ceil(rows / 8), ceil(tokens / 8), 1), Block: 256.
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_gate_up_q8_1_tile8(
        const u8 *gate, const u8 *up, int kind, const dp4a_q8_1 *x_q8, float *y,
        int width, int rows, int tokens) {
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int row = blockIdx.x * 8 + warp;
        const int t0 = blockIdx.y * 8;
        const int t_cnt = min(8, tokens - t0);
        if (row >= rows || t_cnt <= 0) return;

        const int q8_stride = width >> 5;
        const dp4a_q8_1 *x_base = x_q8 + (u64)t0 * q8_stride;
        float g_acc[8] = {}, u_acc[8] = {};

        if (kind == 42) {
            const int num_blocks = width >> 6;
            const u8 *g_ptr = gate + ((u64)row * num_blocks) * 18;
            const u8 *u_ptr = up + ((u64)row * num_blocks) * 18;
            const int sub = lane >> 3;
            const int l8 = lane & 7;
            const int half = l8 >> 2;
            const int pair = l8 & 3;
            for (int b = sub; b < num_blocks; b += 4) {
                const u8 *gp = g_ptr + (u64)b * 18;
                const u8 *up_p = u_ptr + (u64)b * 18;
                float gd_w = half_value_bits(__ldg((const unsigned short *)gp));
                float ud_w = half_value_bits(__ldg((const unsigned short *)up_p));
                unsigned int gq16 = __ldg((const unsigned short *)(gp + 2 + 2 * l8));
                unsigned int uq16 = __ldg((const unsigned short *)(up_p + 2 + 2 * l8));
                unsigned int gq0 = gq16 & 0xffu, gq1 = gq16 >> 8;
                unsigned int uq0 = uq16 & 0xffu, uq1 = uq16 >> 8;
                unsigned int gu_lo = (gq0 | (gq0 << 6) | (gq0 << 12) | (gq0 << 18)) & 0x03030303u;
                unsigned int gu_hi = (gq1 | (gq1 << 6) | (gq1 << 12) | (gq1 << 18)) & 0x03030303u;
                unsigned int uu_lo = (uq0 | (uq0 << 6) | (uq0 << 12) | (uq0 << 18)) & 0x03030303u;
                unsigned int uu_hi = (uq1 | (uq1 << 6) | (uq1 << 12) | (uq1 << 18)) & 0x03030303u;
                int x_blk = 2 * b + half;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < t_cnt) {
                        const dp4a_q8_1 &xb = x_base[(u64)t * q8_stride + x_blk];
                        int2 xv = *(const int2 *)&xb.qs4[2 * pair];
                        int s_sub = (pair == 0 ? xb.sum_q : 0);
                        int g_dot = palito_dp4a_u8s8(gu_hi, xv.y, palito_dp4a_u8s8(gu_lo, xv.x, 0)) - s_sub;
                        int u_dot = palito_dp4a_u8s8(uu_hi, xv.y, palito_dp4a_u8s8(uu_lo, xv.x, 0)) - s_sub;
                        g_acc[t] += (gd_w * xb.d) * (float)g_dot;
                        u_acc[t] += (ud_w * xb.d) * (float)u_dot;
                    }
                }
            }
        } else {
            const int num_blocks = width >> 5;
            const u8 *g_ptr = gate + ((u64)row * num_blocks) * 34;
            const u8 *u_ptr = up + ((u64)row * num_blocks) * 34;
            const int sub = lane >> 2;
            const int pair = lane & 3;
            const int elem = pair << 3;
            for (int b = sub; b < num_blocks; b += 8) {
                const u8 *gp = g_ptr + (u64)b * 34;
                const u8 *up_p = u_ptr + (u64)b * 34;
                float gd_w = half_value_bits(__ldg((const unsigned short *)gp));
                float ud_w = half_value_bits(__ldg((const unsigned short *)up_p));
                const unsigned short *gwp = (const unsigned short *)(gp + 2 + elem);
                const unsigned short *uwp = (const unsigned short *)(up_p + 2 + elem);
                int gw_lo = (int)((unsigned int)__ldg(gwp) | ((unsigned int)__ldg(gwp + 1) << 16));
                int gw_hi = (int)((unsigned int)__ldg(gwp + 2) | ((unsigned int)__ldg(gwp + 3) << 16));
                int uw_lo = (int)((unsigned int)__ldg(uwp) | ((unsigned int)__ldg(uwp + 1) << 16));
                int uw_hi = (int)((unsigned int)__ldg(uwp + 2) | ((unsigned int)__ldg(uwp + 3) << 16));
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < t_cnt) {
                        const dp4a_q8_1 &xb = x_base[(u64)t * q8_stride + b];
                        int2 xv = *(const int2 *)&xb.qs4[2 * pair];
                        int g_dot = palito_dp4a_s8(gw_hi, xv.y, palito_dp4a_s8(gw_lo, xv.x, 0));
                        int u_dot = palito_dp4a_s8(uw_hi, xv.y, palito_dp4a_s8(uw_lo, xv.x, 0));
                        g_acc[t] += (gd_w * xb.d) * (float)g_dot;
                        u_acc[t] += (ud_w * xb.d) * (float)u_dot;
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < t_cnt) {
                float gv = warp_sum(g_acc[t]);
                float uv = warp_sum(u_acc[t]);
                if (lane == 0) {
                    y[(u64)(t0 + t) * rows + row] = (gv / (1.0f + expf(-gv))) * uv;
                }
            }
        }
    }

    extern "C" __global__ void __launch_bounds__(128)
    qwen35_conv_l2_gqa(float *qkv, float *history, const u8 *weights,
                       int k_heads, int channels, int tokens, float epsilon) {
        int b = blockIdx.x;
        int i = threadIdx.x;
        int channel = b * 128 + i;
        float4 wf = reinterpret_cast<const float4 *>(weights)[channel];
        float *hp = history + (u64)channel * 3;
        float h0 = hp[0], h1 = hp[1], h2 = hp[2];
        int qk_blocks = 2 * k_heads;
        for (int t = 0; t < tokens; ++t) {
            u64 idx = (u64)t * channels + channel;
            float x = qkv[idx];
            float y = h0 * wf.x + h1 * wf.y + h2 * wf.z + x * wf.w;
            h0 = h1;
            h1 = h2;
            h2 = x;
            float val = y / (1.0f + expf(-y));
            if (b < qk_blocks) {
                float sq_sum = sum_block(val * val);
                __syncthreads();
                val = val / sqrtf(sq_sum + epsilon);
            }
            qkv[idx] = val;
        }
        hp[0] = h0;
        hp[1] = h1;
        hp[2] = h2;
    }

    // Token-parallel prefill form of qwen35_conv_l2_gqa (kernel 4, state 128): chunk c of
    // `chunk` tokens starts from halo[c] = the raw inputs of its 3 preceding tokens
    // (chunk 0: the conv history), saved by qwen35_conv_halo before any chunk is
    // overwritten in place. grid = (2 * k_heads + v_heads, chunks), block = 128.
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_conv_halo(const float *qkv, const float *history, float *halo, int channels,
                     int tokens, int chunk) {
        int channel = blockIdx.x * blockDim.x + threadIdx.x;
        int c = blockIdx.y;
        if (channel >= channels) return;
        float *dst = halo + (u64)c * 3 * channels + channel;
        for (int k = 0; k < 3; ++k) {
            int t = c * chunk - 3 + k;
            dst[(u64)k * channels] = t >= 0 ? qkv[(u64)t * channels + channel]
                                            : history[(u64)channel * 3 + (3 + t)];
        }
    }

    extern "C" __global__ void __launch_bounds__(128)
    qwen35_conv_l2_chunk(float *qkv, float *history, const u8 *weights, const float *halo,
                         int k_heads, int channels, int tokens, int chunk, float epsilon) {
        int b = blockIdx.x;
        int c = blockIdx.y;
        int channel = b * 128 + threadIdx.x;
        float4 wf = reinterpret_cast<const float4 *>(weights)[channel];
        const float *hp = halo + (u64)c * 3 * channels + channel;
        float h0 = hp[0], h1 = hp[(u64)channels], h2 = hp[2 * (u64)channels];
        int qk_blocks = 2 * k_heads;
        int t_end = min(tokens, (c + 1) * chunk);
        for (int t = c * chunk; t < t_end; ++t) {
            u64 idx = (u64)t * channels + channel;
            float x = qkv[idx];
            float y = h0 * wf.x + h1 * wf.y + h2 * wf.z + x * wf.w;
            h0 = h1;
            h1 = h2;
            h2 = x;
            float val = y / (1.0f + expf(-y));
            if (b < qk_blocks) {
                float sq_sum = sum_block(val * val);
                __syncthreads();
                val = val / sqrtf(sq_sum + epsilon);
            }
            qkv[idx] = val;
        }
        if (t_end == tokens) {
            float *out = history + (u64)channel * 3;
            out[0] = h0;
            out[1] = h1;
            out[2] = h2;
        }
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_conv_general(float *qkv, float *history, const u8 *weights,
                        int channels, int kernel, int tokens) {
        int channel = blockIdx.x * blockDim.x + threadIdx.x;
        if (channel >= channels) return;
        const float *w = reinterpret_cast<const float *>(weights) + (u64)channel * kernel;
        float *h = history + (u64)channel * (kernel - 1);
        for (int t = 0; t < tokens; ++t) {
            u64 idx = (u64)t * channels + channel;
            float x = qkv[idx];
            float y = x * w[kernel - 1];
            for (int k = 0; k < kernel - 1; ++k) {
                y += h[k] * w[k];
            }
            for (int k = 0; k < kernel - 2; ++k) {
                h[k] = h[k + 1];
            }
            h[kernel - 2] = x;
            qkv[idx] = y / (1.0f + expf(-y));
        }
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_l2_general(float *qkv, int channels, int state_dim, float epsilon) {
        float *head = qkv + (u64)blockIdx.y * channels + (u64)blockIdx.x * state_dim;
        float sq = 0.0f;
        for (int i = threadIdx.x; i < state_dim; i += blockDim.x) {
            float x = head[i];
            sq += x * x;
        }
        float inv = 1.0f / sqrtf(sum_block(sq) + epsilon);
        for (int i = threadIdx.x; i < state_dim; i += blockDim.x) {
            head[i] *= inv;
        }
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_delta_gates_gqa(float *alpha, float *beta, const u8 *dt, const u8 *a,
                           int v_heads, int log_space) {
        alpha += (u64)blockIdx.x * v_heads;
        beta += (u64)blockIdx.x * v_heads;
        const float *dt_f = reinterpret_cast<const float *>(dt);
        const float *a_f = reinterpret_cast<const float *>(a);
        for (int i = threadIdx.x; i < v_heads; i += blockDim.x) {
            float x = alpha[i] + dt_f[i];
            float softplus = x > 20.0f ? x : log1pf(expf(x));
            float log_a = softplus * a_f[i];
            alpha[i] = log_space ? log_a : expf(log_a);
            beta[i] = 1.0f / (1.0f + expf(-beta[i]));
        }
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_alpha_beta_prefill_gqa(
        const u8 *walpha, const u8 *wbeta, const u8 *dt, const u8 *ssm_a,
        const float *x, float *yalpha, float *ybeta,
        int width, int v_heads, int tokens, int log_space) {
        int lane = threadIdx.x & 31;
        int warp = threadIdx.x >> 5;
        int row = blockIdx.x * 8 + warp;
        int t0 = blockIdx.y * 8;
        int t_cnt = min(8, tokens - t0);
        if (row >= 2 * v_heads || t_cnt <= 0) return;

        bool is_beta = (row >= v_heads);
        int r = is_beta ? (row - v_heads) : row;
        const u8 *w = is_beta ? wbeta : walpha;
        int num_blocks = width >> 5;
        const u8 *row_ptr = w + (u64)r * num_blocks * 34;
        int sub = lane >> 3;
        int elem = (lane & 7) << 2;

        float acc[8] = {};
        for (int b = sub; b < num_blocks; b += 4) {
            const u8 *p = row_ptr + (u64)b * 34;
            float d = half_value(p);
            unsigned short lo = *(const unsigned short *)(p + 2 + elem);
            unsigned short hi = *(const unsigned short *)(p + 4 + elem);
            float w0 = d * (float)(signed char)(lo & 0xff);
            float w1 = d * (float)(signed char)(lo >> 8);
            float w2 = d * (float)(signed char)(hi & 0xff);
            float w3 = d * (float)(signed char)(hi >> 8);
            int xcol = b * 32 + elem;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < t_cnt) {
                    float4 xv = __ldg((const float4 *)(x + (u64)(t0 + t) * width + xcol));
                    acc[t] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
                }
            }
        }
        float dt_r = is_beta ? 0.0f : reinterpret_cast<const float *>(dt)[r];
        float a_r = is_beta ? 0.0f : reinterpret_cast<const float *>(ssm_a)[r];
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < t_cnt) {
                float sum = warp_sum(acc[t]);
                if (lane == 0) {
                    u64 idx = (u64)(t0 + t) * v_heads + r;
                    if (is_beta) {
                        ybeta[idx] = 1.0f / (1.0f + expf(-sum));
                    } else {
                        float v = sum + dt_r;
                        float sp = v > 20.0f ? v : log1pf(expf(v));
                        float la = sp * a_r;
                        yalpha[idx] = log_space ? la : expf(la);
                    }
                }
            }
        }
    }

    extern "C" __global__ void __launch_bounds__(128)
    qwen35_delta_step_fast_gqa(const float *qkv, const float *decay, const float *beta,
                               float *state, float *output, int k_heads) {
        __shared__ float sq[128];
        __shared__ float sk[128];
        __shared__ float s_red[4][32];

        const int h = blockIdx.x;
        const int kh = h % k_heads;
        const int d_qk = k_heads * 128;
        const int bp = blockIdx.y;
        const int tid = threadIdx.x;
        const int tx = tid & 31;
        const int ty = tid >> 5;
        const int j = bp * 32 + tx;
        const int i_base = ty * 32;

        sq[tid] = qkv[kh * 128 + tid];
        sk[tid] = qkv[d_qk + kh * 128 + tid];
        const float d = decay[h];
        const float b = beta[h];
        const float vj = qkv[2 * d_qk + h * 128 + j];
        __syncthreads();

        float *state_base = state + (u64)h * 16384 + j;
        float s_reg[32];
        float pred_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            int i = i_base + r;
            float sv = state_base[i * 128] * d;
            s_reg[r] = sv;
            pred_part += sv * sk[i];
        }
        s_red[ty][tx] = pred_part;
        __syncthreads();

        float predicted = s_red[0][tx] + s_red[1][tx] + s_red[2][tx] + s_red[3][tx];
        float delta = (vj - predicted) * b;

        float mix_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            int i = i_base + r;
            float sv = s_reg[r] + delta * sk[i];
            state_base[i * 128] = sv;
            mix_part += sv * sq[i];
        }
        s_red[ty][tx] = mix_part;
        __syncthreads();

        if (ty == 0) {
            float mixed = s_red[0][tx] + s_red[1][tx] + s_red[2][tx] + s_red[3][tx];
            output[h * 128 + j] = mixed / sqrtf(128.0f);
        }
    }

    extern "C" __global__ void __launch_bounds__(32)
    qwen35_delta_panel_gqa(const float *qkv, const float *decay, const float *beta,
                           float *state, float *output,
                           int k_heads, int v_heads, int tokens) {
        constexpr int dim = 128, lanes = 32;
        const int h = blockIdx.x, kh = h % k_heads, j = blockIdx.y * lanes + threadIdx.x;
        const int d_qk = k_heads * dim;
        const int d_v = v_heads * dim;
        const int channels = 2 * d_qk + d_v;
        float *global_row = state + (u64)h * dim * dim + j;
        float panel[dim];
        #pragma unroll
        for (int i = 0; i < dim; ++i)
            panel[i] = global_row[i * dim];
        for (int t = 0; t < tokens; ++t) {
            const float *base_t = qkv + (u64)t * channels;
            const float *q = base_t + kh * dim;
            const float *k = base_t + d_qk + kh * dim;
            const float vj = base_t[2 * d_qk + h * dim + j];
            const float d = decay[(u64)t * v_heads + h];
            float predicted = 0.0f;
            #pragma unroll
            for (int i = 0; i < dim; ++i) {
                panel[i] *= d;
                predicted += panel[i] * k[i];
            }
            const float delta = (vj - predicted) * beta[(u64)t * v_heads + h];
            float mixed = 0.0f;
            #pragma unroll
            for (int i = 0; i < dim; ++i) {
                panel[i] += delta * k[i];
                mixed += panel[i] * q[i];
            }
            output[(u64)t * d_v + h * dim + j] = mixed / sqrtf(float(dim));
        }
        #pragma unroll
        for (int i = 0; i < dim; ++i)
            global_row[i * dim] = panel[i];
    }

    extern "C" __global__ void __launch_bounds__(32)
    qwen35_delta_general(const float *qkv, const float *decay, const float *beta,
                         float *state, float *output,
                         int k_heads, int v_heads, int state_dim, int tokens) {
        const int h = blockIdx.x;
        const int j = blockIdx.y * 32 + threadIdx.x;
        if (j >= state_dim) return;
        const int kh = h % k_heads;
        const int d_qk = k_heads * state_dim;
        const int d_v = v_heads * state_dim;
        const int channels = 2 * d_qk + d_v;
        float *col_ptr = state + (u64)h * state_dim * state_dim + j;
        const float inv_sqrt = rsqrtf((float)state_dim);
        for (int t = 0; t < tokens; ++t) {
            const float *base_t = qkv + (u64)t * channels;
            const float *q = base_t + kh * state_dim;
            const float *k = base_t + d_qk + kh * state_dim;
            const float vj = base_t[2 * d_qk + h * state_dim + j];
            const float d = decay[(u64)t * v_heads + h];
            const float b = beta[(u64)t * v_heads + h];
            float predicted = 0.0f;
            for (int i = 0; i < state_dim; ++i) {
                float sv = col_ptr[i * state_dim] * d;
                col_ptr[i * state_dim] = sv;
                predicted += sv * k[i];
            }
            float delta = (vj - predicted) * b;
            float mixed = 0.0f;
            for (int i = 0; i < state_dim; ++i) {
                float sv = col_ptr[i * state_dim] + delta * k[i];
                col_ptr[i * state_dim] = sv;
                mixed += sv * q[i];
            }
            output[(u64)t * d_v + h * state_dim + j] = mixed * inv_sqrt;
        }
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_delta_wy_prep_gqa(const float *qkv, const float *log_alpha, const float *beta,
                             float *wy_u, float *wy_w, float *wy_a, float *wy_g,
                             int k_heads, int v_heads, int tokens, int num_chunks) {
        __shared__ __align__(16) float s_a[64][68];
        __shared__ __align__(16) float s_b[64][68];
        __shared__ float s_g[64];
        __shared__ float s_beta[64];

        const int h = blockIdx.x;
        const int kh = h % k_heads;
        const int d_qk = k_heads * 128;
        const int d_v = v_heads * 128;
        const int channels = 2 * d_qk + d_v;
        const int chunk = blockIdx.y;
        const int tid = threadIdx.x;
        const int t0 = chunk * 64;
        const int clen = min(64, max(0, tokens - t0));
        const u64 hc = (u64)h * num_chunks + chunk;

        if (tid < 32) {
            float la0 = (tid < clen) ? log_alpha[(u64)(t0 + tid) * v_heads + h] : 0.0f;
            float b0 = (tid < clen) ? beta[(u64)(t0 + tid) * v_heads + h] : 0.0f;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float prev = __shfl_up_sync(0xffffffffu, la0, off);
                if (tid >= off) la0 += prev;
            }
            float base_g = __shfl_sync(0xffffffffu, la0, 31);
            int t2 = tid + 32;
            float la1 = (t2 < clen) ? log_alpha[(u64)(t0 + t2) * v_heads + h] : 0.0f;
            float b1 = (t2 < clen) ? beta[(u64)(t0 + t2) * v_heads + h] : 0.0f;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float prev = __shfl_up_sync(0xffffffffu, la1, off);
                if (tid >= off) la1 += prev;
            }
            la1 += base_g;
            s_g[tid] = la0;
            s_g[t2] = la1;
            s_beta[tid] = b0;
            s_beta[t2] = b1;
            wy_g[hc * 64 + tid] = la0;
            wy_g[hc * 64 + t2] = la1;
        }
        __syncthreads();

        const int ty = tid >> 4;
        const int tx = tid & 15;
        float kkt[4][4] = {};
        float qkt[4][4] = {};

        for (int db = 0; db < 128; db += 64) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int idx4 = tid + m * 256;
                int r = idx4 >> 4;
                int c4 = (idx4 & 15) << 2;
                if (r < clen) {
                    const float *p = qkv + (u64)(t0 + r) * channels + kh * 128 + db + c4;
                    *(float4 *)&s_b[r][c4] = *(const float4 *)p;
                    *(float4 *)&s_a[r][c4] = *(const float4 *)(p + d_qk);
                } else {
                    *(float4 *)&s_b[r][c4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    *(float4 *)&s_a[r][c4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            __syncthreads();

            #pragma unroll 8
            for (int k = 0; k < 64; ++k) {
                float kr[4], qr[4], kc[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kr[i] = s_a[ty * 4 + i][k];
                    qr[i] = s_b[ty * 4 + i][k];
                    kc[i] = s_a[tx * 4 + i][k];
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        kkt[i][j] = fmaf(kr[i], kc[j], kkt[i][j]);
                        qkt[i][j] = fmaf(qr[i], kc[j], qkt[i][j]);
                    }
                }
            }
            __syncthreads();
        }

        float *out_a = wy_a + hc * 4096;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = ty * 4 + i;
            float gr = s_g[r];
            float br = s_beta[r];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c = tx * 4 + j;
                float gamma_rc = (r < clen && c <= r) ? expf(gr - s_g[c]) : 0.0f;
                out_a[r * 64 + c] = gamma_rc * qkt[i][j];
                s_a[r][c] = (r < clen && c < r) ? (br * gamma_rc * kkt[i][j]) : 0.0f;
            }
        }
        __syncthreads();

        // Invert unit lower-triangular (I + L) once into T = s_b (1 pass instead of 4),
        // then multiply U = T * (diag(beta) V) and W = T * (diag(beta * exp(g)) K) via
        // parallel 4x4 FP32 register SGEMM.
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            int idx4 = tid + m * 256;
            int r = idx4 >> 4;
            int c4 = (idx4 & 15) << 2;
            float4 id = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < clen) {
                if (c4 == r) id.x = 1.0f;
                if (c4 + 1 == r) id.y = 1.0f;
                if (c4 + 2 == r) id.z = 1.0f;
                if (c4 + 3 == r) id.w = 1.0f;
            }
            *(float4 *)&s_b[r][c4] = id;
        }
        __syncthreads();

        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int c8 = lane & 7;
        const int p4 = lane >> 3;
        const int local_col = warp * 8 + c8;

        for (int t = warp * 8 + 1; t < clen; ++t) {
            float acc = 0.0f;
            if (t > local_col) {
                for (int tau = local_col + p4; tau < t; tau += 4) {
                    acc = fmaf(s_a[t][tau], s_b[tau][local_col], acc);
                }
            }
            acc += __shfl_down_sync(0xffffffffu, acc, 16);
            acc += __shfl_down_sync(0xffffffffu, acc, 8);
            if (p4 == 0 && t > local_col) {
                s_b[t][local_col] = -acc;
            }
            __syncwarp();
        }
        __syncthreads();

        int max_k = min(clen, ty * 4 + 4);
        for (int pass = 0; pass < 4; ++pass) {
            const bool is_u = (pass < 2);
            const int db = (pass & 1) * 64;
            float *dst = (is_u ? wy_u : wy_w) + hc * 8192 + db;
            const int qkv_off = (is_u ? (2 * d_qk + h * 128) : (d_qk + kh * 128)) + db;

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int idx4 = tid + m * 256;
                int r = idx4 >> 4;
                int c4 = (idx4 & 15) << 2;
                float4 rv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < clen) {
                    float scale = is_u ? s_beta[r] : (s_beta[r] * expf(s_g[r]));
                    rv = *(const float4 *)(qkv + (u64)(t0 + r) * channels + qkv_off + c4);
                    rv.x *= scale;
                    rv.y *= scale;
                    rv.z *= scale;
                    rv.w *= scale;
                }
                *(float4 *)&s_a[r][c4] = rv;
            }
            __syncthreads();

            float acc[4][4] = {};
            #pragma unroll 8
            for (int tau = 0; tau < max_k; ++tau) {
                float tr[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) tr[i] = s_b[ty * 4 + i][tau];
                float4 bv = *(const float4 *)&s_a[tau][tx * 4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i][0] = fmaf(tr[i], bv.x, acc[i][0]);
                    acc[i][1] = fmaf(tr[i], bv.y, acc[i][1]);
                    acc[i][2] = fmaf(tr[i], bv.z, acc[i][2]);
                    acc[i][3] = fmaf(tr[i], bv.w, acc[i][3]);
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = ty * 4 + i;
                *(float4 *)(dst + r * 128 + tx * 4) =
                    (r < clen) ? make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3])
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            __syncthreads();
        }
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_delta_wy_sweep_gqa(const float *qkv, const float *wy_u, const float *wy_w,
                              const float *wy_a, const float *wy_g, float *state,
                              float *output, int k_heads, int v_heads,
                              int tokens, int num_chunks) {
        __shared__ __align__(16) float s_work[9216];
        __shared__ __align__(16) float s_Delta[64][36];
        __shared__ float s_g[64];

        const int h = blockIdx.x;
        const int kh = h % k_heads;
        const int d_qk = k_heads * 128;
        const int d_v = v_heads * 128;
        const int channels = 2 * d_qk + d_v;
        const int bp = blockIdx.y;
        const int j_base = bp * 32;
        const int tid = threadIdx.x;
        const int ty = tid >> 3;
        const int tx = tid & 7;

        float4 m_reg[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i_row = ty * 4 + r;
            m_reg[r] = *(const float4 *)(state + (u64)h * 16384 + i_row * 128 + j_base + tx * 4);
        }

        for (int chunk = 0; chunk < num_chunks; ++chunk) {
            const int t0 = chunk * 64;
            const int clen = min(64, max(0, tokens - t0));
            const u64 hc = (u64)h * num_chunks + chunk;

            float (*s_M)[36] = reinterpret_cast<float (*)[36]>(s_work);
            float (*s_wq)[64][36] = reinterpret_cast<float (*)[64][36]>(s_work + 4608);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                *(float4 *)&s_M[ty * 4 + r][tx * 4] = m_reg[r];
            }
            if (tid < 64) s_g[tid] = wy_g[hc * 64 + tid];
            __syncthreads();

            float4 p_acc[2] = {make_float4(0.0f, 0.0f, 0.0f, 0.0f),
                               make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
            float4 o_acc[2] = {make_float4(0.0f, 0.0f, 0.0f, 0.0f),
                               make_float4(0.0f, 0.0f, 0.0f, 0.0f)};

            for (int kb = 0; kb < 128; kb += 32) {
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    int idx4 = tid + m * 256;
                    int t_idx = idx4 >> 3;
                    int c4 = (idx4 & 7) << 2;
                    float4 wv = *(const float4 *)(wy_w + hc * 8192 + t_idx * 128 + kb + c4);
                    float4 qv = (t_idx < clen)
                        ? *(const float4 *)(qkv + (u64)(t0 + t_idx) * channels + kh * 128 + kb + c4)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float gt = (t_idx < clen) ? expf(s_g[t_idx]) : 0.0f;
                    qv.x *= gt; qv.y *= gt; qv.z *= gt; qv.w *= gt;
                    *(float4 *)&s_wq[0][t_idx][c4] = wv;
                    *(float4 *)&s_wq[1][t_idx][c4] = qv;
                }
                __syncthreads();

                #pragma unroll
                for (int k = 0; k < 32; ++k) {
                    float4 mv = *(const float4 *)&s_M[kb + k][tx * 4];
                    float w0 = s_wq[0][ty * 2][k],     w1 = s_wq[0][ty * 2 + 1][k];
                    float q0 = s_wq[1][ty * 2][k],     q1 = s_wq[1][ty * 2 + 1][k];
                    p_acc[0].x = fmaf(w0, mv.x, p_acc[0].x); p_acc[0].y = fmaf(w0, mv.y, p_acc[0].y); p_acc[0].z = fmaf(w0, mv.z, p_acc[0].z); p_acc[0].w = fmaf(w0, mv.w, p_acc[0].w);
                    p_acc[1].x = fmaf(w1, mv.x, p_acc[1].x); p_acc[1].y = fmaf(w1, mv.y, p_acc[1].y); p_acc[1].z = fmaf(w1, mv.z, p_acc[1].z); p_acc[1].w = fmaf(w1, mv.w, p_acc[1].w);
                    o_acc[0].x = fmaf(q0, mv.x, o_acc[0].x); o_acc[0].y = fmaf(q0, mv.y, o_acc[0].y); o_acc[0].z = fmaf(q0, mv.z, o_acc[0].z); o_acc[0].w = fmaf(q0, mv.w, o_acc[0].w);
                    o_acc[1].x = fmaf(q1, mv.x, o_acc[1].x); o_acc[1].y = fmaf(q1, mv.y, o_acc[1].y); o_acc[1].z = fmaf(q1, mv.z, o_acc[1].z); o_acc[1].w = fmaf(q1, mv.w, o_acc[1].w);
                }
                __syncthreads();
            }

            float (*s_A)[68] = reinterpret_cast<float (*)[68]>(s_work);
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                int t_idx = ty * 2 + u;
                float4 uv = *(const float4 *)(wy_u + hc * 8192 + t_idx * 128 + j_base + tx * 4);
                float4 dv = make_float4(uv.x - p_acc[u].x, uv.y - p_acc[u].y,
                                        uv.z - p_acc[u].z, uv.w - p_acc[u].w);
                *(float4 *)&s_Delta[t_idx][tx * 4] = dv;
            }
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int idx4 = tid + m * 256;
                int r = idx4 >> 4;
                int c4 = (idx4 & 15) << 2;
                *(float4 *)&s_A[r][c4] = *(const float4 *)(wy_a + hc * 4096 + r * 64 + c4);
            }
            __syncthreads();

            int max_tau = min(clen - 1, ty * 2 + 1);
            #pragma unroll 8
            for (int tau = 0; tau <= max_tau; ++tau) {
                float4 dv = *(const float4 *)&s_Delta[tau][tx * 4];
                float a0 = s_A[ty * 2][tau];
                float a1 = s_A[ty * 2 + 1][tau];
                o_acc[0].x = fmaf(a0, dv.x, o_acc[0].x); o_acc[0].y = fmaf(a0, dv.y, o_acc[0].y); o_acc[0].z = fmaf(a0, dv.z, o_acc[0].z); o_acc[0].w = fmaf(a0, dv.w, o_acc[0].w);
                o_acc[1].x = fmaf(a1, dv.x, o_acc[1].x); o_acc[1].y = fmaf(a1, dv.y, o_acc[1].y); o_acc[1].z = fmaf(a1, dv.z, o_acc[1].z); o_acc[1].w = fmaf(a1, dv.w, o_acc[1].w);
            }
            const float inv_sqrt_d = 1.0f / sqrtf(128.0f);
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                int t_idx = ty * 2 + u;
                if (t_idx < clen) {
                    float4 out_v = make_float4(o_acc[u].x * inv_sqrt_d, o_acc[u].y * inv_sqrt_d,
                                               o_acc[u].z * inv_sqrt_d, o_acc[u].w * inv_sqrt_d);
                    *(float4 *)(output + (u64)(t0 + t_idx) * d_v + h * 128 + j_base + tx * 4) = out_v;
                }
            }
            __syncthreads();

            if (clen > 0) {
                float g_last = s_g[clen - 1];
                float chunk_decay = expf(g_last);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    m_reg[r].x *= chunk_decay; m_reg[r].y *= chunk_decay;
                    m_reg[r].z *= chunk_decay; m_reg[r].w *= chunk_decay;
                }
                float (*s_K)[132] = reinterpret_cast<float (*)[132]>(s_work);
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    int idx4 = tid + m * 256;
                    int tr = idx4 >> 5;
                    int c4 = (idx4 & 31) << 2;
                    float4 kv = (tr < clen)
                        ? *(const float4 *)(qkv + (u64)(t0 + tr) * channels + d_qk + kh * 128 + c4)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float k_scale = (tr < clen) ? expf(g_last - s_g[tr]) : 0.0f;
                    kv.x *= k_scale; kv.y *= k_scale; kv.z *= k_scale; kv.w *= k_scale;
                    *(float4 *)&s_K[tr][c4] = kv;
                }
                __syncthreads();
                #pragma unroll 8
                for (int tr = 0; tr < clen; ++tr) {
                    float4 kv = *(const float4 *)&s_K[tr][ty * 4];
                    float4 dv = *(const float4 *)&s_Delta[tr][tx * 4];
                    m_reg[0].x = fmaf(kv.x, dv.x, m_reg[0].x); m_reg[0].y = fmaf(kv.x, dv.y, m_reg[0].y); m_reg[0].z = fmaf(kv.x, dv.z, m_reg[0].z); m_reg[0].w = fmaf(kv.x, dv.w, m_reg[0].w);
                    m_reg[1].x = fmaf(kv.y, dv.x, m_reg[1].x); m_reg[1].y = fmaf(kv.y, dv.y, m_reg[1].y); m_reg[1].z = fmaf(kv.y, dv.z, m_reg[1].z); m_reg[1].w = fmaf(kv.y, dv.w, m_reg[1].w);
                    m_reg[2].x = fmaf(kv.z, dv.x, m_reg[2].x); m_reg[2].y = fmaf(kv.z, dv.y, m_reg[2].y); m_reg[2].z = fmaf(kv.z, dv.z, m_reg[2].z); m_reg[2].w = fmaf(kv.z, dv.w, m_reg[2].w);
                    m_reg[3].x = fmaf(kv.w, dv.x, m_reg[3].x); m_reg[3].y = fmaf(kv.w, dv.y, m_reg[3].y); m_reg[3].z = fmaf(kv.w, dv.z, m_reg[3].z); m_reg[3].w = fmaf(kv.w, dv.w, m_reg[3].w);
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i_row = ty * 4 + r;
            *(float4 *)(state + (u64)h * 16384 + i_row * 128 + j_base + tx * 4) = m_reg[r];
        }
    }

    template<typename KV>
    __device__ __forceinline__ void qwen35_dense_prep_gqa_impl(
        const float *qg, const float *k_in, const float *v_in,
        const u8 *q_norm, const u8 *k_norm,
        float *q_out, float *g_out, KV *keys, KV *values,
        int position, int heads, int kv_heads, int head_dim, int rotary_dim,
        float epsilon, float base) {
        __shared__ float rot_buf[256];
        const int item = blockIdx.x;
        const int tok = blockIdx.y;
        const int tid = threadIdx.x;
        const int cur_pos = position + tok;
        const int half_rot = rotary_dim >> 1;

        if (item < heads) {
            u64 qg_base = ((u64)tok * heads + item) * (2 * head_dim);
            u64 qo_base = ((u64)tok * heads + item) * head_dim;
            float sq = 0.0f;
            for (int i = tid; i < head_dim; i += 256) {
                float v = qg[qg_base + i];
                sq += v * v;
                g_out[qo_base + i] = qg[qg_base + head_dim + i];
            }
            float inv = 1.0f / sqrtf(sum_block(sq) / (float)head_dim + epsilon);
            const float *qn = reinterpret_cast<const float *>(q_norm);
            for (int i = tid; i < head_dim; i += 256) {
                float v = qg[qg_base + i] * inv * qn[i];
                if (i < rotary_dim) rot_buf[i] = v;
                else q_out[qo_base + i] = v;
            }
            __syncthreads();
            if (tid < half_rot) {
                float angle = (float)cur_pos * powf(base, -(float)(2 * tid) / (float)rotary_dim);
                float s = sinf(angle), c = cosf(angle);
                float u0 = rot_buf[tid], v0 = rot_buf[tid + half_rot];
                q_out[qo_base + tid] = u0 * c - v0 * s;
                q_out[qo_base + tid + half_rot] = u0 * s + v0 * c;
            }
        } else {
            int kh = item - heads;
            u64 in_base = ((u64)tok * kv_heads + kh) * head_dim;
            u64 kv_base = ((u64)cur_pos * kv_heads + kh) * head_dim;
            float sq = 0.0f;
            for (int i = tid; i < head_dim; i += 256) {
                if constexpr (sizeof(KV) == sizeof(float) || sizeof(KV) == sizeof(kv_f16)) {
                    kv_store(values, kv_base + i, v_in[in_base + i]);
                }
                float v = k_in[in_base + i];
                sq += v * v;
            }
            float inv = 1.0f / sqrtf(sum_block(sq) / (float)head_dim + epsilon);
            const float *kn = reinterpret_cast<const float *>(k_norm);
            if constexpr (sizeof(KV) == sizeof(float) || sizeof(KV) == sizeof(kv_f16)) {
                for (int i = tid; i < head_dim; i += 256) {
                    float v = k_in[in_base + i] * inv * kn[i];
                    if (i < rotary_dim) rot_buf[i] = v;
                    else kv_store(keys, kv_base + i, v);
                }
                __syncthreads();
                if (tid < half_rot) {
                    float angle = (float)cur_pos * powf(base, -(float)(2 * tid) / (float)rotary_dim);
                    float s = sinf(angle), c = cosf(angle);
                    float u0 = rot_buf[tid], v0 = rot_buf[tid + half_rot];
                    kv_store(keys, kv_base + tid, u0 * c - v0 * s);
                    kv_store(keys, kv_base + tid + half_rot, u0 * s + v0 * c);
                }
            } else {
                for (int i = tid; i < head_dim; i += 256) {
                    rot_buf[i] = k_in[in_base + i] * inv * kn[i];
                }
                __syncthreads();
                if (tid < half_rot) {
                    float angle = (float)cur_pos * powf(base, -(float)(2 * tid) / (float)rotary_dim);
                    float s = sinf(angle), c = cosf(angle);
                    float u0 = rot_buf[tid], v0 = rot_buf[tid + half_rot];
                    rot_buf[tid] = u0 * c - v0 * s;
                    rot_buf[tid + half_rot] = u0 * s + v0 * c;
                }
                __syncthreads();
                int lane = tid & 31;
                int warp = tid >> 5;
                int n_blks = head_dim >> 5;
                u64 blk_base = kv_base >> 5;
                for (int b = warp; b < n_blks; b += 8) {
                    int d = (b << 5) + lane;
                    if constexpr (sizeof(KV) == sizeof(kv_q8)) {
                        kv_store_q8_warp(keys, blk_base + b, rot_buf[d], lane);
                        kv_store_q8_warp(values, blk_base + b, v_in[in_base + d], lane);
                    } else {
                        kv_store_q4_warp(keys, blk_base + b, rot_buf[d], lane);
                        kv_store_q4_warp(values, blk_base + b, v_in[in_base + d], lane);
                    }
                }
            }
        }
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_dense_prep_gqa(const float *qg, const float *k_in, const float *v_in,
                          const u8 *q_norm, const u8 *k_norm,
                          float *q_out, float *g_out, float *keys, float *values,
                          int position, int heads, int kv_heads, int head_dim, int rotary_dim,
                          float epsilon, float base) {
        qwen35_dense_prep_gqa_impl(qg, k_in, v_in, q_norm, k_norm, q_out, g_out, keys, values,
                                   position, heads, kv_heads, head_dim, rotary_dim, epsilon, base);
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_dense_prep_gqa_decode(const float *qg, const float *k_in, const float *v_in,
                                 const u8 *q_norm, const u8 *k_norm,
                                 float *q_out, float *g_out, float *keys, float *values,
                                 const int *control, int heads, int kv_heads, int head_dim, int rotary_dim,
                                 float epsilon, float base) {
        qwen35_dense_prep_gqa_impl(qg, k_in, v_in, q_norm, k_norm, q_out, g_out, keys, values,
                                   control[1], heads, kv_heads, head_dim, rotary_dim, epsilon, base);
    }

    #ifdef CUDA_KV_F16
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_dense_prep_gqa_f16(const float *qg, const float *k_in, const float *v_in,
                              const u8 *q_norm, const u8 *k_norm,
                              float *q_out, float *g_out, kv_f16 *keys, kv_f16 *values,
                              int position, int heads, int kv_heads, int head_dim, int rotary_dim,
                              float epsilon, float base) {
        qwen35_dense_prep_gqa_impl(qg, k_in, v_in, q_norm, k_norm, q_out, g_out, keys, values,
                                   position, heads, kv_heads, head_dim, rotary_dim, epsilon, base);
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_dense_prep_gqa_decode_f16(const float *qg, const float *k_in, const float *v_in,
                                     const u8 *q_norm, const u8 *k_norm,
                                     float *q_out, float *g_out, kv_f16 *keys, kv_f16 *values,
                                     const int *control, int heads, int kv_heads, int head_dim, int rotary_dim,
                                     float epsilon, float base) {
        qwen35_dense_prep_gqa_impl(qg, k_in, v_in, q_norm, k_norm, q_out, g_out, keys, values,
                                   control[1], heads, kv_heads, head_dim, rotary_dim, epsilon, base);
    }
    #endif

    #ifdef CUDA_KV_Q8
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_dense_prep_gqa_q8(const float *qg, const float *k_in, const float *v_in,
                             const u8 *q_norm, const u8 *k_norm,
                             float *q_out, float *g_out, kv_q8 *keys, kv_q8 *values,
                             int position, int heads, int kv_heads, int head_dim, int rotary_dim,
                             float epsilon, float base) {
        qwen35_dense_prep_gqa_impl(qg, k_in, v_in, q_norm, k_norm, q_out, g_out, keys, values,
                                   position, heads, kv_heads, head_dim, rotary_dim, epsilon, base);
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_dense_prep_gqa_decode_q8(const float *qg, const float *k_in, const float *v_in,
                                    const u8 *q_norm, const u8 *k_norm,
                                    float *q_out, float *g_out, kv_q8 *keys, kv_q8 *values,
                                    const int *control, int heads, int kv_heads, int head_dim, int rotary_dim,
                                    float epsilon, float base) {
        qwen35_dense_prep_gqa_impl(qg, k_in, v_in, q_norm, k_norm, q_out, g_out, keys, values,
                                   control[1], heads, kv_heads, head_dim, rotary_dim, epsilon, base);
    }
    #endif

    #ifdef CUDA_KV_Q4
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_dense_prep_gqa_q4(const float *qg, const float *k_in, const float *v_in,
                             const u8 *q_norm, const u8 *k_norm,
                             float *q_out, float *g_out, kv_q4 *keys, kv_q4 *values,
                             int position, int heads, int kv_heads, int head_dim, int rotary_dim,
                             float epsilon, float base) {
        qwen35_dense_prep_gqa_impl(qg, k_in, v_in, q_norm, k_norm, q_out, g_out, keys, values,
                                   position, heads, kv_heads, head_dim, rotary_dim, epsilon, base);
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_dense_prep_gqa_decode_q4(const float *qg, const float *k_in, const float *v_in,
                                    const u8 *q_norm, const u8 *k_norm,
                                    float *q_out, float *g_out, kv_q4 *keys, kv_q4 *values,
                                    const int *control, int heads, int kv_heads, int head_dim, int rotary_dim,
                                    float epsilon, float base) {
        qwen35_dense_prep_gqa_impl(qg, k_in, v_in, q_norm, k_norm, q_out, g_out, keys, values,
                                   control[1], heads, kv_heads, head_dim, rotary_dim, epsilon, base);
    }
    #endif

    // Parallel FlashAttention supporting arbitrary GQA ratio, head_dim <= 256, causal / bidirectional
    // prefill, and vectorized F32 / F16 / Q8_0 / Q4_0 KV caches.
    // Grid: (heads, ceil(tokens / 8), 1), Block: 256 threads (8 warps = 8 query tokens sharing 1 KV head!).
    template<typename KV>
    __device__ __forceinline__ void qwen35_attention_flash_gqa_impl(
        const float *q, const KV *keys, const KV *values, float *output, int heads, int kv_heads,
        int head_dim, int tokens, int first_count, int causal) {
        const int head = blockIdx.x;
        const int kv_head = head / (heads / kv_heads);
        const int first_tok = blockIdx.y * 8;
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int tok = first_tok + warp;
        const bool active = (tok < tokens);
        const int total_keys = first_count + tokens - 1;
        const int limit = active ? (causal ? (first_count + tok) : total_keys) : 0;

        if (head_dim != 256) {
            if (!active) return;
            const float scale = rsqrtf((float)head_dim);
            const float *qp = q + ((u64)tok * heads + head) * head_dim;
            float q_reg[8] = {};
            for (int p = 0; p < 8; ++p) {
                int c = lane + p * 32;
                if (c < head_dim) {
                    float qi = qp[c];
                    if constexpr (sizeof(KV) == sizeof(kv_q4)) qi = fwht32_unit(qi);
                    q_reg[p] = qi;
                }
            }
            float m_max = -__int_as_float(0x7f800000);
            float l_sum = 0.0f;
            float acc[8] = {};
            for (int t = 0; t < limit; ++t) {
                u64 kv_base = ((u64)t * kv_heads + kv_head) * head_dim;
                float dot = 0.0f;
                for (int p = 0; p < 8; ++p) {
                    int c = lane + p * 32;
                    if (c < head_dim) dot += q_reg[p] * kv_load(keys, kv_base + c);
                }
                dot = warp_sum(dot) * scale;
                float m_new = fmaxf(m_max, dot);
                float rescale = expf(m_max - m_new);
                float p_val = expf(dot - m_new);
                l_sum = l_sum * rescale + p_val;
                for (int p = 0; p < 8; ++p) {
                    int c = lane + p * 32;
                    if (c < head_dim) acc[p] = acc[p] * rescale + p_val * kv_load(values, kv_base + c);
                }
                m_max = m_new;
            }
            float inv_l = 1.0f / l_sum;
            float *op = output + ((u64)tok * heads + head) * head_dim;
            for (int p = 0; p < 8; ++p) {
                int c = lane + p * 32;
                if (c < head_dim) {
                    float val = acc[p] * inv_l;
                    if constexpr (sizeof(KV) == sizeof(kv_q4)) val = fwht32_unit(val);
                    op[c] = val;
                }
            }
            return;
        }

        __shared__ __align__(16) float s_kv[32][260];
        const int span = causal ? (first_count + min(tokens - 1, first_tok + 7)) : total_keys;

        float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            const float *qp = q + ((u64)tok * heads + head) * 256 + lane * 8;
            q0 = *(const float4 *)qp;
            q1 = *(const float4 *)(qp + 4);
        }

        float m_max = -__int_as_float(0x7f800000);
        float l_sum = 0.0f;
        float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int base = 0; base < span; base += 32) {
            int n = min(32, span - base);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                int idx4 = tid + m * 256;
                int k_row = idx4 >> 6;
                int c4 = (idx4 & 63) << 2;
                float4 kv = (k_row < n)
                    ? kv_load4(keys, ((u64)(base + k_row) * kv_heads + kv_head) * 256 + c4)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if constexpr (sizeof(KV) == sizeof(kv_q4)) kv = fwht32_float4(kv);
                *(float4 *)&s_kv[k_row][c4] = kv;
            }
            __syncthreads();

            float p_lane = 0.0f;
            if (active && base < limit) {
                int keys_here = min(n, limit - base);
                float mine = -__int_as_float(0x7f800000);
                for (int u = 0; u < keys_here; ++u) {
                    float4 k0 = *(const float4 *)&s_kv[u][lane * 8];
                    float4 k1 = *(const float4 *)&s_kv[u][lane * 8 + 4];
                    float dot = q0.x * k0.x + q0.y * k0.y + q0.z * k0.z + q0.w * k0.w
                              + q1.x * k1.x + q1.y * k1.y + q1.z * k1.z + q1.w * k1.w;
                    dot = warp_sum(dot);
                    if (lane == u) mine = dot * 0.0625f;
                }
                float step_max = mine;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    step_max = fmaxf(step_max, __shfl_xor_sync(0xffffffffu, step_max, off));
                float m_new = fmaxf(m_max, step_max);
                float rescale = expf(m_max - m_new);
                p_lane = (lane < keys_here) ? expf(mine - m_new) : 0.0f;
                l_sum = l_sum * rescale + warp_sum(p_lane);
                acc0.x *= rescale; acc0.y *= rescale; acc0.z *= rescale; acc0.w *= rescale;
                acc1.x *= rescale; acc1.y *= rescale; acc1.z *= rescale; acc1.w *= rescale;
                m_max = m_new;
            }
            __syncthreads();

            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                int idx4 = tid + m * 256;
                int k_row = idx4 >> 6;
                int c4 = (idx4 & 63) << 2;
                float4 vv = (k_row < n)
                    ? kv_load4(values, ((u64)(base + k_row) * kv_heads + kv_head) * 256 + c4)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if constexpr (sizeof(KV) == sizeof(kv_q4)) vv = fwht32_float4(vv);
                *(float4 *)&s_kv[k_row][c4] = vv;
            }
            __syncthreads();

            if (active && base < limit) {
                int keys_here = min(n, limit - base);
                for (int u = 0; u < keys_here; ++u) {
                    float pu = __shfl_sync(0xffffffffu, p_lane, u);
                    float4 v0 = *(const float4 *)&s_kv[u][lane * 8];
                    float4 v1 = *(const float4 *)&s_kv[u][lane * 8 + 4];
                    acc0.x += pu * v0.x; acc0.y += pu * v0.y; acc0.z += pu * v0.z; acc0.w += pu * v0.w;
                    acc1.x += pu * v1.x; acc1.y += pu * v1.y; acc1.z += pu * v1.z; acc1.w += pu * v1.w;
                }
            }
            __syncthreads();
        }

        if (active) {
            float inv_l = 1.0f / l_sum;
            float *op = output + ((u64)tok * heads + head) * 256 + lane * 8;
            *(float4 *)op = make_float4(acc0.x * inv_l, acc0.y * inv_l, acc0.z * inv_l, acc0.w * inv_l);
            *(float4 *)(op + 4) = make_float4(acc1.x * inv_l, acc1.y * inv_l, acc1.z * inv_l, acc1.w * inv_l);
        }
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_attention_flash_gqa(const float *q, const float *keys, const float *values,
                               float *output, int heads, int kv_heads, int head_dim,
                               int tokens, int first_count, int causal) {
        qwen35_attention_flash_gqa_impl(q, keys, values, output, heads, kv_heads, head_dim, tokens,
                                        first_count, causal);
    }

    #ifdef CUDA_KV_F16
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_attention_flash_gqa_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                   float *output, int heads, int kv_heads, int head_dim,
                                   int tokens, int first_count, int causal) {
        qwen35_attention_flash_gqa_impl(q, keys, values, output, heads, kv_heads, head_dim, tokens,
                                        first_count, causal);
    }
    #endif

    #ifdef CUDA_KV_Q8
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_attention_flash_gqa_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                                  float *output, int heads, int kv_heads, int head_dim,
                                  int tokens, int first_count, int causal) {
        qwen35_attention_flash_gqa_impl(q, keys, values, output, heads, kv_heads, head_dim, tokens,
                                        first_count, causal);
    }
    #endif

    #ifdef CUDA_KV_Q4
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_attention_flash_gqa_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                                  float *output, int heads, int kv_heads, int head_dim,
                                  int tokens, int first_count, int causal) {
        qwen35_attention_flash_gqa_impl(q, keys, values, output, heads, kv_heads, head_dim, tokens,
                                        first_count, causal);
    }
    #endif

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_gate_gqa(float *x, const float *gate, int row_width, int silu) {
        int col = blockIdx.x * blockDim.x + threadIdx.x;
        if (col >= row_width) return;
        u64 i = (u64)blockIdx.y * row_width + col;
        float g = gate[i];
        x[i] *= (silu ? g : 1.0f) / (1.0f + expf(-g));
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_delta_norm_gate_gqa(float *x, const u8 *weights, const float *gate,
                               int state_dim, float epsilon) {
        u64 off = (u64)blockIdx.x * state_dim;
        x += off;
        gate += off;
        float sq = 0.0f;
        for (int i = threadIdx.x; i < state_dim; i += blockDim.x) {
            float v = x[i];
            sq += v * v;
        }
        float inv = 1.0f / sqrtf(sum_block(sq) / (float)state_dim + epsilon);
        const float *w = reinterpret_cast<const float *>(weights);
        for (int i = threadIdx.x; i < state_dim; i += blockDim.x) {
            float v = x[i] * inv * w[i];
            float g = gate[i];
            x[i] = v * (g / (1.0f + expf(-g)));
        }
    }

    // Register-blocked F32 GEMM (BM=64, BN=64, TM=4, TN=4, 256 threads, double-buffered K=16)
    // supporting Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), and Q2_0 (42) for Qwen3.5 prefill projections.
    template<int Kind>
    __device__ __forceinline__ void qwen35_gemm_fetch(const u8 *w, u64 index, unsigned int raw[6]) {
        if constexpr (Kind == 8) {
            const u8 *p = w + (index / 32) * 34;
            int i = index % 32;
            raw[0] = *reinterpret_cast<const unsigned short *>(p);
            const unsigned short *qs = reinterpret_cast<const unsigned short *>(p + 2 + i);
            raw[1] = (unsigned int)qs[0] | ((unsigned int)qs[1] << 16);
            raw[2] = 0; raw[3] = 0; raw[4] = 0; raw[5] = 0;
        } else if constexpr (Kind == 42) {
            const u8 *p = w + (index / 64) * 18;
            int i = index % 64;
            raw[0] = *reinterpret_cast<const unsigned short *>(p);
            raw[1] = p[2 + (i >> 2)];
            raw[2] = 0; raw[3] = 0; raw[4] = 0; raw[5] = 0;
        } else if constexpr (Kind == 12) {
            const unsigned int *p = reinterpret_cast<const unsigned int *>(w + (index / 256) * 144);
            int i = index % 256;
            raw[0] = p[0];
            raw[1] = p[1];
            raw[2] = p[2];
            raw[3] = p[3];
            raw[4] = p[4 + (i / 64) * 8 + (i % 32) / 4];
            raw[5] = 0;
        } else if constexpr (Kind == 13) {
            const unsigned int *p = reinterpret_cast<const unsigned int *>(w + (index / 256) * 176);
            int i = index % 256;
            int l = i % 32;
            raw[0] = p[0];
            raw[1] = p[1];
            raw[2] = p[2];
            raw[3] = p[3];
            raw[4] = p[12 + (i / 64) * 8 + l / 4];
            raw[5] = p[4 + l / 4];
        } else {
            const u8 *p = w + (index / 256) * 210;
            int i = index % 256, h = i / 128, l = i % 32, quarter = (i % 128) / 32;
            const unsigned short *low = reinterpret_cast<const unsigned short *>(p + h * 64 + l + (quarter % 2) * 32);
            const unsigned short *high = reinterpret_cast<const unsigned short *>(p + 128 + h * 32 + l);
            raw[0] = (unsigned int)low[0] | ((unsigned int)low[1] << 16);
            raw[1] = (unsigned int)high[0] | ((unsigned int)high[1] << 16);
            raw[2] = p[192 + i / 16];
            raw[3] = *reinterpret_cast<const unsigned short *>(p + 208);
            raw[4] = 0;
            raw[5] = 0;
        }
    }

    template<int Kind>
    __device__ __forceinline__ void qwen35_gemm_unpack(const unsigned int raw[6], u64 index, float out[4]) {
        if constexpr (Kind == 8) {
            float d = half_value_bits(raw[0]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                out[j] = d * (float)(signed char)((raw[1] >> (8 * j)) & 0xff);
            }
            return;
        } else if constexpr (Kind == 42) {
            float d = half_value_bits(raw[0]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                out[j] = d * (float)((int)((raw[1] >> (2 * j)) & 3u) - 1);
            }
            return;
        }
        int i = index % 256;
        if constexpr (Kind == 12 || Kind == 13) {
            int g = i / 32;
            #define QWEN35_SCALE_BYTE(j) ((int)((raw[1 + (j) / 4] >> (8 * ((j) % 4))) & 255))
            int sc = g < 4 ? QWEN35_SCALE_BYTE(g) & 63
                           : (QWEN35_SCALE_BYTE(g + 4) & 15) | ((QWEN35_SCALE_BYTE(g - 4) >> 6) << 4);
            int mn = g < 4 ? QWEN35_SCALE_BYTE(g + 4) & 63
                           : (QWEN35_SCALE_BYTE(g + 4) >> 4) | ((QWEN35_SCALE_BYTE(g) >> 6) << 4);
            #undef QWEN35_SCALE_BYTE
            float d = half_value_bits(raw[0] & 0xffff), dmin = half_value_bits(raw[0] >> 16);
            float scale = d * (float)sc, offset = dmin * (float)mn;
            int shift = 4 * (g % 2);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q = (raw[4] >> (8 * j + shift)) & 15;
                if constexpr (Kind == 13) {
                    q |= (((raw[5] >> (8 * j + g)) & 1) << 4);
                }
                out[j] = scale * (float)q - offset;
            }
        } else {
            int quarter = (i % 128) / 32;
            float scale = half_value_bits(raw[3]) * (float)(signed char)raw[2];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int low = (raw[0] >> (8 * j + 4 * (quarter / 2))) & 15;
                int high = (raw[1] >> (8 * j + 2 * quarter)) & 3;
                out[j] = scale * (float)((low | (high << 4)) - 32);
            }
        }
    }

    template<int Kind>
    __device__ __forceinline__ void qwen35_gemm_dense_impl(
        const u8 *w, const float *x, float *y, int width, int rows, int tokens) {
        constexpr int BM = 64, BN = 64, TM = 4, TN = 4, GK = 16;
        constexpr int THREADS = 256;
        __shared__ __align__(16) float s_w[2][GK][BM + 4];
        __shared__ __align__(16) float s_x[2][GK][BN + 4];

        const int first_row = blockIdx.x * BM;
        const int first_tok = blockIdx.y * BN;
        const int tid = threadIdx.x;
        const int tx = tid & 15;
        const int ty = tid >> 4;

        float sums[TM][TN] = {};
        unsigned int raw[6];
        float4 staged_x;

        auto fetch = [&](int fk) {
            int r = tid >> 2, k = (tid & 3) << 2;
            if (first_row + r < rows) {
                qwen35_gemm_fetch<Kind>(w, (u64)(first_row + r) * width + fk + k, raw);
            } else {
                #pragma unroll
                for (int j = 0; j < 6; ++j) raw[j] = 0;
            }
            staged_x = (first_tok + r < tokens)
                ? *(const float4 *)(x + (u64)(first_tok + r) * width + fk + k)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        };

        auto store = [&](int buf, int fk) {
            int r = tid >> 2, k = (tid & 3) << 2;
            float dec[4];
            qwen35_gemm_unpack<Kind>(raw, fk + k, dec);
            #pragma unroll
            for (int j = 0; j < 4; ++j) s_w[buf][k + j][r] = dec[j];
            s_x[buf][k][r] = staged_x.x;
            s_x[buf][k + 1][r] = staged_x.y;
            s_x[buf][k + 2][r] = staged_x.z;
            s_x[buf][k + 3][r] = staged_x.w;
        };

        fetch(0);
        store(0, 0);
        __syncthreads();

        int buf = 0;
        for (int fk = 0; fk < width; fk += GK) {
            bool more = fk + GK < width;
            if (more) fetch(fk + GK);
            #pragma unroll
            for (int k = 0; k < GK; ++k) {
                float4 a = *(const float4 *)&s_w[buf][k][ty * TM];
                float4 b = *(const float4 *)&s_x[buf][k][tx * TN];
                sums[0][0] += a.x * b.x; sums[0][1] += a.x * b.y; sums[0][2] += a.x * b.z; sums[0][3] += a.x * b.w;
                sums[1][0] += a.y * b.x; sums[1][1] += a.y * b.y; sums[1][2] += a.y * b.z; sums[1][3] += a.y * b.w;
                sums[2][0] += a.z * b.x; sums[2][1] += a.z * b.y; sums[2][2] += a.z * b.z; sums[2][3] += a.z * b.w;
                sums[3][0] += a.w * b.x; sums[3][1] += a.w * b.y; sums[3][2] += a.w * b.z; sums[3][3] += a.w * b.w;
            }
            if (more) store(buf ^ 1, fk + GK);
            buf ^= 1;
            __syncthreads();
        }

        #pragma unroll
        for (int t = 0; t < TN; ++t) {
            int tok = first_tok + tx * TN + t;
            if (tok < tokens) {
                #pragma unroll
                for (int r = 0; r < TM; ++r) {
                    int row = first_row + ty * TM + r;
                    if (row < rows) y[(u64)tok * rows + row] = sums[r][t];
                }
            }
        }
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_gemm_packed(const u8 *w, int kind, const float *x, float *y,
                       int width, int rows, int tokens) {
        if (kind == 8) qwen35_gemm_dense_impl<8>(w, x, y, width, rows, tokens);
        else if (kind == 12) qwen35_gemm_dense_impl<12>(w, x, y, width, rows, tokens);
        else if (kind == 13) qwen35_gemm_dense_impl<13>(w, x, y, width, rows, tokens);
        else if (kind == 14) qwen35_gemm_dense_impl<14>(w, x, y, width, rows, tokens);
        else if (kind == 42) qwen35_gemm_dense_impl<42>(w, x, y, width, rows, tokens);
    }

    // Fast 2-stage parallel argmax + finiteness check over 248,320 vocabulary logits:
    // Stage 1: grid=(248, 1, 1), block=256 (each CTA scans ~1,000 floats via float4).
    // Stage 2: grid=(1, 1, 1), block=256 -> writes `[best_id, nonfinite_flag]` (8 bytes DtoH!).
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_argmax_stage1(const float *logits, int count, float *scores, int *ids, int *status) {
        __shared__ float s_val[256];
        __shared__ int s_id[256];
        int tid = threadIdx.x;
        int blocks = gridDim.x;
        int best_id = -1;
        float best_val = -__int_as_float(0x7f800000);
        int bad = 0;

        int vec_n = count >> 2;
        const float4 *l4 = reinterpret_cast<const float4 *>(logits);
        for (int idx4 = blockIdx.x * 256 + tid; idx4 < vec_n; idx4 += blocks * 256) {
            float4 v = __ldg(l4 + idx4);
            int base = idx4 << 2;
            if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) bad = 1;
            if (better_token(v.x, base, best_val, best_id)) { best_val = v.x; best_id = base; }
            if (better_token(v.y, base + 1, best_val, best_id)) { best_val = v.y; best_id = base + 1; }
            if (better_token(v.z, base + 2, best_val, best_id)) { best_val = v.z; best_id = base + 2; }
            if (better_token(v.w, base + 3, best_val, best_id)) { best_val = v.w; best_id = base + 3; }
        }
        if (blockIdx.x == 0) {
            for (int i = (vec_n << 2) + tid; i < count; i += 256) {
                float v = __ldg(logits + i);
                if (!isfinite(v)) bad = 1;
                if (better_token(v, i, best_val, best_id)) { best_val = v; best_id = i; }
            }
        }
        if (__any_sync(0xffffffffu, bad)) {
            if ((tid & 31) == 0) atomicExch(status, 1);
        }
        s_val[tid] = best_val;
        s_id[tid] = best_id;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride && better_token(s_val[tid + stride], s_id[tid + stride], s_val[tid], s_id[tid])) {
                s_val[tid] = s_val[tid + stride];
                s_id[tid] = s_id[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) {
            scores[blockIdx.x] = s_val[0];
            ids[blockIdx.x] = s_id[0];
        }
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_argmax_stage2(const float *scores, const int *ids, int blocks,
                         int *out_pair, int *status, int *control, int advance_control) {
        __shared__ float s_val[256];
        __shared__ int s_id[256];
        int tid = threadIdx.x;
        int best_id = -1;
        float best_val = -__int_as_float(0x7f800000);
        for (int i = tid; i < blocks; i += 256) {
            if (better_token(scores[i], ids[i], best_val, best_id)) {
                best_val = scores[i];
                best_id = ids[i];
            }
        }
        s_val[tid] = best_val;
        s_id[tid] = best_id;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride && better_token(s_val[tid + stride], s_id[tid + stride], s_val[tid], s_id[tid])) {
                s_val[tid] = s_val[tid + stride];
                s_id[tid] = s_id[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) {
            int id = s_id[0];
            int st = *status;
            if (id < 0) st = 1;
            out_pair[0] = id;
            out_pair[1] = st;
            *status = 0; // reset status for next step
            if (advance_control) {
                int slot = control[2];
                if (slot >= 0 && slot < 8) out_pair[2 + slot] = id;
                if (st != 0) out_pair[10] = 1;
                control[0] = id;
                control[1] += 1;
                control[2] = slot + 1;
            }
        }
    }

    // Qwen3.5 MoE softmax router: 32-lane warp-parallel register-shuffle top-k.
    // Computes expf() once per expert across all 32 lanes, preserves deterministic tie-breaking
    // toward smaller expert ID, normalizes by max(sum, 6.103515625e-5), and scales by `w_scale`.
    // Grid: (tokens, 1, 1), Block: 32
    extern "C" __global__ void __launch_bounds__(32)
    qwen35_moe_router_topk_softmax(const float *logits, int *selected_ids, float *selected_weights,
                                   int n_expert, int k_used, float w_scale) {
        int lane = threadIdx.x & 31;
        const float *row = logits + (u64)blockIdx.x * n_expert;
        int *out_ids = selected_ids + (u64)blockIdx.x * k_used;
        float *out_w = selected_weights + (u64)blockIdx.x * k_used;

        const float neg_inf = -__int_as_float(0x7f800000);
        float probs[16];
        int n_local = 0;
        float max_l = neg_inf;
        for (int e = lane; e < n_expert; e += 32) {
            float v = __ldg(row + e);
            if (n_local < 16) probs[n_local] = v;
            if (v > max_l) max_l = v;
            ++n_local;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, off));
        }

        float sum_all = 0.0f;
        if (n_expert <= 512) {
            for (int j = 0; j < n_local; ++j) {
                float p = expf(probs[j] - max_l);
                probs[j] = p;
                sum_all += p;
            }
        } else {
            for (int e = lane; e < n_expert; e += 32) {
                sum_all += expf(__ldg(row + e) - max_l);
            }
        }
        sum_all = warp_sum(sum_all);
        float inv_all = 1.0f / sum_all;

        if (n_expert <= 512) {
            for (int j = 0; j < n_local; ++j) probs[j] *= inv_all;
            unsigned int used_mask = 0u;
            float sum_sel = 0.0f;
            for (int k = 0; k < k_used; ++k) {
                int b_id = -1;
                float b_p = neg_inf;
                for (int j = 0; j < n_local; ++j) {
                    if (used_mask & (1u << j)) continue;
                    float p = probs[j];
                    int e = lane + (j << 5);
                    if (b_id < 0 || p > b_p) {
                        b_p = p;
                        b_id = e;
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float o_p = __shfl_xor_sync(0xffffffffu, b_p, off);
                    int o_id = __shfl_xor_sync(0xffffffffu, b_id, off);
                    if (o_id >= 0 && (b_id < 0 || o_p > b_p || (o_p == b_p && o_id < b_id))) {
                        b_p = o_p;
                        b_id = o_id;
                    }
                }
                if ((b_id & 31) == lane) used_mask |= (1u << (b_id >> 5));
                if (lane == 0) {
                    out_ids[k] = b_id;
                    out_w[k] = b_p;
                }
                sum_sel += b_p;
            }
            float norm_scale = w_scale / fmaxf(sum_sel, 6.103515625e-5f);
            for (int k = lane; k < k_used; k += 32) {
                out_w[k] *= norm_scale;
            }
            return;
        }

        // General fallback for n_expert > 512 (still 32-lane warp-parallel)
        float sum_sel = 0.0f;
        for (int k = 0; k < k_used; ++k) {
            int b_id = -1;
            float b_p = neg_inf;
            for (int e = lane; e < n_expert; e += 32) {
                bool seen = false;
                for (int prev = 0; prev < k; ++prev) {
                    if (out_ids[prev] == e) { seen = true; break; }
                }
                if (seen) continue;
                float p = expf(__ldg(row + e) - max_l) * inv_all;
                if (b_id < 0 || p > b_p) { b_p = p; b_id = e; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float o_p = __shfl_xor_sync(0xffffffffu, b_p, off);
                int o_id = __shfl_xor_sync(0xffffffffu, b_id, off);
                if (o_id >= 0 && (b_id < 0 || o_p > b_p || (o_p == b_p && o_id < b_id))) {
                    b_p = o_p;
                    b_id = o_id;
                }
            }
            if (lane == 0) {
                out_ids[k] = b_id;
                out_w[k] = b_p;
            }
            __syncwarp();
            sum_sel += b_p;
        }
        float norm_scale = w_scale / fmaxf(sum_sel, 6.103515625e-5f);
        for (int k = lane; k < k_used; k += 32) {
            out_w[k] *= norm_scale;
        }
    }

    // Fused gate_up SwiGLU for `FusedGateUp` [2 * n_ff_exp] per expert slot.
    // Grid: ((n_ff_exp + 255) / 256, k_used, 1), Block: 256
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_fused_swiglu(const float *gate_up, float *acts, int n_ff_exp, int k_used) {
        int i = blockIdx.x * 256 + threadIdx.x;
        int slot = blockIdx.y;
        if (i < n_ff_exp && slot < k_used) {
            const float *src = gate_up + (u64)slot * (2 * n_ff_exp);
            float g = src[i];
            float u = src[n_ff_exp + i];
            acts[(u64)slot * n_ff_exp + i] = (g / (1.0f + expf(-g))) * u;
        }
    }

    // Combines `k_used` routed expert outputs `[k_used, width]` with optional sigmoid-gated
    // shared expert output `[width]` into `out[width]`.
    // Grid: ((width + 255) / 256, 1, 1), Block: 256
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_moe_combine_shexp(const float *downs, const float *selected_weights,
                             const float *shexp_out, const float *shexp_gate_logit,
                             int has_shexp, float *out, int width, int k_used) {
        int d = blockIdx.x * 256 + threadIdx.x;
        if (d >= width) return;
        float acc = 0.0f;
        for (int slot = 0; slot < k_used; ++slot) {
            acc += selected_weights[slot] * downs[(u64)slot * width + d];
        }
        if (has_shexp) {
            float sg = 1.0f / (1.0f + expf(-shexp_gate_logit[0]));
            acc += sg * shexp_out[d];
        }
        out[d] = acc;
    }

    // Fuses per-head DeltaNet RMSNorm + SiLU gate (`qwen35_delta_norm_gate_gqa`, state_dim = 128)
    // directly with `quantize32_q8` (one s8 plane + scale + sum per 32 values) for `ssm_out`.
    // Grid: (v_heads * tokens, 1, 1), Block: 128
    extern "C" __global__ void __launch_bounds__(128)
    qwen35_delta_norm_gate_quantize32_q8(const float *x, const u8 *weights, const float *gate,
                                         signed char *q, float *scales, int *sums,
                                         float epsilon, int *status) {
        __shared__ float sh_w[4];
        int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
        u64 off = (u64)blockIdx.x * 128;
        float vx = x[off + tid];
        float sq = warp_sum(vx * vx);
        if (lane == 0) sh_w[warp] = sq;
        __syncthreads();
        float tot = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3];
        float inv = 1.0f / sqrtf(tot * (1.0f / 128.0f) + epsilon);
        const float *w = reinterpret_cast<const float *>(weights);
        float g = gate[off + tid];
        float val = (vx * inv * w[tid]) * (g / (1.0f + expf(-g)));
        if (__any_sync(0xffffffffu, !isfinite(val))) {
            if (lane == 0) atomicOr(status, 1);
            return;
        }
        float mx = fabsf(val);
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
        float d = mx == 0.0f ? 0.0f : fmaxf(__fdiv_rn(mx, 127.0f), __uint_as_float(1));
        int iv = d == 0.0f ? 0 : max(-127, min(127, __float2int_rn(__fdiv_rn(val, d))));
        u64 idx = off + tid;
        q[idx] = (signed char)iv;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1)
            iv += __shfl_down_sync(0xffffffffu, iv, s);
        if (lane == 0) {
            u64 blk = idx >> 5;
            scales[blk] = d;
            sums[blk] = iv;
        }
    }

    // Single-pass DeltaNet RMSNorm + SiLU gate directly into unit-scaled FP16 for `gemm_q*_f16`
    // (`ssm_out`). Grid: (v_heads * tokens, 1, 1), Block: 128 (state_dim = 128).
    extern "C" __global__ void __launch_bounds__(128)
    qwen35_delta_norm_gate_f16_unit(const float *x, const u8 *weights, const float *gate,
                                    unsigned short *x_f16, float *x_scales, int v_heads,
                                    float epsilon) {
    #if __CUDA_ARCH__ >= 800
        __shared__ float sh_w[4];
        int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
        u64 off = (u64)blockIdx.x * 128;
        float vx = x[off + tid];
        float sq = warp_sum(vx * vx);
        if (lane == 0) sh_w[warp] = sq;
        __syncthreads();
        float tot = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3];
        float inv = 1.0f / sqrtf(tot * (1.0f / 128.0f) + epsilon);
        const float *w = reinterpret_cast<const float *>(weights);
        float g = gate[off + tid];
        float val = (vx * inv * w[tid]) * (g / (1.0f + expf(-g)));
        float mate = __shfl_down_sync(0xffffffffu, val, 1);
        if ((lane & 1) == 0) {
            unsigned int pair;
            asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(mate), "f"(val));
            *reinterpret_cast<unsigned int *>(x_f16 + off + tid) = pair;
        }
        if (tid == 0 && (int)(blockIdx.x % (unsigned int)v_heads) == 0) {
            x_scales[blockIdx.x / (unsigned int)v_heads] = 1.0f;
        }
    #endif
    }

    // 1-warp-per-head (8 heads/CTA, zero __syncthreads) DeltaNet RMSNorm + SiLU gate + q8_xds
    // quantizer for `state_dim == 128`. Grid: (ceil(total_heads / 8), 1, 1), Block: 256.
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_delta_norm_gate_q8_xds(const float *x, const u8 *weights, const float *gate,
                                  signed char *q, float2 *xds, int total_heads, float epsilon) {
        int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
        int head = (int)blockIdx.x * 8 + warp;
        if (head >= total_heads) return;
        u64 idx4 = (u64)head * 32 + lane;
        float4 vx = reinterpret_cast<const float4 *>(x)[idx4];
        float4 vw = reinterpret_cast<const float4 *>(weights)[lane];
        float4 vg = reinterpret_cast<const float4 *>(gate)[idx4];
        float sq = vx.x * vx.x + vx.y * vx.y + vx.z * vx.z + vx.w * vx.w;
        sq = warp_sum(sq);
        float inv = 1.0f / sqrtf(sq * (1.0f / 128.0f) + epsilon);
        auto silu = [](float g) { return g / (1.0f + expf(-g)); };
        float4 v = make_float4(
            (vx.x * inv * vw.x) * silu(vg.x),
            (vx.y * inv * vw.y) * silu(vg.y),
            (vx.z * inv * vw.z) * silu(vg.z),
            (vx.w * inv * vw.w) * silu(vg.w));
        float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        float d = mx > 0.0f ? (mx * (1.0f / 127.0f)) : 0.0f;
        float q_inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
        int q0 = max(-127, min(127, __float2int_rn(v.x * q_inv)));
        int q1 = max(-127, min(127, __float2int_rn(v.y * q_inv)));
        int q2 = max(-127, min(127, __float2int_rn(v.z * q_inv)));
        int q3 = max(-127, min(127, __float2int_rn(v.w * q_inv)));
        reinterpret_cast<unsigned int *>(q)[idx4] =
            ((unsigned int)(q0 & 0xff))
            | ((unsigned int)(q1 & 0xff) << 8)
            | ((unsigned int)(q2 & 0xff) << 16)
            | ((unsigned int)(q3 & 0xff) << 24);
        int s = q0 + q1 + q2 + q3;
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        if ((lane & 7) == 0) {
            xds[idx4 >> 3] = make_float2(d, d * (float)s);
        }
    }

    // KV-only dense prep for last-layer non-readout tokens: writes K and V into the cache
    // without requiring QG projections. Grid: (kv_heads, tokens, 1), Block: 256.
    template<typename KV>
    __device__ __forceinline__ void qwen35_kv_only_prep_gqa_impl(
        const float *k_in, const float *v_in, const u8 *k_norm, KV *keys, KV *values,
        int position, int kv_heads, int head_dim, int rotary_dim, float epsilon, float base) {
        __shared__ float rot_buf[256];
        const int kh = blockIdx.x;
        const int tok = blockIdx.y;
        const int tid = threadIdx.x;
        const int cur_pos = position + tok;
        const int half_rot = rotary_dim >> 1;
        u64 in_base = ((u64)tok * kv_heads + kh) * head_dim;
        u64 kv_base = ((u64)cur_pos * kv_heads + kh) * head_dim;
        float sq = 0.0f;
        for (int i = tid; i < head_dim; i += 256) {
            if constexpr (sizeof(KV) == sizeof(float) || sizeof(KV) == sizeof(kv_f16)) {
                kv_store(values, kv_base + i, v_in[in_base + i]);
            }
            float v = k_in[in_base + i];
            sq += v * v;
        }
        float inv = 1.0f / sqrtf(sum_block(sq) / (float)head_dim + epsilon);
        const float *kn = reinterpret_cast<const float *>(k_norm);
        if constexpr (sizeof(KV) == sizeof(float) || sizeof(KV) == sizeof(kv_f16)) {
            for (int i = tid; i < head_dim; i += 256) {
                float v = k_in[in_base + i] * inv * kn[i];
                if (i < rotary_dim) rot_buf[i] = v;
                else kv_store(keys, kv_base + i, v);
            }
            __syncthreads();
            if (tid < half_rot) {
                float angle = (float)cur_pos * powf(base, -(float)(2 * tid) / (float)rotary_dim);
                float s = sinf(angle), c = cosf(angle);
                float u0 = rot_buf[tid], v0 = rot_buf[tid + half_rot];
                kv_store(keys, kv_base + tid, u0 * c - v0 * s);
                kv_store(keys, kv_base + tid + half_rot, u0 * s + v0 * c);
            }
        } else {
            for (int i = tid; i < head_dim; i += 256) {
                rot_buf[i] = k_in[in_base + i] * inv * kn[i];
            }
            __syncthreads();
            if (tid < half_rot) {
                float angle = (float)cur_pos * powf(base, -(float)(2 * tid) / (float)rotary_dim);
                float s = sinf(angle), c = cosf(angle);
                float u0 = rot_buf[tid], v0 = rot_buf[tid + half_rot];
                rot_buf[tid] = u0 * c - v0 * s;
                rot_buf[tid + half_rot] = u0 * s + v0 * c;
            }
            __syncthreads();
            int lane = tid & 31, warp = tid >> 5, n_blks = head_dim >> 5;
            u64 blk_base = kv_base >> 5;
            for (int b = warp; b < n_blks; b += 8) {
                int d = (b << 5) + lane;
                if constexpr (sizeof(KV) == sizeof(kv_q8)) {
                    kv_store_q8_warp(keys, blk_base + b, rot_buf[d], lane);
                    kv_store_q8_warp(values, blk_base + b, v_in[in_base + d], lane);
                } else {
                    kv_store_q4_warp(keys, blk_base + b, rot_buf[d], lane);
                    kv_store_q4_warp(values, blk_base + b, v_in[in_base + d], lane);
                }
            }
        }
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_kv_only_prep_gqa(const float *k_in, const float *v_in, const u8 *k_norm,
                            float *keys, float *values, int position, int kv_heads,
                            int head_dim, int rotary_dim, float epsilon, float base) {
        qwen35_kv_only_prep_gqa_impl(k_in, v_in, k_norm, keys, values, position, kv_heads,
                                     head_dim, rotary_dim, epsilon, base);
    }
    #ifdef CUDA_KV_F16
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_kv_only_prep_gqa_f16(const float *k_in, const float *v_in, const u8 *k_norm,
                                kv_f16 *keys, kv_f16 *values, int position, int kv_heads,
                                int head_dim, int rotary_dim, float epsilon, float base) {
        qwen35_kv_only_prep_gqa_impl(k_in, v_in, k_norm, keys, values, position, kv_heads,
                                     head_dim, rotary_dim, epsilon, base);
    }
    #endif
    #ifdef CUDA_KV_Q8
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_kv_only_prep_gqa_q8(const float *k_in, const float *v_in, const u8 *k_norm,
                               kv_q8 *keys, kv_q8 *values, int position, int kv_heads,
                               int head_dim, int rotary_dim, float epsilon, float base) {
        qwen35_kv_only_prep_gqa_impl(k_in, v_in, k_norm, keys, values, position, kv_heads,
                                     head_dim, rotary_dim, epsilon, base);
    }
    #endif
    #ifdef CUDA_KV_Q4
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_kv_only_prep_gqa_q4(const float *k_in, const float *v_in, const u8 *k_norm,
                               kv_q4 *keys, kv_q4 *values, int position, int kv_heads,
                               int head_dim, int rotary_dim, float epsilon, float base) {
        qwen35_kv_only_prep_gqa_impl(k_in, v_in, k_norm, keys, values, position, kv_heads,
                                     head_dim, rotary_dim, epsilon, base);
    }
    #endif

    // Q-only dense prep for single readout token on last layer after KV cache was populated.
    // Grid: (heads, 1, 1), Block: 256.
    extern "C" __global__ void __launch_bounds__(256)
    qwen35_q_only_prep_gqa(const float *qg, const u8 *q_norm, float *q_out, float *g_out,
                           int position, int heads, int head_dim, int rotary_dim,
                           float epsilon, float base) {
        __shared__ float rot_buf[256];
        const int item = blockIdx.x;
        const int tid = threadIdx.x;
        const int half_rot = rotary_dim >> 1;
        u64 qg_base = (u64)item * (2 * head_dim);
        u64 qo_base = (u64)item * head_dim;
        float sq = 0.0f;
        for (int i = tid; i < head_dim; i += 256) {
            float v = qg[qg_base + i];
            sq += v * v;
            g_out[qo_base + i] = qg[qg_base + head_dim + i];
        }
        float inv = 1.0f / sqrtf(sum_block(sq) / (float)head_dim + epsilon);
        const float *qn = reinterpret_cast<const float *>(q_norm);
        for (int i = tid; i < head_dim; i += 256) {
            float v = qg[qg_base + i] * inv * qn[i];
            if (i < rotary_dim) rot_buf[i] = v;
            else q_out[qo_base + i] = v;
        }
        __syncthreads();
        if (tid < half_rot) {
            float angle = (float)position * powf(base, -(float)(2 * tid) / (float)rotary_dim);
            float s = sinf(angle), c = cosf(angle);
            float u0 = rot_buf[tid], v0 = rot_buf[tid + half_rot];
            q_out[qo_base + tid] = u0 * c - v0 * s;
            q_out[qo_base + tid + half_rot] = u0 * s + v0 * c;
        }
    }

    #ifdef CUDA_KV_F16
    #if __CUDA_ARCH__ >= 800
    // GQA-grouped Flash-Decoding split kernel for Qwen 3.5 FP16 KV cache (GROUP = 4 or 8, D = 128 or 256).
    // Grid: (kv_heads, max_splits, 1), Block: GROUP * 32 (128 threads for GROUP=4, 256 for GROUP=8).
    // Stages 16-key K and V tiles via cp.async once per KV head so K and V are read 1x instead of GROUPx.
    template<int D, int GROUP>
    __device__ __forceinline__ void qwen35_attend_split_gqa_f16_impl(
        const float *q, const kv_f16 *keys, const kv_f16 *values, float *partials, float *out,
        int kv_heads, int count, int max_splits, unsigned short (&s_k)[16][D],
        unsigned short (&s_v)[16][D]) {
        constexpr int THREADS = GROUP * 32;
        constexpr int VECS = D / 128;
        constexpr int CH = D / 8;
        constexpr int PART_STRIDE = D + 4;
        int active_splits = min(max_splits, (count + 31) >> 5);
        if (active_splits < 1) active_splits = 1;
        int split = blockIdx.y;
        if (split >= active_splits) return;

        int per_split = (count + active_splits - 1) / active_splits;
        int s_start = split * per_split;
        int s_end = min(count, s_start + per_split);
        int kv_head = blockIdx.x;
        int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        int h = kv_head * GROUP + warp;
        float *part_dst = partials + ((u64)h * max_splits + split) * PART_STRIDE;

        if (s_start >= s_end) {
            if (active_splits == 1) {
                float4 *out4 = reinterpret_cast<float4 *>(out + (u64)h * D);
                #pragma unroll
                for (int c = 0; c < VECS; ++c) out4[c * 32 + lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else if (lane == 0) {
                part_dst[D] = -1e38f;
                part_dst[D + 1] = 0.0f;
            }
            return;
        }

        const float scale = rsqrtf((float)D);
        const float4 *qh4 = reinterpret_cast<const float4 *>(q + (u64)h * D);
        float4 q_reg[VECS];
        float4 acc[VECS];
        #pragma unroll
        for (int c = 0; c < VECS; ++c) {
            float4 qv = qh4[c * 32 + lane];
            q_reg[c] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
            acc[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        const int kv_width = kv_heads * D;
        auto load_kv = [&](unsigned short (&dst)[16][D], const kv_f16 *src, int base) {
            #pragma unroll
            for (int j = 0; j < (16 * CH) / THREADS; ++j) {
                int idx = threadIdx.x + j * THREADS;
                int key = idx / CH, col = (idx % CH) * 8;
                int tk = base + key;
                bool ok = tk < s_end;
                const void *sp = src + (u64)(ok ? tk : s_start) * kv_width + (u64)kv_head * D + col;
                unsigned int dp = (unsigned int)__cvta_generic_to_shared(&dst[key][col]);
                int nbytes = ok ? 16 : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                             :: "r"(dp), "l"(sp), "r"(nbytes) : "memory");
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        };

        float m_i = -1e38f, l_i = 0.0f;
        load_kv(s_k, keys, s_start);
        for (int base = s_start; base < s_end; base += 16) {
            int n_keys = min(16, s_end - base);
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
            load_kv(s_v, values, base);

            float my_dot = -1e38f;
            for (int u = 0; u < n_keys; ++u) {
                const uint2 *ku2 = reinterpret_cast<const uint2 *>(s_k[u]);
                float dot = 0.0f;
                #pragma unroll
                for (int c = 0; c < VECS; ++c) {
                    uint2 raw = ku2[c * 32 + lane];
                    float k0, k1, k2, k3;
                    asm("cvt.f32.f16 %0, %1;" : "=f"(k0) : "h"((unsigned short)(raw.x & 0xffffu)));
                    asm("cvt.f32.f16 %0, %1;" : "=f"(k1) : "h"((unsigned short)(raw.x >> 16)));
                    asm("cvt.f32.f16 %0, %1;" : "=f"(k2) : "h"((unsigned short)(raw.y & 0xffffu)));
                    asm("cvt.f32.f16 %0, %1;" : "=f"(k3) : "h"((unsigned short)(raw.y >> 16)));
                    float4 qv = q_reg[c];
                    dot += qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3;
                }
                dot = warp_sum(dot);
                if (lane == u) my_dot = dot;
            }
            __syncthreads();
            if (base + 16 < s_end) load_kv(s_k, keys, base + 16);

            float k_max = my_dot;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                k_max = fmaxf(k_max, __shfl_xor_sync(0xffffffffu, k_max, off));
            float m_new = fmaxf(m_i, k_max);
            float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
            #pragma unroll
            for (int c = 0; c < VECS; ++c) {
                acc[c].x *= alpha;
                acc[c].y *= alpha;
                acc[c].z *= alpha;
                acc[c].w *= alpha;
            }
            float my_p = (lane < n_keys) ? expf(my_dot - m_new) : 0.0f;
            l_i = l_i * alpha + warp_sum(my_p);
            m_i = m_new;

            if (base + 16 < s_end) {
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();
            for (int u = 0; u < n_keys; ++u) {
                float p = __shfl_sync(0xffffffffu, my_p, u);
                const uint2 *vu2 = reinterpret_cast<const uint2 *>(s_v[u]);
                #pragma unroll
                for (int c = 0; c < VECS; ++c) {
                    uint2 raw = vu2[c * 32 + lane];
                    float v0, v1, v2, v3;
                    asm("cvt.f32.f16 %0, %1;" : "=f"(v0) : "h"((unsigned short)(raw.x & 0xffffu)));
                    asm("cvt.f32.f16 %0, %1;" : "=f"(v1) : "h"((unsigned short)(raw.x >> 16)));
                    asm("cvt.f32.f16 %0, %1;" : "=f"(v2) : "h"((unsigned short)(raw.y & 0xffffu)));
                    asm("cvt.f32.f16 %0, %1;" : "=f"(v3) : "h"((unsigned short)(raw.y >> 16)));
                    acc[c].x = fmaf(p, v0, acc[c].x);
                    acc[c].y = fmaf(p, v1, acc[c].y);
                    acc[c].z = fmaf(p, v2, acc[c].z);
                    acc[c].w = fmaf(p, v3, acc[c].w);
                }
            }
        }

        if (active_splits == 1) {
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            float4 *out4 = reinterpret_cast<float4 *>(out + (u64)h * D);
            #pragma unroll
            for (int c = 0; c < VECS; ++c) {
                out4[c * 32 + lane] =
                    make_float4(acc[c].x * inv_l, acc[c].y * inv_l, acc[c].z * inv_l, acc[c].w * inv_l);
            }
        } else {
            float4 *pd4 = reinterpret_cast<float4 *>(part_dst);
            #pragma unroll
            for (int c = 0; c < VECS; ++c) pd4[c * 32 + lane] = acc[c];
            if (lane == 0) {
                part_dst[D] = m_i;
                part_dst[D + 1] = l_i;
            }
        }
    }
    #endif

    extern "C" __global__ void __launch_bounds__(128, 4)
    qwen35_attend_split_gqa4_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                 float *partials, float *out, int dim, int kv_heads, int count,
                                 int max_splits) {
    #if __CUDA_ARCH__ >= 800
        __shared__ __align__(16) unsigned short s_k256[16][256];
        __shared__ __align__(16) unsigned short s_v256[16][256];
        if (dim == 128) {
            auto &s_k = reinterpret_cast<unsigned short (&)[16][128]>(s_k256);
            auto &s_v = reinterpret_cast<unsigned short (&)[16][128]>(s_v256);
            qwen35_attend_split_gqa_f16_impl<128, 4>(q, keys, values, partials, out, kv_heads,
                                                     count, max_splits, s_k, s_v);
        } else {
            qwen35_attend_split_gqa_f16_impl<256, 4>(q, keys, values, partials, out, kv_heads,
                                                     count, max_splits, s_k256, s_v256);
        }
    #endif
    }

    extern "C" __global__ void __launch_bounds__(128, 4)
    qwen35_attend_split_gqa4_decode_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                        float *partials, float *out, int dim, int kv_heads,
                                        const int *control, int max_splits) {
    #if __CUDA_ARCH__ >= 800
        int count = control[1] + 1;
        __shared__ __align__(16) unsigned short s_k256[16][256];
        __shared__ __align__(16) unsigned short s_v256[16][256];
        if (dim == 128) {
            auto &s_k = reinterpret_cast<unsigned short (&)[16][128]>(s_k256);
            auto &s_v = reinterpret_cast<unsigned short (&)[16][128]>(s_v256);
            qwen35_attend_split_gqa_f16_impl<128, 4>(q, keys, values, partials, out, kv_heads,
                                                     count, max_splits, s_k, s_v);
        } else {
            qwen35_attend_split_gqa_f16_impl<256, 4>(q, keys, values, partials, out, kv_heads,
                                                     count, max_splits, s_k256, s_v256);
        }
    #endif
    }

    __device__ __forceinline__ void qwen35_attend_combine_fast_impl(
        const float *partials, float *out, int dim, int max_splits, int count) {
        int active_splits = min(max_splits, (count + 31) >> 5);
        if (active_splits <= 1) return;

        __shared__ float sh_red[8];
        __shared__ float sh_w[256];
        const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
        const int part_stride = dim + 4;
        const float *h_part = partials + (u64)blockIdx.x * max_splits * part_stride;

        float m_s = -1e38f, l_s = 0.0f;
        if (tid < active_splits) {
            m_s = h_part[(u64)tid * part_stride + dim];
            l_s = h_part[(u64)tid * part_stride + dim + 1];
        }
        float m_val = (l_s > 0.0f) ? m_s : -1e38f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            m_val = fmaxf(m_val, __shfl_xor_sync(0xffffffffu, m_val, mask));
        if (lane == 0) sh_red[warp] = m_val;
        __syncthreads();
        float m_max = (lane < 8) ? sh_red[lane] : -1e38f;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1)
            m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, mask));
        m_max = __shfl_sync(0xffffffffu, m_max, 0);

        float ws_me = (tid < active_splits && l_s > 0.0f) ? expf(m_s - m_max) : 0.0f;
        float l_part = warp_sum(l_s * ws_me);
        if (lane == 0) sh_red[warp] = l_part;
        __syncthreads();
        float l_tot = (lane < 8) ? sh_red[lane] : 0.0f;
        l_tot = warp_sum(l_tot);
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        sh_w[tid] = ws_me * inv_l;
        __syncthreads();

        int n4 = dim >> 2;
        int p4_stride = part_stride >> 2;
        const float4 *hp4 = reinterpret_cast<const float4 *>(h_part);
        if (tid < n4) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < active_splits; ++s) {
                float ws = sh_w[s];
                if (ws > 0.0f) {
                    float4 pv = __ldg(hp4 + (u64)s * p4_stride + tid);
                    acc.x = fmaf(ws, pv.x, acc.x);
                    acc.y = fmaf(ws, pv.y, acc.y);
                    acc.z = fmaf(ws, pv.z, acc.z);
                    acc.w = fmaf(ws, pv.w, acc.w);
                }
            }
            reinterpret_cast<float4 *>(out + (u64)blockIdx.x * dim)[tid] = acc;
        }
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_attend_combine_gqa(const float *partials, float *out, int dim, int max_splits,
                              int count) {
        qwen35_attend_combine_fast_impl(partials, out, dim, max_splits, count);
    }

    extern "C" __global__ void __launch_bounds__(256)
    qwen35_attend_combine_gqa_decode(const float *partials, float *out, int dim, int max_splits,
                                     const int *control) {
        qwen35_attend_combine_fast_impl(partials, out, dim, max_splits, control[1] + 1);
    }
    #endif
#endif
