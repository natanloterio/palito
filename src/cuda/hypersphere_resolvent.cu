// NVRTC CUDA Kernels for `general.architecture = "hypersphere_resolvent"`.
// Concatenated after `kernels.cu` and `prefill.cu`, so `u8`, `u64`, `sum_block`, and `weight()`
// (covering F32, F16, BF16, Q4_0..Q8_0, Q2_K..Q6_K, IQ4_NL) are directly in scope.

__device__ __forceinline__ float hr_sigmoid(float z) {
    return 1.0f / (1.0f + expf(-z));
}

__device__ __forceinline__ float hr_softplus(float z) {
    return (z > 20.0f) ? z : log1pf(expf(z));
}

// 1. Batched projection onto Riemannian sphere S^{D-1}(sqrt(D)): Grid = (tokens, 1, 1), Block = 256
extern "C" __global__ void hr_sphere_project_batch(float *x, int width, int tokens) {
    int tok = blockIdx.x;
    if (tok >= tokens) return;
    float *row = x + (u64)tok * width;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = row[i];
        sq += v * v;
    }
    float total_sq = sum_block(sq);
    float scale = sqrtf((float)width) * rsqrtf(fmaxf(total_sq, 1.0e-12f));
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        row[i] *= scale;
    }
}

// 2. Batched Riemannian tangent retraction on S^{D-1}(sqrt(D)): Grid = (tokens, 1, 1), Block = 256
extern "C" __global__ void hr_sphere_step_batch(
    float *h_all,
    const float *f_all,
    const float *raw_eta_ptr,
    int width,
    int tokens
) {
    int tok = blockIdx.x;
    if (tok >= tokens) return;
    float *h = h_all + (u64)tok * width;
    const float *f = f_all + (u64)tok * width;

    float dot_hf = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        dot_hf += h[i] * f[i];
    }
    float p = sum_block(dot_hf) / (float)width;
    float eta = hr_softplus(raw_eta_ptr[0]);

    float sq_y = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float hi = h[i];
        float yi = hi + eta * (f[i] - p * hi);
        sq_y += yi * yi;
    }
    // Barrier inside sum_block ensures all reads of h[i] finished before writing h[i]
    float r = fmaxf(sqrtf(sum_block(sq_y)), 1.0e-6f);
    float scale = sqrtf((float)width) / r;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float hi = h[i];
        float yi = hi + eta * (f[i] - p * hi);
        h[i] = yi * scale;
    }
}

// 3. Causal 2-tap K shift-blend + gate conditioning shift for token `tok_offset` in a chunk
extern "C" __global__ void hr_blend_k_step(
    const float *x_chunk,
    float *prev_x,
    const float *k_raw_chunk,
    float *prev_k,
    const float *conv_w0,
    const float *conv_w1,
    const float *gate_shift,
    float *k_blend_out,
    float *gate_in_out,
    int width,
    int tok_offset
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        const float *x_t = x_chunk + (u64)tok_offset * width;
        const float *kr_t = k_raw_chunk + (u64)tok_offset * width;
        float kr = kr_t[i];
        float pk = prev_k[i];
        k_blend_out[i] = conv_w0[i] * kr + conv_w1[i] * pk;
        prev_k[i] = kr;

        float xt = x_t[i];
        float px = prev_x[i];
        gate_in_out[i] = xt + gate_shift[i] * px;
        prev_x[i] = xt;
    }
}

// 4. Per-Head Reflective Householder-Delta Fast-Weight Update + 1-Hop & Resolvent Readouts
//    Grid = (heads, 1, 1), Block = (d_head, 1, 1) where d_head is a power of 2 in 16..=256.
extern "C" __global__ void hr_resolvent_fast_step(
    const float *q_chunk,
    const float *k_blend,
    const float *v_chunk,
    const float *gates_raw,
    const float *gates_bias,
    float *S_all,
    const float *R_bound_all,
    const float *fast1_norm_w,
    const float *res_norm_w,
    float *k_hat_out,
    float *q_hat_out,
    float *y_fast_out,
    float *g_fast_out,
    float *g_ep_out,
    int heads,
    int d_head,
    int tok_offset
) {
    __shared__ float s_red[256];
    __shared__ float s_khat[256];
    __shared__ float s_q[256];
    __shared__ float s_qres[256];

    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (tid >= d_head) return;

    int width = heads * d_head;
    const float *q_h = q_chunk + (u64)tok_offset * width + h * d_head;
    const float *k_h = k_blend + h * d_head;
    const float *v_h = v_chunk + (u64)tok_offset * width + h * d_head;
    float *S_h = S_all + (u64)h * d_head * d_head;
    const float *R_h = R_bound_all + (u64)h * d_head * d_head;

    float ki = k_h[tid];
    s_red[tid] = ki * ki;
    __syncthreads();
    for (int s = d_head / 2; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    float khat_i = ki * rsqrtf(fmaxf(s_red[0], 1.0e-12f));
    s_khat[tid] = khat_i;
    k_hat_out[h * d_head + tid] = khat_i;

    float qi = q_h[tid];
    s_q[tid] = qi;
    __syncthreads();
    s_red[tid] = qi * qi;
    __syncthreads();
    for (int s = d_head / 2; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    q_hat_out[h * d_head + tid] = qi * rsqrtf(fmaxf(s_red[0], 1.0e-12f));

    float alpha  = hr_sigmoid(gates_raw[0 * heads + h] + gates_bias[0 * heads + h]);
    float beta   = 2.0f * hr_sigmoid(gates_raw[1 * heads + h] + gates_bias[1 * heads + h]);
    float g_res  = hr_sigmoid(gates_raw[2 * heads + h] + gates_bias[2 * heads + h]);
    float g_fast = hr_sigmoid(gates_raw[3 * heads + h] + gates_bias[3 * heads + h]);
    float g_ep   = hr_sigmoid(gates_raw[4 * heads + h] + gates_bias[4 * heads + h]);
    if (tid == 0) {
        g_fast_out[h] = g_fast;
        g_ep_out[h]   = g_ep;
    }

    float sk_i = 0.0f;
    float qres_i = 0.0f;
    for (int j = 0; j < d_head; ++j) {
        sk_i   += S_h[tid * d_head + j] * s_khat[j];
        qres_i += R_h[tid * d_head + j] * s_q[j];
    }
    s_qres[tid] = qres_i;
    __syncthreads();

    float u_i = beta * (v_h[tid] - alpha * sk_i);
    float y1_i = 0.0f;
    float yres_i = 0.0f;
    for (int j = 0; j < d_head; ++j) {
        float s_new = alpha * S_h[tid * d_head + j] + u_i * s_khat[j];
        S_h[tid * d_head + j] = s_new;
        y1_i   += s_new * s_q[j];
        yres_i += s_new * s_qres[j];
    }

    s_red[tid] = y1_i * y1_i;
    __syncthreads();
    for (int s = d_head / 2; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    float y1_n = y1_i * rsqrtf(s_red[0] / (float)d_head + 1.0e-6f) * fast1_norm_w[h * d_head + tid];
    __syncthreads();

    s_red[tid] = yres_i * yres_i;
    __syncthreads();
    for (int s = d_head / 2; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    float yres_n = yres_i * rsqrtf(s_red[0] / (float)d_head + 1.0e-6f) * res_norm_w[h * d_head + tid];
    y_fast_out[h * d_head + tid] = y1_n + g_res * yres_n;
}

__device__ __forceinline__ void hr_attend_slot(
    int h,
    int tid,
    int s_idx,
    float ts,
    int pos,
    int chunk_size,
    int max_cand,
    int d_head,
    float sharp,
    float recency,
    const float *s_qhat,
    float *s_red,
    const float *cand_k,
    const float *cand_v,
    float &m_val,
    float &l_sum,
    float &acc_v
) {
    u64 base = ((u64)h * max_cand + s_idx) * d_head;
    s_red[tid] = s_qhat[tid] * cand_k[base + tid];
    __syncthreads();
    for (int r = d_head / 2; r > 0; r >>= 1) {
        if (tid < r) s_red[tid] += s_red[tid + r];
        __syncthreads();
    }
    float dist = ((float)pos - ts) / (float)chunk_size;
    float score = s_red[0] * sharp - recency * dist;
    float m_new = fmaxf(m_val, score);
    float a_sc = expf(m_val - m_new);
    float p_w  = expf(score - m_new);
    l_sum = l_sum * a_sc + p_w;
    acc_v = acc_v * a_sc + p_w * cand_v[base + tid];
    m_val = m_new;
    __syncthreads();
}

// 5. Race-Free Dual-Scale Wave-Chunk Episodic Memory Write + Online Softmax + Path Fusion
//    Grid = (heads, 1, 1), Block = (d_head, 1, 1)
extern "C" __global__ void hr_wave_chunk_ep_step(
    const float *q_hat_all,
    const float *k_hat_all,
    const float *v_chunk,
    const float *y_fast_all,
    const float *g_fast_all,
    const float *g_ep_all,
    const float *theta_ep_sharp,
    const float *theta_recency,
    const float *ep_norm_w,
    float *cand_k,
    float *cand_v,
    float *y_chunk_out,
    int pos,
    int chunk_size,
    int n_landmarks,
    int max_cand,
    int heads,
    int d_head,
    int tok_offset
) {
    __shared__ float s_qhat[256];
    __shared__ float s_red[256];

    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (tid >= d_head) return;

    int width = heads * d_head;
    int chunk_idx = pos / chunk_size;
    int in_chunk = pos % chunk_size;
    int cur_slot = chunk_size + in_chunk;

    const float *v_h = v_chunk + (u64)tok_offset * width + h * d_head;
    cand_k[((u64)h * max_cand + cur_slot) * d_head + tid] = k_hat_all[h * d_head + tid];
    cand_v[((u64)h * max_cand + cur_slot) * d_head + tid] = v_h[tid];
    s_qhat[tid] = q_hat_all[h * d_head + tid];
    __syncthreads();

    float sharp   = hr_softplus(theta_ep_sharp[h]) + 1.0f;
    float recency = hr_softplus(theta_recency[h]) * 0.1f;

    float m_val = -1.0e30f;
    float l_sum = 0.0f;
    float acc_v = 0.0f;

    // 1. Historical landmarks (chunks 0 .. chunk_idx - 2)
    if (chunk_idx >= 2) {
        int n_land = (chunk_idx - 1) * n_landmarks;
        for (int l = 0; l < n_land; ++l) {
            int land_c = l / n_landmarks;
            float ts = (float)((land_c + 1) * chunk_size - 1);
            hr_attend_slot(
                h, tid, 2 * chunk_size + l, ts, pos, chunk_size, max_cand, d_head,
                sharp, recency, s_qhat, s_red, cand_k, cand_v, m_val, l_sum, acc_v
            );
        }
    }
    // 2. Exact previous chunk
    if (chunk_idx >= 1) {
        for (int j = 0; j < chunk_size; ++j) {
            float ts = (float)((chunk_idx - 1) * chunk_size + j);
            hr_attend_slot(
                h, tid, j, ts, pos, chunk_size, max_cand, d_head,
                sharp, recency, s_qhat, s_red, cand_k, cand_v, m_val, l_sum, acc_v
            );
        }
    }
    // 3. Causal prefix of active chunk [0 ..= in_chunk]
    for (int j = 0; j <= in_chunk; ++j) {
        float ts = (float)(chunk_idx * chunk_size + j);
        hr_attend_slot(
            h, tid, chunk_size + j, ts, pos, chunk_size, max_cand, d_head,
            sharp, recency, s_qhat, s_red, cand_k, cand_v, m_val, l_sum, acc_v
        );
    }

    float y_ep_i = acc_v / fmaxf(l_sum, 1.0e-12f);
    s_red[tid] = y_ep_i * y_ep_i;
    __syncthreads();
    for (int r = d_head / 2; r > 0; r >>= 1) {
        if (tid < r) s_red[tid] += s_red[tid + r];
        __syncthreads();
    }
    float y_ep_n = y_ep_i * rsqrtf(s_red[0] / (float)d_head + 1.0e-6f) * ep_norm_w[h * d_head + tid];
    float *y_dst = y_chunk_out + (u64)tok_offset * width + h * d_head;
    y_dst[tid] = g_fast_all[h] * y_fast_all[h * d_head + tid] + g_ep_all[h] * y_ep_n;
}

// 6. 100% GPU Chunk-Boundary Wave-Chunk Landmark Summarize + Window Shift
//    Invoked when (pos + 1) % chunk_size == 0. Grid = (heads, 1, 1), Block = (d_head, 1, 1).
extern "C" __global__ void hr_wave_chunk_roll(
    float *cand_k,
    float *cand_v,
    const float *landmark_queries,
    const float *theta_pool_sharp,
    int pos,
    int chunk_size,
    int n_landmarks,
    int max_cand,
    int d_head
) {
    __shared__ float s_q[256];
    __shared__ float s_red[256];

    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (tid >= d_head) return;

    int chunk_idx = pos / chunk_size;
    if (chunk_idx >= 1) {
        int start_slot = 2 * chunk_size + (chunk_idx - 1) * n_landmarks;
        float sharp = hr_softplus(theta_pool_sharp[h]) + 1.0f;

        for (int m = 0; m < n_landmarks; ++m) {
            float qi = landmark_queries[(h * n_landmarks + m) * d_head + tid];
            s_red[tid] = qi * qi;
            __syncthreads();
            for (int r = d_head / 2; r > 0; r >>= 1) {
                if (tid < r) s_red[tid] += s_red[tid + r];
                __syncthreads();
            }
            s_q[tid] = qi * rsqrtf(fmaxf(s_red[0], 1.0e-12f));
            __syncthreads();

            // Online 1-pass softmax pooling over prev_chunk slots [0 .. chunk_size - 1]
            float m_val = -1.0e30f;
            float l_sum = 0.0f;
            float k_acc = 0.0f;
            float v_acc = 0.0f;

            for (int tok_i = 0; tok_i < chunk_size; ++tok_i) {
                u64 base = ((u64)h * max_cand + tok_i) * d_head;
                float ki = cand_k[base + tid];
                float vi = cand_v[base + tid];
                s_red[tid] = s_q[tid] * ki;
                __syncthreads();
                for (int r = d_head / 2; r > 0; r >>= 1) {
                    if (tid < r) s_red[tid] += s_red[tid + r];
                    __syncthreads();
                }
                float l = s_red[0] * sharp;
                float m_new = fmaxf(m_val, l);
                float a_sc = expf(m_val - m_new);
                float p_w  = expf(l - m_new);
                l_sum = l_sum * a_sc + p_w;
                k_acc = k_acc * a_sc + p_w * ki;
                v_acc = v_acc * a_sc + p_w * vi;
                m_val = m_new;
                __syncthreads();
            }

            float inv_l = 1.0f / fmaxf(l_sum, 1.0e-12f);
            float k_bar_i = k_acc * inv_l;
            float v_bar_i = v_acc * inv_l;

            s_red[tid] = k_bar_i * k_bar_i;
            __syncthreads();
            for (int r = d_head / 2; r > 0; r >>= 1) {
                if (tid < r) s_red[tid] += s_red[tid + r];
                __syncthreads();
            }
            float kb_inv = rsqrtf(fmaxf(s_red[0], 1.0e-12f));
            u64 dst = ((u64)h * max_cand + start_slot + m) * d_head;
            cand_k[dst + tid] = k_bar_i * kb_inv;
            cand_v[dst + tid] = v_bar_i;
            __syncthreads();
        }
    }

    // Shift active chunk [chunk_size .. 2*chunk_size - 1] -> [0 .. chunk_size - 1]
    for (int tok_i = 0; tok_i < chunk_size; ++tok_i) {
        u64 src = ((u64)h * max_cand + chunk_size + tok_i) * d_head;
        u64 dst = ((u64)h * max_cand + tok_i) * d_head;
        cand_k[dst + tid] = cand_k[src + tid];
        cand_v[dst + tid] = cand_v[src + tid];
    }
}

// 7. 100% GPU 32-Hop Euler Neumann Resolvent with Schatten-8 + Schur Spectral Guard
//    Grid = (heads, 1, 1), Block = (d_head, 1, 1). Uses L2-hot scratch `mat_m`, `mat_p`, `mat_tmp`.
extern "C" __global__ void hr_resolvent_euler32(
    const float *S_all,
    float *R_bound_all,
    const float *theta_gamma,
    float *mat_m_all,
    float *mat_p_all,
    float *mat_tmp_all,
    float gamma_max,
    int d_head
) {
    __shared__ float s_red[256];
    __shared__ float s_red2[256];

    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (tid >= d_head) return;

    u64 mat_off = (u64)h * d_head * d_head;
    const float *S = S_all + mat_off;
    float *R_out = R_bound_all + mat_off;
    float *M = mat_m_all + mat_off;
    float *P = mat_p_all + mat_off;
    float *Tmp = mat_tmp_all + mat_off;

    // 1. Schur bound: max row L1 (norm_inf) & max col L1 (norm_1)
    float row_l1 = 0.0f;
    float col_l1 = 0.0f;
    for (int j = 0; j < d_head; ++j) {
        row_l1 += fabsf(S[tid * d_head + j]);
        col_l1 += fabsf(S[j * d_head + tid]);
    }
    s_red[tid] = row_l1;
    s_red2[tid] = col_l1;
    __syncthreads();
    for (int r = d_head / 2; r > 0; r >>= 1) {
        if (tid < r) {
            s_red[tid] = fmaxf(s_red[tid], s_red[tid + r]);
            s_red2[tid] = fmaxf(s_red2[tid], s_red2[tid + r]);
        }
        __syncthreads();
    }
    float schur = sqrtf(s_red[0] * s_red2[0] + 1.0e-12f);

    // 2. Schatten-8 bound: M = S^T @ S, Tmp = M @ M, s8 = (||Tmp||_F^2 + 1e-12)^0.125
    for (int j = 0; j < d_head; ++j) {
        float acc = 0.0f;
        for (int k = 0; k < d_head; ++k) {
            acc += S[k * d_head + tid] * S[k * d_head + j];
        }
        M[tid * d_head + j] = acc;
    }
    __syncthreads();

    float row_sq = 0.0f;
    for (int j = 0; j < d_head; ++j) {
        float acc = 0.0f;
        for (int k = 0; k < d_head; ++k) {
            acc += M[tid * d_head + k] * M[k * d_head + j];
        }
        row_sq += acc * acc;
    }
    s_red[tid] = row_sq;
    __syncthreads();
    for (int r = d_head / 2; r > 0; r >>= 1) {
        if (tid < r) s_red[tid] += s_red[tid + r];
        __syncthreads();
    }
    float s8 = powf(s_red[0] + 1.0e-12f, 0.125f);

    float rho = fmaxf(fminf(s8, schur), 1.0f);
    float gamma = gamma_max * hr_sigmoid(theta_gamma[h]);
    float scale = gamma / rho;

    // Initialize M = scale * S, P = I + M
    for (int j = 0; j < d_head; ++j) {
        float m_ij = scale * S[tid * d_head + j];
        M[tid * d_head + j] = m_ij;
        P[tid * d_head + j] = ((tid == j) ? 1.0f : 0.0f) + m_ij;
    }
    __syncthreads();

    // 4 squaring steps: M -> M^2 -> M^4 -> M^8 -> M^16; P <- P @ (I + M^{2^step})
    for (int step = 0; step < 4; ++step) {
        for (int j = 0; j < d_head; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < d_head; ++k) {
                acc += M[tid * d_head + k] * M[k * d_head + j];
            }
            Tmp[tid * d_head + j] = acc;
        }
        __syncthreads();
        for (int j = 0; j < d_head; ++j) {
            M[tid * d_head + j] = Tmp[tid * d_head + j];
        }
        __syncthreads();

        for (int j = 0; j < d_head; ++j) {
            float acc = P[tid * d_head + j];
            for (int k = 0; k < d_head; ++k) {
                acc += P[tid * d_head + k] * M[k * d_head + j];
            }
            Tmp[tid * d_head + j] = acc;
        }
        __syncthreads();
        for (int j = 0; j < d_head; ++j) {
            P[tid * d_head + j] = Tmp[tid * d_head + j];
        }
        __syncthreads();
    }

    // R_out = (scale * S) @ P
    for (int j = 0; j < d_head; ++j) {
        float acc = 0.0f;
        for (int k = 0; k < d_head; ++k) {
            acc += (scale * S[tid * d_head + k]) * P[k * d_head + j];
        }
        R_out[tid * d_head + j] = acc;
    }
}

// 8. Sink-Free Decoupled-RoPE Multi-Head Latent Attention (MLA) Step (Quantized-Aware!)
//    Grid = (heads, 1, 1), Block = 256, dynamic shared_mem = (2 * d_c + d_r + 256) * 4 bytes.
extern "C" __global__ void hr_mla_step(
    const float *q_nope_chunk,
    const float *q_rope_chunk,
    const float *c_kv_norm_chunk,
    const float *k_rope_raw_chunk,
    const u8 *w_uk,
    int uk_kind,
    const u8 *w_uv,
    int uv_kind,
    const float *sink_raw_chunk,
    const float *sink_bias,
    float *cache_c_kv,
    float *cache_k_rope,
    float *y_chunk_out,
    int pos,
    int heads,
    int d_n,
    int d_r,
    int d_c,
    float rope_theta,
    int tok_offset
) {
    extern __shared__ float smem[];
    float *s_q_abs  = smem;                 // d_c
    float *s_q_rope = smem + d_c;           // d_r
    float *s_c_agg  = smem + d_c + d_r;     // d_c
    float *s_red    = smem + 2 * d_c + d_r; // 256

    int h = blockIdx.x;
    int tid = threadIdx.x;
    int width = heads * d_n;
    int half_r = d_r / 2;

    const float *q_nope = q_nope_chunk + (u64)tok_offset * width + h * d_n;
    const float *q_rope = q_rope_chunk + (u64)(tok_offset * heads + h) * d_r;
    const float *c_kv_new = c_kv_norm_chunk + (u64)tok_offset * d_c;
    const float *k_rope_raw = k_rope_raw_chunk + (u64)tok_offset * d_r;
    const float *sink_raw = sink_raw_chunk + (u64)tok_offset * heads;

    // 1. Write new latent c_kv and RoPE(k_rope) at `pos` via head 0
    if (h == 0) {
        for (int c = tid; c < d_c; c += blockDim.x) {
            cache_c_kv[(u64)pos * d_c + c] = c_kv_new[c];
        }
        for (int i = tid; i < half_r; i += blockDim.x) {
            float freq = powf(rope_theta, -((float)(2 * i)) / (float)d_r);
            float ang = (float)pos * freq;
            float cs = cosf(ang), sn = sinf(ang);
            float x1 = k_rope_raw[i], x2 = k_rope_raw[i + half_r];
            cache_k_rope[(u64)pos * d_r + i]          = x1 * cs - x2 * sn;
            cache_k_rope[(u64)pos * d_r + i + half_r] = x1 * sn + x2 * cs;
        }
    }

    // 2. Apply split-half RoPE to q_rope[h]
    for (int i = tid; i < half_r; i += blockDim.x) {
        float freq = powf(rope_theta, -((float)(2 * i)) / (float)d_r);
        float ang = (float)pos * freq;
        float cs = cosf(ang), sn = sinf(ang);
        float x1 = q_rope[i], x2 = q_rope[i + half_r];
        s_q_rope[i]          = x1 * cs - x2 * sn;
        s_q_rope[i + half_r] = x1 * sn + x2 * cs;
    }

    // 3. Latent absorption: s_q_abs[c] = sum_{d=0..d_n-1} q_nope[d] * w_uk[(h*d_n + d)*d_c + c]
    for (int c = tid; c < d_c; c += blockDim.x) {
        float acc = 0.0f;
        for (int d = 0; d < d_n; ++d) {
            u64 idx = ((u64)(h * d_n + d)) * d_c + c;
            acc += q_nope[d] * weight(w_uk, uk_kind, idx);
        }
        s_q_abs[c] = acc;
        s_c_agg[c] = 0.0f;
    }
    __syncthreads();

    // 4. Online Flash-Decoding over latent KV cache [0 ..= pos]
    float scale = rsqrtf((float)(d_n + d_r));
    float m_val = -1.0e30f;
    float l_sum = 0.0f;

    for (int s = 0; s <= pos; ++s) {
        float partial = 0.0f;
        const float *ck_ptr = (s == pos) ? c_kv_new : (cache_c_kv + (u64)s * d_c);
        for (int c = tid; c < d_c; c += blockDim.x) {
            partial += s_q_abs[c] * ck_ptr[c];
        }
        for (int i = tid; i < half_r; i += blockDim.x) {
            float kr1, kr2;
            if (s == pos) {
                float freq = powf(rope_theta, -((float)(2 * i)) / (float)d_r);
                float ang = (float)pos * freq;
                float cs = cosf(ang), sn = sinf(ang);
                float x1 = k_rope_raw[i], x2 = k_rope_raw[i + half_r];
                kr1 = x1 * cs - x2 * sn;
                kr2 = x1 * sn + x2 * cs;
            } else {
                kr1 = cache_k_rope[(u64)s * d_r + i];
                kr2 = cache_k_rope[(u64)s * d_r + i + half_r];
            }
            partial += s_q_rope[i] * kr1 + s_q_rope[i + half_r] * kr2;
        }
        s_red[tid] = partial;
        __syncthreads();
        for (int r = 128; r > 0; r >>= 1) {
            if (tid < r) s_red[tid] += s_red[tid + r];
            __syncthreads();
        }
        float score = s_red[0] * scale;
        float m_new = fmaxf(m_val, score);
        float a_sc  = expf(m_val - m_new);
        float p_w   = expf(score - m_new);
        l_sum = l_sum * a_sc + p_w;
        for (int c = tid; c < d_c; c += blockDim.x) {
            s_c_agg[c] = s_c_agg[c] * a_sc + p_w * ck_ptr[c];
        }
        m_val = m_new;
        __syncthreads();
    }

    float inv_l = 1.0f / fmaxf(l_sum, 1.0e-12f);
    for (int c = tid; c < d_c; c += blockDim.x) {
        s_c_agg[c] *= inv_l;
    }
    __syncthreads();

    float gate = hr_sigmoid(sink_raw[h] + sink_bias[h]);
    float *y_dst = y_chunk_out + (u64)tok_offset * width + h * d_n;
    for (int d = tid; d < d_n; d += blockDim.x) {
        float out_d = 0.0f;
        u64 row_off = ((u64)(h * d_n + d)) * d_c;
        for (int c = 0; c < d_c; ++c) {
            out_d += s_c_agg[c] * weight(w_uv, uv_kind, row_off + c);
        }
        y_dst[d] = out_d * gate;
    }
}

// 9. Reset per-head diagonal fast-weight state S_h = tanh(theta_s0[h]) * I
extern "C" __global__ void hr_init_s0(
    float *S_all,
    const float *theta_s0,
    int d_head
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    if (tid >= d_head) return;
    float scale = tanhf(theta_s0[h]);
    float *S_h = S_all + (u64)h * d_head * d_head;
    for (int j = 0; j < d_head; ++j) {
        S_h[tid * d_head + j] = (tid == j) ? scale : 0.0f;
    }
}
