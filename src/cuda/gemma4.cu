// Native CUDA kernels for `gemma4` (E2B, E4B, 12B, 26B/MedGemma2) and `gemma-embedding2`.

__device__ __forceinline__ float g4_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
}

extern "C" __global__ void g4_scale_inplace(float *x, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] *= scale;
    }
}

extern "C" __global__ void g4_add_inplace(float *dst, const float *src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] += src[i];
    }
}

// Grid: (rows, 1, 1), Block: 256. Standard weighted RMSNorm.
extern "C" __global__ void g4_rms_norm(const float *x, const u8 *w_bytes, float *y, int width,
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
    float inv_rms = rsqrtf(sum_block(sq) / (float)width + eps);
    for (int i = threadIdx.x; i < width; i += 256) {
        y[i] = x[i] * inv_rms * w[i];
    }
}

extern "C" __global__ void g4_rms_norm_inplace(float *x, const u8 *w_bytes, int width,
                                               float eps) {
    x += (u64)blockIdx.x * width;
    const float *w = reinterpret_cast<const float *>(w_bytes);
    float sq = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float v = x[i];
        sq += v * v;
    }
    float inv_rms = rsqrtf(sum_block(sq) / (float)width + eps);
    for (int i = threadIdx.x; i < width; i += 256) {
        x[i] = x[i] * inv_rms * w[i];
    }
}

// Fuses: x[t] += RMSNorm(proj[t], post_w, eps)
extern "C" __global__ void g4_post_norm_add(float *x, const float *proj, const u8 *post_w_bytes,
                                            int width, float eps) {
    u64 off = (u64)blockIdx.x * width;
    x += off;
    proj += off;
    const float *post_w = reinterpret_cast<const float *>(post_w_bytes);
    float sq = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float v = proj[i];
        sq += v * v;
    }
    float inv_rms = rsqrtf(sum_block(sq) / (float)width + eps);
    for (int i = threadIdx.x; i < width; i += 256) {
        x[i] += proj[i] * inv_rms * post_w[i];
    }
}

// Fuses: x[t] += RMSNorm(proj[t], post_w, eps); next_normed[t] = RMSNorm(x[t], next_w, eps)
extern "C" __global__ void g4_post_norm_add_norm(float *x, const float *proj,
                                                 const u8 *post_w_bytes, float *next_normed,
                                                 const u8 *next_w_bytes, int width, float eps) {
    u64 off = (u64)blockIdx.x * width;
    x += off;
    proj += off;
    next_normed += off;
    const float *post_w = reinterpret_cast<const float *>(post_w_bytes);
    const float *next_w = reinterpret_cast<const float *>(next_w_bytes);

    float sq1 = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float v = proj[i];
        sq1 += v * v;
    }
    float inv1 = rsqrtf(sum_block(sq1) / (float)width + eps);
    __syncthreads();

    float sq2 = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float xv = x[i] + proj[i] * inv1 * post_w[i];
        x[i] = xv;
        sq2 += xv * xv;
    }
    float inv2 = rsqrtf(sum_block(sq2) / (float)width + eps);
    for (int i = threadIdx.x; i < width; i += 256) {
        next_normed[i] = x[i] * inv2 * next_w[i];
    }
}

// Combines normed model-projected PLE with per-layer token embeddings:
// ple_normed[t, col] = (ple_normed[t, col] + tok_embd[tokens[t], col] * sqrt(d_ple)) / sqrt(2)
// Grid: ((ple_row + 255) / 256, count, 1), Block: 256
extern "C" __global__ void g4_ple_combine(float *ple_normed, const u8 *ple_tok_embd, int kind,
                                          const int *tokens, int ple_row, int d_ple, int count) {
    int col = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (col >= ple_row || t >= count) return;
    int tok = tokens[t];
    float e = weight(ple_tok_embd, kind, (u64)tok * ple_row + col);
    float emb_scale = sqrtf((float)d_ple);
    u64 idx = (u64)t * ple_row + col;
    ple_normed[idx] = (ple_normed[idx] + e * emb_scale) * 0.7071067811865475244f;
}

// Per-layer PLE GeGLU: gated[t, d] = gelu_tanh(gated[t, d]) * ple_all[t * ple_stride + il * d_ple + d]
// Grid: ((d_ple + 255) / 256, count, 1), Block: 256
extern "C" __global__ void g4_ple_geglu(float *gated, const float *ple_all, int d_ple,
                                        int ple_stride, int il, int count) {
    int d = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (d >= d_ple || t >= count) return;
    float g = gated[(u64)t * d_ple + d];
    float p = ple_all[(u64)t * ple_stride + (u64)il * d_ple + d];
    gated[(u64)t * d_ple + d] = g4_gelu_tanh(g) * p;
}

extern "C" __global__ void g4_geglu(float *gate, const float *up, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        gate[i] = g4_gelu_tanh(gate[i]) * up[i];
    }
}

// Splits fused [k_used, 2 * n_ff_exp] into GeGLU activations [k_used, n_ff_exp].
extern "C" __global__ void g4_fused_geglu(const float *gate_up, float *acts, int n_ff_exp,
                                          int k_used) {
    int d = blockIdx.x * 256 + threadIdx.x;
    int slot = blockIdx.y;
    if (d >= n_ff_exp || slot >= k_used) return;
    const float *row = gate_up + (u64)slot * (2 * n_ff_exp);
    acts[(u64)slot * n_ff_exp + d] = g4_gelu_tanh(row[d]) * row[n_ff_exp + d];
}

// Q head RMSNorm + NeoX RoPE (supports any even head_dim <= 1024).
// Grid: (heads, count, 1), Block: 256
extern "C" __global__ void g4_q_norm_rope(float *q, const u8 *q_norm_bytes,
                                          const float *rope_freqs, int has_freqs, int heads,
                                          int head_dim, int start_pos, float rope_base,
                                          float eps) {
    __shared__ float sh[1024];
    int h = blockIdx.x;
    int t = blockIdx.y;
    int pos = start_pos + t;
    float *qh = q + ((u64)t * heads + h) * head_dim;
    const float *nw = reinterpret_cast<const float *>(q_norm_bytes);

    float sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        float v = qh[d];
        sq += v * v;
    }
    float inv_rms = rsqrtf(sum_block(sq) / (float)head_dim + eps);
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        sh[d] = qh[d] * inv_rms * nw[d];
    }
    __syncthreads();

    int pairs = head_dim >> 1;
    for (int pair = threadIdx.x; pair < pairs; pair += 256) {
        float angle = (float)pos * powf(rope_base, -(float)(2 * pair) / (float)head_dim);
        if (has_freqs) {
            angle /= rope_freqs[pair];
        }
        float s, c;
        sincosf(angle, &s, &c);
        float a = sh[pair];
        float b = sh[pair + pairs];
        qh[pair] = a * c - b * s;
        qh[pair + pairs] = a * s + b * c;
    }
}

// K RMSNorm + NeoX RoPE + parameterless V RMSNorm + KV cache write.
// Grid: (kv_heads, count, 1), Block: 256
extern "C" __global__ void g4_kv_norm_rope_cache(const float *k_in, const float *v_in, int k_eq_v,
                                                 const u8 *k_norm_bytes, const float *rope_freqs,
                                                 int has_freqs, float *k_cache, float *v_cache,
                                                 int kv_heads, int head_dim, int start_pos,
                                                 float rope_base, float eps) {
    __shared__ float sh_k[1024];
    int kh = blockIdx.x;
    int t = blockIdx.y;
    int pos = start_pos + t;
    int kv_width = kv_heads * head_dim;
    const float *kh_in = k_in + ((u64)t * kv_heads + kh) * head_dim;
    const float *vh_in = k_eq_v ? kh_in : (v_in + ((u64)t * kv_heads + kh) * head_dim);
    float *kh_dst = k_cache + (u64)pos * kv_width + kh * head_dim;
    float *vh_dst = v_cache + (u64)pos * kv_width + kh * head_dim;
    const float *knw = reinterpret_cast<const float *>(k_norm_bytes);

    float sq_k = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        float kv = kh_in[d];
        sq_k += kv * kv;
    }
    float inv_k = rsqrtf(sum_block(sq_k) / (float)head_dim + eps);
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        sh_k[d] = kh_in[d] * inv_k * knw[d];
    }
    __syncthreads();

    int pairs = head_dim >> 1;
    for (int pair = threadIdx.x; pair < pairs; pair += 256) {
        float angle = (float)pos * powf(rope_base, -(float)(2 * pair) / (float)head_dim);
        if (has_freqs) {
            angle /= rope_freqs[pair];
        }
        float s, c;
        sincosf(angle, &s, &c);
        float a = sh_k[pair];
        float b = sh_k[pair + pairs];
        kh_dst[pair] = a * c - b * s;
        kh_dst[pair + pairs] = a * s + b * c;
    }
    __syncthreads();

    float sq_v = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        float vv = vh_in[d];
        sq_v += vv * vv;
    }
    float inv_v = rsqrtf(sum_block(sq_v) / (float)head_dim + eps);
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        vh_dst[d] = vh_in[d] * inv_v;
    }
}

// Streaming online-softmax GQA attention with attn_scale = 1.0 (supports causal & bidirectional
// symmetric SWA, any head_dim <= 512, or general fallback up to 1024).
// Grid: (heads, count, 1), Block: 256 (8 warps)
extern "C" __global__ void g4_attend_batch(const float *q, const float *k_cache,
                                           const float *v_cache, float *out, int heads,
                                           int kv_heads, int head_dim, int start_pos,
                                           int total_kv, int is_swa, int swa_window, int causal) {
    __shared__ float sh_q[1024];
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][64]; // tiled reduction across 8 warps in 64-dim chunks

    int h = blockIdx.x;
    int t = blockIdx.y;
    int pos = start_pos + t;
    int kv_head = h / (heads / kv_heads);
    int kv_width = kv_heads * head_dim;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    const float *qh = q + ((u64)t * heads + h) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        sh_q[d] = qh[d];
    }
    __syncthreads();

    int start, end;
    if (causal) {
        start = is_swa ? max(0, pos + 1 - swa_window) : 0;
        end = pos + 1;
    } else {
        int half_swa = swa_window / 2;
        start = is_swa ? max(0, pos - half_swa) : 0;
        end = is_swa ? min(total_kv, pos + half_swa + 1) : total_kv;
    }

    // Each lane owns up to 32 elements (head_dim <= 1024: d = lane + 32 * c, c < 32).
    float acc[32];
    int chunks32 = (head_dim + 31) >> 5;
    #pragma unroll
    for (int c = 0; c < 32; ++c) acc[c] = 0.0f;

    float m_i = -1e38f;
    float l_i = 0.0f;

    for (int tk = start + warp; tk < end; tk += 8) {
        const float *kh = k_cache + (u64)tk * kv_width + kv_head * head_dim;
        const float *vh = v_cache + (u64)tk * kv_width + kv_head * head_dim;
        float dot = 0.0f;
        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) {
                dot += sh_q[d] * kh[d];
            }
        }
        dot = warp_sum(dot); // attn_scale = 1.0 in Gemma 4 / EmbeddingGemma-2

        float m_new = fmaxf(m_i, dot);
        float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) {
                acc[c] = acc[c] * alpha + p * vh[d];
            }
        }
    }

    if (lane == 0) {
        sh_m[warp] = m_i;
        sh_l[warp] = l_i;
    }
    __syncthreads();

    float m_max = -1e38f;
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
            out_h[base + threadIdx.x] = s * inv_l;
        }
        __syncthreads();
    }
}

// Split-K single-token causal decode attention (saturates GPU SMs for long sequences).
// Grid: (heads, num_splits, 1), Block: 256
// partials layout per (head, split): [head_dim + 2] floats -> [0..head_dim]: unnormalized o,
// [head_dim]: m, [head_dim + 1]: l.
extern "C" __global__ void g4_attend_split_decode(const float *q, const float *k_cache,
                                                  const float *v_cache, float *partials,
                                                  int heads, int kv_heads, int head_dim, int pos,
                                                  int is_swa, int swa_window, int num_splits) {
    __shared__ float sh_q[1024];
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][64];

    int h = blockIdx.x;
    int split = blockIdx.y;
    int kv_head = h / (heads / kv_heads);
    int kv_width = kv_heads * head_dim;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    int win_start = is_swa ? max(0, pos + 1 - swa_window) : 0;
    int total = pos + 1 - win_start;
    int per_split = (total + num_splits - 1) / num_splits;
    int s_start = win_start + split * per_split;
    int s_end = min(pos + 1, s_start + per_split);

    float *part_dst = partials + ((u64)h * num_splits + split) * (head_dim + 2);
    if (s_start >= s_end) {
        if (threadIdx.x == 0) {
            part_dst[head_dim] = -1e38f;
            part_dst[head_dim + 1] = 0.0f;
        }
        return;
    }

    const float *qh = q + (u64)h * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        sh_q[d] = qh[d];
    }
    __syncthreads();

    float acc[32];
    int chunks32 = (head_dim + 31) >> 5;
    #pragma unroll
    for (int c = 0; c < 32; ++c) acc[c] = 0.0f;

    float m_i = -1e38f;
    float l_i = 0.0f;

    for (int tk = s_start + warp; tk < s_end; tk += 8) {
        const float *kh = k_cache + (u64)tk * kv_width + kv_head * head_dim;
        const float *vh = v_cache + (u64)tk * kv_width + kv_head * head_dim;
        float dot = 0.0f;
        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) dot += sh_q[d] * kh[d];
        }
        dot = warp_sum(dot);

        float m_new = fmaxf(m_i, dot);
        float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) acc[c] = acc[c] * alpha + p * vh[d];
        }
    }

    if (lane == 0) {
        sh_m[warp] = m_i;
        sh_l[warp] = l_i;
    }
    __syncthreads();

    float m_max = -1e38f;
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
            part_dst[base + threadIdx.x] = s;
        }
        __syncthreads();
    }
}

// Grid: (heads, 1, 1), Block: 256 (num_splits <= 256)
extern "C" __global__ void g4_attend_combine_decode(const float *partials, float *out,
                                                    int head_dim, int num_splits) {
    __shared__ float sh_m[256];
    __shared__ float sh_l[256];
    __shared__ float sh_w[256];

    int h = blockIdx.x;
    int tid = threadIdx.x;
    const float *h_part = partials + (u64)h * num_splits * (head_dim + 2);

    float m_s = -1e38f;
    float l_s = 0.0f;
    if (tid < num_splits) {
        m_s = h_part[(u64)tid * (head_dim + 2) + head_dim];
        l_s = h_part[(u64)tid * (head_dim + 2) + head_dim + 1];
    }
    sh_m[tid] = m_s;
    sh_l[tid] = l_s;
    __syncthreads();

    if (tid == 0) {
        float m_max = -1e38f;
        for (int s = 0; s < num_splits; ++s) {
            if (sh_l[s] > 0.0f) m_max = fmaxf(m_max, sh_m[s]);
        }
        float l_tot = 0.0f;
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
            if (ws > 0.0f) {
                acc += ws * h_part[(u64)s * (head_dim + 2) + d];
            }
        }
        out_h[d] = acc;
    }
}

// Router input preparation for Gemma 4 MoE (26B):
// r_out[t, d] = rms_norm_unit(x[t])[d] * (1 / sqrt(width)) * router_scale[d]
// Grid: (count, 1, 1), Block: 256
extern "C" __global__ void g4_router_prep(const float *x, const u8 *router_scale_bytes,
                                          float *r_out, int width, float eps) {
    u64 off = (u64)blockIdx.x * width;
    x += off;
    r_out += off;
    const float *r_scale = reinterpret_cast<const float *>(router_scale_bytes);

    float sq = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float v = x[i];
        sq += v * v;
    }
    float inv_rms = rsqrtf(sum_block(sq) / (float)width + eps);
    float inv_sqrt_w = rsqrtf((float)width);
    float factor = inv_rms * inv_sqrt_w;
    for (int i = threadIdx.x; i < width; i += 256) {
        r_out[i] = x[i] * factor * r_scale[i];
    }
}

// Deterministic top-K + normalized softmax for Gemma 4 MoE router.
// Grid: (count, 1, 1), Block: 32
extern "C" __global__ void g4_router_topk_softmax(const float *logits, int *selected_ids,
                                                  float *selected_weights, int n_expert,
                                                  int k_used) {
    if (threadIdx.x != 0) return;
    int t = blockIdx.x;
    const float *row = logits + (u64)t * n_expert;
    int *out_ids = selected_ids + (u64)t * k_used;
    float *out_w = selected_weights + (u64)t * k_used;

    // Select top-K breaking ties toward smaller expert ID (identical to transformer::route).
    for (int k = 0; k < k_used; ++k) {
        int best_id = -1;
        float best_val = -1e38f;
        for (int e = 0; e < n_expert; ++e) {
            bool already = false;
            for (int prev = 0; prev < k; ++prev) {
                if (out_ids[prev] == e) {
                    already = true;
                    break;
                }
            }
            if (already) continue;
            float v = row[e];
            if (best_id < 0 || v > best_val) {
                best_val = v;
                best_id = e;
            }
        }
        out_ids[k] = best_id;
        out_w[k] = best_val;
    }

    float max_v = out_w[0];
    float sum = 0.0f;
    for (int k = 0; k < k_used; ++k) {
        float e = expf(out_w[k] - max_v);
        out_w[k] = e;
        sum += e;
    }
    float inv_sum = 1.0f / sum;
    for (int k = 0; k < k_used; ++k) {
        out_w[k] *= inv_sum;
    }
}

// Combines `k_used` expert down projections `[k_used, width]` with router probabilities
// and optional per-expert `down_exps_scale[expert_id]`.
// Grid: ((width + 255) / 256, 1, 1), Block: 256
extern "C" __global__ void g4_moe_combine_scale(const float *downs, const int *selected_ids,
                                                const float *selected_weights,
                                                const float *down_exps_scale, int has_scale,
                                                float *moe_out, int width, int k_used) {
    int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= width) return;
    float acc = 0.0f;
    for (int slot = 0; slot < k_used; ++slot) {
        int exp_id = selected_ids[slot];
        float prob = selected_weights[slot];
        float scale = has_scale ? down_exps_scale[exp_id] : 1.0f;
        acc += prob * scale * downs[(u64)slot * width + d];
    }
    moe_out[d] = acc;
}

extern "C" __global__ void g4_softcap(float *logits, int vocab, float cap) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < vocab) {
        logits[i] = cap * tanhf(logits[i] / cap);
    }
}

// Mean-pools `[count, out_dim]` across `t = 0..count` in FP64 into `pooled[0..out_dim]`.
extern "C" __global__ void g4_mean_pool(const float *projected, float *pooled, int count,
                                        int out_dim) {
    int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= out_dim) return;
    double sum = 0.0;
    for (int t = 0; t < count; ++t) {
        sum += (double)projected[(u64)t * out_dim + d];
    }
    pooled[d] = (float)(sum / (double)count);
}

// Two-stage deterministic GPU argmax for fast single-token decode without copying 262k logits.
extern "C" __global__ void g4_argmax_stage1(const float *logits, int vocab, float *part_scores,
                                            int *part_ids) {
    __shared__ float sv[256];
    __shared__ int si[256];
    int tid = threadIdx.x;
    int blocks = gridDim.x;
    float best_v = -1e38f;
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

extern "C" __global__ void g4_argmax_stage2(const float *part_scores, const int *part_ids,
                                            int n_parts, int *out_token) {
    __shared__ float sv[256];
    __shared__ int si[256];
    int tid = threadIdx.x;
    float best_v = -1e38f;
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
