// Native CUDA kernels for `general.architecture = "lfm3"` (Liquid AI LFM3).

__device__ __forceinline__ float lfm3_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float lfm3_silu(float x) {
    return x / (1.0f + expf(-x));
}

// Grid: (rows, 1, 1), Block: 256. Standard weighted RMSNorm.
extern "C" __global__ void lfm3_rms_norm(const float *x, const u8 *w_bytes, float *y, int width,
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

// Fuses: x[t] += (has_post ? RMSNorm(op_out[t], post_w, eps) : op_out[t]);
//        if (has_next) next_normed[t] = RMSNorm(x[t], next_w, eps);
extern "C" __global__ void lfm3_sandwich_residual(float *x, const float *op_out,
                                                  const u8 *post_w_bytes, int has_post,
                                                  float *next_normed, const u8 *next_w_bytes,
                                                  int has_next, int width, float eps) {
    u64 off = (u64)blockIdx.x * width;
    x += off;
    op_out += off;
    if (has_next) next_normed += off;

    float inv_post = 1.0f;
    const float *post_w = has_post ? reinterpret_cast<const float *>(post_w_bytes) : nullptr;
    if (has_post) {
        float sq1 = 0.0f;
        for (int i = threadIdx.x; i < width; i += 256) {
            float v = op_out[i];
            sq1 += v * v;
        }
        inv_post = rsqrtf(sum_block(sq1) / (float)width + eps);
        __syncthreads();
    }

    float sq2 = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float add = has_post ? (op_out[i] * inv_post * post_w[i]) : op_out[i];
        float xv = x[i] + add;
        x[i] = xv;
        if (has_next) sq2 += xv * xv;
    }

    if (has_next) {
        const float *next_w = reinterpret_cast<const float *>(next_w_bytes);
        float inv_next = rsqrtf(sum_block(sq2) / (float)width + eps);
        for (int i = threadIdx.x; i < width; i += 256) {
            next_normed[i] = x[i] * inv_next * next_w[i];
        }
    }
}

extern "C" __global__ void lfm3_swiglu(float *gate, const float *up, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        gate[i] = lfm3_silu(gate[i]) * up[i];
    }
}

// Causal depthwise ShortConv (`l_cache <= 16`, rolling state `d_conv = l_cache - 1` per channel).
// One thread owns one channel `ch` across all `count` tokens in the chunk, holding `st` and `cw`
// in registers!
// Grid: ((width + 255) / 256, 1, 1), Block: 256
extern "C" __global__ void lfm3_shortconv(const float *bcx, const float *conv_w, float *state,
                                          float *y, int width, int l_cache, int count) {
    int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= width) return;

    int d_conv = l_cache - 1;
    const float *cw_ptr = conv_w + (u64)ch * l_cache;
    float *st_ptr = state + (u64)ch * d_conv;

    float cw[16];
    float st[15];
    for (int i = 0; i < l_cache; ++i) cw[i] = cw_ptr[i];
    for (int i = 0; i < d_conv; ++i) st[i] = st_ptr[i];

    for (int t = 0; t < count; ++t) {
        u64 base = (u64)t * 3 * width;
        float b_val = bcx[base + ch];
        float c_val = bcx[base + width + ch];
        float x_val = bcx[base + 2 * width + ch];
        float bx = b_val * x_val;

        float sum = 0.0f;
        for (int tap = 0; tap < d_conv; ++tap) {
            sum += st[tap] * cw[tap];
        }
        sum += bx * cw[d_conv];

        for (int tap = 0; tap < d_conv - 1; ++tap) {
            st[tap] = st[tap + 1];
        }
        st[d_conv - 1] = bx;

        y[(u64)t * width + ch] = c_val * sum;
    }

    for (int i = 0; i < d_conv; ++i) st_ptr[i] = st[i];
}

// Fused QK-RMSNorm + NeoX RoPE + KV cache store.
// Grid: (heads + kv_heads, count, 1), Block: 256
extern "C" __global__ void lfm3_qk_norm_rope_cache(float *q, const float *k_in, const float *v_in,
                                                   const u8 *q_norm_bytes, const u8 *k_norm_bytes,
                                                   const float *rope_freqs, int has_freqs,
                                                   float *k_cache, float *v_cache, int heads,
                                                   int kv_heads, int head_dim, int start_pos,
                                                   float rope_base, float eps) {
    __shared__ float sh[512];
    int blk = blockIdx.x;
    int t = blockIdx.y;
    int pos = start_pos + t;
    int pairs = head_dim >> 1;

    if (blk < heads) {
        float *qh = q + ((u64)t * heads + blk) * head_dim;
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
        for (int pair = threadIdx.x; pair < pairs; pair += 256) {
            float angle = (float)pos * powf(rope_base, -(float)(2 * pair) / (float)head_dim);
            if (has_freqs) angle /= rope_freqs[pair];
            float s, c;
            sincosf(angle, &s, &c);
            float a = sh[pair];
            float b = sh[pair + pairs];
            qh[pair] = a * c - b * s;
            qh[pair + pairs] = a * s + b * c;
        }
    } else {
        int kh = blk - heads;
        int kv_width = kv_heads * head_dim;
        const float *kh_in = k_in + ((u64)t * kv_heads + kh) * head_dim;
        const float *vh_in = v_in + ((u64)t * kv_heads + kh) * head_dim;
        float *kh_dst = k_cache + (u64)pos * kv_width + kh * head_dim;
        float *vh_dst = v_cache + (u64)pos * kv_width + kh * head_dim;
        const float *knw = reinterpret_cast<const float *>(k_norm_bytes);

        float sq = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += 256) {
            float v = kh_in[d];
            sq += v * v;
            vh_dst[d] = vh_in[d];
        }
        float inv_rms = rsqrtf(sum_block(sq) / (float)head_dim + eps);
        for (int d = threadIdx.x; d < head_dim; d += 256) {
            sh[d] = kh_in[d] * inv_rms * knw[d];
        }
        __syncthreads();
        for (int pair = threadIdx.x; pair < pairs; pair += 256) {
            float angle = (float)pos * powf(rope_base, -(float)(2 * pair) / (float)head_dim);
            if (has_freqs) angle /= rope_freqs[pair];
            float s, c;
            sincosf(angle, &s, &c);
            float a = sh[pair];
            float b = sh[pair + pairs];
            kh_dst[pair] = a * c - b * s;
            kh_dst[pair + pairs] = a * s + b * c;
        }
    }
}

// Streaming online-softmax causal GQA attention + fused per-head sigmoid `attn_gate`.
// Grid: (heads, count, 1), Block: 256 (8 warps)
extern "C" __global__ void lfm3_attend_gated_batch(const float *q, const float *k_cache,
                                                   const float *v_cache, const float *attn_gates,
                                                   float *out, int heads, int kv_heads,
                                                   int head_dim, int start_pos, int is_swa,
                                                   int swa_window) {
    __shared__ float sh_q[512];
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][64];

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

    int start = is_swa ? max(0, pos + 1 - swa_window) : 0;
    int end = pos + 1;
    float scale = rsqrtf((float)head_dim);

    float acc[16];
    int chunks32 = (head_dim + 31) >> 5;
    #pragma unroll
    for (int c = 0; c < 16; ++c) acc[c] = 0.0f;

    float m_i = -1e38f;
    float l_i = 0.0f;

    for (int tk = start + warp; tk < end; tk += 8) {
        const float *kh = k_cache + (u64)tk * kv_width + kv_head * head_dim;
        const float *vh = v_cache + (u64)tk * kv_width + kv_head * head_dim;
        float dot = 0.0f;
        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) dot += sh_q[d] * kh[d];
        }
        dot = warp_sum(dot) * scale;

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
    float head_gate = lfm3_sigmoid(attn_gates[(u64)t * heads + h]);
    float inv_l_gated = (l_sum > 0.0f) ? (head_gate / l_sum) : 0.0f;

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
            out_h[base + threadIdx.x] = s * inv_l_gated;
        }
        __syncthreads();
    }
}

// Split-K single-token causal decode attention for LFM3 (`scale = 1 / sqrt(head_dim)`).
extern "C" __global__ void lfm3_attend_split_decode(const float *q, const float *k_cache,
                                                    const float *v_cache, float *partials,
                                                    int heads, int kv_heads, int head_dim, int pos,
                                                    int is_swa, int swa_window, int num_splits) {
    __shared__ float sh_q[512];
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

    float scale = rsqrtf((float)head_dim);
    float acc[16];
    int chunks32 = (head_dim + 31) >> 5;
    #pragma unroll
    for (int c = 0; c < 16; ++c) acc[c] = 0.0f;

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
        dot = warp_sum(dot) * scale;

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

extern "C" __global__ void lfm3_attend_combine_gated_decode(const float *partials,
                                                            const float *attn_gates, float *out,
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
        float gate = lfm3_sigmoid(attn_gates[h]);
        float inv_l = (l_tot > 0.0f) ? (gate / l_tot) : 0.0f;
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

extern "C" __global__ void lfm3_argmax_stage1(const float *logits, int vocab, float *part_scores,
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

extern "C" __global__ void lfm3_argmax_stage2(const float *part_scores, const int *part_ids,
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
