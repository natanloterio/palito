// Native CUDA kernels for Cycle 18 Wave-3 architectures:
// - `muse-glimmer` (parameterless embd RMSNorm, NORM RoPE on SWA / NoPE on global,
//   sigmoid attn_gate, post_norm_eps=1e-8, logit_scale + softcap)
// - `ricursive` (embedding_scale, learned value residual `v_in = lerp(x0, attn_in, sigmoid(lambda))`,
//   NEOX RoPE on SWA / NoPE on global, clamped SwiGLU `min(gate, limit)` & `clamp(up, -limit, limit)`)
// - `flint` (leading dense + 256-expert top-6 biased-sigmoid MoE + 2 shared experts,
//   SWA + learned per-head `attn_sinks` in attention softmax denominator)

extern "C" __global__ void w3_scale_inplace(float *x, int total, float scale) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) {
        x[i] *= scale;
    }
}

extern "C" __global__ void w3_add_inplace(float *dst, const float *src, int total) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) {
        dst[i] += src[i];
    }
}

// Parameterless RMSNorm (`inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1)` in muse-glimmer.cpp).
// Grid: (count, 1, 1), Block: 256
extern "C" __global__ void w3_rms_norm_unit_inplace(float *x, int width, float eps) {
    x += (u64)blockIdx.x * width;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float v = x[i];
        sq += v * v;
    }
    float inv = rsqrtf(sum_block(sq) / (float)width + eps);
    for (int i = threadIdx.x; i < width; i += 256) {
        x[i] *= inv;
    }
}

// Weighted RMSNorm supporting arbitrary width (`5120`, `6656`, etc.).
// Grid: (count, 1, 1), Block: 256
extern "C" __global__ void w3_rms_norm(const float *x, const u8 *w_bytes, float *y, int width,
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

// Fused post-norm (`post_eps`) + residual add into `x`:
// x[t, i] += rms_norm(sub[t], post_w, post_eps)[i]
// Grid: (count, 1, 1), Block: 256
extern "C" __global__ void w3_post_norm_add(float *x, const float *sub, const u8 *post_w_bytes,
                                            int width, float post_eps) {
    u64 off = (u64)blockIdx.x * width;
    x += off;
    sub += off;
    const float *pw = reinterpret_cast<const float *>(post_w_bytes);
    float sq = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float v = sub[i];
        sq += v * v;
    }
    float inv = rsqrtf(sum_block(sq) / (float)width + post_eps);
    for (int i = threadIdx.x; i < width; i += 256) {
        x[i] += sub[i] * inv * pw[i];
    }
}

// Fused post-attn norm (`post_eps`) + residual add into `x` + pre-FFN norm (`ffn_eps`) into `normed`:
// Grid: (count, 1, 1), Block: 256
extern "C" __global__ void w3_post_norm_add_norm(float *x, const float *sub, const u8 *post_w_bytes,
                                                 float *normed, const u8 *ffn_w_bytes, int width,
                                                 float post_eps, float ffn_eps) {
    u64 off = (u64)blockIdx.x * width;
    x += off;
    sub += off;
    normed += off;
    const float *pw = reinterpret_cast<const float *>(post_w_bytes);
    const float *fw = reinterpret_cast<const float *>(ffn_w_bytes);

    float sq_sub = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float v = sub[i];
        sq_sub += v * v;
    }
    float inv_sub = rsqrtf(sum_block(sq_sub) / (float)width + post_eps);
    __syncthreads();

    float sq_x = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float nx = x[i] + sub[i] * inv_sub * pw[i];
        x[i] = nx;
        sq_x += nx * nx;
    }
    float inv_x = rsqrtf(sum_block(sq_x) / (float)width + ffn_eps);
    for (int i = threadIdx.x; i < width; i += 256) {
        normed[i] = x[i] * inv_x * fw[i];
    }
}

// Fused un-post-normed residual add into `x` + RMSNorm (`eps`) into `normed` (Flint).
// Grid: (count, 1, 1), Block: 256
extern "C" __global__ void w3_add_norm(float *x, const float *sub, float *normed,
                                       const u8 *w_bytes, int width, float eps) {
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

// Value residual interpolation (`ricursive.cpp:128-133`):
// v_in[i] = x0[i] + (attn_in[i] - x0[i]) * mix
extern "C" __global__ void w3_vres_lerp(const float *x0, const float *attn_in, float *v_in,
                                        int total, float mix) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) {
        float base = x0[i];
        v_in[i] = base + (attn_in[i] - base) * mix;
    }
}

// Unpack fused `attn_qkv` `[count, q_w + 2 * kv_w]` into `q`, `k`, `v`.
extern "C" __global__ void w3_unpack_qkv(const float *qkv, float *q, float *k, float *v,
                                         int q_w, int kv_w, int count) {
    int t = blockIdx.y;
    int col = blockIdx.x * 256 + threadIdx.x;
    int stride = q_w + 2 * kv_w;
    if (t >= count || col >= stride) return;
    float val = qkv[(u64)t * stride + col];
    if (col < q_w) {
        q[(u64)t * q_w + col] = val;
    } else if (col < q_w + kv_w) {
        k[(u64)t * kv_w + (col - q_w)] = val;
    } else {
        v[(u64)t * kv_w + (col - q_w - kv_w)] = val;
    }
}

// Per-head QK-RMSNorm + optional RoPE (`neox == 1`: split-half, `neox == 0`: consecutive pairs)
// + KV cache write.
// Grid: (heads + kv_heads, count, 1), Block: 256 (head_dim <= 256)
template<typename KV>
__device__ __forceinline__ void w3_qk_norm_rope_cache_impl(
    float *q, const float *k_in, const float *v_in, const u8 *q_norm_bytes, const u8 *k_norm_bytes,
    KV *k_cache, KV *v_cache, int start_pos, int kv_cap, int heads, int kv_heads, int head_dim,
    int rotary_dim, int has_rope, int neox, float eps, float rope_base) {
    __shared__ float buf[256];
    int item = blockIdx.x;
    int tok = blockIdx.y;
    int tid = threadIdx.x;
    int pos = start_pos + tok;
    int half_rot = rotary_dim >> 1;

    if (item < heads) {
        float *qh = q + ((u64)tok * heads + item) * head_dim;
        const float *qn = reinterpret_cast<const float *>(q_norm_bytes);
        float sq = 0.0f;
        if (tid < head_dim) {
            float v = qh[tid];
            buf[tid] = v;
            sq = v * v;
        }
        float inv = rsqrtf(sum_block(sq) / (float)head_dim + eps);
        if (tid < head_dim) {
            buf[tid] = buf[tid] * inv * qn[tid];
        }
        __syncthreads();

        if (!has_rope) {
            if (tid < head_dim) qh[tid] = buf[tid];
            return;
        }
        if (tid >= rotary_dim && tid < head_dim) {
            qh[tid] = buf[tid];
        }
        if (tid < half_rot) {
            float angle = (float)pos * powf(rope_base, -(float)(2 * tid) / (float)rotary_dim);
            float s = sinf(angle), c = cosf(angle);
            int a = neox ? tid : (2 * tid);
            int b = neox ? (tid + half_rot) : (2 * tid + 1);
            float x0 = buf[a], x1 = buf[b];
            qh[a] = x0 * c - x1 * s;
            qh[b] = x0 * s + x1 * c;
        }
    } else {
        int kh = item - heads;
        const float *kin = k_in + ((u64)tok * kv_heads + kh) * head_dim;
        const float *vin = v_in + ((u64)tok * kv_heads + kh) * head_dim;
        int slot = pos % kv_cap;
        u64 kv_off = ((u64)slot * kv_heads + kh) * head_dim;
        const float *kn = reinterpret_cast<const float *>(k_norm_bytes);
        float sq = 0.0f;
        if (tid < head_dim) {
            float v = kin[tid];
            buf[tid] = v;
            sq = v * v;
        }
        float inv = rsqrtf(sum_block(sq) / (float)head_dim + eps);
        if (tid < head_dim) {
            buf[tid] = buf[tid] * inv * kn[tid];
        }
        __syncthreads();

        if constexpr (sizeof(KV) == sizeof(float) || sizeof(KV) == sizeof(kv_f16)) {
            if (tid < head_dim) {
                kv_store(v_cache, kv_off + tid, vin[tid]);
            }
            if (!has_rope) {
                if (tid < head_dim) kv_store(k_cache, kv_off + tid, buf[tid]);
                return;
            }
            if (tid >= rotary_dim && tid < head_dim) {
                kv_store(k_cache, kv_off + tid, buf[tid]);
            }
            if (tid < half_rot) {
                float angle = (float)pos * powf(rope_base, -(float)(2 * tid) / (float)rotary_dim);
                float s = sinf(angle), c = cosf(angle);
                int a = neox ? tid : (2 * tid);
                int b = neox ? (tid + half_rot) : (2 * tid + 1);
                float x0 = buf[a], x1 = buf[b];
                kv_store(k_cache, kv_off + a, x0 * c - x1 * s);
                kv_store(k_cache, kv_off + b, x0 * s + x1 * c);
            }
        } else {
            if (has_rope && tid < half_rot) {
                float angle = (float)pos * powf(rope_base, -(float)(2 * tid) / (float)rotary_dim);
                float s = sinf(angle), c = cosf(angle);
                int a = neox ? tid : (2 * tid);
                int b = neox ? (tid + half_rot) : (2 * tid + 1);
                float x0 = buf[a], x1 = buf[b];
                buf[a] = x0 * c - x1 * s;
                buf[b] = x0 * s + x1 * c;
            }
            __syncthreads();
            int lane = tid & 31;
            int warp = tid >> 5;
            int n_blks = head_dim >> 5;
            u64 blk_base = kv_off >> 5;
            for (int b = warp; b < n_blks; b += 8) {
                int d = (b << 5) + lane;
                float kv_val = buf[d];
                float vv_val = vin[d];
                if constexpr (sizeof(KV) == sizeof(kv_q8)) {
                    kv_store_q8_warp(k_cache, blk_base + b, kv_val, lane);
                    kv_store_q8_warp(v_cache, blk_base + b, vv_val, lane);
                } else {
                    kv_store_q4_warp(k_cache, blk_base + b, kv_val, lane);
                    kv_store_q4_warp(v_cache, blk_base + b, vv_val, lane);
                }
            }
        }
    }
}

extern "C" __global__ void w3_qk_norm_rope_cache(
    float *q, const float *k_in, const float *v_in, const u8 *q_norm_bytes, const u8 *k_norm_bytes,
    float *k_cache, float *v_cache, int start_pos, int kv_cap, int heads, int kv_heads,
    int head_dim, int rotary_dim, int has_rope, int neox, float eps, float rope_base) {
    w3_qk_norm_rope_cache_impl(q, k_in, v_in, q_norm_bytes, k_norm_bytes, k_cache, v_cache,
                               start_pos, kv_cap, heads, kv_heads, head_dim, rotary_dim, has_rope,
                               neox, eps, rope_base);
}

extern "C" __global__ void w3_qk_norm_rope_cache_decode(
    float *q, const float *k_in, const float *v_in, const u8 *q_norm_bytes, const u8 *k_norm_bytes,
    float *k_cache, float *v_cache, const int *control, int kv_cap, int heads, int kv_heads,
    int head_dim, int rotary_dim, int has_rope, int neox, float eps, float rope_base) {
    w3_qk_norm_rope_cache_impl(q, k_in, v_in, q_norm_bytes, k_norm_bytes, k_cache, v_cache,
                               control[1], kv_cap, heads, kv_heads, head_dim, rotary_dim, has_rope,
                               neox, eps, rope_base);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void w3_qk_norm_rope_cache_f16(
    float *q, const float *k_in, const float *v_in, const u8 *q_norm_bytes, const u8 *k_norm_bytes,
    kv_f16 *k_cache, kv_f16 *v_cache, int start_pos, int kv_cap, int heads, int kv_heads,
    int head_dim, int rotary_dim, int has_rope, int neox, float eps, float rope_base) {
    w3_qk_norm_rope_cache_impl(q, k_in, v_in, q_norm_bytes, k_norm_bytes, k_cache, v_cache,
                               start_pos, kv_cap, heads, kv_heads, head_dim, rotary_dim, has_rope,
                               neox, eps, rope_base);
}

extern "C" __global__ void w3_qk_norm_rope_cache_decode_f16(
    float *q, const float *k_in, const float *v_in, const u8 *q_norm_bytes, const u8 *k_norm_bytes,
    kv_f16 *k_cache, kv_f16 *v_cache, const int *control, int kv_cap, int heads, int kv_heads,
    int head_dim, int rotary_dim, int has_rope, int neox, float eps, float rope_base) {
    w3_qk_norm_rope_cache_impl(q, k_in, v_in, q_norm_bytes, k_norm_bytes, k_cache, v_cache,
                               control[1], kv_cap, heads, kv_heads, head_dim, rotary_dim, has_rope,
                               neox, eps, rope_base);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void w3_qk_norm_rope_cache_q8(
    float *q, const float *k_in, const float *v_in, const u8 *q_norm_bytes, const u8 *k_norm_bytes,
    kv_q8 *k_cache, kv_q8 *v_cache, int start_pos, int kv_cap, int heads, int kv_heads,
    int head_dim, int rotary_dim, int has_rope, int neox, float eps, float rope_base) {
    w3_qk_norm_rope_cache_impl(q, k_in, v_in, q_norm_bytes, k_norm_bytes, k_cache, v_cache,
                               start_pos, kv_cap, heads, kv_heads, head_dim, rotary_dim, has_rope,
                               neox, eps, rope_base);
}

extern "C" __global__ void w3_qk_norm_rope_cache_decode_q8(
    float *q, const float *k_in, const float *v_in, const u8 *q_norm_bytes, const u8 *k_norm_bytes,
    kv_q8 *k_cache, kv_q8 *v_cache, const int *control, int kv_cap, int heads, int kv_heads,
    int head_dim, int rotary_dim, int has_rope, int neox, float eps, float rope_base) {
    w3_qk_norm_rope_cache_impl(q, k_in, v_in, q_norm_bytes, k_norm_bytes, k_cache, v_cache,
                               control[1], kv_cap, heads, kv_heads, head_dim, rotary_dim, has_rope,
                               neox, eps, rope_base);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void w3_qk_norm_rope_cache_q4(
    float *q, const float *k_in, const float *v_in, const u8 *q_norm_bytes, const u8 *k_norm_bytes,
    kv_q4 *k_cache, kv_q4 *v_cache, int start_pos, int kv_cap, int heads, int kv_heads,
    int head_dim, int rotary_dim, int has_rope, int neox, float eps, float rope_base) {
    w3_qk_norm_rope_cache_impl(q, k_in, v_in, q_norm_bytes, k_norm_bytes, k_cache, v_cache,
                               start_pos, kv_cap, heads, kv_heads, head_dim, rotary_dim, has_rope,
                               neox, eps, rope_base);
}

extern "C" __global__ void w3_qk_norm_rope_cache_decode_q4(
    float *q, const float *k_in, const float *v_in, const u8 *q_norm_bytes, const u8 *k_norm_bytes,
    kv_q4 *k_cache, kv_q4 *v_cache, const int *control, int kv_cap, int heads, int kv_heads,
    int head_dim, int rotary_dim, int has_rope, int neox, float eps, float rope_base) {
    w3_qk_norm_rope_cache_impl(q, k_in, v_in, q_norm_bytes, k_norm_bytes, k_cache, v_cache,
                               control[1], kv_cap, heads, kv_heads, head_dim, rotary_dim, has_rope,
                               neox, eps, rope_base);
}
#endif

// Batched causal / SWA attention with optional per-head `attn_sinks` (`flint`), SWA ring wrap
// `tk % kv_cap`, and F32/F16/Q8_0/Q4_0 KV storage.
// Grid: (heads, count, 1), Block: 256 (8 warps cooperate across KV positions).
template<typename KV>
__device__ __forceinline__ void w3_attend_batch_impl(const float *q, const KV *k_cache,
                                                     const KV *v_cache, const float *sinks,
                                                     int has_sinks, float *out, int heads,
                                                     int kv_heads, int head_dim, int start_pos,
                                                     int kv_cap, int is_swa, int swa_window) {
    __shared__ float sh_q[256];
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
    float scale = rsqrtf((float)head_dim);

    const float *qh = q + ((u64)t * heads + h) * head_dim;
    if constexpr (sizeof(KV) == sizeof(kv_q4)) {
        int n_blks = head_dim >> 5;
        for (int b = warp; b < n_blks; b += 8) {
            int d = (b << 5) + lane;
            sh_q[d] = fwht32_unit(qh[d] * scale);
        }
    } else {
        for (int d = threadIdx.x; d < head_dim; d += 256) {
            sh_q[d] = qh[d] * scale;
        }
    }
    __syncthreads();

    int end = pos + 1;
    int start = is_swa ? max(0, end - swa_window) : 0;

    float acc[8] = {};
    int chunks32 = (head_dim + 31) >> 5;
    float m_i = -1e38f;
    float l_i = 0.0f;

    for (int tk = start + warp; tk < end; tk += 8) {
        int slot = tk % kv_cap;
        u64 kv_base = (u64)slot * kv_width + kv_head * head_dim;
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

    float m_max = has_sinks ? sinks[h] : -1e38f;
    for (int w = 0; w < 8; ++w) {
        if (sh_l[w] > 0.0f) m_max = fmaxf(m_max, sh_m[w]);
    }
    float l_sum = has_sinks ? expf(sinks[h] - m_max) : 0.0f;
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
            if constexpr (sizeof(KV) == sizeof(kv_q4)) s = fwht32_unit(s);
            out_h[base + threadIdx.x] = s;
        }
        __syncthreads();
    }
}

extern "C" __global__ void w3_attend_batch(const float *q, const float *k_cache,
                                           const float *v_cache, const float *sinks,
                                           int has_sinks, float *out, int heads, int kv_heads,
                                           int head_dim, int start_pos, int kv_cap, int is_swa,
                                           int swa_window) {
    w3_attend_batch_impl(q, k_cache, v_cache, sinks, has_sinks, out, heads, kv_heads, head_dim,
                         start_pos, kv_cap, is_swa, swa_window);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void w3_attend_batch_f16(const float *q, const kv_f16 *k_cache,
                                               const kv_f16 *v_cache, const float *sinks,
                                               int has_sinks, float *out, int heads, int kv_heads,
                                               int head_dim, int start_pos, int kv_cap, int is_swa,
                                               int swa_window) {
    w3_attend_batch_impl(q, k_cache, v_cache, sinks, has_sinks, out, heads, kv_heads, head_dim,
                         start_pos, kv_cap, is_swa, swa_window);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void w3_attend_batch_q8(const float *q, const kv_q8 *k_cache,
                                              const kv_q8 *v_cache, const float *sinks,
                                              int has_sinks, float *out, int heads, int kv_heads,
                                              int head_dim, int start_pos, int kv_cap, int is_swa,
                                              int swa_window) {
    w3_attend_batch_impl(q, k_cache, v_cache, sinks, has_sinks, out, heads, kv_heads, head_dim,
                         start_pos, kv_cap, is_swa, swa_window);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void w3_attend_batch_q4(const float *q, const kv_q4 *k_cache,
                                              const kv_q4 *v_cache, const float *sinks,
                                              int has_sinks, float *out, int heads, int kv_heads,
                                              int head_dim, int start_pos, int kv_cap, int is_swa,
                                              int swa_window) {
    w3_attend_batch_impl(q, k_cache, v_cache, sinks, has_sinks, out, heads, kv_heads, head_dim,
                         start_pos, kv_cap, is_swa, swa_window);
}
#endif

// Split-K single-token causal / SWA decode attention.
// Grid: (heads, num_splits, 1), Block: 256
template<typename KV>
__device__ __forceinline__ void w3_attend_split_decode_impl(
    const float *q, const KV *k_cache, const KV *v_cache, float *partials, int heads, int kv_heads,
    int head_dim, int pos, int kv_cap, int is_swa, int swa_window, int num_splits) {
    __shared__ float sh_q[256];
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][64];

    int h = blockIdx.x;
    int split = blockIdx.y;
    int kv_head = h / (heads / kv_heads);
    int kv_width = kv_heads * head_dim;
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
            part_dst[head_dim] = -1e38f;
            part_dst[head_dim + 1] = 0.0f;
        }
        return;
    }

    const float *qh = q + (u64)h * head_dim;
    if constexpr (sizeof(KV) == sizeof(kv_q4)) {
        int n_blks = head_dim >> 5;
        for (int b = warp; b < n_blks; b += 8) {
            int d = (b << 5) + lane;
            sh_q[d] = fwht32_unit(qh[d] * scale);
        }
    } else {
        for (int d = threadIdx.x; d < head_dim; d += 256) {
            sh_q[d] = qh[d] * scale;
        }
    }
    __syncthreads();

    float acc[8] = {};
    int chunks32 = (head_dim + 31) >> 5;
    float m_i = -1e38f;
    float l_i = 0.0f;

    for (int tk = s_start + warp; tk < s_end; tk += 8) {
        int slot = tk % kv_cap;
        u64 kv_base = (u64)slot * kv_width + kv_head * head_dim;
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
            if constexpr (sizeof(KV) == sizeof(kv_q4)) s = fwht32_unit(s);
            part_dst[base + threadIdx.x] = s;
        }
        __syncthreads();
    }
}

extern "C" __global__ void w3_attend_split_decode(const float *q, const float *k_cache,
                                                  const float *v_cache, float *partials,
                                                  int heads, int kv_heads, int head_dim, int pos,
                                                  int kv_cap, int is_swa, int swa_window,
                                                  int num_splits) {
    w3_attend_split_decode_impl(q, k_cache, v_cache, partials, heads, kv_heads, head_dim, pos,
                                kv_cap, is_swa, swa_window, num_splits);
}

template<typename KV>
__device__ __forceinline__ void w3_attend_split_decode_graph_impl(
    const float *q, const KV *k_cache, const KV *v_cache, float *partials, int heads, int kv_heads,
    int head_dim, const int *control, int kv_cap, int is_swa, int swa_window, int max_splits) {
    int pos = control[1];
    int total = is_swa ? min(pos + 1, swa_window) : (pos + 1);
    int active_splits = min(max_splits, (total + 15) >> 4);
    if ((int)blockIdx.y >= active_splits) return;
    w3_attend_split_decode_impl(q, k_cache, v_cache, partials, heads, kv_heads, head_dim, pos,
                                kv_cap, is_swa, swa_window, active_splits);
}

extern "C" __global__ void w3_attend_split_decode_graph(const float *q, const float *k_cache,
                                                        const float *v_cache, float *partials,
                                                        int heads, int kv_heads, int head_dim,
                                                        const int *control, int kv_cap, int is_swa,
                                                        int swa_window, int max_splits) {
    w3_attend_split_decode_graph_impl(q, k_cache, v_cache, partials, heads, kv_heads, head_dim,
                                      control, kv_cap, is_swa, swa_window, max_splits);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void w3_attend_split_decode_f16(const float *q, const kv_f16 *k_cache,
                                                      const kv_f16 *v_cache, float *partials,
                                                      int heads, int kv_heads, int head_dim,
                                                      int pos, int kv_cap, int is_swa,
                                                      int swa_window, int num_splits) {
    w3_attend_split_decode_impl(q, k_cache, v_cache, partials, heads, kv_heads, head_dim, pos,
                                kv_cap, is_swa, swa_window, num_splits);
}

extern "C" __global__ void w3_attend_split_decode_graph_f16(const float *q, const kv_f16 *k_cache,
                                                            const kv_f16 *v_cache, float *partials,
                                                            int heads, int kv_heads, int head_dim,
                                                            const int *control, int kv_cap,
                                                            int is_swa, int swa_window,
                                                            int max_splits) {
    w3_attend_split_decode_graph_impl(q, k_cache, v_cache, partials, heads, kv_heads, head_dim,
                                      control, kv_cap, is_swa, swa_window, max_splits);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void w3_attend_split_decode_q8(const float *q, const kv_q8 *k_cache,
                                                     const kv_q8 *v_cache, float *partials,
                                                     int heads, int kv_heads, int head_dim,
                                                     int pos, int kv_cap, int is_swa,
                                                     int swa_window, int num_splits) {
    w3_attend_split_decode_impl(q, k_cache, v_cache, partials, heads, kv_heads, head_dim, pos,
                                kv_cap, is_swa, swa_window, num_splits);
}

extern "C" __global__ void w3_attend_split_decode_graph_q8(const float *q, const kv_q8 *k_cache,
                                                           const kv_q8 *v_cache, float *partials,
                                                           int heads, int kv_heads, int head_dim,
                                                           const int *control, int kv_cap,
                                                           int is_swa, int swa_window,
                                                           int max_splits) {
    w3_attend_split_decode_graph_impl(q, k_cache, v_cache, partials, heads, kv_heads, head_dim,
                                      control, kv_cap, is_swa, swa_window, max_splits);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void w3_attend_split_decode_q4(const float *q, const kv_q4 *k_cache,
                                                     const kv_q4 *v_cache, float *partials,
                                                     int heads, int kv_heads, int head_dim,
                                                     int pos, int kv_cap, int is_swa,
                                                     int swa_window, int num_splits) {
    w3_attend_split_decode_impl(q, k_cache, v_cache, partials, heads, kv_heads, head_dim, pos,
                                kv_cap, is_swa, swa_window, num_splits);
}

extern "C" __global__ void w3_attend_split_decode_graph_q4(const float *q, const kv_q4 *k_cache,
                                                           const kv_q4 *v_cache, float *partials,
                                                           int heads, int kv_heads, int head_dim,
                                                           const int *control, int kv_cap,
                                                           int is_swa, int swa_window,
                                                           int max_splits) {
    w3_attend_split_decode_graph_impl(q, k_cache, v_cache, partials, heads, kv_heads, head_dim,
                                      control, kv_cap, is_swa, swa_window, max_splits);
}
#endif

// Split-K combine with optional learned per-head `attn_sinks[h]` (`flint`).
// Grid: (heads, 1, 1), Block: 256 (num_splits <= 256)
__device__ __forceinline__ void w3_attend_combine_impl(const float *partials, const float *sinks,
                                                       int has_sinks, float *out, int head_dim,
                                                       int num_splits) {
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
        float m_max = has_sinks ? sinks[h] : -1e38f;
        for (int s = 0; s < num_splits; ++s) {
            if (sh_l[s] > 0.0f) m_max = fmaxf(m_max, sh_m[s]);
        }
        float l_tot = has_sinks ? expf(sinks[h] - m_max) : 0.0f;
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

extern "C" __global__ void w3_attend_combine_decode(const float *partials, const float *sinks,
                                                    int has_sinks, float *out, int head_dim,
                                                    int num_splits) {
    w3_attend_combine_impl(partials, sinks, has_sinks, out, head_dim, num_splits);
}

extern "C" __global__ void w3_attend_combine_decode_graph(const float *partials, const float *sinks,
                                                          int has_sinks, float *out,
                                                          const int *control, int head_dim,
                                                          int is_swa, int swa_window,
                                                          int max_splits) {
    int pos = control[1];
    int total = is_swa ? min(pos + 1, swa_window) : (pos + 1);
    int active_splits = min(max_splits, (total + 15) >> 4);
    w3_attend_combine_impl(partials, sinks, has_sinks, out, head_dim, active_splits);
}

// Elementwise sigmoid gate: `x[i] *= sigmoid(gate[i])`.
extern "C" __global__ void w3_sigmoid_mul(float *x, const float *gate, int total) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) {
        x[i] *= 1.0f / (1.0f + expf(-gate[i]));
    }
}

// SwiGLU with optional `limit > 0.0f` clamping (`ggml_compute_forward_swiglu_clamp_f32`):
// gate_c = min(gate, limit), up_c = clamp(up, -limit, limit).
extern "C" __global__ void w3_swiglu_clamp(float *gate, const float *up, int total, float limit) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) {
        float g = gate[i];
        float u = up[i];
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        gate[i] = (g / (1.0f + expf(-g))) * u;
    }
}

extern "C" __global__ void w3_fused_swiglu(const float *gate_up, float *acts, int n_ff_exp,
                                           int k_used) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int slot = blockIdx.y;
    if (i < n_ff_exp && slot < k_used) {
        const float *src = gate_up + (u64)slot * (2 * n_ff_exp);
        float g = src[i];
        float u = src[n_ff_exp + i];
        acts[(u64)slot * n_ff_exp + i] = (g / (1.0f + expf(-g))) * u;
    }
}

// Biased-sigmoid or softmax MoE router (`flint.cpp` + `build_moe_ffn` in `llama-graph.cpp`):
// - `gating_func == 2`: `probs[e] = sigmoid(logits[e])`
// - `gating_func == 1`: `probs[e] = softmax(logits)[e]`
// - `selection_probs[e] = probs[e] + (has_bias ? bias[e] : 0)`
// - Top-k selected by `selection_probs` (ties broken toward smaller `e`)
// - Unbiased `probs[selected]` normalized if `norm_w != 0` (`max(sum, 6.103515625e-5)`) and scaled by `w_scale`.
// Grid: (count, 1, 1), Block: 32
extern "C" __global__ void w3_moe_router_topk(const float *logits, const float *bias, int has_bias,
                                              int *selected_ids, float *selected_weights,
                                              int n_expert, int k_used, int gating_func,
                                              int norm_w, float w_scale) {
    int lane = threadIdx.x & 31;
    const float *row = logits + (u64)blockIdx.x * n_expert;
    int *out_ids = selected_ids + (u64)blockIdx.x * k_used;
    float *out_w = selected_weights + (u64)blockIdx.x * k_used;

    const float neg_inf = -__int_as_float(0x7f800000);
    float vals[16];
    float sels[16];
    int n_local = 0;
    float max_l = neg_inf;

    for (int e = lane; e < n_expert; e += 32) {
        float v = __ldg(row + e);
        if (n_local < 16) vals[n_local] = v;
        if (v > max_l) max_l = v;
        ++n_local;
    }

    float inv_all = 1.0f;
    if (gating_func == 1) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            max_l = fmaxf(max_l, __shfl_xor_sync(0xffffffffu, max_l, off));
        }
        float sum_all = 0.0f;
        if (n_expert <= 512) {
            for (int j = 0; j < n_local; ++j) {
                float p = expf(vals[j] - max_l);
                vals[j] = p;
                sum_all += p;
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
        for (int j = 0; j < n_local; ++j) {
            int e = lane + (j << 5);
            float prob = (gating_func == 2) ? (1.0f / (1.0f + expf(-vals[j])))
                                            : (vals[j] * inv_all);
            vals[j] = prob;
            sels[j] = has_bias ? (prob + __ldg(bias + e)) : prob;
        }
        unsigned int used_mask = 0u;
        float sum_sel = 0.0f;
        for (int k = 0; k < k_used; ++k) {
            int b_id = -1;
            float b_sel = neg_inf;
            float b_prob = 0.0f;
            for (int j = 0; j < n_local; ++j) {
                if (used_mask & (1u << j)) continue;
                float s = sels[j];
                int e = lane + (j << 5);
                if (b_id < 0 || s > b_sel) {
                    b_sel = s;
                    b_prob = vals[j];
                    b_id = e;
                }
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
            if ((b_id & 31) == lane) used_mask |= (1u << (b_id >> 5));
            if (lane == 0) {
                out_ids[k] = b_id;
                out_w[k] = b_prob;
            }
            sum_sel += b_prob;
        }
        float factor = norm_w ? (w_scale / fmaxf(sum_sel, 6.103515625e-5f)) : w_scale;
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
    float factor = norm_w ? (w_scale / fmaxf(sum_sel, 6.103515625e-5f)) : w_scale;
    for (int k = lane; k < k_used; k += 32) {
        out_w[k] *= factor;
    }
}

// Combines `k_used` routed expert outputs `[k_used, width]` + un-gated shared expert `[width]`.
// Grid: ((width + 255) / 256, 1, 1), Block: 256
extern "C" __global__ void w3_moe_combine_shexp(const float *downs, const float *selected_weights,
                                                const float *shexp_out, float *out, int width,
                                                int k_used) {
    int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= width) return;
    float acc = shexp_out[d];
    for (int slot = 0; slot < k_used; ++slot) {
        acc += selected_weights[slot] * downs[(u64)slot * width + d];
    }
    out[d] = acc;
}

// Output logit scale + optional tanh softcap (`muse-glimmer.cpp:173-180`):
// scaled = logit * logit_scale; out = softcap > 0 ? softcap * tanh(scaled / softcap) : scaled.
extern "C" __global__ void w3_scale_softcap(float *logits, int vocab, float logit_scale,
                                            float softcap) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < vocab) {
        float v = logits[i] * logit_scale;
        if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
        }
        logits[i] = v;
    }
}

// Two-stage deterministic GPU argmax.
extern "C" __global__ void w3_argmax_stage1(const float *logits, int vocab, float *part_scores,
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

extern "C" __global__ void w3_argmax_stage2(const float *part_scores, const int *part_ids,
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
