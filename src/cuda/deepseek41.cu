// Native CUDA kernels for DeepSeek-V4.1-Flash-1214 (`deepseek41`):
// - Pure f32 RMSNorm (preserving layer_norm_rms_epsilon = 1e-20 without f16 underflow)
// - 4-stream Manifold-Constrained Hyper-Connections (mHC) with Sinkhorn-Knopp-20 in f32
// - CSA2 / Absorbed MLA with cross-layer KV sharing (`kv_source_layers`),
//   sliding window (128), and Lightning Sparse Indexer (`top_k = 512`).

typedef unsigned long long ds41_u64;

__device__ __forceinline__ float ds41_warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float ds41_block_sum_256(float v) {
    __shared__ float s_part[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = ds41_warp_sum(v);
    if (lane == 0) s_part[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_part[lane] : 0.0f;
        w = ds41_warp_sum(w);
        if (lane == 0) s_part[0] = w;
    }
    __syncthreads();
    return s_part[0];
}

// ============================================================================
// 1. Pure f32 RMSNorm (safe for eps = 1e-20 even on exact zeros / sub-f16 inputs)
// Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
ds41_rms_norm_f32(
    const float *__restrict__ x,
    const float *__restrict__ gamma,
    float *__restrict__ y,
    int width,
    float eps
) {
    float sq = 0.0f;
    for (int i = threadIdx.x; i < width; i += 256) {
        float v = x[i];
        sq += v * v;
    }
    float total_sq = ds41_block_sum_256(sq);
    float inv_rms = rsqrtf(total_sq / (float)width + eps);
    for (int i = threadIdx.x; i < width; i += 256) {
        y[i] = x[i] * inv_rms * gamma[i];
    }
}

// ============================================================================
// 2. Dense f32 Matrix-Vector Multiply: y[rows] = W[rows, cols] @ x[cols]
// Grid: (ceil(rows / 8), 1, 1), Block: (256, 1, 1) [1 warp per row]
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
ds41_matvec_f32(
    const float *__restrict__ w,
    const float *__restrict__ x,
    float *__restrict__ y,
    int rows,
    int cols
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    const float *w_row = w + (ds41_u64)row * (ds41_u64)cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        acc += w_row[c] * x[c];
    }
    acc = ds41_warp_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

// ============================================================================
// 3. 4-Stream mHC Routing + Sinkhorn-Knopp-20 Projection (pure f32)
// Grid: (1, 1, 1), Block: (32, 1, 1)
// Supports S <= 8 (4 streams default).
// ============================================================================
extern "C" __global__ void __launch_bounds__(32)
ds41_mhc_sinkhorn20_f32(
    const float *__restrict__ pre_lin,   // [S]
    const float *__restrict__ post_lin,  // [S]
    const float *__restrict__ res_lin,   // [S * S]
    const float *__restrict__ b_pre,     // [S]
    const float *__restrict__ b_post,    // [S]
    const float *__restrict__ b_res,     // [S * S]
    float alpha_pre,
    float alpha_post,
    float alpha_res,
    float *__restrict__ h_pre_out,       // [S]
    float *__restrict__ h_post_out,      // [S]
    float *__restrict__ h_res_out,       // [S * S]
    int streams,
    int sinkhorn_iters,
    float sinkhorn_eps
) {
    if (threadIdx.x != 0) return;

    for (int i = 0; i < streams; ++i) {
        float vp = alpha_pre * pre_lin[i] + b_pre[i];
        h_pre_out[i] = 1.0f / (1.0f + expf(-vp)) + sinkhorn_eps;
        float vq = alpha_post * post_lin[i] + b_post[i];
        h_post_out[i] = 2.0f / (1.0f + expf(-vq));
    }

    // comb layout is [src_hc, dst_hc] in row-major (ggml ne[0]=dst, ne[1]=src).
    // Matches llama.cpp build_hc_sinkhorn:
    // 1) per-row softmax over dst + sinkhorn_eps
    // 2) column normalization
    // 3) (sinkhorn_iters - 1) x (row normalization, column normalization)
    float mat[64]; // S <= 8
    int ss = streams * streams;
    for (int i = 0; i < streams; ++i) {
        int base = i * streams;
        float row_max = -3.402823466e+38f;
        for (int j = 0; j < streams; ++j) {
            float raw = alpha_res * res_lin[base + j] + b_res[base + j];
            mat[base + j] = raw;
            if (raw > row_max) row_max = raw;
        }
        float rsum = 0.0f;
        for (int j = 0; j < streams; ++j) {
            float e = expf(mat[base + j] - row_max);
            mat[base + j] = e;
            rsum += e;
        }
        float inv_r = 1.0f / rsum;
        for (int j = 0; j < streams; ++j) {
            mat[base + j] = mat[base + j] * inv_r + sinkhorn_eps;
        }
    }

    // Initial column normalization
    for (int j = 0; j < streams; ++j) {
        float csum = sinkhorn_eps;
        for (int i = 0; i < streams; ++i) {
            csum += mat[i * streams + j];
        }
        float inv_c = 1.0f / csum;
        for (int i = 0; i < streams; ++i) {
            mat[i * streams + j] *= inv_c;
        }
    }

    for (int iter = 1; iter < sinkhorn_iters; ++iter) {
        // Row normalization
        for (int i = 0; i < streams; ++i) {
            float rsum = sinkhorn_eps;
            int base = i * streams;
            for (int j = 0; j < streams; ++j) {
                rsum += mat[base + j];
            }
            float inv_r = 1.0f / rsum;
            for (int j = 0; j < streams; ++j) {
                mat[base + j] *= inv_r;
            }
        }
        // Column normalization
        for (int j = 0; j < streams; ++j) {
            float csum = sinkhorn_eps;
            for (int i = 0; i < streams; ++i) {
                csum += mat[i * streams + j];
            }
            float inv_c = 1.0f / csum;
            for (int i = 0; i < streams; ++i) {
                mat[i * streams + j] *= inv_c;
            }
        }
    }

    for (int idx = 0; idx < ss; ++idx) {
        h_res_out[idx] = mat[idx];
    }
}

// ============================================================================
// 4. mHC Pre-Mix: mixed[d] = sum_s h_pre[s] * res_hc[s, d]
// Grid: (ceil(width / 256), 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
ds41_mhc_pre_mix_f32(
    const float *__restrict__ res_hc,   // [S, width]
    const float *__restrict__ h_pre,    // [S]
    float *__restrict__ mixed,          // [width]
    int width,
    int streams
) {
    int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= width) return;
    float acc = 0.0f;
    for (int s = 0; s < streams; ++s) {
        acc += h_pre[s] * res_hc[(ds41_u64)s * (ds41_u64)width + d];
    }
    mixed[d] = acc;
}

// ============================================================================
// 5. mHC Post-Mix: res_out[dst, d] = sum_src h_res[src, dst] * res_hc[src, d] + h_post[dst] * sub_out[d]
// Grid: (ceil(width / 256), streams, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
ds41_mhc_post_mix_f32(
    const float *__restrict__ res_hc,   // [S, width]
    const float *__restrict__ sub_out,  // [width]
    const float *__restrict__ h_res,    // [src=S, dst=S] (row-major)
    const float *__restrict__ h_post,   // [S]
    float *__restrict__ res_out,        // [S, width]
    int width,
    int streams
) {
    int d = blockIdx.x * 256 + threadIdx.x;
    int dst = blockIdx.y;
    if (d >= width || dst >= streams) return;

    float acc = h_post[dst] * sub_out[d];
    for (int src = 0; src < streams; ++src) {
        acc += h_res[src * streams + dst] * res_hc[(ds41_u64)src * (ds41_u64)width + d];
    }
    res_out[(ds41_u64)dst * (ds41_u64)width + d] = acc;
}

// ============================================================================
// 6. MLA KV Latent RMSNorm + Decoupled NeoX RoPE (KV source layer)
// Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
ds41_mla_rope_and_cache_f32(
    const float *__restrict__ kv_a_raw,     // [kv_lora_rank + rope_dim]
    const float *__restrict__ kv_a_norm,    // [kv_lora_rank]
    float *__restrict__ q_rope,             // [n_heads * rope_dim] (in-place)
    float *__restrict__ latent_cache,       // [max_seq_len, kv_lora_rank + rope_dim]
    int pos,
    int n_heads,
    int kv_lora_rank,
    int rope_dim,
    float rms_eps,
    float rope_freq_base,
    float rope_scale
) {
    int tid = threadIdx.x;
    int lat_stride = kv_lora_rank + rope_dim;
    float *dst = latent_cache + (ds41_u64)pos * (ds41_u64)lat_stride;

    // 1. Pure f32 RMSNorm on c_kv
    float sq = 0.0f;
    for (int i = tid; i < kv_lora_rank; i += 256) {
        float v = kv_a_raw[i];
        sq += v * v;
    }
    float total_sq = ds41_block_sum_256(sq);
    float inv_rms = rsqrtf(total_sq / (float)kv_lora_rank + rms_eps);
    for (int i = tid; i < kv_lora_rank; i += 256) {
        dst[i] = kv_a_raw[i] * inv_rms * kv_a_norm[i];
    }

    // 2. NeoX RoPE on k_rope
    int half_r = rope_dim >> 1;
    float scaled_pos = (float)pos / rope_scale;
    const float *kr_in = kv_a_raw + kv_lora_rank;
    float *kr_dst = dst + kv_lora_rank;
    for (int i = tid; i < half_r; i += 256) {
        float freq = powf(rope_freq_base, (-2.0f * (float)i) / (float)rope_dim);
        float angle = scaled_pos * freq;
        float cs = cosf(angle);
        float sn = sinf(angle);
        float x0 = kr_in[i];
        float x1 = kr_in[i + half_r];
        kr_dst[i]          = x0 * cs - x1 * sn;
        kr_dst[i + half_r] = x0 * sn + x1 * cs;
    }

    // 3. NeoX RoPE on q_rope [n_heads, rope_dim]
    int total_pairs = n_heads * half_r;
    for (int idx = tid; idx < total_pairs; idx += 256) {
        int h = idx / half_r;
        int i = idx - h * half_r;
        float freq = powf(rope_freq_base, (-2.0f * (float)i) / (float)rope_dim);
        float angle = scaled_pos * freq;
        float cs = cosf(angle);
        float sn = sinf(angle);
        float *qh = q_rope + h * rope_dim;
        float x0 = qh[i];
        float x1 = qh[i + half_r];
        qh[i]          = x0 * cs - x1 * sn;
        qh[i + half_r] = x0 * sn + x1 * cs;
    }
}

// ============================================================================
// 7. Query-only NeoX RoPE (for CSA2 KV-sharing consumer layers)
// Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
ds41_apply_rope_q_only_f32(
    float *__restrict__ q_rope,             // [n_heads * rope_dim] (in-place)
    int pos,
    int n_heads,
    int rope_dim,
    float rope_freq_base,
    float rope_scale
) {
    int tid = threadIdx.x;
    int half_r = rope_dim >> 1;
    float scaled_pos = (float)pos / rope_scale;
    int total_pairs = n_heads * half_r;
    for (int idx = tid; idx < total_pairs; idx += 256) {
        int h = idx / half_r;
        int i = idx - h * half_r;
        float freq = powf(rope_freq_base, (-2.0f * (float)i) / (float)rope_dim);
        float angle = scaled_pos * freq;
        float cs = cosf(angle);
        float sn = sinf(angle);
        float *qh = q_rope + h * rope_dim;
        float x0 = qh[i];
        float x1 = qh[i + half_r];
        qh[i]          = x0 * cs - x1 * sn;
        qh[i + half_r] = x0 * sn + x1 * cs;
    }
}

// ============================================================================
// 7b. In-place MLA KV Latent RMSNorm + Trailing NeoX RoPE (real GGUF `attn_kv`)
// Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
ds41_mla_rope_and_cache_inplace_f32(
    const float *__restrict__ kv_raw,       // [kv_lora_rank]
    const float *__restrict__ kv_a_norm,    // [kv_lora_rank]
    float *__restrict__ q_all,              // [n_heads * kv_lora_rank] (in-place RoPE on trailing rope_dim)
    float *__restrict__ latent_cache,       // [max_seq_len, kv_lora_rank]
    int pos,
    int n_heads,
    int kv_lora_rank,
    int rope_dim,
    float rms_eps,
    float rope_freq_base,
    float rope_scale
) {
    int tid = threadIdx.x;
    float *dst = latent_cache + (ds41_u64)pos * (ds41_u64)kv_lora_rank;

    // 1. Pure f32 RMSNorm on kv_raw -> dst
    float sq = 0.0f;
    for (int i = tid; i < kv_lora_rank; i += 256) {
        float v = kv_raw[i];
        sq += v * v;
    }
    float total_sq = ds41_block_sum_256(sq);
    float inv_rms = rsqrtf(total_sq / (float)kv_lora_rank + rms_eps);
    for (int i = tid; i < kv_lora_rank; i += 256) {
        dst[i] = kv_raw[i] * inv_rms * kv_a_norm[i];
    }
    __syncthreads();

    // 2. NeoX RoPE in-place on trailing rope_dim of dst and each q head
    if (rope_dim <= 0 || rope_dim > kv_lora_rank) return;
    int rope_off = kv_lora_rank - rope_dim;
    int half_r = rope_dim >> 1;
    float scaled_pos = (float)pos / rope_scale;
    float *kr_dst = dst + rope_off;
    for (int i = tid; i < half_r; i += 256) {
        float freq = powf(rope_freq_base, (-2.0f * (float)i) / (float)rope_dim);
        float angle = scaled_pos * freq;
        float cs = cosf(angle);
        float sn = sinf(angle);
        float x0 = kr_dst[i];
        float x1 = kr_dst[i + half_r];
        kr_dst[i]          = x0 * cs - x1 * sn;
        kr_dst[i + half_r] = x0 * sn + x1 * cs;
    }

    int total_pairs = n_heads * half_r;
    for (int idx = tid; idx < total_pairs; idx += 256) {
        int h = idx / half_r;
        int i = idx - h * half_r;
        float freq = powf(rope_freq_base, (-2.0f * (float)i) / (float)rope_dim);
        float angle = scaled_pos * freq;
        float cs = cosf(angle);
        float sn = sinf(angle);
        float *qh = q_all + (ds41_u64)h * (ds41_u64)kv_lora_rank + rope_off;
        float x0 = qh[i];
        float x1 = qh[i + half_r];
        qh[i]          = x0 * cs - x1 * sn;
        qh[i + half_r] = x0 * sn + x1 * cs;
    }
}

// ============================================================================
// 7c. Query-only (or Attention Output De-RoPE) Trailing NeoX RoPE (in-place on [n_heads, kv_lora_rank])
// Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
ds41_apply_rope_q_inplace_f32(
    float *__restrict__ q_all,              // [n_heads * kv_lora_rank] (in-place)
    int pos,
    int n_heads,
    int kv_lora_rank,
    int rope_dim,
    float rope_freq_base,
    float rope_scale,
    int inverse
) {
    if (rope_dim <= 0 || rope_dim > kv_lora_rank) return;
    int tid = threadIdx.x;
    int rope_off = kv_lora_rank - rope_dim;
    int half_r = rope_dim >> 1;
    float scaled_pos = (float)pos / rope_scale;
    float sign = inverse ? -1.0f : 1.0f;
    int total_pairs = n_heads * half_r;
    for (int idx = tid; idx < total_pairs; idx += 256) {
        int h = idx / half_r;
        int i = idx - h * half_r;
        float freq = powf(rope_freq_base, (-2.0f * (float)i) / (float)rope_dim);
        float angle = sign * scaled_pos * freq;
        float cs = cosf(angle);
        float sn = sinf(angle);
        float *qh = q_all + (ds41_u64)h * (ds41_u64)kv_lora_rank + rope_off;
        float x0 = qh[i];
        float x1 = qh[i + half_r];
        qh[i]          = x0 * cs - x1 * sn;
        qh[i + half_r] = x0 * sn + x1 * cs;
    }
}

// ============================================================================
// 8. Sparse Indexer: Normalize & Store K at `pos`
// Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
ds41_indexer_norm_store_f32(
    const float *__restrict__ k_raw,
    const float *__restrict__ k_norm,
    float *__restrict__ idx_k_cache,        // [max_seq_len, idx_dim]
    int pos,
    int idx_dim,
    float rms_eps
) {
    float sq = 0.0f;
    for (int i = threadIdx.x; i < idx_dim; i += 256) {
        float v = k_raw[i];
        sq += v * v;
    }
    float total_sq = ds41_block_sum_256(sq);
    float inv_rms = rsqrtf(total_sq / (float)idx_dim + rms_eps);
    float *dst = idx_k_cache + (ds41_u64)pos * (ds41_u64)idx_dim;
    for (int i = threadIdx.x; i < idx_dim; i += 256) {
        dst[i] = k_raw[i] * inv_rms * k_norm[i];
    }
}

// ============================================================================
// 9. Sparse Indexer: Score positions [0 .. win_start)
// Grid: (ceil(win_start / 8), 1, 1), Block: (256, 1, 1) [1 warp per position]
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
ds41_indexer_score_f32(
    const float *__restrict__ q_idx,        // [idx_heads, idx_dim]
    const float *__restrict__ w_idx,        // [idx_heads]
    const float *__restrict__ idx_k_cache,  // [max_seq_len, idx_dim]
    float *__restrict__ scores,             // [max_seq_len]
    int win_start,
    int idx_heads,
    int idx_dim
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t = blockIdx.x * 8 + warp;
    if (t >= win_start) return;

    const float *kt = idx_k_cache + (ds41_u64)t * (ds41_u64)idx_dim;
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float *qh = q_idx + (ds41_u64)h * (ds41_u64)idx_dim;
        float dot = 0.0f;
        for (int d = lane; d < idx_dim; d += 32) {
            dot += qh[d] * kt[d];
        }
        dot = ds41_warp_sum(dot);
        if (lane == 0 && dot > 0.0f) {
            total += w_idx[h] * dot;
        }
    }
    if (lane == 0) {
        scores[t] = total;
    }
}

// ============================================================================
// 10. Sparse Indexer: Select Top-K from [0..win_start) + Sliding Window [win_start..pos]
// Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
ds41_indexer_select_topk_f32(
    float *__restrict__ scores,             // [max_seq_len] (mutated in-place)
    int *__restrict__ sel_indices,          // [max_seq_len]
    int *__restrict__ sel_count_out,        // [1]
    int pos,
    int sliding_window,
    int top_k
) {
    __shared__ float sv[256];
    __shared__ int si[256];
    __shared__ int picked[2048];

    int tid = threadIdx.x;
    int n_vis = pos + 1;
    int win_start = (n_vis > sliding_window) ? (n_vis - sliding_window) : 0;

    if (win_start <= top_k) {
        for (int t = tid; t < n_vis; t += 256) {
            sel_indices[t] = t;
        }
        if (tid == 0) sel_count_out[0] = n_vis;
        return;
    }

    int take = (top_k < 2048) ? top_k : 2048;
    const float neg_inf = -__int_as_float(0x7f800000);

    for (int k = 0; k < take; ++k) {
        float best_v = neg_inf;
        int best_i = -1;
        for (int t = tid; t < win_start; t += 256) {
            float v = scores[t];
            if (best_i < 0 || v > best_v || (v == best_v && t < best_i)) {
                best_v = v;
                best_i = t;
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
            int win = si[0];
            picked[k] = win;
            scores[win] = neg_inf;
        }
        __syncthreads();
    }

    // Sort picked[0..take] ascending for deterministic summation order.
    if (tid == 0) {
        for (int i = 1; i < take; ++i) {
            int key = picked[i];
            int j = i - 1;
            while (j >= 0 && picked[j] > key) {
                picked[j + 1] = picked[j];
                --j;
            }
            picked[j + 1] = key;
        }
    }
    __syncthreads();

    for (int i = tid; i < take; i += 256) {
        sel_indices[i] = picked[i];
    }
    int win_len = n_vis - win_start;
    for (int i = tid; i < win_len; i += 256) {
        sel_indices[take + i] = win_start + i;
    }
    if (tid == 0) {
        sel_count_out[0] = take + win_len;
    }
}

// ============================================================================
// 11. CSA2 Indexed Absorbed MLA Attention + Fused W_uv Projection (pure f32)
// Grid: (n_heads, 1, 1), Block: (128, 1, 1) [4 warps]
// Dynamic SMEM: (5 * kv_lora_rank + 8) * sizeof(float)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128)
ds41_csa2_mla_attend_f32(
    const float *__restrict__ q_abs,        // [n_heads, kv_lora_rank]
    const float *__restrict__ q_rope,       // [n_heads, rope_dim]
    const float *__restrict__ latent_cache, // [max_seq_len, kv_lora_rank + rope_dim]
    const float *__restrict__ w_uv,         // [n_heads, v_head_dim, kv_lora_rank]
    const float *__restrict__ attn_sinks,   // [n_heads] (optional, guarded by has_sinks)
    const int *__restrict__ sel_indices,    // [max_seq_len]
    const int *__restrict__ sel_count_d,    // [1]
    float *__restrict__ out_v,              // [n_heads, v_head_dim]
    int kv_lora_rank,
    int rope_dim,
    int key_length,
    int v_head_dim,
    int has_w_uv,
    int has_sinks
) {
    extern __shared__ float smem[];
    float *s_m_warp = smem;                         // [4]
    float *s_l_warp = smem + 4;                     // [4]
    float *s_o_warp = smem + 8;                     // [4, kv_lora_rank]
    float *s_olat   = smem + 8 + 4 * kv_lora_rank;  // [kv_lora_rank]

    int h = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int sel_count = sel_count_d[0];
    int lat_stride = kv_lora_rank + rope_dim;
    float scale = rsqrtf((float)key_length);

    const float *qa_h = q_abs  + (ds41_u64)h * (ds41_u64)kv_lora_rank;
    const float *qr_h = q_rope + (ds41_u64)h * (ds41_u64)rope_dim;
    float *ow = s_o_warp + warp_id * kv_lora_rank;

    for (int i = lane; i < kv_lora_rank; i += 32) {
        ow[i] = 0.0f;
    }

    float m_cur = -3.402823466e+38f;
    float l_cur = 0.0f;

    for (int idx = warp_id; idx < sel_count; idx += 4) {
        int s = sel_indices[idx];
        const float *lat_s = latent_cache + (ds41_u64)s * (ds41_u64)lat_stride;
        const float *ckv_s = lat_s;
        const float *kr_s  = lat_s + kv_lora_rank;

        float dot = 0.0f;
        for (int i = lane; i < kv_lora_rank; i += 32) {
            dot += qa_h[i] * ckv_s[i];
        }
        for (int r = lane; r < rope_dim; r += 32) {
            dot += qr_h[r] * kr_s[r];
        }
        dot = ds41_warp_sum(dot);
        dot = __shfl_sync(0xffffffffu, dot, 0) * scale;

        float m_next = fmaxf(m_cur, dot);
        float alpha_old = (l_cur > 0.0f) ? expf(m_cur - m_next) : 0.0f;
        float p_new = expf(dot - m_next);
        l_cur = l_cur * alpha_old + p_new;
        for (int i = lane; i < kv_lora_rank; i += 32) {
            ow[i] = ow[i] * alpha_old + p_new * ckv_s[i];
        }
        m_cur = m_next;
    }

    if (lane == 0) {
        s_m_warp[warp_id] = m_cur;
        s_l_warp[warp_id] = l_cur;
    }
    __syncthreads();

    float m_glob = has_sinks ? attn_sinks[h] : -3.402823466e+38f;
    for (int w = 0; w < 4; ++w) {
        if (s_l_warp[w] > 0.0f && s_m_warp[w] > m_glob) {
            m_glob = s_m_warp[w];
        }
    }
    float w0 = (s_l_warp[0] > 0.0f) ? expf(s_m_warp[0] - m_glob) : 0.0f;
    float w1 = (s_l_warp[1] > 0.0f) ? expf(s_m_warp[1] - m_glob) : 0.0f;
    float w2 = (s_l_warp[2] > 0.0f) ? expf(s_m_warp[2] - m_glob) : 0.0f;
    float w3 = (s_l_warp[3] > 0.0f) ? expf(s_m_warp[3] - m_glob) : 0.0f;
    float l_glob = (has_sinks ? expf(attn_sinks[h] - m_glob) : 0.0f)
                 + s_l_warp[0] * w0 + s_l_warp[1] * w1 + s_l_warp[2] * w2 + s_l_warp[3] * w3;
    float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;

    for (int i = tid; i < kv_lora_rank; i += 128) {
        float acc = s_o_warp[0 * kv_lora_rank + i] * w0
                  + s_o_warp[1 * kv_lora_rank + i] * w1
                  + s_o_warp[2 * kv_lora_rank + i] * w2
                  + s_o_warp[3 * kv_lora_rank + i] * w3;
        s_olat[i] = acc * inv_l;
    }
    __syncthreads();

    // Fused per-head W_uv projection (when present), or direct copy s_olat -> out_v[h].
    float *ov_dst = out_v + (ds41_u64)h * (ds41_u64)v_head_dim;
    if (has_w_uv) {
        const float *uv_head = w_uv + (ds41_u64)h * (ds41_u64)(v_head_dim * kv_lora_rank);
        for (int j = warp_id; j < v_head_dim; j += 4) {
            const float *uv_row = uv_head + (ds41_u64)j * (ds41_u64)kv_lora_rank;
            float v_acc = 0.0f;
            for (int i = lane; i < kv_lora_rank; i += 32) {
                v_acc += uv_row[i] * s_olat[i];
            }
            v_acc = ds41_warp_sum(v_acc);
            if (lane == 0) {
                ov_dst[j] = v_acc;
            }
        }
    } else {
        int copy_dim = (v_head_dim < kv_lora_rank) ? v_head_dim : kv_lora_rank;
        for (int i = tid; i < copy_dim; i += 128) {
            ov_dst[i] = s_olat[i];
        }
    }
}

// ============================================================================
// 12. Clamped SwiGLU Activation (pure f32): gate[i] = silu(clamp(gate[i])) * clamp(up[i])
// Grid: (ceil(count / 256), 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
ds41_clamped_swiglu_f32(
    float *__restrict__ gate,
    const float *__restrict__ up,
    int count,
    float clamp_val
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    float g = gate[i];
    float u = up[i];
    if (clamp_val > 0.0f) {
        g = fminf(fmaxf(g, -clamp_val), clamp_val);
        u = fminf(fmaxf(u, -clamp_val), clamp_val);
    }
    float silu = g / (1.0f + expf(-g));
    gate[i] = silu * u;
}

// ============================================================================
// 13. Weighted Accumulate (AXPY): dst[i] += scale * src[i]
// Grid: (ceil(count / 256), 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
ds41_axpy_f32(
    float *__restrict__ dst,
    const float *__restrict__ src,
    float scale,
    int count
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    dst[i] += scale * src[i];
}

// ============================================================================
// 14. Engram Residual Gate Update (pure f32)
// Grid: (streams, 1, 1), Block: (256, 1, 1)
// Matches llama.cpp deepseek41 build_engram:
//   dot[s]  = sum_d (rms_norm(x[s])[d] * rms_norm(key[s])[d] * engram_gate[s, d]) / sqrt(width)
//   gate[s] = sigmoid(copysign(sqrt(max(|dot[s]|, 1e-6)), dot[s]))
//   x[s, d] += value[d] * gate[s]
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
ds41_engram_apply_f32(
    float *__restrict__ res_hc,             // [streams, width] (updated in-place)
    const float *__restrict__ engram_kv,    // [(streams + 1), width]: [key[0..streams], value]
    const float *__restrict__ engram_gate,  // [streams, width]
    int width,
    int streams,
    float rms_eps
) {
    int s = blockIdx.x;
    if (s >= streams) return;
    int tid = threadIdx.x;

    float *x_s = res_hc + (ds41_u64)s * (ds41_u64)width;
    const float *k_s = engram_kv + (ds41_u64)s * (ds41_u64)width;
    const float *v   = engram_kv + (ds41_u64)streams * (ds41_u64)width;
    const float *g_s = engram_gate + (ds41_u64)s * (ds41_u64)width;

    float sq_x = 0.0f;
    float sq_k = 0.0f;
    for (int i = tid; i < width; i += 256) {
        float vx = x_s[i];
        float vk = k_s[i];
        sq_x += vx * vx;
        sq_k += vk * vk;
    }
    float total_sq_x = ds41_block_sum_256(sq_x);
    __syncthreads();
    float total_sq_k = ds41_block_sum_256(sq_k);
    __syncthreads();
    float inv_rms_x = rsqrtf(total_sq_x / (float)width + rms_eps);
    float inv_rms_k = rsqrtf(total_sq_k / (float)width + rms_eps);

    float dot_part = 0.0f;
    for (int i = tid; i < width; i += 256) {
        dot_part += (x_s[i] * inv_rms_x) * (k_s[i] * inv_rms_k) * g_s[i];
    }
    float dot = ds41_block_sum_256(dot_part) * rsqrtf((float)width);
    float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    float signed_mag = (dot >= 0.0f) ? mag : -mag;
    float gate = 1.0f / (1.0f + expf(-signed_mag));

    for (int i = tid; i < width; i += 256) {
        x_s[i] += v[i] * gate;
    }
}
