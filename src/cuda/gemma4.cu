// Native CUDA kernels for `gemma4` (E2B, E4B, 12B, 26B/MedGemma2) and `gemma-embedding2`.

__device__ __forceinline__ float g4_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
}

extern "C" __global__ void g4_add_inplace(float *dst, const float *src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] += src[i];
    }
}

// Fuses `prefill_embedding` + `sqrt(width)` scaling for batch/prefill (`count >= 1`).
// Grid: ((width + 255) / 256, count, 1), Block: 256
extern "C" __global__ void g4_embedding_batch(const u8 *emb, int kind, const int *tokens,
                                              float *x, int width, float emb_scale) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (i < width) {
        int tok = tokens[t];
        x[(u64)t * width + i] = weight(emb, kind, (u64)tok * width + i) * emb_scale;
    }
}

// CUDA-Graph single-token embedding + `sqrt(width)` scaling (reads `tok = control[0]`).
// Grid: ((width + 255) / 256, 1, 1), Block: 256
extern "C" __global__ void g4_embedding_decode(const u8 *emb, int kind, const int *control,
                                               float *x, int width, float emb_scale) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < width) {
        int tok = control[0];
        x[i] = weight(emb, kind, (u64)tok * width + i) * emb_scale;
    }
}

// Fast 256-thread block reduction: warp shuffle + 1 shared-memory barrier (replaces 8-barrier sum_block).
__device__ __forceinline__ float g4_block_sum256(float val, float *sh_warp) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    val = warp_sum(val);
    if (lane == 0) sh_warp[warp] = val;
    __syncthreads();
    float total = (lane < 8) ? sh_warp[lane] : 0.0f;
    return warp_sum(total);
}

// Grid: (rows, 1, 1), Block: 256. Standard weighted RMSNorm.
extern "C" __global__ void g4_rms_norm(const float *x, const u8 *w_bytes, float *y, int width,
                                       float eps) {
    __shared__ float sh_w[8];
    u64 off = (u64)blockIdx.x * width;
    x += off;
    y += off;
    const float *w = reinterpret_cast<const float *>(w_bytes);
    int tid = threadIdx.x;

    if ((width & 3) == 0 && width <= 2048) {
        int n4 = width >> 2;
        const float4 *x4 = reinterpret_cast<const float4 *>(x);
        const float4 *w4 = reinterpret_cast<const float4 *>(w);
        float4 *y4 = reinterpret_cast<float4 *>(y);
        float4 v0 = (tid < n4) ? __ldg(x4 + tid) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 v1 = (tid + 256 < n4) ? __ldg(x4 + tid + 256) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sq = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                 + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
        float inv_rms = rsqrtf(g4_block_sum256(sq, sh_w) / (float)width + eps);
        if (tid < n4) {
            float4 ww = __ldg(w4 + tid);
            y4[tid] = make_float4(v0.x * inv_rms * ww.x, v0.y * inv_rms * ww.y,
                                  v0.z * inv_rms * ww.z, v0.w * inv_rms * ww.w);
        }
        if (tid + 256 < n4) {
            float4 ww = __ldg(w4 + tid + 256);
            y4[tid + 256] = make_float4(v1.x * inv_rms * ww.x, v1.y * inv_rms * ww.y,
                                        v1.z * inv_rms * ww.z, v1.w * inv_rms * ww.w);
        }
        return;
    }

    float sq = 0.0f;
    for (int i = tid; i < width; i += 256) {
        float v = x[i];
        sq += v * v;
    }
    float inv_rms = rsqrtf(g4_block_sum256(sq, sh_w) / (float)width + eps);
    for (int i = tid; i < width; i += 256) {
        y[i] = x[i] * inv_rms * w[i];
    }
}

// Fuses: x[t] += RMSNorm(proj[t], post_w, eps)
extern "C" __global__ void g4_post_norm_add(float *x, const float *proj, const u8 *post_w_bytes,
                                            int width, float eps) {
    __shared__ float sh_w[8];
    u64 off = (u64)blockIdx.x * width;
    x += off;
    proj += off;
    const float *post_w = reinterpret_cast<const float *>(post_w_bytes);
    int tid = threadIdx.x;

    if ((width & 3) == 0 && width <= 2048) {
        int n4 = width >> 2;
        float4 *x4 = reinterpret_cast<float4 *>(x);
        const float4 *p4 = reinterpret_cast<const float4 *>(proj);
        const float4 *pw4 = reinterpret_cast<const float4 *>(post_w);
        float4 p0 = (tid < n4) ? __ldg(p4 + tid) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 p1 = (tid + 256 < n4) ? __ldg(p4 + tid + 256) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sq = p0.x * p0.x + p0.y * p0.y + p0.z * p0.z + p0.w * p0.w
                 + p1.x * p1.x + p1.y * p1.y + p1.z * p1.z + p1.w * p1.w;
        float inv_rms = rsqrtf(g4_block_sum256(sq, sh_w) / (float)width + eps);
        if (tid < n4) {
            float4 xv = x4[tid];
            float4 pw = __ldg(pw4 + tid);
            x4[tid] = make_float4(xv.x + p0.x * inv_rms * pw.x, xv.y + p0.y * inv_rms * pw.y,
                                  xv.z + p0.z * inv_rms * pw.z, xv.w + p0.w * inv_rms * pw.w);
        }
        if (tid + 256 < n4) {
            float4 xv = x4[tid + 256];
            float4 pw = __ldg(pw4 + tid + 256);
            x4[tid + 256] = make_float4(xv.x + p1.x * inv_rms * pw.x, xv.y + p1.y * inv_rms * pw.y,
                                        xv.z + p1.z * inv_rms * pw.z, xv.w + p1.w * inv_rms * pw.w);
        }
        return;
    }

    float sq = 0.0f;
    for (int i = tid; i < width; i += 256) {
        float v = proj[i];
        sq += v * v;
    }
    float inv_rms = rsqrtf(g4_block_sum256(sq, sh_w) / (float)width + eps);
    for (int i = tid; i < width; i += 256) {
        x[i] += proj[i] * inv_rms * post_w[i];
    }
}

// Fuses: x[t] = (x[t] + RMSNorm(proj[t], post_w, eps)) * (has_scale ? scale : 1)
extern "C" __global__ void g4_post_norm_add_scale(float *x, const float *proj,
                                                  const u8 *post_w_bytes, int width, float eps,
                                                  int has_scale, float scale) {
    __shared__ float sh_w[8];
    u64 off = (u64)blockIdx.x * width;
    x += off;
    proj += off;
    const float *post_w = reinterpret_cast<const float *>(post_w_bytes);
    int tid = threadIdx.x;

    if ((width & 3) == 0 && width <= 2048) {
        int n4 = width >> 2;
        float4 *x4 = reinterpret_cast<float4 *>(x);
        const float4 *p4 = reinterpret_cast<const float4 *>(proj);
        const float4 *pw4 = reinterpret_cast<const float4 *>(post_w);
        float4 p0 = (tid < n4) ? __ldg(p4 + tid) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 p1 = (tid + 256 < n4) ? __ldg(p4 + tid + 256) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sq = p0.x * p0.x + p0.y * p0.y + p0.z * p0.z + p0.w * p0.w
                 + p1.x * p1.x + p1.y * p1.y + p1.z * p1.z + p1.w * p1.w;
        float inv_rms = rsqrtf(g4_block_sum256(sq, sh_w) / (float)width + eps);
        if (tid < n4) {
            float4 xv = x4[tid];
            float4 pw = __ldg(pw4 + tid);
            float4 r = make_float4(xv.x + p0.x * inv_rms * pw.x, xv.y + p0.y * inv_rms * pw.y,
                                   xv.z + p0.z * inv_rms * pw.z, xv.w + p0.w * inv_rms * pw.w);
            if (has_scale) {
                r = make_float4(r.x * scale, r.y * scale, r.z * scale, r.w * scale);
            }
            x4[tid] = r;
        }
        if (tid + 256 < n4) {
            float4 xv = x4[tid + 256];
            float4 pw = __ldg(pw4 + tid + 256);
            float4 r = make_float4(xv.x + p1.x * inv_rms * pw.x, xv.y + p1.y * inv_rms * pw.y,
                                   xv.z + p1.z * inv_rms * pw.z, xv.w + p1.w * inv_rms * pw.w);
            if (has_scale) {
                r = make_float4(r.x * scale, r.y * scale, r.z * scale, r.w * scale);
            }
            x4[tid + 256] = r;
        }
        return;
    }

    float sq = 0.0f;
    for (int i = tid; i < width; i += 256) {
        float v = proj[i];
        sq += v * v;
    }
    float inv_rms = rsqrtf(g4_block_sum256(sq, sh_w) / (float)width + eps);
    for (int i = tid; i < width; i += 256) {
        float xv = x[i] + proj[i] * inv_rms * post_w[i];
        if (has_scale) xv *= scale;
        x[i] = xv;
    }
}

// Fuses: x[t] += RMSNorm(proj[t], post_w, eps); next_normed[t] = RMSNorm(x[t], next_w, eps)
extern "C" __global__ void g4_post_norm_add_norm(float *x, const float *proj,
                                                 const u8 *post_w_bytes, float *next_normed,
                                                 const u8 *next_w_bytes, int width, float eps) {
    __shared__ float sh_w1[8];
    __shared__ float sh_w2[8];
    u64 off = (u64)blockIdx.x * width;
    x += off;
    proj += off;
    next_normed += off;
    const float *post_w = reinterpret_cast<const float *>(post_w_bytes);
    const float *next_w = reinterpret_cast<const float *>(next_w_bytes);
    int tid = threadIdx.x;

    if ((width & 3) == 0 && width <= 2048) {
        int n4 = width >> 2;
        float4 *x4 = reinterpret_cast<float4 *>(x);
        const float4 *p4 = reinterpret_cast<const float4 *>(proj);
        const float4 *pw4 = reinterpret_cast<const float4 *>(post_w);
        float4 *nx4 = reinterpret_cast<float4 *>(next_normed);
        const float4 *nw4 = reinterpret_cast<const float4 *>(next_w);

        float4 p0 = (tid < n4) ? __ldg(p4 + tid) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 p1 = (tid + 256 < n4) ? __ldg(p4 + tid + 256) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sq1 = p0.x * p0.x + p0.y * p0.y + p0.z * p0.z + p0.w * p0.w
                  + p1.x * p1.x + p1.y * p1.y + p1.z * p1.z + p1.w * p1.w;
        float inv1 = rsqrtf(g4_block_sum256(sq1, sh_w1) / (float)width + eps);

        float4 xv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 xv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sq2 = 0.0f;
        if (tid < n4) {
            float4 x0 = x4[tid];
            float4 pw0 = __ldg(pw4 + tid);
            xv0 = make_float4(x0.x + p0.x * inv1 * pw0.x, x0.y + p0.y * inv1 * pw0.y,
                              x0.z + p0.z * inv1 * pw0.z, x0.w + p0.w * inv1 * pw0.w);
            x4[tid] = xv0;
            sq2 += xv0.x * xv0.x + xv0.y * xv0.y + xv0.z * xv0.z + xv0.w * xv0.w;
        }
        if (tid + 256 < n4) {
            float4 x1 = x4[tid + 256];
            float4 pw1 = __ldg(pw4 + tid + 256);
            xv1 = make_float4(x1.x + p1.x * inv1 * pw1.x, x1.y + p1.y * inv1 * pw1.y,
                              x1.z + p1.z * inv1 * pw1.z, x1.w + p1.w * inv1 * pw1.w);
            x4[tid + 256] = xv1;
            sq2 += xv1.x * xv1.x + xv1.y * xv1.y + xv1.z * xv1.z + xv1.w * xv1.w;
        }
        float inv2 = rsqrtf(g4_block_sum256(sq2, sh_w2) / (float)width + eps);
        if (tid < n4) {
            float4 nw0 = __ldg(nw4 + tid);
            nx4[tid] = make_float4(xv0.x * inv2 * nw0.x, xv0.y * inv2 * nw0.y,
                                   xv0.z * inv2 * nw0.z, xv0.w * inv2 * nw0.w);
        }
        if (tid + 256 < n4) {
            float4 nw1 = __ldg(nw4 + tid + 256);
            nx4[tid + 256] = make_float4(xv1.x * inv2 * nw1.x, xv1.y * inv2 * nw1.y,
                                         xv1.z * inv2 * nw1.z, xv1.w * inv2 * nw1.w);
        }
        return;
    }

    float sq1 = 0.0f;
    for (int i = tid; i < width; i += 256) {
        float v = proj[i];
        sq1 += v * v;
    }
    float inv1 = rsqrtf(g4_block_sum256(sq1, sh_w1) / (float)width + eps);

    float sq2 = 0.0f;
    for (int i = tid; i < width; i += 256) {
        float xv = x[i] + proj[i] * inv1 * post_w[i];
        x[i] = xv;
        sq2 += xv * xv;
    }
    float inv2 = rsqrtf(g4_block_sum256(sq2, sh_w2) / (float)width + eps);
    for (int i = tid; i < width; i += 256) {
        next_normed[i] = x[i] * inv2 * next_w[i];
    }
}

// Fuses:
//   x[t] = (x[t] + RMSNorm(proj[t], post_w, eps)) * (has_scale ? scale : 1)
//   next_normed[t] = RMSNorm(x[t], next_w, eps)
extern "C" __global__ void g4_post_norm_add_scale_norm(float *x, const float *proj,
                                                       const u8 *post_w_bytes,
                                                       float *next_normed,
                                                       const u8 *next_w_bytes, int width,
                                                       float eps, int has_scale, float scale) {
    __shared__ float sh_w1[8];
    __shared__ float sh_w2[8];
    u64 off = (u64)blockIdx.x * width;
    x += off;
    proj += off;
    next_normed += off;
    const float *post_w = reinterpret_cast<const float *>(post_w_bytes);
    const float *next_w = reinterpret_cast<const float *>(next_w_bytes);
    int tid = threadIdx.x;

    if ((width & 3) == 0 && width <= 2048) {
        int n4 = width >> 2;
        float4 *x4 = reinterpret_cast<float4 *>(x);
        const float4 *p4 = reinterpret_cast<const float4 *>(proj);
        const float4 *pw4 = reinterpret_cast<const float4 *>(post_w);
        float4 *nx4 = reinterpret_cast<float4 *>(next_normed);
        const float4 *nw4 = reinterpret_cast<const float4 *>(next_w);

        float4 p0 = (tid < n4) ? __ldg(p4 + tid) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 p1 = (tid + 256 < n4) ? __ldg(p4 + tid + 256) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sq1 = p0.x * p0.x + p0.y * p0.y + p0.z * p0.z + p0.w * p0.w
                  + p1.x * p1.x + p1.y * p1.y + p1.z * p1.z + p1.w * p1.w;
        float inv1 = rsqrtf(g4_block_sum256(sq1, sh_w1) / (float)width + eps);

        float4 xv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 xv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sq2 = 0.0f;
        if (tid < n4) {
            float4 x0 = x4[tid];
            float4 pw0 = __ldg(pw4 + tid);
            xv0 = make_float4(x0.x + p0.x * inv1 * pw0.x, x0.y + p0.y * inv1 * pw0.y,
                              x0.z + p0.z * inv1 * pw0.z, x0.w + p0.w * inv1 * pw0.w);
            if (has_scale) {
                xv0 = make_float4(xv0.x * scale, xv0.y * scale, xv0.z * scale, xv0.w * scale);
            }
            x4[tid] = xv0;
            sq2 += xv0.x * xv0.x + xv0.y * xv0.y + xv0.z * xv0.z + xv0.w * xv0.w;
        }
        if (tid + 256 < n4) {
            float4 x1 = x4[tid + 256];
            float4 pw1 = __ldg(pw4 + tid + 256);
            xv1 = make_float4(x1.x + p1.x * inv1 * pw1.x, x1.y + p1.y * inv1 * pw1.y,
                              x1.z + p1.z * inv1 * pw1.z, x1.w + p1.w * inv1 * pw1.w);
            if (has_scale) {
                xv1 = make_float4(xv1.x * scale, xv1.y * scale, xv1.z * scale, xv1.w * scale);
            }
            x4[tid + 256] = xv1;
            sq2 += xv1.x * xv1.x + xv1.y * xv1.y + xv1.z * xv1.z + xv1.w * xv1.w;
        }
        float inv2 = rsqrtf(g4_block_sum256(sq2, sh_w2) / (float)width + eps);
        if (tid < n4) {
            float4 nw0 = __ldg(nw4 + tid);
            nx4[tid] = make_float4(xv0.x * inv2 * nw0.x, xv0.y * inv2 * nw0.y,
                                   xv0.z * inv2 * nw0.z, xv0.w * inv2 * nw0.w);
        }
        if (tid + 256 < n4) {
            float4 nw1 = __ldg(nw4 + tid + 256);
            nx4[tid + 256] = make_float4(xv1.x * inv2 * nw1.x, xv1.y * inv2 * nw1.y,
                                         xv1.z * inv2 * nw1.z, xv1.w * inv2 * nw1.w);
        }
        return;
    }

    float sq1 = 0.0f;
    for (int i = tid; i < width; i += 256) {
        float v = proj[i];
        sq1 += v * v;
    }
    float inv1 = rsqrtf(g4_block_sum256(sq1, sh_w1) / (float)width + eps);

    float sq2 = 0.0f;
    for (int i = tid; i < width; i += 256) {
        float xv = x[i] + proj[i] * inv1 * post_w[i];
        if (has_scale) xv *= scale;
        x[i] = xv;
        sq2 += xv * xv;
    }
    float inv2 = rsqrtf(g4_block_sum256(sq2, sh_w2) / (float)width + eps);
    for (int i = tid; i < width; i += 256) {
        next_normed[i] = x[i] * inv2 * next_w[i];
    }
}

// Fuses `1/sqrt(width)` scaling + per-(t, layer) RMSNorm + optional lazy-gathered PLE row combine!
// `ple_tok_rows` holds `count` contiguous packed rows (`[count, ple_row]`) staged from host `pread`.
// Grid: (layers, count, 1), Block: 256
extern "C" __global__ void g4_ple_prep_norm_combine(float *ple_all, const u8 *proj_norm_bytes,
                                                    const u8 *ple_tok_rows, int tok_kind,
                                                    int has_tok_embd, int ple_row, int d_ple,
                                                    float inv_sqrt_w, float eps) {
    __shared__ float sh_w[8];
    int il = blockIdx.x;
    int t = blockIdx.y;
    u64 base_col = (u64)il * d_ple;
    float *slice = ple_all + (u64)t * ple_row + base_col;
    const float *nw = reinterpret_cast<const float *>(proj_norm_bytes);

    float sq = 0.0f;
    for (int d = threadIdx.x; d < d_ple; d += 256) {
        float v = slice[d] * inv_sqrt_w;
        sq += v * v;
    }
    float inv_rms = rsqrtf(g4_block_sum256(sq, sh_w) / (float)d_ple + eps);
    float emb_scale = sqrtf((float)d_ple);
    for (int d = threadIdx.x; d < d_ple; d += 256) {
        float normed = (slice[d] * inv_sqrt_w) * inv_rms * nw[d];
        if (has_tok_embd) {
            float e = weight(ple_tok_rows, tok_kind, (u64)t * ple_row + base_col + d);
            normed = (normed + e * emb_scale) * 0.7071067811865475244f;
        }
        slice[d] = normed;
    }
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

__device__ __forceinline__ float g4_fast_row_part(const u8 *w, int kind, const float *x,
                                                  u64 offset, int width, int lane, int part,
                                                  int warps) {
    if (kind == 12) return q4k_wide_row_part(w, x, offset, width, lane, part, warps);
    if (kind == 13) return q5k_wide_row_part(w, x, offset, width, lane, part, warps);
    if (kind == 14) return q6k_wide_row_part(w, x, offset, width, lane, part, warps);
    if (kind == 8) return q8_0_row_part(w, x, offset, width, lane, part, warps);
    if (kind == 42) return q2_0_row_part(w, x, offset, width, lane, part, warps);
    if (kind == 1) return f16_wide_row_part(w, x, offset, width, lane, part, warps);
    if (kind == 30) return bf16_wide_row_part(w, x, offset, width, lane, part, warps);
    return f32_wide_row_part(w, x, offset, width, lane, part, warps);
}

// 16-lanes-per-256-block fused Q4_K gate+up accumulator:
// 1 warp covers 2 blocks (512 elements) per step -> 1536 / 512 = 3 exact full warp steps
// with 100% active lanes, 8-byte `uint2` weight loads, and single `float4` `x` reads!
__device__ __forceinline__ void g4_q4k_geglu_part(const u8 *gate, const u8 *up, const float *x,
                                                  u64 offset, int width, int lane, int part,
                                                  int warps, float *out_g, float *out_u) {
    int sub = lane & 15;
    int blk_in_step = lane >> 4;
    int pair = sub >> 2;
    int col8 = (sub & 3) << 3;
    float g_acc = 0.0f, u_acc = 0.0f;

    for (int first = (part * 2 + blk_in_step) * 256; first < width; first += warps * 512) {
        u64 blk_off = ((offset + first) >> 8) * 144;
        const u8 *pg = gate + blk_off;
        const u8 *pu = up + blk_off;

        unsigned int ddg = __ldg((const unsigned int *)pg);
        float dg = half_value_bits(ddg & 0xffffu), dmg = half_value_bits(ddg >> 16);
        const unsigned int *swg = (const unsigned int *)(pg + 4);
        unsigned int sg0 = __ldg(swg), sg1 = __ldg(swg + 1), sg2 = __ldg(swg + 2);
        uint2 qvg = __ldg((const uint2 *)(pg + 16 + (pair << 5) + col8));

        unsigned int ddu = __ldg((const unsigned int *)pu);
        float du = half_value_bits(ddu & 0xffffu), dmu = half_value_bits(ddu >> 16);
        const unsigned int *swu = (const unsigned int *)(pu + 4);
        unsigned int su0 = __ldg(swu), su1 = __ldg(swu + 1), su2 = __ldg(swu + 2);
        uint2 qvu = __ldg((const uint2 *)(pu + 16 + (pair << 5) + col8));

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int group = 2 * pair + half, shift = 8 * (group & 3);

            unsigned int log = (sg0 >> shift) & 255u, midg = (sg1 >> shift) & 255u,
                         hig = (sg2 >> shift) & 255u;
            int sc_g = group < 4 ? (int)(log & 63u) : (int)((hig & 15u) | ((log >> 6) << 4));
            int mn_g = group < 4 ? (int)(midg & 63u) : (int)((hig >> 4) | ((midg >> 6) << 4));
            float dsg = dg * (float)sc_g, msg = dmg * (float)mn_g;

            unsigned int lou = (su0 >> shift) & 255u, midu = (su1 >> shift) & 255u,
                         hiu = (su2 >> shift) & 255u;
            int sc_u = group < 4 ? (int)(lou & 63u) : (int)((hiu & 15u) | ((lou >> 6) << 4));
            int mn_u = group < 4 ? (int)(midu & 63u) : (int)((hiu >> 4) | ((midu >> 6) << 4));
            float dsu = du * (float)sc_u, msu = dmu * (float)mn_u;

            const float *xb = x + first + 32 * group + col8;
            float4 xa = __ldg((const float4 *)xb);
            float4 xb4 = __ldg((const float4 *)(xb + 4));
            int nsh = half << 2;

            g_acc = fmaf(dsg * small_uint_float((qvg.x >> (0 + nsh)) & 15u) - msg, xa.x, g_acc);
            g_acc = fmaf(dsg * small_uint_float((qvg.x >> (8 + nsh)) & 15u) - msg, xa.y, g_acc);
            g_acc = fmaf(dsg * small_uint_float((qvg.x >> (16 + nsh)) & 15u) - msg, xa.z, g_acc);
            g_acc = fmaf(dsg * small_uint_float((qvg.x >> (24 + nsh)) & 15u) - msg, xa.w, g_acc);
            g_acc = fmaf(dsg * small_uint_float((qvg.y >> (0 + nsh)) & 15u) - msg, xb4.x, g_acc);
            g_acc = fmaf(dsg * small_uint_float((qvg.y >> (8 + nsh)) & 15u) - msg, xb4.y, g_acc);
            g_acc = fmaf(dsg * small_uint_float((qvg.y >> (16 + nsh)) & 15u) - msg, xb4.z, g_acc);
            g_acc = fmaf(dsg * small_uint_float((qvg.y >> (24 + nsh)) & 15u) - msg, xb4.w, g_acc);

            u_acc = fmaf(dsu * small_uint_float((qvu.x >> (0 + nsh)) & 15u) - msu, xa.x, u_acc);
            u_acc = fmaf(dsu * small_uint_float((qvu.x >> (8 + nsh)) & 15u) - msu, xa.y, u_acc);
            u_acc = fmaf(dsu * small_uint_float((qvu.x >> (16 + nsh)) & 15u) - msu, xa.z, u_acc);
            u_acc = fmaf(dsu * small_uint_float((qvu.x >> (24 + nsh)) & 15u) - msu, xa.w, u_acc);
            u_acc = fmaf(dsu * small_uint_float((qvu.y >> (0 + nsh)) & 15u) - msu, xb4.x, u_acc);
            u_acc = fmaf(dsu * small_uint_float((qvu.y >> (8 + nsh)) & 15u) - msu, xb4.y, u_acc);
            u_acc = fmaf(dsu * small_uint_float((qvu.y >> (16 + nsh)) & 15u) - msu, xb4.z, u_acc);
            u_acc = fmaf(dsu * small_uint_float((qvu.y >> (24 + nsh)) & 15u) - msu, xb4.w, u_acc);
        }
    }
    *out_g = warp_sum(g_acc);
    *out_u = warp_sum(u_acc);
}

__device__ __forceinline__ int g4_warps_per_row(int kind, int rows, int selections, int width) {
    int step = (kind == 12 || kind == 13) ? 1024
             : (kind == 14 || kind == 1 || kind == 30) ? 512
             : 128;
    int steps = width / step > 0 ? width / step : 1;
    int warps = 1;
    while (warps < 8 && warps < steps && rows * selections * warps < 2048) {
        warps *= 2;
    }
    return warps;
}

// Fast single-token / MoE projection using exact per-format `step` sizing (`g4_warps_per_row`)
// to eliminate idle warps and unnecessary CTA barriers on Q6_K / BF16 / F16 / Q4_K!
extern "C" __global__ void g4_matvec_rows(const u8 *w, int kind, const float *x, float *y,
                                          int width, int rows, const int *ids, int moe,
                                          int batched) {
    __shared__ float partial[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, selected = blockIdx.y;
    int warps = g4_warps_per_row(kind, rows, gridDim.y, width);
    int part = warp % warps, row = blockIdx.x * (8 / warps) + warp / warps;
    float sum = 0.0f;
    if (row < rows) {
        int expert = moe ? ids[selected] : 0;
        u64 offset = ((u64)expert * rows + row) * width;
        const float *input = x + (batched ? (u64)selected * width : 0);
        sum = g4_fast_row_part(w, kind, input, offset, width, lane, part, warps);
    }
    if (warps > 1) {
        if (lane == 0) partial[warp] = sum;
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) sum += partial[warp + i];
    }
    if (lane == 0 && row < rows) y[(u64)selected * rows + row] = sum;
}
// Fused single-token Q + K (+ optional V when `v_rows > 0`) projection.
// Grid: g4_matvec_grid(q_kind, q_rows + k_rows + v_rows, 1, width), Block: 256
extern "C" __global__ void g4_matvec_qkv_rows(const u8 *wq, int q_kind, int q_rows, float *yq,
                                              const u8 *wk, int k_kind, int k_rows, float *yk,
                                              const u8 *wv, int v_kind, int v_rows, float *yv,
                                              const float *x, int width) {
    __shared__ float partial[8];
    int total = q_rows + k_rows + v_rows;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int warps = g4_warps_per_row(q_kind, total, 1, width);
    int part = warp % warps, row = blockIdx.x * (8 / warps) + warp / warps;
    const u8 *w = wq;
    int kind = q_kind, local = row;
    float *y = yq;
    if (row >= q_rows + k_rows) {
        w = wv;
        kind = v_kind;
        y = yv;
        local = row - q_rows - k_rows;
    } else if (row >= q_rows) {
        w = wk;
        kind = k_kind;
        y = yk;
        local = row - q_rows;
    }
    float sum = 0.0f;
    if (row < total) {
        sum = g4_fast_row_part(w, kind, x, (u64)local * width, width, lane, part, warps);
    }
    if (warps > 1) {
        if (lane == 0) partial[warp] = sum;
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) sum += partial[warp + i];
    }
    if (lane == 0 && row < total) y[local] = sum;
}

// Fused gate + up projections + GeGLU (`y = gelu_tanh(gate . x) * (up . x)`) for dense or split-MoE.
// Grid: g4_matvec_grid(gate_kind, rows, selections, width), Block: 256
extern "C" __global__ void g4_matvec_geglu_rows(const u8 *gate, int gate_kind, const u8 *up,
                                                int up_kind, const float *x, float *y, int width,
                                                int rows, const int *ids, int moe) {
    __shared__ float partial[2][8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, selected = blockIdx.y;
    int step = (gate_kind == 12 && up_kind == 12) ? 512
             : (gate_kind == 12 || gate_kind == 13) ? 1024
             : (gate_kind == 14 || gate_kind == 1 || gate_kind == 30) ? 512
             : 128;
    int steps = width / step > 0 ? width / step : 1;
    int warps = 1;
    while (warps < 8 && warps < steps && rows * (int)gridDim.y * warps < 2048) warps *= 2;
    int part = warp % warps, row = blockIdx.x * (8 / warps) + warp / warps;
    float g = 0.0f, u = 0.0f;
    if (row < rows) {
        int expert = moe ? ids[selected] : 0;
        u64 offset = ((u64)expert * rows + row) * width;
        if (gate_kind == 12 && up_kind == 12) {
            g4_q4k_geglu_part(gate, up, x, offset, width, lane, part, warps, &g, &u);
        } else {
            g = g4_fast_row_part(gate, gate_kind, x, offset, width, lane, part, warps);
            u = g4_fast_row_part(up, up_kind, x, offset, width, lane, part, warps);
        }
    }
    if (warps > 1) {
        if (lane == 0) {
            partial[0][warp] = g;
            partial[1][warp] = u;
        }
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) {
            g += partial[0][warp + i];
            u += partial[1][warp + i];
        }
    }
    if (lane == 0 && row < rows) {
        y[(u64)selected * rows + row] = g4_gelu_tanh(g) * u;
    }
}

// Fused per-layer PLE `inp_gate` projection + GeGLU multiply with `ple_slice[0..d_ple]`.
// Grid: g4_matvec_grid(gate_kind, d_ple, 1, width), Block: 256
extern "C" __global__ void g4_matvec_ple_geglu(const u8 *inp_gate, int gate_kind, const float *x,
                                               const float *ple_slice, float *y, int width,
                                               int rows) {
    __shared__ float partial[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int warps = g4_warps_per_row(gate_kind, rows, 1, width);
    int part = warp % warps, row = blockIdx.x * (8 / warps) + warp / warps;
    float g = 0.0f;
    if (row < rows) {
        g = g4_fast_row_part(inp_gate, gate_kind, x, (u64)row * width, width, lane, part, warps);
    }
    if (warps > 1) {
        if (lane == 0) partial[warp] = g;
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) g += partial[warp + i];
    }
    if (lane == 0 && row < rows) {
        y[row] = g4_gelu_tanh(g) * ple_slice[row];
    }
}

// Vectorized Q4_K multi-vector product (1 <= tokens <= 16, width % 256 == 0):
// 16 lanes per 256-value block (2 blocks = 512 elements per warp step -> 100% active lanes
// at width = 1536, 8-byte `uint2` weight loads, zero register spilling!).
extern "C" __global__ void g4_matvec_q4k_multi16(const u8 *w, const float *x, float *y,
                                                 int width, int rows, int tokens) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    u64 offset = (u64)row * width;
    int sub = lane & 15;
    int blk_in_step = lane >> 4;
    int pair = sub >> 2;
    int col8 = (sub & 3) << 3;

    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; t++) acc[t] = 0.0f;

    for (int first = blk_in_step * 256; first < width; first += 512) {
        const u8 *p = w + ((offset + first) >> 8) * 144;
        unsigned int dd = __ldg((const unsigned int *)p);
        float d = half_value_bits(dd & 0xffffu), dm = half_value_bits(dd >> 16);
        const unsigned int *sw = (const unsigned int *)(p + 4);
        unsigned int s0 = __ldg(sw), s1 = __ldg(sw + 1), s2 = __ldg(sw + 2);
        uint2 qv = __ldg((const uint2 *)(p + 16 + (pair << 5) + col8));

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int group = 2 * pair + half, shift = 8 * (group & 3);
            unsigned int lo = (s0 >> shift) & 255u, mid = (s1 >> shift) & 255u,
                         hi = (s2 >> shift) & 255u;
            int scale = group < 4 ? (int)(lo & 63u) : (int)((hi & 15u) | ((lo >> 6) << 4));
            int minimum = group < 4 ? (int)(mid & 63u) : (int)((hi >> 4) | ((mid >> 6) << 4));
            float ds = d * (float)scale, ms = dm * (float)minimum;
            int nsh = half << 2;

            float wd[8] = {
                ds * small_uint_float((qv.x >> (0 + nsh)) & 15u) - ms,
                ds * small_uint_float((qv.x >> (8 + nsh)) & 15u) - ms,
                ds * small_uint_float((qv.x >> (16 + nsh)) & 15u) - ms,
                ds * small_uint_float((qv.x >> (24 + nsh)) & 15u) - ms,
                ds * small_uint_float((qv.y >> (0 + nsh)) & 15u) - ms,
                ds * small_uint_float((qv.y >> (8 + nsh)) & 15u) - ms,
                ds * small_uint_float((qv.y >> (16 + nsh)) & 15u) - ms,
                ds * small_uint_float((qv.y >> (24 + nsh)) & 15u) - ms,
            };
            int xoff = first + 32 * group + col8;
            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                if (t < tokens) {
                    const float *xt = x + (u64)t * width + xoff;
                    float4 xa = __ldg((const float4 *)xt);
                    float4 xb = __ldg((const float4 *)(xt + 4));
                    acc[t] = fmaf(wd[0], xa.x, acc[t]);
                    acc[t] = fmaf(wd[1], xa.y, acc[t]);
                    acc[t] = fmaf(wd[2], xa.z, acc[t]);
                    acc[t] = fmaf(wd[3], xa.w, acc[t]);
                    acc[t] = fmaf(wd[4], xb.x, acc[t]);
                    acc[t] = fmaf(wd[5], xb.y, acc[t]);
                    acc[t] = fmaf(wd[6], xb.z, acc[t]);
                    acc[t] = fmaf(wd[7], xb.w, acc[t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < 16; t++) {
        if (t < tokens) {
            float sum = warp_sum(acc[t]);
            if (lane == 0) y[(u64)t * rows + row] = sum;
        }
    }
}

// Vectorized BF16 multi-vector product (1 <= tokens <= 16, width % 256 == 0):
// 1 warp per output row (8 rows/block, grid = ceil(rows / 8)), reads each 16-byte BF16
// pack ONCE across up to 16 input tokens.
extern "C" __global__ void g4_matvec_bf16_multi16(const u8 *w, const float *x, float *y,
                                                  int width, int rows, int tokens) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    const uint4 *row_ptr = (const uint4 *)(w + (u64)row * width * 2);
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; t++) acc[t] = 0.0f;

    for (int i = lane * 8; i < width; i += 256) {
        uint4 packed = __ldg(row_ptr + (i >> 3));
        float wd[8] = {
            __uint_as_float(packed.x << 16),
            __uint_as_float(packed.x & 0xffff0000u),
            __uint_as_float(packed.y << 16),
            __uint_as_float(packed.y & 0xffff0000u),
            __uint_as_float(packed.z << 16),
            __uint_as_float(packed.z & 0xffff0000u),
            __uint_as_float(packed.w << 16),
            __uint_as_float(packed.w & 0xffff0000u),
        };
        #pragma unroll
        for (int t = 0; t < 16; t++) {
            if (t < tokens) {
                const float *xt = x + (u64)t * width + i;
                float4 xa = __ldg((const float4 *)xt);
                float4 xb = __ldg((const float4 *)(xt + 4));
                acc[t] = fmaf(wd[0], xa.x, acc[t]);
                acc[t] = fmaf(wd[1], xa.y, acc[t]);
                acc[t] = fmaf(wd[2], xa.z, acc[t]);
                acc[t] = fmaf(wd[3], xa.w, acc[t]);
                acc[t] = fmaf(wd[4], xb.x, acc[t]);
                acc[t] = fmaf(wd[5], xb.y, acc[t]);
                acc[t] = fmaf(wd[6], xb.z, acc[t]);
                acc[t] = fmaf(wd[7], xb.w, acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < 16; t++) {
        if (t < tokens) {
            float sum = warp_sum(acc[t]);
            if (lane == 0) y[(u64)t * rows + row] = sum;
        }
    }
}

// Vectorized Q8_0 multi-vector product (1 <= tokens <= 16, width % 32 == 0):
// 1 warp per output row (8 rows/block, grid = ceil(rows / 8)).
__device__ __forceinline__ void g4_matvec_q8_0_multi16_body(const u8 *w, const float *x,
                                                            float *y, int width, int rows,
                                                            int tokens);

extern "C" __global__ void g4_matvec_q8_0_multi16(const u8 *w, const float *x, float *y,
                                                  int width, int rows, int tokens) {
    g4_matvec_q8_0_multi16_body(w, x, y, width, rows, tokens);
}

// All `tokens` in one launch: blockIdx.y selects a 16-token tile (same per-token arithmetic
// as g4_matvec_q8_0_multi16, so results are bitwise identical). Grid: (ceil(rows / 8), ceil(tokens / 16))
extern "C" __global__ void g4_matvec_q8_0_multi16_grid(const u8 *w, const float *x, float *y,
                                                       int width, int rows, int tokens) {
    int base = blockIdx.y * 16;
    g4_matvec_q8_0_multi16_body(w, x + (u64)base * width, y + (u64)base * rows, width, rows,
                                min(16, tokens - base));
}

__device__ __forceinline__ void g4_matvec_q8_0_multi16_body(const u8 *w, const float *x,
                                                            float *y, int width, int rows,
                                                            int tokens) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    int num_blocks = width >> 5;
    const u8 *row_ptr = w + ((u64)row * num_blocks) * 34;
    int sub = lane >> 3;
    int elem = (lane & 7) * 4;

    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; t++) acc[t] = 0.0f;

    for (int b = sub; b < num_blocks; b += 4) {
        const u8 *p = row_ptr + (u64)b * 34;
        float d = half_value(p);
        unsigned short lo = *(const unsigned short *)(p + 2 + elem);
        unsigned short hi = *(const unsigned short *)(p + 4 + elem);
        float wd0 = d * (float)(signed char)(lo & 0xff);
        float wd1 = d * (float)(signed char)(lo >> 8);
        float wd2 = d * (float)(signed char)(hi & 0xff);
        float wd3 = d * (float)(signed char)(hi >> 8);
        int xoff = (b << 5) + elem;
        #pragma unroll
        for (int t = 0; t < 16; t++) {
            if (t < tokens) {
                float4 xv = __ldg((const float4 *)(x + (u64)t * width + xoff));
                acc[t] = fmaf(wd0, xv.x, acc[t]);
                acc[t] = fmaf(wd1, xv.y, acc[t]);
                acc[t] = fmaf(wd2, xv.z, acc[t]);
                acc[t] = fmaf(wd3, xv.w, acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < 16; t++) {
        if (t < tokens) {
            float sum = warp_sum(acc[t]);
            if (lane == 0) y[(u64)t * rows + row] = sum;
        }
    }
}

__device__ __forceinline__ void g4_q_norm_rope_head(float *qh, const float *nw,
                                                    const float *rope_freqs, int has_freqs,
                                                    int head_dim, int pos, float rope_base,
                                                    float eps, float *sh, float *sh_w) {
    float sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        float v = qh[d];
        sq += v * v;
    }
    float inv_rms = rsqrtf(g4_block_sum256(sq, sh_w) / (float)head_dim + eps);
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

template<typename KV>
__device__ __forceinline__ void g4_kv_norm_rope_cache_head(
    const float *kh_in, const float *vh_in, const float *knw, const float *rope_freqs,
    int has_freqs, KV *k_cache, KV *v_cache, int kv_heads, int kh, int head_dim, int pos,
    int kv_cap, float rope_base, float eps, float *sh_k, float *sh_w1, float *sh_w2) {
    int slot = pos % kv_cap;
    u64 kv_off = ((u64)slot * kv_heads + kh) * head_dim;

    float sq_k = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        float kv = kh_in[d];
        sq_k += kv * kv;
    }
    float inv_k = rsqrtf(g4_block_sum256(sq_k, sh_w1) / (float)head_dim + eps);
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        sh_k[d] = kh_in[d] * inv_k * knw[d];
    }
    __syncthreads();

    int pairs = head_dim >> 1;
    if constexpr (sizeof(KV) == sizeof(float) || sizeof(KV) == sizeof(kv_f16)) {
        for (int pair = threadIdx.x; pair < pairs; pair += 256) {
            float angle = (float)pos * powf(rope_base, -(float)(2 * pair) / (float)head_dim);
            if (has_freqs) {
                angle /= rope_freqs[pair];
            }
            float s, c;
            sincosf(angle, &s, &c);
            float a = sh_k[pair];
            float b = sh_k[pair + pairs];
            kv_store(k_cache, kv_off + pair, a * c - b * s);
            kv_store(k_cache, kv_off + pair + pairs, a * s + b * c);
        }

        float sq_v = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += 256) {
            float vv = vh_in[d];
            sq_v += vv * vv;
        }
        float inv_v = rsqrtf(g4_block_sum256(sq_v, sh_w2) / (float)head_dim + eps);
        for (int d = threadIdx.x; d < head_dim; d += 256) {
            kv_store(v_cache, kv_off + d, vh_in[d] * inv_v);
        }
    } else {
        for (int pair = threadIdx.x; pair < pairs; pair += 256) {
            float angle = (float)pos * powf(rope_base, -(float)(2 * pair) / (float)head_dim);
            if (has_freqs) {
                angle /= rope_freqs[pair];
            }
            float s, c;
            sincosf(angle, &s, &c);
            float a = sh_k[pair];
            float b = sh_k[pair + pairs];
            sh_k[pair] = a * c - b * s;
            sh_k[pair + pairs] = a * s + b * c;
        }

        float sq_v = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += 256) {
            float vv = vh_in[d];
            sq_v += vv * vv;
        }
        float inv_v = rsqrtf(g4_block_sum256(sq_v, sh_w2) / (float)head_dim + eps);
        int lane = threadIdx.x & 31;
        int warp = threadIdx.x >> 5;
        int n_blks = head_dim >> 5;
        u64 blk_base = kv_off >> 5;
        for (int b = warp; b < n_blks; b += 8) {
            int d = (b << 5) + lane;
            float kv_val = sh_k[d];
            float vv_val = vh_in[d] * inv_v;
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

// Q head RMSNorm + NeoX RoPE (supports any even head_dim <= 1024).
// Grid: (heads, count, 1), Block: 256
extern "C" __global__ void g4_q_norm_rope(float *q, const u8 *q_norm_bytes,
                                          const float *rope_freqs, int has_freqs, int heads,
                                          int head_dim, int start_pos, float rope_base,
                                          float eps) {
    __shared__ float sh[1024];
    __shared__ float sh_w[8];
    int h = blockIdx.x;
    int t = blockIdx.y;
    float *qh = q + ((u64)t * heads + h) * head_dim;
    const float *nw = reinterpret_cast<const float *>(q_norm_bytes);
    g4_q_norm_rope_head(qh, nw, rope_freqs, has_freqs, head_dim, start_pos + t, rope_base, eps, sh,
                        sh_w);
}

// CUDA-Graph single-token Q RMSNorm + NeoX RoPE for KV-shared layers (`pos = control[1]`).
// Grid: (heads, 1, 1), Block: 256
extern "C" __global__ void g4_q_norm_rope_decode(float *q, const u8 *q_norm_bytes,
                                                 const float *rope_freqs, int has_freqs,
                                                 const int *control, int head_dim, float rope_base,
                                                 float eps) {
    __shared__ float sh[1024];
    __shared__ float sh_w[8];
    int h = blockIdx.x;
    float *qh = q + (u64)h * head_dim;
    const float *nw = reinterpret_cast<const float *>(q_norm_bytes);
    g4_q_norm_rope_head(qh, nw, rope_freqs, has_freqs, head_dim, control[1], rope_base, eps, sh,
                        sh_w);
}

// K RMSNorm + NeoX RoPE + parameterless V RMSNorm + KV cache write (ring-buffer indexed by `pos % kv_cap`).
// Grid: (kv_heads, count, 1), Block: 256
template<typename KV>
__device__ __forceinline__ void g4_kv_norm_rope_cache_impl(
    const float *k_in, const float *v_in, int k_eq_v, const u8 *k_norm_bytes,
    const float *rope_freqs, int has_freqs, KV *k_cache, KV *v_cache, int kv_heads, int head_dim,
    int start_pos, int kv_cap, float rope_base, float eps) {
    __shared__ float sh_k[1024];
    __shared__ float sh_w1[8];
    __shared__ float sh_w2[8];
    int kh = blockIdx.x;
    int t = blockIdx.y;
    int pos = start_pos + t;
    const float *kh_in = k_in + ((u64)t * kv_heads + kh) * head_dim;
    const float *vh_in = k_eq_v ? kh_in : (v_in + ((u64)t * kv_heads + kh) * head_dim);
    const float *knw = reinterpret_cast<const float *>(k_norm_bytes);
    g4_kv_norm_rope_cache_head(kh_in, vh_in, knw, rope_freqs, has_freqs, k_cache, v_cache, kv_heads,
                               kh, head_dim, pos, kv_cap, rope_base, eps, sh_k, sh_w1, sh_w2);
}

extern "C" __global__ void g4_kv_norm_rope_cache(const float *k_in, const float *v_in, int k_eq_v,
                                                 const u8 *k_norm_bytes, const float *rope_freqs,
                                                 int has_freqs, float *k_cache, float *v_cache,
                                                 int kv_heads, int head_dim, int start_pos,
                                                 int kv_cap, float rope_base, float eps) {
    g4_kv_norm_rope_cache_impl(k_in, v_in, k_eq_v, k_norm_bytes, rope_freqs, has_freqs, k_cache,
                               v_cache, kv_heads, head_dim, start_pos, kv_cap, rope_base, eps);
}

// Fused CUDA-Graph single-token Q RMSNorm+RoPE + K RMSNorm+RoPE + V RMSNorm + KV cache write!
// Grid: (heads + kv_heads, 1, 1), Block: 256 (`pos = control[1]`, ring slot = `pos % kv_cap`).
template<typename KV>
__device__ __forceinline__ void g4_qkv_norm_rope_cache_decode_impl(
    float *q, const float *k_in, const float *v_in, int k_eq_v, const u8 *q_norm_bytes,
    const u8 *k_norm_bytes, const float *rope_freqs, int has_freqs, KV *k_cache, KV *v_cache,
    const int *control, int heads, int kv_heads, int head_dim, int kv_cap, float rope_base,
    float eps) {
    __shared__ float sh[1024];
    __shared__ float sh_w1[8];
    __shared__ float sh_w2[8];
    int bid = blockIdx.x;
    int pos = control[1];
    if (bid < heads) {
        float *qh = q + (u64)bid * head_dim;
        const float *nw = reinterpret_cast<const float *>(q_norm_bytes);
        g4_q_norm_rope_head(qh, nw, rope_freqs, has_freqs, head_dim, pos, rope_base, eps, sh,
                            sh_w1);
    } else {
        int kh = bid - heads;
        const float *kh_in = k_in + (u64)kh * head_dim;
        const float *vh_in = k_eq_v ? kh_in : (v_in + (u64)kh * head_dim);
        const float *knw = reinterpret_cast<const float *>(k_norm_bytes);
        g4_kv_norm_rope_cache_head(kh_in, vh_in, knw, rope_freqs, has_freqs, k_cache, v_cache,
                                   kv_heads, kh, head_dim, pos, kv_cap, rope_base, eps, sh, sh_w1,
                                   sh_w2);
    }
}

extern "C" __global__ void g4_qkv_norm_rope_cache_decode(
    float *q, const float *k_in, const float *v_in, int k_eq_v, const u8 *q_norm_bytes,
    const u8 *k_norm_bytes, const float *rope_freqs, int has_freqs, float *k_cache, float *v_cache,
    const int *control, int heads, int kv_heads, int head_dim, int kv_cap, float rope_base,
    float eps) {
    g4_qkv_norm_rope_cache_decode_impl(q, k_in, v_in, k_eq_v, q_norm_bytes, k_norm_bytes,
                                       rope_freqs, has_freqs, k_cache, v_cache, control, heads,
                                       kv_heads, head_dim, kv_cap, rope_base, eps);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void g4_kv_norm_rope_cache_f16(const float *k_in, const float *v_in,
                                                     int k_eq_v, const u8 *k_norm_bytes,
                                                     const float *rope_freqs, int has_freqs,
                                                     kv_f16 *k_cache, kv_f16 *v_cache, int kv_heads,
                                                     int head_dim, int start_pos, int kv_cap,
                                                     float rope_base, float eps) {
    g4_kv_norm_rope_cache_impl(k_in, v_in, k_eq_v, k_norm_bytes, rope_freqs, has_freqs, k_cache,
                               v_cache, kv_heads, head_dim, start_pos, kv_cap, rope_base, eps);
}

extern "C" __global__ void g4_qkv_norm_rope_cache_decode_f16(
    float *q, const float *k_in, const float *v_in, int k_eq_v, const u8 *q_norm_bytes,
    const u8 *k_norm_bytes, const float *rope_freqs, int has_freqs, kv_f16 *k_cache,
    kv_f16 *v_cache, const int *control, int heads, int kv_heads, int head_dim, int kv_cap,
    float rope_base, float eps) {
    g4_qkv_norm_rope_cache_decode_impl(q, k_in, v_in, k_eq_v, q_norm_bytes, k_norm_bytes,
                                       rope_freqs, has_freqs, k_cache, v_cache, control, heads,
                                       kv_heads, head_dim, kv_cap, rope_base, eps);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void g4_kv_norm_rope_cache_q8(const float *k_in, const float *v_in,
                                                    int k_eq_v, const u8 *k_norm_bytes,
                                                    const float *rope_freqs, int has_freqs,
                                                    kv_q8 *k_cache, kv_q8 *v_cache, int kv_heads,
                                                    int head_dim, int start_pos, int kv_cap,
                                                    float rope_base, float eps) {
    g4_kv_norm_rope_cache_impl(k_in, v_in, k_eq_v, k_norm_bytes, rope_freqs, has_freqs, k_cache,
                               v_cache, kv_heads, head_dim, start_pos, kv_cap, rope_base, eps);
}

extern "C" __global__ void g4_qkv_norm_rope_cache_decode_q8(
    float *q, const float *k_in, const float *v_in, int k_eq_v, const u8 *q_norm_bytes,
    const u8 *k_norm_bytes, const float *rope_freqs, int has_freqs, kv_q8 *k_cache, kv_q8 *v_cache,
    const int *control, int heads, int kv_heads, int head_dim, int kv_cap, float rope_base,
    float eps) {
    g4_qkv_norm_rope_cache_decode_impl(q, k_in, v_in, k_eq_v, q_norm_bytes, k_norm_bytes,
                                       rope_freqs, has_freqs, k_cache, v_cache, control, heads,
                                       kv_heads, head_dim, kv_cap, rope_base, eps);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void g4_kv_norm_rope_cache_q4(const float *k_in, const float *v_in,
                                                    int k_eq_v, const u8 *k_norm_bytes,
                                                    const float *rope_freqs, int has_freqs,
                                                    kv_q4 *k_cache, kv_q4 *v_cache, int kv_heads,
                                                    int head_dim, int start_pos, int kv_cap,
                                                    float rope_base, float eps) {
    g4_kv_norm_rope_cache_impl(k_in, v_in, k_eq_v, k_norm_bytes, rope_freqs, has_freqs, k_cache,
                               v_cache, kv_heads, head_dim, start_pos, kv_cap, rope_base, eps);
}

extern "C" __global__ void g4_qkv_norm_rope_cache_decode_q4(
    float *q, const float *k_in, const float *v_in, int k_eq_v, const u8 *q_norm_bytes,
    const u8 *k_norm_bytes, const float *rope_freqs, int has_freqs, kv_q4 *k_cache, kv_q4 *v_cache,
    const int *control, int heads, int kv_heads, int head_dim, int kv_cap, float rope_base,
    float eps) {
    g4_qkv_norm_rope_cache_decode_impl(q, k_in, v_in, k_eq_v, q_norm_bytes, k_norm_bytes,
                                       rope_freqs, has_freqs, k_cache, v_cache, control, heads,
                                       kv_heads, head_dim, kv_cap, rope_base, eps);
}
#endif

// Streaming online-softmax GQA attention with attn_scale = 1.0 (supports causal & bidirectional
// symmetric SWA, SWA circular ring wrap `tk % kv_cap`, and F32/F16/Q8_0/Q4_0 KV storage).
// Grid: (heads, count, 1), Block: 256 (8 warps)
template<typename KV>
__device__ __forceinline__ void g4_attend_batch_impl(const float *q, const KV *k_cache,
                                                     const KV *v_cache, float *out, int heads,
                                                     int kv_heads, int head_dim, int start_pos,
                                                     int total_kv, int kv_cap, int is_swa,
                                                     int swa_window, int causal) {
    __shared__ __align__(16) float sh_q[1024];
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ __align__(16) float sh_o[8][128];

    int h = blockIdx.x;
    int t = blockIdx.y;
    int pos = start_pos + t;
    int kv_head = h / (heads / kv_heads);
    int kv_width = kv_heads * head_dim;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    const float *qh = q + ((u64)t * heads + h) * head_dim;
    if constexpr (sizeof(KV) == sizeof(kv_q4)) {
        int n_blks = head_dim >> 5;
        for (int b = warp; b < n_blks; b += 8) {
            int d = (b << 5) + lane;
            sh_q[d] = fwht32_unit(qh[d]);
        }
    } else {
        for (int d = threadIdx.x; d < head_dim; d += 256) {
            sh_q[d] = qh[d];
        }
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

    if ((head_dim & 3) == 0) {
        int n4 = head_dim >> 2;
        int chunks4 = (n4 + 31) >> 5;
        const float4 *sh_q4 = reinterpret_cast<const float4 *>(sh_q);
        float4 acc4[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc4[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        float m_i = -1e38f;
        float l_i = 0.0f;

        for (int tk = start + warp; tk < end; tk += 8) {
            int slot = tk % kv_cap;
            u64 kv_base = (u64)slot * kv_width + kv_head * head_dim;
            float dot = 0.0f;
            for (int c = 0; c < chunks4; ++c) {
                int i4 = (c << 5) + lane;
                if (i4 < n4) {
                    float4 qv = sh_q4[i4];
                    float4 kv;
                    if constexpr (sizeof(KV) == sizeof(float)) {
                        kv = __ldg(reinterpret_cast<const float4 *>(k_cache + kv_base) + i4);
                    } else {
                        kv = kv_load4(k_cache, kv_base + (i4 << 2));
                    }
                    dot += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
                }
            }
            dot = warp_sum(dot);

            float m_new = fmaxf(m_i, dot);
            float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
            float p = expf(dot - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            for (int c = 0; c < chunks4; ++c) {
                int i4 = (c << 5) + lane;
                if (i4 < n4) {
                    float4 vv;
                    if constexpr (sizeof(KV) == sizeof(float)) {
                        vv = __ldg(reinterpret_cast<const float4 *>(v_cache + kv_base) + i4);
                    } else {
                        vv = kv_load4(v_cache, kv_base + (i4 << 2));
                    }
                    acc4[c].x = acc4[c].x * alpha + p * vv.x;
                    acc4[c].y = acc4[c].y * alpha + p * vv.y;
                    acc4[c].z = acc4[c].z * alpha + p * vv.z;
                    acc4[c].w = acc4[c].w * alpha + p * vv.w;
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
        float ws = w_scale[warp];

        float *out_h = out + ((u64)t * heads + h) * head_dim;
        for (int c = 0; c < chunks4; ++c) {
            int base = c << 7;
            float4 scaled = (base + (lane << 2) < head_dim)
                                ? make_float4(acc4[c].x * ws, acc4[c].y * ws, acc4[c].z * ws,
                                              acc4[c].w * ws)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            reinterpret_cast<float4 *>(sh_o[warp])[lane] = scaled;
            __syncthreads();
            if (threadIdx.x < 128 && base + (int)threadIdx.x < head_dim) {
                float s = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) s += sh_o[w][threadIdx.x];
                s *= inv_l;
                if constexpr (sizeof(KV) == sizeof(kv_q4)) s = fwht32_unit(s);
                out_h[base + threadIdx.x] = s;
            }
            __syncthreads();
        }
        return;
    }

    float acc[32];
    int chunks32 = (head_dim + 31) >> 5;
    #pragma unroll
    for (int c = 0; c < 32; ++c) acc[c] = 0.0f;

    float m_i = -1e38f;
    float l_i = 0.0f;

    for (int tk = start + warp; tk < end; tk += 8) {
        int slot = tk % kv_cap;
        u64 kv_base = (u64)slot * kv_width + kv_head * head_dim;
        float dot = 0.0f;
        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) {
                dot += sh_q[d] * kv_load(k_cache, kv_base + d);
            }
        }
        dot = warp_sum(dot);

        float m_new = fmaxf(m_i, dot);
        float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        for (int c = 0; c < chunks32; ++c) {
            int d = (c << 5) + lane;
            if (d < head_dim) {
                acc[c] = acc[c] * alpha + p * kv_load(v_cache, kv_base + d);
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
            s *= inv_l;
            if constexpr (sizeof(KV) == sizeof(kv_q4)) s = fwht32_unit(s);
            out_h[base + threadIdx.x] = s;
        }
        __syncthreads();
    }
}

extern "C" __global__ void g4_attend_batch(const float *q, const float *k_cache,
                                           const float *v_cache, float *out, int heads,
                                           int kv_heads, int head_dim, int start_pos,
                                           int total_kv, int kv_cap, int is_swa, int swa_window,
                                           int causal) {
    g4_attend_batch_impl(q, k_cache, v_cache, out, heads, kv_heads, head_dim, start_pos, total_kv,
                         kv_cap, is_swa, swa_window, causal);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void g4_attend_batch_f16(const float *q, const kv_f16 *k_cache,
                                               const kv_f16 *v_cache, float *out, int heads,
                                               int kv_heads, int head_dim, int start_pos,
                                               int total_kv, int kv_cap, int is_swa,
                                               int swa_window, int causal) {
    g4_attend_batch_impl(q, k_cache, v_cache, out, heads, kv_heads, head_dim, start_pos, total_kv,
                         kv_cap, is_swa, swa_window, causal);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void g4_attend_batch_q8(const float *q, const kv_q8 *k_cache,
                                              const kv_q8 *v_cache, float *out, int heads,
                                              int kv_heads, int head_dim, int start_pos,
                                              int total_kv, int kv_cap, int is_swa,
                                              int swa_window, int causal) {
    g4_attend_batch_impl(q, k_cache, v_cache, out, heads, kv_heads, head_dim, start_pos, total_kv,
                         kv_cap, is_swa, swa_window, causal);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void g4_attend_batch_q4(const float *q, const kv_q4 *k_cache,
                                              const kv_q4 *v_cache, float *out, int heads,
                                              int kv_heads, int head_dim, int start_pos,
                                              int total_kv, int kv_cap, int is_swa,
                                              int swa_window, int causal) {
    g4_attend_batch_impl(q, k_cache, v_cache, out, heads, kv_heads, head_dim, start_pos, total_kv,
                         kv_cap, is_swa, swa_window, causal);
}
#endif

template<typename KV>
__device__ __forceinline__ void g4_attend_split_range(const float *qh, const KV *k_cache,
                                                      const KV *v_cache, float *part_dst,
                                                      float *direct_out, int kv_head, int kv_width,
                                                      int head_dim, int kv_cap, int s_start,
                                                      int s_end, float *sh_q, float *sh_m,
                                                      float *sh_l, float sh_o[8][128]) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    if (s_start >= s_end) {
        if (direct_out != nullptr) {
            for (int d = threadIdx.x; d < head_dim; d += 256) direct_out[d] = 0.0f;
        } else if (threadIdx.x == 0) {
            part_dst[head_dim] = -1e38f;
            part_dst[head_dim + 1] = 0.0f;
        }
        return;
    }

    if constexpr (sizeof(KV) == sizeof(kv_q4)) {
        int n_blks = head_dim >> 5;
        for (int b = warp; b < n_blks; b += 8) {
            int d = (b << 5) + lane;
            sh_q[d] = fwht32_unit(qh[d]);
        }
    } else {
        for (int d = threadIdx.x; d < head_dim; d += 256) {
            sh_q[d] = qh[d];
        }
    }
    __syncthreads();

    if ((head_dim & 3) == 0) {
        int n4 = head_dim >> 2;
        int chunks4 = (n4 + 31) >> 5;
        const float4 *sh_q4 = reinterpret_cast<const float4 *>(sh_q);
        float4 acc4[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc4[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        float m_i = -1e38f;
        float l_i = 0.0f;

        for (int tk = s_start + warp; tk < s_end; tk += 8) {
            int slot = tk % kv_cap;
            u64 kv_base = (u64)slot * kv_width + kv_head * head_dim;
            float dot = 0.0f;
            for (int c = 0; c < chunks4; ++c) {
                int i4 = (c << 5) + lane;
                if (i4 < n4) {
                    float4 qv = sh_q4[i4];
                    float4 kv;
                    if constexpr (sizeof(KV) == sizeof(float)) {
                        kv = __ldg(reinterpret_cast<const float4 *>(k_cache + kv_base) + i4);
                    } else {
                        kv = kv_load4(k_cache, kv_base + (i4 << 2));
                    }
                    dot += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
                }
            }
            dot = warp_sum(dot);

            float m_new = fmaxf(m_i, dot);
            float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
            float p = expf(dot - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            for (int c = 0; c < chunks4; ++c) {
                int i4 = (c << 5) + lane;
                if (i4 < n4) {
                    float4 vv;
                    if constexpr (sizeof(KV) == sizeof(float)) {
                        vv = __ldg(reinterpret_cast<const float4 *>(v_cache + kv_base) + i4);
                    } else {
                        vv = kv_load4(v_cache, kv_base + (i4 << 2));
                    }
                    acc4[c].x = acc4[c].x * alpha + p * vv.x;
                    acc4[c].y = acc4[c].y * alpha + p * vv.y;
                    acc4[c].z = acc4[c].z * alpha + p * vv.z;
                    acc4[c].w = acc4[c].w * alpha + p * vv.w;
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

        float out_scale = 1.0f;
        float *dst = part_dst;
        if (direct_out != nullptr) {
            out_scale = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            dst = direct_out;
        } else if (threadIdx.x == 0) {
            part_dst[head_dim] = m_max;
            part_dst[head_dim + 1] = l_sum;
        }
        float ws = w_scale[warp] * out_scale;

        for (int c = 0; c < chunks4; ++c) {
            int base = c << 7;
            float4 scaled = (base + (lane << 2) < head_dim)
                                ? make_float4(acc4[c].x * ws, acc4[c].y * ws, acc4[c].z * ws,
                                              acc4[c].w * ws)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            reinterpret_cast<float4 *>(sh_o[warp])[lane] = scaled;
            __syncthreads();
            if (threadIdx.x < 128 && base + (int)threadIdx.x < head_dim) {
                float s = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) s += sh_o[w][threadIdx.x];
                if constexpr (sizeof(KV) == sizeof(kv_q4)) s = fwht32_unit(s);
                dst[base + threadIdx.x] = s;
            }
            __syncthreads();
        }
        return;
    }

    float acc[32];
    int chunks32 = (head_dim + 31) >> 5;
    #pragma unroll
    for (int c = 0; c < 32; ++c) acc[c] = 0.0f;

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

    float out_scale = 1.0f;
    float *dst = part_dst;
    if (direct_out != nullptr) {
        out_scale = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        dst = direct_out;
    } else if (threadIdx.x == 0) {
        part_dst[head_dim] = m_max;
        part_dst[head_dim + 1] = l_sum;
    }
    float ws = w_scale[warp] * out_scale;

    for (int base = 0; base < head_dim; base += 64) {
        int c0 = base >> 5;
        sh_o[warp][lane] = (base + lane < head_dim) ? (acc[c0] * ws) : 0.0f;
        sh_o[warp][32 + lane] = (base + 32 + lane < head_dim) ? (acc[c0 + 1] * ws) : 0.0f;
        __syncthreads();
        if (threadIdx.x < 64 && base + (int)threadIdx.x < head_dim) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += sh_o[w][threadIdx.x];
            if constexpr (sizeof(KV) == sizeof(kv_q4)) s = fwht32_unit(s);
            dst[base + threadIdx.x] = s;
        }
        __syncthreads();
    }
}

// Split-K single-token causal decode attention (eager mode with explicit `pos`, `kv_cap` & `num_splits`).
template<typename KV>
__device__ __forceinline__ void g4_attend_split_decode_impl(
    const float *q, const KV *k_cache, const KV *v_cache, float *partials, int heads, int kv_heads,
    int head_dim, int pos, int kv_cap, int is_swa, int swa_window, int num_splits) {
    __shared__ __align__(16) float sh_q[1024];
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ __align__(16) float sh_o[8][128];

    int h = blockIdx.x;
    int split = blockIdx.y;
    int kv_head = h / (heads / kv_heads);
    int kv_width = kv_heads * head_dim;
    int win_start = is_swa ? max(0, pos + 1 - swa_window) : 0;
    int total = pos + 1 - win_start;
    int per_split = (total + num_splits - 1) / num_splits;
    int s_start = win_start + split * per_split;
    int s_end = min(pos + 1, s_start + per_split);
    float *part_dst = partials + ((u64)h * num_splits + split) * (head_dim + 2);
    g4_attend_split_range(q + (u64)h * head_dim, k_cache, v_cache, part_dst, nullptr, kv_head,
                          kv_width, head_dim, kv_cap, s_start, s_end, sh_q, sh_m, sh_l, sh_o);
}

extern "C" __global__ void g4_attend_split_decode(const float *q, const float *k_cache,
                                                  const float *v_cache, float *partials,
                                                  int heads, int kv_heads, int head_dim, int pos,
                                                  int kv_cap, int is_swa, int swa_window,
                                                  int num_splits) {
    g4_attend_split_decode_impl(q, k_cache, v_cache, partials, heads, kv_heads, head_dim, pos,
                                kv_cap, is_swa, swa_window, num_splits);
}

// CUDA-Graph single-token causal decode attention (`pos = control[1]`, `slot = tk % kv_cap`, fixed grid `max_splits`).
// 8 warps/CTA cooperatively process `~16` keys (`~2` keys/warp) for minimal per-warp latency;
// when `active_splits == 1`, writes normalized output directly to `out`!
// `partials` stride per (head, split) is `head_dim + 4` floats (16-byte aligned!).
template<typename KV>
__device__ __forceinline__ void g4_attend_split_decode_graph_impl(
    const float *q, const KV *k_cache, const KV *v_cache, float *partials, float *out,
    const int *control, int heads, int kv_heads, int head_dim, int kv_cap, int is_swa,
    int swa_window, int max_splits) {
    int pos = control[1];
    int win_start = is_swa ? max(0, pos + 1 - swa_window) : 0;
    int total = pos + 1 - win_start;
    int active_splits = min(max_splits, (total + 15) >> 4);
    int split = blockIdx.y;
    if (split >= active_splits) return;

    __shared__ __align__(16) float sh_q[1024];
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ __align__(16) float sh_o[8][128];

    int h = blockIdx.x;
    int kv_head = h / (heads / kv_heads);
    int kv_width = kv_heads * head_dim;
    int per_split = (total + active_splits - 1) / active_splits;
    int s_start = win_start + split * per_split;
    int s_end = min(pos + 1, s_start + per_split);
    float *part_dst = partials + ((u64)h * max_splits + split) * (head_dim + 4);
    float *direct_out = (active_splits == 1) ? (out + (u64)h * head_dim) : nullptr;
    g4_attend_split_range(q + (u64)h * head_dim, k_cache, v_cache, part_dst, direct_out, kv_head,
                          kv_width, head_dim, kv_cap, s_start, s_end, sh_q, sh_m, sh_l, sh_o);
}

extern "C" __global__ void g4_attend_split_decode_graph(const float *q, const float *k_cache,
                                                        const float *v_cache, float *partials,
                                                        float *out, const int *control, int heads,
                                                        int kv_heads, int head_dim, int kv_cap,
                                                        int is_swa, int swa_window,
                                                        int max_splits) {
    g4_attend_split_decode_graph_impl(q, k_cache, v_cache, partials, out, control, heads, kv_heads,
                                      head_dim, kv_cap, is_swa, swa_window, max_splits);
}

#ifdef CUDA_KV_F16
#if __CUDA_ARCH__ >= 800
// GQA-grouped (GROUP = 8) Flash-Decoding split kernel for FP16 KV cache (D = 256 or 512).
// Grid: (kv_heads, splits, 1), Block: 256 (warp w = 0..7 owns query head kv_head * 8 + w).
// Cooperatively stages 16-key K and V tiles via cp.async so K and V are read from HBM 1x
// instead of 8x across the 8 query heads sharing each KV head.
template<int D>
__device__ __forceinline__ void g4_attend_split_gqa8_range_f16(
    const float *q, const kv_f16 *k_cache, const kv_f16 *v_cache, float *partials,
    float *direct_out, int kv_head, int kv_heads, int kv_cap, int s_start, int s_end,
    int max_splits, int part_stride, unsigned short (&s_k)[16][D], unsigned short (&s_v)[16][D]) {
    constexpr int VECS = D / 128;
    constexpr int CH = D / 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = kv_head * 8 + warp;
    float *part_dst = partials + ((u64)h * max_splits + blockIdx.y) * part_stride;

    if (s_start >= s_end) {
        if (direct_out != nullptr) {
            float4 *out4 = reinterpret_cast<float4 *>(direct_out + (u64)h * D);
            #pragma unroll
            for (int c = 0; c < VECS; ++c) out4[c * 32 + lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else if (lane == 0) {
            part_dst[D] = -1e38f;
            part_dst[D + 1] = 0.0f;
        }
        return;
    }

    const float4 *qh4 = reinterpret_cast<const float4 *>(q + (u64)h * D);
    float4 q_reg[VECS];
    float4 acc[VECS];
    #pragma unroll
    for (int c = 0; c < VECS; ++c) {
        q_reg[c] = qh4[c * 32 + lane];
        acc[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    const int kv_width = kv_heads * D;
    auto load_kv = [&](unsigned short (&dst)[16][D], const kv_f16 *src, int base) {
        #pragma unroll
        for (int j = 0; j < (16 * CH) / 256; ++j) {
            int idx = threadIdx.x + j * 256;
            int key = idx / CH, col = (idx % CH) * 8;
            int tk = base + key;
            bool ok = tk < s_end;
            int slot = (ok ? tk : s_start) % kv_cap;
            const void *sp = src + (u64)slot * kv_width + (u64)kv_head * D + col;
            unsigned int dp = (unsigned int)__cvta_generic_to_shared(&dst[key][col]);
            int nbytes = ok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                         :: "r"(dp), "l"(sp), "r"(nbytes) : "memory");
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float m_i = -1e38f, l_i = 0.0f;
    load_kv(s_k, k_cache, s_start);
    for (int base = s_start; base < s_end; base += 16) {
        int n_keys = min(16, s_end - base);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        load_kv(s_v, v_cache, base);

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
        if (base + 16 < s_end) load_kv(s_k, k_cache, base + 16);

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

    if (direct_out != nullptr) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float4 *out4 = reinterpret_cast<float4 *>(direct_out + (u64)h * D);
        #pragma unroll
        for (int c = 0; c < VECS; ++c) {
            out4[c * 32 + lane] =
                make_float4(acc[c].x * inv_l, acc[c].y * inv_l, acc[c].z * inv_l, acc[c].w * inv_l);
        }
    } else if ((part_stride & 3) == 0) {
        float4 *pd4 = reinterpret_cast<float4 *>(part_dst);
        #pragma unroll
        for (int c = 0; c < VECS; ++c) pd4[c * 32 + lane] = acc[c];
        if (lane == 0) {
            part_dst[D] = m_i;
            part_dst[D + 1] = l_i;
        }
    } else {
        float2 *pd2 = reinterpret_cast<float2 *>(part_dst);
        #pragma unroll
        for (int c = 0; c < VECS; ++c) {
            pd2[(c * 32 + lane) * 2] = make_float2(acc[c].x, acc[c].y);
            pd2[(c * 32 + lane) * 2 + 1] = make_float2(acc[c].z, acc[c].w);
        }
        if (lane == 0) {
            part_dst[D] = m_i;
            part_dst[D + 1] = l_i;
        }
    }
}
#endif

extern "C" __global__ void __launch_bounds__(256, 2)
g4_attend_split_gqa8_decode_f16(const float *q, const kv_f16 *k_cache, const kv_f16 *v_cache,
                                float *partials, int heads, int kv_heads, int head_dim, int pos,
                                int kv_cap, int is_swa, int swa_window, int num_splits) {
#if __CUDA_ARCH__ >= 800
    (void)heads;
    int split = blockIdx.y;
    int win_start = is_swa ? max(0, pos + 1 - swa_window) : 0;
    int total = pos + 1 - win_start;
    int per_split = (total + num_splits - 1) / num_splits;
    int s_start = win_start + split * per_split;
    int s_end = min(pos + 1, s_start + per_split);
    __shared__ __align__(16) unsigned short s_k512[16][512];
    __shared__ __align__(16) unsigned short s_v512[16][512];
    if (head_dim == 256) {
        auto &s_k = reinterpret_cast<unsigned short (&)[16][256]>(s_k512);
        auto &s_v = reinterpret_cast<unsigned short (&)[16][256]>(s_v512);
        g4_attend_split_gqa8_range_f16<256>(q, k_cache, v_cache, partials, nullptr, blockIdx.x,
                                            kv_heads, kv_cap, s_start, s_end, num_splits, 258, s_k,
                                            s_v);
    } else {
        g4_attend_split_gqa8_range_f16<512>(q, k_cache, v_cache, partials, nullptr, blockIdx.x,
                                            kv_heads, kv_cap, s_start, s_end, num_splits, 514,
                                            s_k512, s_v512);
    }
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2)
g4_attend_split_gqa8_decode_graph_f16(const float *q, const kv_f16 *k_cache, const kv_f16 *v_cache,
                                      float *partials, float *out, const int *control, int heads,
                                      int kv_heads, int head_dim, int kv_cap, int is_swa,
                                      int swa_window, int max_splits) {
#if __CUDA_ARCH__ >= 800
    (void)heads;
    int pos = control[1];
    int win_start = is_swa ? max(0, pos + 1 - swa_window) : 0;
    int total = pos + 1 - win_start;
    int active_splits = min(max_splits, (total + 15) >> 4);
    int split = blockIdx.y;
    if (split >= active_splits) return;
    int per_split = (total + active_splits - 1) / active_splits;
    int s_start = win_start + split * per_split;
    int s_end = min(pos + 1, s_start + per_split);
    float *direct_out = (active_splits == 1) ? out : nullptr;
    __shared__ __align__(16) unsigned short s_k512[16][512];
    __shared__ __align__(16) unsigned short s_v512[16][512];
    if (head_dim == 256) {
        auto &s_k = reinterpret_cast<unsigned short (&)[16][256]>(s_k512);
        auto &s_v = reinterpret_cast<unsigned short (&)[16][256]>(s_v512);
        g4_attend_split_gqa8_range_f16<256>(q, k_cache, v_cache, partials, direct_out, blockIdx.x,
                                            kv_heads, kv_cap, s_start, s_end, max_splits, 260, s_k,
                                            s_v);
    } else {
        g4_attend_split_gqa8_range_f16<512>(q, k_cache, v_cache, partials, direct_out, blockIdx.x,
                                            kv_heads, kv_cap, s_start, s_end, max_splits, 516,
                                            s_k512, s_v512);
    }
#endif
}

extern "C" __global__ void g4_attend_split_decode_f16(const float *q, const kv_f16 *k_cache,
                                                      const kv_f16 *v_cache, float *partials,
                                                      int heads, int kv_heads, int head_dim,
                                                      int pos, int kv_cap, int is_swa,
                                                      int swa_window, int num_splits) {
    g4_attend_split_decode_impl(q, k_cache, v_cache, partials, heads, kv_heads, head_dim, pos,
                                kv_cap, is_swa, swa_window, num_splits);
}

extern "C" __global__ void g4_attend_split_decode_graph_f16(const float *q, const kv_f16 *k_cache,
                                                            const kv_f16 *v_cache, float *partials,
                                                            float *out, const int *control,
                                                            int heads, int kv_heads, int head_dim,
                                                            int kv_cap, int is_swa, int swa_window,
                                                            int max_splits) {
    g4_attend_split_decode_graph_impl(q, k_cache, v_cache, partials, out, control, heads, kv_heads,
                                      head_dim, kv_cap, is_swa, swa_window, max_splits);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void g4_attend_split_decode_q8(const float *q, const kv_q8 *k_cache,
                                                     const kv_q8 *v_cache, float *partials,
                                                     int heads, int kv_heads, int head_dim,
                                                     int pos, int kv_cap, int is_swa,
                                                     int swa_window, int num_splits) {
    g4_attend_split_decode_impl(q, k_cache, v_cache, partials, heads, kv_heads, head_dim, pos,
                                kv_cap, is_swa, swa_window, num_splits);
}

extern "C" __global__ void g4_attend_split_decode_graph_q8(const float *q, const kv_q8 *k_cache,
                                                           const kv_q8 *v_cache, float *partials,
                                                           float *out, const int *control,
                                                           int heads, int kv_heads, int head_dim,
                                                           int kv_cap, int is_swa, int swa_window,
                                                           int max_splits) {
    g4_attend_split_decode_graph_impl(q, k_cache, v_cache, partials, out, control, heads, kv_heads,
                                      head_dim, kv_cap, is_swa, swa_window, max_splits);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void g4_attend_split_decode_q4(const float *q, const kv_q4 *k_cache,
                                                     const kv_q4 *v_cache, float *partials,
                                                     int heads, int kv_heads, int head_dim,
                                                     int pos, int kv_cap, int is_swa,
                                                     int swa_window, int num_splits) {
    g4_attend_split_decode_impl(q, k_cache, v_cache, partials, heads, kv_heads, head_dim, pos,
                                kv_cap, is_swa, swa_window, num_splits);
}

extern "C" __global__ void g4_attend_split_decode_graph_q4(const float *q, const kv_q4 *k_cache,
                                                           const kv_q4 *v_cache, float *partials,
                                                           float *out, const int *control,
                                                           int heads, int kv_heads, int head_dim,
                                                           int kv_cap, int is_swa, int swa_window,
                                                           int max_splits) {
    g4_attend_split_decode_graph_impl(q, k_cache, v_cache, partials, out, control, heads, kv_heads,
                                      head_dim, kv_cap, is_swa, swa_window, max_splits);
}
#endif

__device__ __forceinline__ void g4_attend_combine_impl(const float *h_part, float *out_h,
                                                       int head_dim, int part_stride,
                                                       int active_splits, float *sh_w) {
    __shared__ float sh_red1[8];
    __shared__ float sh_red2[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    float m_s = -1e38f;
    float l_s = 0.0f;
    if (tid < active_splits) {
        m_s = h_part[(u64)tid * part_stride + head_dim];
        l_s = h_part[(u64)tid * part_stride + head_dim + 1];
    }
    float m_val = (l_s > 0.0f) ? m_s : -1e38f;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        m_val = fmaxf(m_val, __shfl_xor_sync(0xffffffffu, m_val, mask));
    }
    if (lane == 0) sh_red1[warp] = m_val;
    __syncthreads();
    float m_max = (lane < 8) ? sh_red1[lane] : -1e38f;
    #pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
        m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffffu, m_max, mask));
    }
    m_max = __shfl_sync(0xffffffffu, m_max, 0);

    float ws_me = (tid < active_splits && l_s > 0.0f) ? expf(m_s - m_max) : 0.0f;
    float l_tot = g4_block_sum256(l_s * ws_me, sh_red2);
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    sh_w[tid] = ws_me * inv_l;
    __syncthreads();

    if ((head_dim & 3) == 0 && (part_stride & 3) == 0) {
        int n4 = head_dim >> 2;
        int p4_stride = part_stride >> 2;
        const float4 *hp4 = reinterpret_cast<const float4 *>(h_part);
        float4 *out4 = reinterpret_cast<float4 *>(out_h);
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
            out4[tid] = acc;
        }
        return;
    }

    for (int d = tid; d < head_dim; d += 256) {
        float acc = 0.0f;
        for (int s = 0; s < active_splits; ++s) {
            float ws = sh_w[s];
            if (ws > 0.0f) {
                acc += ws * h_part[(u64)s * part_stride + d];
            }
        }
        out_h[d] = acc;
    }
}

// Grid: (heads, 1, 1), Block: 256 (num_splits <= 256)
extern "C" __global__ void g4_attend_combine_decode(const float *partials, float *out,
                                                    int head_dim, int num_splits) {
    __shared__ float sh_w[256];
    int h = blockIdx.x;
    int part_stride = head_dim + 2;
    const float *h_part = partials + (u64)h * num_splits * part_stride;
    g4_attend_combine_impl(h_part, out + (u64)h * head_dim, head_dim, part_stride, num_splits,
                           sh_w);
}

// CUDA-Graph combine matching `g4_attend_split_decode_graph` (`pos = control[1]`).
extern "C" __global__ void g4_attend_combine_decode_graph(const float *partials, float *out,
                                                          const int *control, int head_dim,
                                                          int is_swa, int swa_window,
                                                          int max_splits) {
    int pos = control[1];
    int win_start = is_swa ? max(0, pos + 1 - swa_window) : 0;
    int total = pos + 1 - win_start;
    int active_splits = min(max_splits, (total + 15) >> 4);
    if (active_splits <= 1) return;

    __shared__ float sh_w[256];
    int h = blockIdx.x;
    int part_stride = head_dim + 4;
    const float *h_part = partials + (u64)h * max_splits * part_stride;
    g4_attend_combine_impl(h_part, out + (u64)h * head_dim, head_dim, part_stride, active_splits,
                           sh_w);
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
    int lane = threadIdx.x & 31;
    int t = blockIdx.x;
    const float *row = logits + (u64)t * n_expert;
    int *out_ids = selected_ids + (u64)t * k_used;
    float *out_w = selected_weights + (u64)t * k_used;

    const float neg_inf = -__int_as_float(0x7f800000);
    float vals[16];
    int n_local = 0;
    if (n_expert <= 512) {
        for (int e = lane; e < n_expert; e += 32) {
            vals[n_local++] = __ldg(row + e);
        }
    }

    unsigned int used_mask = 0u;
    float max_v = neg_inf;
    float sum_e = 0.0f;
    for (int k = 0; k < k_used; ++k) {
        int b_id = -1;
        float b_val = neg_inf;
        if (n_expert <= 512) {
            for (int j = 0; j < n_local; ++j) {
                if (used_mask & (1u << j)) continue;
                float v = vals[j];
                int e = lane + (j << 5);
                if (b_id < 0 || v > b_val) { b_val = v; b_id = e; }
            }
        } else {
            for (int e = lane; e < n_expert; e += 32) {
                bool seen = false;
                for (int prev = 0; prev < k; ++prev) {
                    if (out_ids[prev] == e) { seen = true; break; }
                }
                if (seen) continue;
                float v = __ldg(row + e);
                if (b_id < 0 || v > b_val) { b_val = v; b_id = e; }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o_val = __shfl_xor_sync(0xffffffffu, b_val, off);
            int o_id = __shfl_xor_sync(0xffffffffu, b_id, off);
            if (o_id >= 0 && (b_id < 0 || o_val > b_val || (o_val == b_val && o_id < b_id))) {
                b_val = o_val;
                b_id = o_id;
            }
        }
        if (n_expert <= 512 && (b_id & 31) == lane) used_mask |= (1u << (b_id >> 5));
        if (k == 0) max_v = b_val;
        float ew = expf(b_val - max_v);
        sum_e += ew;
        if (lane == 0) {
            out_ids[k] = b_id;
            out_w[k] = ew;
        }
        if (n_expert > 512) __syncwarp();
    }

    float inv_sum = 1.0f / sum_e;
    for (int k = lane; k < k_used; k += 32) {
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

// ---- Packed varlen bidirectional embedding batch (many sequences in one forward) ----
// `seg` = [seg_start[count], seg_len[count], offsets[n_seqs + 1]]: token t belongs to the
// sequence starting at row seg_start[t] with seg_len[t] tokens; RoPE uses the local position
// t - seg_start[t] and attention never crosses sequence boundaries.

// Grid: (heads, count, 1), Block: 256
extern "C" __global__ void g4_q_norm_rope_seg(float *q, const u8 *q_norm_bytes,
                                              const float *rope_freqs, int has_freqs, int heads,
                                              int head_dim, const int *seg, float rope_base,
                                              float eps) {
    __shared__ float sh[1024];
    __shared__ float sh_w[8];
    int h = blockIdx.x;
    int t = blockIdx.y;
    float *qh = q + ((u64)t * heads + h) * head_dim;
    const float *nw = reinterpret_cast<const float *>(q_norm_bytes);
    g4_q_norm_rope_head(qh, nw, rope_freqs, has_freqs, head_dim, t - seg[t], rope_base, eps, sh,
                        sh_w);
}

// F32 K/V rows land at the packed row `t`; RoPE angle uses the local position.
// Grid: (kv_heads, count, 1), Block: 256
extern "C" __global__ void g4_kv_norm_rope_seg(const float *k_in, const float *v_in, int k_eq_v,
                                               const u8 *k_norm_bytes, const float *rope_freqs,
                                               int has_freqs, float *k_out, float *v_out,
                                               int kv_heads, int head_dim, const int *seg,
                                               float rope_base, float eps) {
    __shared__ float sh_k[1024];
    __shared__ float sh_w1[8];
    __shared__ float sh_w2[8];
    int kh = blockIdx.x;
    int t = blockIdx.y;
    int base = seg[t];
    int kv_width = kv_heads * head_dim;
    const float *kh_in = k_in + (u64)t * kv_width + (u64)kh * head_dim;
    const float *vh_in = k_eq_v ? kh_in : (v_in + (u64)t * kv_width + (u64)kh * head_dim);
    const float *knw = reinterpret_cast<const float *>(k_norm_bytes);
    u64 off = (u64)base * kv_width;
    g4_kv_norm_rope_cache_head(kh_in, vh_in, knw, rope_freqs, has_freqs, k_out + off, v_out + off,
                               kv_heads, kh, head_dim, t - base, 1 << 30, rope_base, eps, sh_k,
                               sh_w1, sh_w2);
}

// Non-causal (optionally symmetric-SWA) attention restricted to the token's own sequence:
// one warp per (query token, head) with an online softmax over the sequence's keys; lane l
// owns dims l, l + 32, ... (coalesced K/V rows). Neighbouring warps share a sequence, so
// K/V rows are reused from L1/L2. Grid: (heads, ceil(count / 8), 1), Block: 256
template<int PER>
__device__ __forceinline__ void g4_attend_seg_warp(const float *q, const float *k, const float *v,
                                                   float *out, int heads, int kv_heads,
                                                   const int *seg, int count, int is_swa,
                                                   int swa_window) {
    constexpr int HD = PER * 32;
    int lane = threadIdx.x & 31;
    int t = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (t >= count) return;
    int h = blockIdx.x;
    int kv_head = h / (heads / kv_heads);
    int base = seg[t];
    int len = seg[count + t];
    int pos = t - base;
    int half_swa = swa_window / 2;
    int start = is_swa ? max(0, pos - half_swa) : 0;
    int end = is_swa ? min(len, pos + half_swa + 1) : len;
    const float *qh = q + ((u64)t * heads + h) * HD;
    float qr[PER], acc[PER];
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        qr[i] = qh[lane + 32 * i];
        acc[i] = 0.0f;
    }
    u64 kv_width = (u64)kv_heads * HD;
    const float *kb = k + (u64)base * kv_width + (u64)kv_head * HD;
    const float *vb = v + (u64)base * kv_width + (u64)kv_head * HD;
    float m_i = -1e38f, l_i = 0.0f;
    for (int tk = start; tk < end; ++tk) {
        const float *kr = kb + (u64)tk * kv_width;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < PER; ++i) dot = fmaf(qr[i], __ldg(kr + lane + 32 * i), dot);
        dot = warp_sum(dot);
        float m_new = fmaxf(m_i, dot);
        float alpha = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
        const float *vr = vb + (u64)tk * kv_width;
        #pragma unroll
        for (int i = 0; i < PER; ++i) acc[i] = fmaf(p, __ldg(vr + lane + 32 * i), acc[i] * alpha);
    }
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float *oh = out + ((u64)t * heads + h) * HD;
    #pragma unroll
    for (int i = 0; i < PER; ++i) oh[lane + 32 * i] = acc[i] * inv_l;
}

extern "C" __global__ void g4_attend_seg(const float *q, const float *k, const float *v,
                                         float *out, int heads, int kv_heads, int head_dim,
                                         const int *seg, int count, int is_swa, int swa_window) {
    switch (head_dim) {
    case 128: g4_attend_seg_warp<4>(q, k, v, out, heads, kv_heads, seg, count, is_swa, swa_window); break;
    case 256: g4_attend_seg_warp<8>(q, k, v, out, heads, kv_heads, seg, count, is_swa, swa_window); break;
    case 512: g4_attend_seg_warp<16>(q, k, v, out, heads, kv_heads, seg, count, is_swa, swa_window); break;
    default: break;
    }
}

// Per-sequence FP64 mean pool. Grid: (ceil(out_dim / 256), n_seqs, 1), Block: 256
extern "C" __global__ void g4_mean_pool_seg(const float *projected, float *pooled,
                                            const int *offsets, int out_dim) {
    int d = blockIdx.x * 256 + threadIdx.x;
    int s = blockIdx.y;
    if (d >= out_dim) return;
    int begin = offsets[s];
    int end = offsets[s + 1];
    double sum = 0.0;
    for (int t = begin; t < end; ++t) {
        sum += (double)projected[(u64)t * out_dim + d];
    }
    pooled[(u64)s * out_dim + d] = (float)(sum / (double)(end - begin));
}

// Two-stage deterministic GPU argmax (fuses optional `final_softcap` & NaN/Inf detection!).
extern "C" __global__ void g4_argmax_stage1(const float *logits, int vocab, float softcap,
                                            float *part_scores, int *part_ids) {
    __shared__ float sv[256];
    __shared__ int si[256];
    int tid = threadIdx.x;
    int blocks = gridDim.x;
    float best_v = -1e38f;
    int best_i = -1;
    int bad = 0;
    for (int idx = blockIdx.x * 256 + tid; idx < vocab; idx += blocks * 256) {
        float v = logits[idx];
        if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
        }
        if (!isfinite(v)) {
            bad = 1;
        } else if (best_i < 0 || v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    int any_bad = __syncthreads_or(bad);
    if (any_bad) {
        if (tid == 0) {
            part_scores[blockIdx.x] = 0.0f;
            part_ids[blockIdx.x] = -2;
        }
        return;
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
    int bad = 0;
    for (int i = tid; i < n_parts; i += 256) {
        float v = part_scores[i];
        int id = part_ids[i];
        if (id == -2) {
            bad = 1;
        } else if (id >= 0 && (best_i < 0 || v > best_v || (v == best_v && id < best_i))) {
            best_v = v;
            best_i = id;
        }
    }
    int any_bad = __syncthreads_or(bad);
    if (any_bad) {
        if (tid == 0) out_token[0] = -2;
        return;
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
