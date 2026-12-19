// One block per query/head keeps bounded scores on chip. Match the original
// 256-lane dot and softmax trees rather than changing numerical precision.
template<typename KV>
__device__ __forceinline__ void attention_fused_impl(const float *q, const KV *keys,
                                                    const KV *values, float *output,
                                                    int dim, int heads, int kv_heads, int count) {
    __shared__ float scores[1024];
    __shared__ float maxima[256];
    int head = blockIdx.x, token = blockIdx.y, thread = threadIdx.x;
    int lane = thread % 32, warp = thread / 32;
    int kv_head = head / (heads / kv_heads);
    count += token;
    q += ((u64)token * heads + head) * dim;
#ifdef CUDA_ATTENTION_REUSE_RESEARCH
    float query[8] = {};
    #pragma unroll
    for (int p = 0; p < 8; p++) {
        int i = lane + p * 32;
        if (i < dim) {
            float qi = q[i];
            if constexpr (sizeof(KV) == sizeof(kv_q4)) qi = fwht32_unit(qi);
            query[p] = qi;
        }
    }
#else
    float query_q4[8] = {};
    if constexpr (sizeof(KV) == sizeof(kv_q4)) {
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            int i = lane + p * 32;
            if (i < dim) query_q4[p] = fwht32_unit(q[i]);
        }
    }
#endif
    for (int time = warp; time < count; time += 8) {
        float parts[8] = {};
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            int i = lane + p * 32;
            if (i < dim) {
#ifdef CUDA_ATTENTION_REUSE_RESEARCH
                parts[p] = query[p] * kv_load(keys, ((u64)time * kv_heads + kv_head) * dim + i);
#else
                float qi = (sizeof(KV) == sizeof(kv_q4)) ? query_q4[p] : q[i];
                parts[p] = qi * kv_load(keys, ((u64)time * kv_heads + kv_head) * dim + i);
#endif
            }
        }

        parts[0] += parts[4];
        parts[1] += parts[5];
        parts[2] += parts[6];
        parts[3] += parts[7];
        parts[0] += parts[2];
        parts[1] += parts[3];
        float sum = parts[0] + parts[1];
        for (int stride = 16; stride > 0; stride /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, stride);
        if (lane == 0) scores[time] = sum / sqrtf((float)dim);
    }
    __syncthreads();
    float maximum = -__int_as_float(0x7f800000);
    for (int time = thread; time < count; time += 256) maximum = fmaxf(maximum, scores[time]);
    maxima[thread] = maximum;
    __syncthreads();
#ifdef CUDA_ATTENTION_REUSE_RESEARCH
    __shared__ float reduced_maximum;
    if (thread < 32) {
        float a = fmaxf(maximum, maxima[thread + 128]);
        float b = fmaxf(maxima[thread + 64], maxima[thread + 192]);
        float c = fmaxf(maxima[thread + 32], maxima[thread + 160]);
        float d = fmaxf(maxima[thread + 96], maxima[thread + 224]);
        maximum = fmaxf(fmaxf(a, b), fmaxf(c, d));
        #pragma unroll
        for (int stride = 16; stride > 0; stride /= 2)
            maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, stride));
        if (thread == 0) reduced_maximum = maximum;
    }
    __syncthreads();
    maximum = reduced_maximum;
#else
    for (int stride = 128; stride > 0; stride /= 2) {
        if (thread < stride) maxima[thread] = fmaxf(maxima[thread], maxima[thread + stride]);
        __syncthreads();
    }
    maximum = maxima[0];
#endif
    float total = 0.0f;
    for (int time = thread; time < count; time += 256) {
        scores[time] = expf(scores[time] - maximum);
        total += scores[time];
    }
    total = sum_block(total);
#ifdef CUDA_NORMALIZED_ATTENTION
    for (int time = thread; time < count; time += 256) scores[time] /= total;
    __syncthreads();
#endif
    for (int i = thread; i < dim; i += 256) {
        float value = 0.0f;
        for (int time = 0; time < count; time++)
#ifdef CUDA_NORMALIZED_ATTENTION
            value += scores[time] * kv_load(values, ((u64)time * kv_heads + kv_head) * dim + i);
#else
            value += scores[time] / total
                * kv_load(values, ((u64)time * kv_heads + kv_head) * dim + i);
#endif
        if constexpr (sizeof(KV) == sizeof(kv_q4)) value = fwht32_unit(value);
        output[((u64)token * heads + head) * dim + i] = value;
    }
}

extern "C" __global__ void attention_fused(const float *q, const float *keys,
                                          const float *values, float *output,
                                          int dim, int heads, int kv_heads, int count) {
    attention_fused_impl(q, keys, values, output, dim, heads, kv_heads, count);
}

// Fast 1-warp-per-(head, token) causal FlashAttention for small-batch verification
// and EAGLE-3 drafting (dim == 128, 1 <= n <= 16, zero __syncthreads(), float4 loads).
// Grid: (heads, n, 1), Block: 32 threads.
template<typename KV>
__device__ __forceinline__ void attention_warp128_impl(
    const float *q, const KV *keys, const KV *values, float *output,
    int heads, int kv_heads, int count) {
    int head = blockIdx.x, token = blockIdx.y, lane = threadIdx.x;
    int kv_head = head / (heads / kv_heads);
    int limit = count + token;
    float4 qv = __ldg((const float4 *)(q + ((u64)token * heads + head) * 128) + lane);
    if constexpr (sizeof(KV) == sizeof(kv_q4)) qv = fwht32_float4(qv);
    const float scale = 0.0883883476f; // 1 / sqrt(128)

    float m = -1.0e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = 0; t < limit; ++t) {
        u64 kv_off = ((u64)t * kv_heads + kv_head) * 128 + lane * 4;
        float k0, k1, k2, k3;
        if constexpr (sizeof(KV) == sizeof(float)) {
            float4 kv = __ldg((const float4 *)((const float *)keys + kv_off));
            k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
        } else if constexpr (sizeof(KV) == sizeof(kv_q8) || sizeof(KV) == sizeof(kv_q4)) {
            float4 kv = kv_load4(keys, kv_off);
            k0 = kv.x; k1 = kv.y; k2 = kv.z; k3 = kv.w;
        } else {
            k0 = kv_load(keys, kv_off);
            k1 = kv_load(keys, kv_off + 1);
            k2 = kv_load(keys, kv_off + 2);
            k3 = kv_load(keys, kv_off + 3);
        }
        float dot = qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, s);
        float score = dot * scale;
        float m_new = fmaxf(m, score);
        float alpha = __expf(m - m_new);
        float p = __expf(score - m_new);
        float v0, v1, v2, v3;
        if constexpr (sizeof(KV) == sizeof(float)) {
            float4 vv = __ldg((const float4 *)((const float *)values + kv_off));
            v0 = vv.x; v1 = vv.y; v2 = vv.z; v3 = vv.w;
        } else if constexpr (sizeof(KV) == sizeof(kv_q8) || sizeof(KV) == sizeof(kv_q4)) {
            float4 vv = kv_load4(values, kv_off);
            v0 = vv.x; v1 = vv.y; v2 = vv.z; v3 = vv.w;
        } else {
            v0 = kv_load(values, kv_off);
            v1 = kv_load(values, kv_off + 1);
            v2 = kv_load(values, kv_off + 2);
            v3 = kv_load(values, kv_off + 3);
        }
        o0 = fmaf(o0, alpha, p * v0);
        o1 = fmaf(o1, alpha, p * v1);
        o2 = fmaf(o2, alpha, p * v2);
        o3 = fmaf(o3, alpha, p * v3);
        l = fmaf(l, alpha, p);
        m = m_new;
    }
    float inv_l = 1.0f / l;
    float4 out_v = make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
    if constexpr (sizeof(KV) == sizeof(kv_q4)) out_v = fwht32_float4(out_v);
    float4 *out4 = (float4 *)(output + ((u64)token * heads + head) * 128);
    out4[lane] = out_v;
}

extern "C" __global__ void attention_warp128(const float *q, const float *keys,
                                             const float *values, float *output,
                                             int heads, int kv_heads, int count) {
    attention_warp128_impl(q, keys, values, output, heads, kv_heads, count);
}

extern "C" __global__ void attention_warp128_decode(const float *q, const float *keys,
                                                    const float *values, float *output,
                                                    int heads, int kv_heads, const int *control) {
    attention_warp128_impl(q, keys, values, output, heads, kv_heads, control[1] + 1);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void attention_warp128_f16(const float *q, const kv_f16 *keys,
                                                 const kv_f16 *values, float *output,
                                                 int heads, int kv_heads, int count) {
    attention_warp128_impl(q, keys, values, output, heads, kv_heads, count);
}

extern "C" __global__ void attention_warp128_decode_f16(const float *q, const kv_f16 *keys,
                                                        const kv_f16 *values, float *output,
                                                        int heads, int kv_heads,
                                                        const int *control) {
    attention_warp128_impl(q, keys, values, output, heads, kv_heads, control[1] + 1);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void attention_warp128_q8(const float *q, const kv_q8 *keys,
                                                const kv_q8 *values, float *output,
                                                int heads, int kv_heads, int count) {
    attention_warp128_impl(q, keys, values, output, heads, kv_heads, count);
}

extern "C" __global__ void attention_warp128_decode_q8(const float *q, const kv_q8 *keys,
                                                       const kv_q8 *values, float *output,
                                                       int heads, int kv_heads,
                                                       const int *control) {
    attention_warp128_impl(q, keys, values, output, heads, kv_heads, control[1] + 1);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void attention_warp128_q4(const float *q, const kv_q4 *keys,
                                                const kv_q4 *values, float *output,
                                                int heads, int kv_heads, int count) {
    attention_warp128_impl(q, keys, values, output, heads, kv_heads, count);
}

extern "C" __global__ void attention_warp128_decode_q4(const float *q, const kv_q4 *keys,
                                                       const kv_q4 *values, float *output,
                                                       int heads, int kv_heads,
                                                       const int *control) {
    attention_warp128_impl(q, keys, values, output, heads, kv_heads, control[1] + 1);
}
#endif

// Zero-dynamic-SMEM 8-warp parallel online-softmax tree-masked causal attention
// (tree_len <= 64, dim <= 256, arbitrary prefix_len 0..65535+).
// Eliminates O(total_kv) dynamic shared memory (which overflowed 48 KB past 12k tokens)
// and eliminates the serial O(total_kv) value reduction loop.
// Grid: (heads, tree_len, 1), Block: 256 threads (8 warps), shared_mem_bytes = 0.
template<typename KV>
__device__ __forceinline__ void attention_tree_impl(const float *q, const KV *keys,
                                                    const KV *values, float *output,
                                                    int dim, int heads, int kv_heads,
                                                    int prefix_len, int tree_len,
                                                    const unsigned long long *tree_mask) {
    __shared__ float warp_m[8];
    __shared__ float warp_l[8];
    __shared__ float warp_o[8][256];
    int head = blockIdx.x, token = blockIdx.y, thread = threadIdx.x;
    int lane = thread & 31, warp = thread >> 5;
    int kv_head = head / (heads / kv_heads);
    int total_kv = prefix_len + tree_len;
    unsigned long long mask = tree_mask[token];
    const float *query = q + ((u64)token * heads + head) * dim;
    float inv_sqrt_d = rsqrtf((float)dim);
    const float neg_inf = -__int_as_float(0x7f800000);

    float qreg[8] = {};
    float oreg[8] = {};
    #pragma unroll
    for (int p = 0; p < 8; p++) {
        int i = lane + p * 32;
        if (i < dim) {
            float qv = query[i];
            if constexpr (sizeof(KV) == sizeof(kv_q4)) qv = fwht32_unit(qv);
            qreg[p] = qv;
        }
    }

    float m_w = neg_inf;
    float l_w = 0.0f;
    for (int time = warp; time < total_kv; time += 8) {
        bool visible = (time < prefix_len) || (((mask >> (time - prefix_len)) & 1ULL) != 0ULL);
        if (!visible) continue;
        u64 kv_base = ((u64)time * kv_heads + kv_head) * dim;
        float parts[8] = {};
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            int i = lane + p * 32;
            if (i < dim) parts[p] = qreg[p] * kv_load(keys, kv_base + i);
        }
        parts[0] += parts[4];
        parts[1] += parts[5];
        parts[2] += parts[6];
        parts[3] += parts[7];
        parts[0] += parts[2];
        parts[1] += parts[3];
        float sum = parts[0] + parts[1];
        #pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, stride);
        sum *= inv_sqrt_d;
        float m_new = fmaxf(m_w, sum);
        float alpha = expf(m_w - m_new);
        float prob = expf(sum - m_new);
        l_w = l_w * alpha + prob;
        m_w = m_new;
        #pragma unroll
        for (int p = 0; p < 8; p++) {
            int i = lane + p * 32;
            if (i < dim) {
                oreg[p] = fmaf(oreg[p], alpha, prob * kv_load(values, kv_base + i));
            }
        }
    }

    if (lane == 0) {
        warp_m[warp] = m_w;
        warp_l[warp] = l_w;
    }
    #pragma unroll
    for (int p = 0; p < 8; p++) {
        int i = lane + p * 32;
        if (i < dim) warp_o[warp][i] = oreg[p];
    }
    __syncthreads();

    float m_global = warp_m[0];
    #pragma unroll
    for (int w = 1; w < 8; w++) m_global = fmaxf(m_global, warp_m[w]);

    float w_scale[8];
    float denom = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; w++) {
        w_scale[w] = (warp_l[w] > 0.0f) ? expf(warp_m[w] - m_global) : 0.0f;
        denom += w_scale[w] * warp_l[w];
    }
    float inv_denom = 1.0f / denom;
    if (thread < dim) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) acc += w_scale[w] * warp_o[w][thread];
        float out_v = acc * inv_denom;
        if constexpr (sizeof(KV) == sizeof(kv_q4)) out_v = fwht32_unit(out_v);
        output[((u64)token * heads + head) * dim + thread] = out_v;
    }
}

extern "C" __global__ void attention_tree(const float *q, const float *keys,
                                          const float *values, float *output,
                                          int dim, int heads, int kv_heads,
                                          int prefix_len, int tree_len,
                                          const unsigned long long *tree_mask) {
    attention_tree_impl(q, keys, values, output, dim, heads, kv_heads, prefix_len, tree_len,
                        tree_mask);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void attention_tree_f16(const float *q, const kv_f16 *keys,
                                              const kv_f16 *values, float *output,
                                              int dim, int heads, int kv_heads,
                                              int prefix_len, int tree_len,
                                              const unsigned long long *tree_mask) {
    attention_tree_impl(q, keys, values, output, dim, heads, kv_heads, prefix_len, tree_len,
                        tree_mask);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void attention_tree_q8(const float *q, const kv_q8 *keys,
                                             const kv_q8 *values, float *output,
                                             int dim, int heads, int kv_heads,
                                             int prefix_len, int tree_len,
                                             const unsigned long long *tree_mask) {
    attention_tree_impl(q, keys, values, output, dim, heads, kv_heads, prefix_len, tree_len,
                        tree_mask);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void attention_tree_q4(const float *q, const kv_q4 *keys,
                                             const kv_q4 *values, float *output,
                                             int dim, int heads, int kv_heads,
                                             int prefix_len, int tree_len,
                                             const unsigned long long *tree_mask) {
    attention_tree_impl(q, keys, values, output, dim, heads, kv_heads, prefix_len, tree_len,
                        tree_mask);
}
#endif

extern "C" __global__ void attention_fused_decode(const float *q, const float *keys,
                                                 const float *values, float *output,
                                                 int dim, int heads, int kv_heads,
                                                 const int *control) {
    attention_fused_impl(q, keys, values, output, dim, heads, kv_heads, control[1] + 1);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void attention_fused_f16(const float *q, const kv_f16 *keys,
                                              const kv_f16 *values, float *output,
                                              int dim, int heads, int kv_heads, int count) {
    attention_fused_impl(q, keys, values, output, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_fused_decode_f16(const float *q, const kv_f16 *keys,
                                                     const kv_f16 *values, float *output,
                                                     int dim, int heads, int kv_heads,
                                                     const int *control) {
    attention_fused_impl(q, keys, values, output, dim, heads, kv_heads, control[1] + 1);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void attention_fused_q8(const float *q, const kv_q8 *keys,
                                              const kv_q8 *values, float *output,
                                              int dim, int heads, int kv_heads, int count) {
    attention_fused_impl(q, keys, values, output, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_fused_decode_q8(const float *q, const kv_q8 *keys,
                                                     const kv_q8 *values, float *output,
                                                     int dim, int heads, int kv_heads,
                                                     const int *control) {
    attention_fused_impl(q, keys, values, output, dim, heads, kv_heads, control[1] + 1);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void attention_fused_q4(const float *q, const kv_q4 *keys,
                                              const kv_q4 *values, float *output,
                                              int dim, int heads, int kv_heads, int count) {
    attention_fused_impl(q, keys, values, output, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_fused_decode_q4(const float *q, const kv_q4 *keys,
                                                     const kv_q4 *values, float *output,
                                                     int dim, int heads, int kv_heads,
                                                     const int *control) {
    attention_fused_impl(q, keys, values, output, dim, heads, kv_heads, control[1] + 1);
}
#endif

#if defined(CUDA_M8_PROTOTYPES) || defined(CUDA_ATTENTION_QUERY_PAIR_RESEARCH)
// Launch with even query count, 128-wide heads and 256 threads.
extern "C" __global__ void attention_fused_query_pair(const float *q, const float *keys,
    const float *values, float *output, int heads, int kv_heads, int count) {
    __shared__ float scores[2][1024], maxima[2][256], peak[2];
    int head = blockIdx.x, token = blockIdx.y * 2, tid = threadIdx.x;
    int lane = tid % 32, warp = tid / 32, kv_head = head / (heads / kv_heads);
    int limit = count + token;
    u64 query_offset = ((u64)token * heads + head) * 128;
    float query[2][4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int i = lane + p * 32;
        query[0][p] = q[query_offset + i];
        query[1][p] = q[query_offset + heads * 128 + i];
    }
    for (int time = warp; time <= limit; time += 8) {
        float products[2][4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float key = keys[((u64)time * kv_heads + kv_head) * 128 + lane + p * 32];
            products[0][p] = query[0][p] * key;
            products[1][p] = query[1][p] * key;
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (time >= limit + j) continue;
            // The original 256-lane tree includes four inactive products.
            float sum = (__fadd_rn(products[j][0], 0.0f) + __fadd_rn(products[j][2], 0.0f))
                      + (__fadd_rn(products[j][1], 0.0f) + __fadd_rn(products[j][3], 0.0f));
            #pragma unroll
            for (int stride = 16; stride > 0; stride /= 2)
                sum += __shfl_down_sync(0xffffffff, sum, stride);
            if (lane == 0) scores[j][time] = sum / sqrtf(128.0f);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        float max_score = -__int_as_float(0x7f800000);
        for (int time = tid; time < limit + j; time += 256)
            max_score = fmaxf(max_score, scores[j][time]);
        maxima[j][tid] = max_score;
    }
    __syncthreads();
    if (tid < 64) {
        int j = tid / 32;
        const float *m = maxima[j] + lane;
        float maximum = fmaxf(fmaxf(fmaxf(m[0], m[128]), fmaxf(m[64], m[192])),
                              fmaxf(fmaxf(m[32], m[160]), fmaxf(m[96], m[224])));
        #pragma unroll
        for (int stride = 16; stride > 0; stride /= 2)
            maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, stride));
        if (lane == 0) peak[j] = maximum;
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        float total = 0.0f;
        for (int time = tid; time < limit + j; time += 256) {
            scores[j][time] = expf(scores[j][time] - peak[j]);
            total += scores[j][time];
        }
        total = sum_block(total);
        for (int time = tid; time < limit + j; time += 256) scores[j][time] /= total;
        __syncthreads();
    }
    if (tid < 128) {
        float a = 0.0f, b = 0.0f;
        for (int time = 0; time < limit; ++time) {
            float value = values[((u64)time * kv_heads + kv_head) * 128 + tid];
            a += scores[0][time] * value;
            b += scores[1][time] * value;
        }
        b += scores[1][limit] * values[((u64)limit * kv_heads + kv_head) * 128 + tid];
        output[query_offset + tid] = a;
        output[query_offset + heads * 128 + tid] = b;
    }
}
#endif

// Split-K (flash-decoding) attention for one decode query, any context length.
// Pass 1: grid=(heads, splits), block=256. Split j covers keys
// [j * ATTENTION_SPLIT, (j + 1) * ATTENTION_SPLIT) and writes, per head/split,
// unnormalized o[dim], its max m and its exp-sum l into
// partial[(head * splits + j) * (dim + 2)]. Splits past `count` exit, so one
// captured grid serves every decode position. F32; requires dim <= 256.
#define ATTENTION_SPLIT 16
template<typename KV>
__device__ __forceinline__ void attention_split_impl(const float *q, const KV *keys,
                                                    const KV *values, float *partial,
                                                    int dim, int heads, int kv_heads, int count) {
    __shared__ float scores[ATTENTION_SPLIT];
    __shared__ float stats[2];
    int head = blockIdx.x, split = blockIdx.y, splits = gridDim.y, thread = threadIdx.x;
    int lane = thread % 32, warp = thread / 32, kv_head = head / (heads / kv_heads);
    int first = split * ATTENTION_SPLIT;
    if (first >= count) return;
    int tile = min(ATTENTION_SPLIT, count - first);
    q += (u64)head * dim;
    for (int t = warp; t < tile; t += 8) {
        u64 key_base = ((u64)(first + t) * kv_heads + kv_head) * dim;
        float sum = 0.0f;
        for (int i = lane; i < dim; i += 32) {
            float qi = q[i];
            if constexpr (sizeof(KV) == sizeof(kv_q4)) qi = fwht32_unit(qi);
            sum += qi * kv_load(keys, key_base + i);
        }
        #pragma unroll
        for (int stride = 16; stride > 0; stride /= 2)
            sum += __shfl_xor_sync(0xffffffff, sum, stride);
        if (lane == 0) scores[t] = sum / sqrtf((float)dim);
    }
    __syncthreads();
    if (warp == 0) {
        float maximum = -__int_as_float(0x7f800000);
        for (int t = lane; t < tile; t += 32) maximum = fmaxf(maximum, scores[t]);
        #pragma unroll
        for (int stride = 16; stride > 0; stride /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, stride));
        float total = 0.0f;
        for (int t = lane; t < tile; t += 32) {
            float p = expf(scores[t] - maximum);
            scores[t] = p;
            total += p;
        }
        #pragma unroll
        for (int stride = 16; stride > 0; stride /= 2)
            total += __shfl_xor_sync(0xffffffff, total, stride);
        if (lane == 0) {
            stats[0] = maximum;
            stats[1] = total;
        }
    }
    __syncthreads();
    float *out = partial + ((u64)head * splits + split) * (dim + 2);
    for (int i = thread; i < dim; i += 256) {
        float value = 0.0f;
        for (int t = 0; t < tile; t++)
            value += scores[t] * kv_load(values, ((u64)(first + t) * kv_heads + kv_head) * dim + i);
        if constexpr (sizeof(KV) == sizeof(kv_q4)) value = fwht32_unit(value);
        out[i] = value;
    }
    if (thread == 0) {
        out[dim] = stats[0];
        out[dim + 1] = stats[1];
    }
}

extern "C" __global__ void attention_split(const float *q, const float *keys,
                                          const float *values, float *partial,
                                          int dim, int heads, int kv_heads, int count) {
    attention_split_impl(q, keys, values, partial, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_split_decode(const float *q, const float *keys,
                                                 const float *values, float *partial,
                                                 int dim, int heads, int kv_heads,
                                                 const int *control) {
    attention_split_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void attention_split_f16(const float *q, const kv_f16 *keys,
                                              const kv_f16 *values, float *partial,
                                              int dim, int heads, int kv_heads, int count) {
    attention_split_impl(q, keys, values, partial, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_split_decode_f16(const float *q, const kv_f16 *keys,
                                                     const kv_f16 *values, float *partial,
                                                     int dim, int heads, int kv_heads,
                                                     const int *control) {
    attention_split_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void attention_split_q8(const float *q, const kv_q8 *keys,
                                              const kv_q8 *values, float *partial,
                                              int dim, int heads, int kv_heads, int count) {
    attention_split_impl(q, keys, values, partial, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_split_decode_q8(const float *q, const kv_q8 *keys,
                                                     const kv_q8 *values, float *partial,
                                                     int dim, int heads, int kv_heads,
                                                     const int *control) {
    attention_split_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void attention_split_q4(const float *q, const kv_q4 *keys,
                                              const kv_q4 *values, float *partial,
                                              int dim, int heads, int kv_heads, int count) {
    attention_split_impl(q, keys, values, partial, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_split_decode_q4(const float *q, const kv_q4 *keys,
                                                     const kv_q4 *values, float *partial,
                                                     int dim, int heads, int kv_heads,
                                                     const int *control) {
    attention_split_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1);
}
#endif

// Pass 2: grid=(heads), block=256. Rescales every active split to the global max.
__device__ __forceinline__ void attention_combine_impl(const float *partial, float *output,
                                                      int dim, int splits, int count) {
    int head = blockIdx.x, active = (count + ATTENTION_SPLIT - 1) / ATTENTION_SPLIT;
    const float *base = partial + (u64)head * splits * (dim + 2);
    float maximum = -__int_as_float(0x7f800000);
    for (int j = 0; j < active; j++) maximum = fmaxf(maximum, base[(u64)j * (dim + 2) + dim]);
    float total = 0.0f;
    for (int j = 0; j < active; j++) {
        const float *stats = base + (u64)j * (dim + 2) + dim;
        total += expf(stats[0] - maximum) * stats[1];
    }
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float value = 0.0f;
        for (int j = 0; j < active; j++) {
            const float *split = base + (u64)j * (dim + 2);
            value += expf(split[dim] - maximum) * split[i];
        }
        output[(u64)head * dim + i] = value / total;
    }
}

extern "C" __global__ void attention_combine(const float *partial, float *output,
                                            int dim, int splits, int count) {
    attention_combine_impl(partial, output, dim, splits, count);
}

extern "C" __global__ void attention_combine_decode(const float *partial, float *output,
                                                   int dim, int splits, const int *control) {
    attention_combine_impl(partial, output, dim, splits, control[1] + 1);
}

// Flash-decoding split pass: grid=(kv_heads * parts, chunks), block=256. Block
// (x, c) serves heads / kv_heads / parts (<= 8) query heads of one KV head over the
// contiguous key range c * chunk .. (c + 1) * chunk as a single tile. The chunk is
// sized on the device from the live count (attention_chunk), so short contexts use
// 16-key chunks and long ones fewer, larger chunks; the host sizes the grid so a
// chunk never exceeds ATTENTION_TILE_MAX. Writes (o, max, sum) to
// partial[(head * chunks + c) * (dim + 2)] for attention_combine_chunks.
// Requires dim <= 256 and 256 % dim == 0.
#define ATTENTION_GROUP_MAX 8
#define ATTENTION_TILE_MAX 128
__device__ __forceinline__ int attention_chunk(int count, int chunks,
                                               int granule = ATTENTION_SPLIT) {
    int per = (count + chunks - 1) / chunks;
    return (per + granule - 1) / granule * granule;
}

// Chunk granularity of attention_split_group: fine, so short contexts still spread
// over many blocks.
#define ATTENTION_GROUP_GRANULE 4

template<typename KV>
__device__ __forceinline__ void attention_split_gqa_impl(
    const float *q, const KV *keys, const KV *values, float *partial, int dim,
    int heads, int kv_heads, int count) {
    __shared__ float scores[ATTENTION_GROUP_MAX][ATTENTION_TILE_MAX];
    __shared__ float stats[ATTENTION_GROUP_MAX][2];
    int parts = gridDim.x / kv_heads, kv_head = blockIdx.x / parts;
    int group = heads / kv_heads / parts, thread = threadIdx.x;
    int lane = thread % 32, warp = thread / 32;
    int first_head = kv_head * group * parts + (blockIdx.x % parts) * group;
    int chunks = gridDim.y, chunk = attention_chunk(count, chunks);
    int first = blockIdx.y * chunk;
    if (first >= count) return;
    int tile = min(chunk, count - first);
    for (int pair = warp; pair < group * tile; pair += 8) {
        int h = pair / tile, t = pair % tile;
        u64 key_base = ((u64)(first + t) * kv_heads + kv_head) * dim;
        const float *query = q + (u64)(first_head + h) * dim;
        float sum = 0.0f;
        if constexpr (sizeof(KV) == sizeof(kv_f16) || sizeof(KV) == sizeof(kv_q8)) {
            if ((dim & 3) == 0) {
                for (int j = lane * 4; j < dim; j += 128) {
                    float4 qv = *(const float4 *)(query + j);
                    float4 kv = kv_load4(keys, key_base + j);
                    sum += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
                }
            } else {
                for (int j = lane; j < dim; j += 32) {
                    sum += query[j] * kv_load(keys, key_base + j);
                }
            }
        } else {
            for (int j = lane; j < dim; j += 32) {
                float qj = query[j];
                if constexpr (sizeof(KV) == sizeof(kv_q4)) qj = fwht32_unit(qj);
                sum += qj * kv_load(keys, key_base + j);
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            sum += __shfl_xor_sync(0xffffffff, sum, offset);
        if (lane == 0) scores[h][t] = sum / sqrtf((float)dim);
    }
    __syncthreads();
    if (warp < group) {
        float maximum = -__int_as_float(0x7f800000);
        for (int t = lane; t < tile; t += 32) maximum = fmaxf(maximum, scores[warp][t]);
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
        float total = 0.0f;
        for (int t = lane; t < tile; t += 32) {
            float p = expf(scores[warp][t] - maximum);
            scores[warp][t] = p;
            total += p;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            total += __shfl_xor_sync(0xffffffff, total, offset);
        if (lane == 0) {
            stats[warp][0] = maximum;
            stats[warp][1] = total;
        }
    }
    __syncthreads();
    if constexpr (sizeof(KV) == sizeof(kv_f16) || sizeof(KV) == sizeof(kv_q8)) {
        if ((dim & 3) == 0) {
            int n4 = dim >> 2;
            int i4 = thread % n4;
            for (int h = thread / n4; h < group; h += blockDim.x / n4) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int t = 0; t < tile; t++) {
                    float s = scores[h][t];
                    float4 vv = kv_load4(values, ((u64)(first + t) * kv_heads + kv_head) * dim + (i4 << 2));
                    acc.x = fmaf(s, vv.x, acc.x);
                    acc.y = fmaf(s, vv.y, acc.y);
                    acc.z = fmaf(s, vv.z, acc.z);
                    acc.w = fmaf(s, vv.w, acc.w);
                }
                float *out = partial + ((u64)(first_head + h) * chunks + blockIdx.y) * (dim + 2);
                out[(i4 << 2) + 0] = acc.x;
                out[(i4 << 2) + 1] = acc.y;
                out[(i4 << 2) + 2] = acc.z;
                out[(i4 << 2) + 3] = acc.w;
                if (i4 == 0) {
                    out[dim] = stats[h][0];
                    out[dim + 1] = stats[h][1];
                }
            }
            return;
        }
    }
    int i = thread % dim;
    for (int h = thread / dim; h < group; h += blockDim.x / dim) {
        float value = 0.0f;
        for (int t = 0; t < tile; t++)
            value += scores[h][t] * kv_load(values, ((u64)(first + t) * kv_heads + kv_head) * dim + i);
        if constexpr (sizeof(KV) == sizeof(kv_q4)) value = fwht32_unit(value);
        float *out = partial + ((u64)(first_head + h) * chunks + blockIdx.y) * (dim + 2);
        out[i] = value;
        if (i == 0) {
            out[dim] = stats[h][0];
            out[dim + 1] = stats[h][1];
        }
    }
}

extern "C" __global__ void attention_split_gqa(const float *q, const float *keys,
                                              const float *values, float *partial, int dim,
                                              int heads, int kv_heads, int count) {
    attention_split_gqa_impl(q, keys, values, partial, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_split_gqa_decode(const float *q, const float *keys,
                                                     const float *values, float *partial,
                                                     int dim, int heads, int kv_heads,
                                                     const int *control) {
    attention_split_gqa_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void attention_split_gqa_f16(const float *q, const kv_f16 *keys,
                                                  const kv_f16 *values, float *partial, int dim,
                                                  int heads, int kv_heads, int count) {
    attention_split_gqa_impl(q, keys, values, partial, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_split_gqa_decode_f16(const float *q, const kv_f16 *keys,
                                                         const kv_f16 *values, float *partial,
                                                         int dim, int heads, int kv_heads,
                                                         const int *control) {
    attention_split_gqa_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void attention_split_gqa_q8(const float *q, const kv_q8 *keys,
                                                  const kv_q8 *values, float *partial, int dim,
                                                  int heads, int kv_heads, int count) {
    attention_split_gqa_impl(q, keys, values, partial, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_split_gqa_decode_q8(const float *q, const kv_q8 *keys,
                                                         const kv_q8 *values, float *partial,
                                                         int dim, int heads, int kv_heads,
                                                         const int *control) {
    attention_split_gqa_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void attention_split_gqa_q4(const float *q, const kv_q4 *keys,
                                                  const kv_q4 *values, float *partial, int dim,
                                                  int heads, int kv_heads, int count) {
    attention_split_gqa_impl(q, keys, values, partial, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_split_gqa_decode_q4(const float *q, const kv_q4 *keys,
                                                         const kv_q4 *values, float *partial,
                                                         int dim, int heads, int kv_heads,
                                                         const int *control) {
    attention_split_gqa_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1);
}
#endif

// Pass 2 for attention_split_gqa: grid=(heads), block=256, over the active chunks.
__device__ __forceinline__ void attention_combine_chunks_impl(const float *partial,
                                                             float *output, int dim,
                                                             int chunks, int count) {
    int chunk = attention_chunk(count, chunks), active = (count + chunk - 1) / chunk;
    const float *base = partial + (u64)blockIdx.x * chunks * (dim + 2);
    float maximum = -__int_as_float(0x7f800000);
    for (int j = 0; j < active; j++) maximum = fmaxf(maximum, base[(u64)j * (dim + 2) + dim]);
    float total = 0.0f;
    for (int j = 0; j < active; j++) {
        const float *stats = base + (u64)j * (dim + 2) + dim;
        total += expf(stats[0] - maximum) * stats[1];
    }
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float value = 0.0f;
        for (int j = 0; j < active; j++) {
            const float *split = base + (u64)j * (dim + 2);
            value += expf(split[dim] - maximum) * split[i];
        }
        output[(u64)blockIdx.x * dim + i] = value / total;
    }
}

extern "C" __global__ void attention_combine_chunks(const float *partial, float *output,
                                                   int dim, int chunks, int count) {
    attention_combine_chunks_impl(partial, output, dim, chunks, count);
}

extern "C" __global__ void attention_combine_chunks_decode(const float *partial,
                                                          float *output, int dim,
                                                          int chunks, const int *control) {
    attention_combine_chunks_impl(partial, output, dim, chunks, control[1] + 1);
}

#define ATTENTION_KV_DIM 128

#if defined(CUDA_PACKED_DECODE)
// Single-head split pass with vector loads: grid=(heads, chunks), block=256,
// dim % 4 == 0 and dim <= 128 (lane l owns dims 4l..4l+3). Chunk c covers keys
// c * chunk .. (c + 1) * chunk (attention_chunk, <= ATTENTION_TILE_MAX). Warp w
// scores keys w, w + 8, ... and later accumulates their values; the 8 warp
// partials are reduced in shared memory. Same partial layout and combine as
// attention_split_gqa. F32 arithmetic; summation order differs.
template<typename KV>
__device__ __forceinline__ void attention_split_head_impl(
    const float *q, const KV *keys, const KV *values, float *partial, int dim,
    int heads, int kv_heads, int count) {
    __shared__ float scores[ATTENTION_TILE_MAX];
    __shared__ float reduce[8][ATTENTION_KV_DIM];
    __shared__ float stats[2];
    int head = blockIdx.x, kv_head = head / (heads / kv_heads), thread = threadIdx.x;
    int lane = thread % 32, warp = thread / 32;
    int chunks = gridDim.y, chunk = attention_chunk(count, chunks);
    int first = blockIdx.y * chunk;
    if (first >= count) return;
    int tile = min(chunk, count - first);
    bool active = 4 * lane < dim;
    float4 query = active ? *(const float4 *)(q + (u64)head * dim + 4 * lane)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (sizeof(KV) == sizeof(kv_q4)) query = fwht32_float4(query);
    float scale = sqrtf((float)dim);
    // Four keys per warp step so their loads are in flight together.
    for (int base = warp; base < tile; base += 32) {
        float4 k[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            int t = base + 8 * u;
            k[u] = active && t < tile
                ? kv_load4(keys, ((u64)(first + t) * kv_heads + kv_head) * dim + 4 * lane)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            float sum = warp_sum(query.x * k[u].x + query.y * k[u].y + query.z * k[u].z
                                 + query.w * k[u].w);
            int t = base + 8 * u;
            if (lane == 0 && t < tile) scores[t] = sum / scale;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float maximum = -__int_as_float(0x7f800000);
        for (int t = lane; t < tile; t += 32) maximum = fmaxf(maximum, scores[t]);
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
        float total = 0.0f;
        for (int t = lane; t < tile; t += 32) {
            float p = expf(scores[t] - maximum);
            scores[t] = p;
            total += p;
        }
        total = warp_sum(total);
        if (lane == 0) {
            stats[0] = maximum;
            stats[1] = total;
        }
    }
    __syncthreads();
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        for (int base = warp; base < tile; base += 32) {
            float4 v[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                int t = base + 8 * u;
                v[u] = t < tile
                    ? kv_load4(values, ((u64)(first + t) * kv_heads + kv_head) * dim + 4 * lane)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                int t = base + 8 * u;
                float p = t < tile ? scores[t] : 0.0f;
                acc.x += p * v[u].x;
                acc.y += p * v[u].y;
                acc.z += p * v[u].z;
                acc.w += p * v[u].w;
            }
        }
        reduce[warp][4 * lane] = acc.x;
        reduce[warp][4 * lane + 1] = acc.y;
        reduce[warp][4 * lane + 2] = acc.z;
        reduce[warp][4 * lane + 3] = acc.w;
    }
    __syncthreads();
    float *out = partial + ((u64)head * chunks + blockIdx.y) * (dim + 2);
    if (thread < dim) {
        float value = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) value += reduce[w][thread];
        if constexpr (sizeof(KV) == sizeof(kv_q4)) value = fwht32_unit(value);
        out[thread] = value;
    }
    if (thread == 0) {
        out[dim] = stats[0];
        out[dim + 1] = stats[1];
    }
}

extern "C" __global__ void attention_split_head(const float *q, const float *keys,
                                               const float *values, float *partial, int dim,
                                               int heads, int kv_heads, int count) {
    attention_split_head_impl(q, keys, values, partial, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_split_head_decode(const float *q, const float *keys,
                                                      const float *values, float *partial,
                                                      int dim, int heads, int kv_heads,
                                                      const int *control) {
    attention_split_head_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void attention_split_head_f16(const float *q, const kv_f16 *keys,
                                                   const kv_f16 *values, float *partial,
                                                   int dim, int heads, int kv_heads, int count) {
    attention_split_head_impl(q, keys, values, partial, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_split_head_decode_f16(const float *q, const kv_f16 *keys,
                                                          const kv_f16 *values, float *partial,
                                                          int dim, int heads, int kv_heads,
                                                          const int *control) {
    attention_split_head_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void attention_split_head_q8(const float *q, const kv_q8 *keys,
                                                   const kv_q8 *values, float *partial,
                                                   int dim, int heads, int kv_heads, int count) {
    attention_split_head_impl(q, keys, values, partial, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_split_head_decode_q8(const float *q, const kv_q8 *keys,
                                                          const kv_q8 *values, float *partial,
                                                          int dim, int heads, int kv_heads,
                                                          const int *control) {
    attention_split_head_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void attention_split_head_q4(const float *q, const kv_q4 *keys,
                                                   const kv_q4 *values, float *partial,
                                                   int dim, int heads, int kv_heads, int count) {
    attention_split_head_impl(q, keys, values, partial, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_split_head_decode_q4(const float *q, const kv_q4 *keys,
                                                          const kv_q4 *values, float *partial,
                                                          int dim, int heads, int kv_heads,
                                                          const int *control) {
    attention_split_head_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1);
}
#endif

// Grouped split pass, one warp per query head: grid=(kv_heads, chunks), block =
// 32 * (heads / kv_heads) threads (<= 256), dim % 4 == 0 and dim <= 128 (lane l owns
// dims 4l..4l+3). Every warp of a block reads the same key/value rows, so L1 serves
// the group's reuse and L2 sees each row once per block. Warp-local online softmax
// over 32-key steps; no block barriers. Same partial layout and combine as
// attention_split_head.
template<typename KV>
__device__ __forceinline__ void attention_split_group_impl(
    const float *q, const KV *keys, const KV *values, float *partial, int dim,
    int heads, int kv_heads, int count, const int *selected_pages = nullptr,
    int budget_tokens = 0) {
    int kv_head = blockIdx.x, group = heads / kv_heads;
    int lane = threadIdx.x % 32, head = kv_head * group + threadIdx.x / 32;
    int eff_count = (selected_pages != nullptr && count > budget_tokens)
        ? ((((budget_tokens >> 6) - 1) << 6) + (((count - 1) & 63) + 1))
        : count;
    int chunks = gridDim.y, chunk = attention_chunk(eff_count, chunks, ATTENTION_GROUP_GRANULE);
    int begin = blockIdx.y * chunk, end = min(eff_count, begin + chunk);
    if (begin >= end) return;
    bool active = 4 * lane < dim;
    float4 query = active ? *(const float4 *)(q + (u64)head * dim + 4 * lane)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (sizeof(KV) == sizeof(kv_q4)) query = fwht32_float4(query);
    float scale = sqrtf((float)dim), maximum = -__int_as_float(0x7f800000), total = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int *head_pages = (selected_pages != nullptr)
        ? (selected_pages + (u64)kv_head * (budget_tokens >> 6))
        : nullptr;
    for (int base = begin; base < end; base += 32) {
        int n = min(32, end - base);
        float mine = -__int_as_float(0x7f800000);
        for (int u = 0; u < n; u += 4) {
            float4 k[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (active && u + j < n) {
                    int v_idx = base + u + j;
                    int p_idx = (head_pages != nullptr)
                        ? (head_pages[v_idx >> 6] * 64 + (v_idx & 63))
                        : v_idx;
                    k[j] = kv_load4(keys, ((u64)p_idx * kv_heads + kv_head) * dim + 4 * lane);
                } else {
                    k[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float sum = warp_sum(query.x * k[j].x + query.y * k[j].y + query.z * k[j].z
                                     + query.w * k[j].w);
                if (lane == u + j && u + j < n) mine = sum / scale;
            }
        }
        float step = mine;
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            step = fmaxf(step, __shfl_xor_sync(0xffffffff, step, offset));
        float updated = fmaxf(maximum, step), rescale = expf(maximum - updated);
        float p = lane < n ? expf(mine - updated) : 0.0f;
        total = total * rescale + warp_sum(p);
        maximum = updated;
        acc.x *= rescale;
        acc.y *= rescale;
        acc.z *= rescale;
        acc.w *= rescale;
        for (int u = 0; u < n; u += 4) {
            float4 v[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (active && u + j < n) {
                    int v_idx = base + u + j;
                    int p_idx = (head_pages != nullptr)
                        ? (head_pages[v_idx >> 6] * 64 + (v_idx & 63))
                        : v_idx;
                    v[j] = kv_load4(values, ((u64)p_idx * kv_heads + kv_head) * dim + 4 * lane);
                } else {
                    v[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float pj = __shfl_sync(0xffffffff, p, u + j);
                acc.x += pj * v[j].x;
                acc.y += pj * v[j].y;
                acc.z += pj * v[j].z;
                acc.w += pj * v[j].w;
            }
        }
    }
    if constexpr (sizeof(KV) == sizeof(kv_q4)) acc = fwht32_float4(acc);
    float *out = partial + ((u64)head * chunks + blockIdx.y) * (dim + 2);
    if (active) {
        out[4 * lane] = acc.x;
        out[4 * lane + 1] = acc.y;
        out[4 * lane + 2] = acc.z;
        out[4 * lane + 3] = acc.w;
    }
    if (lane == 0) {
        out[dim] = maximum;
        out[dim + 1] = total;
    }
}

extern "C" __global__ void attention_split_group(const float *q, const float *keys,
                                                const float *values, float *partial, int dim,
                                                int heads, int kv_heads, int count) {
    attention_split_group_impl(q, keys, values, partial, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_split_group_decode(const float *q, const float *keys,
                                                       const float *values, float *partial,
                                                       int dim, int heads, int kv_heads,
                                                       const int *control) {
    attention_split_group_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1);
}

// Batched chain/tree variant of attention_split_group (grid = (kv_heads, chunks, tokens)).
// Bit-exact with attention_split_group for every token in a speculative chain or tree.
template<typename KV>
__device__ __forceinline__ void attention_split_group_batch_impl(
    const float *q, const KV *keys, const KV *values, float *partial, int dim,
    int heads, int kv_heads, int prefix_len, const unsigned long long *tree_mask) {
    int kv_head = blockIdx.x, tok = blockIdx.z, group = heads / kv_heads;
    int lane = threadIdx.x % 32, head = kv_head * group + threadIdx.x / 32;
    int anc[16];
    int count;
    if (tree_mask != nullptr) {
        unsigned long long m = tree_mask[tok];
        int n_anc = 0;
        while (m != 0ULL && n_anc < 16) {
            int b = __ffsll((long long)m) - 1;
            anc[n_anc++] = b;
            m &= m - 1ULL;
        }
        count = prefix_len + n_anc;
    } else {
        count = prefix_len + tok + 1;
    }
    int chunks = gridDim.y, chunk = attention_chunk(count, chunks, ATTENTION_GROUP_GRANULE);
    int begin = blockIdx.y * chunk, end = min(count, begin + chunk);
    if (begin >= end) return;
    const float *q_tok = q + ((u64)tok * heads + head) * dim;
    bool active = 4 * lane < dim;
    float4 query = active ? *(const float4 *)(q_tok + 4 * lane)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (sizeof(KV) == sizeof(kv_q4)) query = fwht32_float4(query);
    float scale = sqrtf((float)dim), maximum = -__int_as_float(0x7f800000), total = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int base = begin; base < end; base += 32) {
        int n = min(32, end - base);
        float mine = -__int_as_float(0x7f800000);
        for (int u = 0; u < n; u += 4) {
            float4 k[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (active && u + j < n) {
                    int idx = base + u + j;
                    int row = (tree_mask != nullptr && idx >= prefix_len)
                        ? (prefix_len + anc[idx - prefix_len]) : idx;
                    k[j] = kv_load4(keys, ((u64)row * kv_heads + kv_head) * dim + 4 * lane);
                } else {
                    k[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float sum = warp_sum(query.x * k[j].x + query.y * k[j].y + query.z * k[j].z
                                     + query.w * k[j].w);
                if (lane == u + j && u + j < n) mine = sum / scale;
            }
        }
        float step = mine;
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            step = fmaxf(step, __shfl_xor_sync(0xffffffff, step, offset));
        float updated = fmaxf(maximum, step), rescale = expf(maximum - updated);
        float p = lane < n ? expf(mine - updated) : 0.0f;
        total = total * rescale + warp_sum(p);
        maximum = updated;
        acc.x *= rescale;
        acc.y *= rescale;
        acc.z *= rescale;
        acc.w *= rescale;
        for (int u = 0; u < n; u += 4) {
            float4 v[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                if (active && u + j < n) {
                    int idx = base + u + j;
                    int row = (tree_mask != nullptr && idx >= prefix_len)
                        ? (prefix_len + anc[idx - prefix_len]) : idx;
                    v[j] = kv_load4(values, ((u64)row * kv_heads + kv_head) * dim + 4 * lane);
                } else {
                    v[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float pj = __shfl_sync(0xffffffff, p, u + j);
                acc.x += pj * v[j].x;
                acc.y += pj * v[j].y;
                acc.z += pj * v[j].z;
                acc.w += pj * v[j].w;
            }
        }
    }
    if constexpr (sizeof(KV) == sizeof(kv_q4)) acc = fwht32_float4(acc);
    float *out = partial + (((u64)tok * heads + head) * chunks + blockIdx.y) * (dim + 2);
    if (active) {
        out[4 * lane] = acc.x;
        out[4 * lane + 1] = acc.y;
        out[4 * lane + 2] = acc.z;
        out[4 * lane + 3] = acc.w;
    }
    if (lane == 0) {
        out[dim] = maximum;
        out[dim + 1] = total;
    }
}

extern "C" __global__ void attention_split_group_batch(
    const float *q, const float *keys, const float *values, float *partial, int dim,
    int heads, int kv_heads, int prefix_len, const unsigned long long *tree_mask) {
    attention_split_group_batch_impl(q, keys, values, partial, dim, heads, kv_heads, prefix_len,
                                     tree_mask);
}

extern "C" __global__ void attention_split_group_batch_graph(
    const float *q, const float *keys, const float *values, float *partial, int dim,
    int heads, int kv_heads, const int *control, const unsigned long long *tree_mask) {
    attention_split_group_batch_impl(q, keys, values, partial, dim, heads, kv_heads, control[1],
                                     tree_mask);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void attention_split_group_f16(const float *q, const kv_f16 *keys,
                                                    const kv_f16 *values, float *partial,
                                                    int dim, int heads, int kv_heads, int count) {
    attention_split_group_impl(q, keys, values, partial, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_split_group_decode_f16(const float *q, const kv_f16 *keys,
                                                           const kv_f16 *values, float *partial,
                                                           int dim, int heads, int kv_heads,
                                                           const int *control) {
    attention_split_group_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1);
}

extern "C" __global__ void attention_split_group_batch_f16(
    const float *q, const kv_f16 *keys, const kv_f16 *values, float *partial, int dim,
    int heads, int kv_heads, int prefix_len, const unsigned long long *tree_mask) {
    attention_split_group_batch_impl(q, keys, values, partial, dim, heads, kv_heads, prefix_len,
                                     tree_mask);
}

extern "C" __global__ void attention_split_group_batch_graph_f16(
    const float *q, const kv_f16 *keys, const kv_f16 *values, float *partial, int dim,
    int heads, int kv_heads, const int *control, const unsigned long long *tree_mask) {
    attention_split_group_batch_impl(q, keys, values, partial, dim, heads, kv_heads, control[1],
                                     tree_mask);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void attention_split_group_q8(const float *q, const kv_q8 *keys,
                                                    const kv_q8 *values, float *partial,
                                                    int dim, int heads, int kv_heads, int count) {
    attention_split_group_impl(q, keys, values, partial, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_split_group_decode_q8(const float *q, const kv_q8 *keys,
                                                           const kv_q8 *values, float *partial,
                                                           int dim, int heads, int kv_heads,
                                                           const int *control) {
    attention_split_group_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1);
}

extern "C" __global__ void attention_split_group_batch_q8(
    const float *q, const kv_q8 *keys, const kv_q8 *values, float *partial, int dim,
    int heads, int kv_heads, int prefix_len, const unsigned long long *tree_mask) {
    attention_split_group_batch_impl(q, keys, values, partial, dim, heads, kv_heads, prefix_len,
                                     tree_mask);
}

extern "C" __global__ void attention_split_group_batch_graph_q8(
    const float *q, const kv_q8 *keys, const kv_q8 *values, float *partial, int dim,
    int heads, int kv_heads, const int *control, const unsigned long long *tree_mask) {
    attention_split_group_batch_impl(q, keys, values, partial, dim, heads, kv_heads, control[1],
                                     tree_mask);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void attention_split_group_q4(const float *q, const kv_q4 *keys,
                                                    const kv_q4 *values, float *partial,
                                                    int dim, int heads, int kv_heads, int count) {
    attention_split_group_impl(q, keys, values, partial, dim, heads, kv_heads, count);
}

extern "C" __global__ void attention_split_group_decode_q4(const float *q, const kv_q4 *keys,
                                                           const kv_q4 *values, float *partial,
                                                           int dim, int heads, int kv_heads,
                                                           const int *control) {
    attention_split_group_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1);
}

extern "C" __global__ void attention_split_group_batch_q4(
    const float *q, const kv_q4 *keys, const kv_q4 *values, float *partial, int dim,
    int heads, int kv_heads, int prefix_len, const unsigned long long *tree_mask) {
    attention_split_group_batch_impl(q, keys, values, partial, dim, heads, kv_heads, prefix_len,
                                     tree_mask);
}

extern "C" __global__ void attention_split_group_batch_graph_q4(
    const float *q, const kv_q4 *keys, const kv_q4 *values, float *partial, int dim,
    int heads, int kv_heads, const int *control, const unsigned long long *tree_mask) {
    attention_split_group_batch_impl(q, keys, values, partial, dim, heads, kv_heads, control[1],
                                     tree_mask);
}
#endif

// Shared-KV batched chain attention for speculative verification (tokens <= 16, no tree mask).
// Grid = (kv_heads, chunks, ceil(tokens / 8)), block = 32 * group.
// Loads each K and V row ONCE per tile of up to 8 tokens (8x less KV HBM traffic than
// attention_split_group_batch at long context) while keeping exact F32 online softmax.
#define ATTENTION_SHARED_TOK_TILE 8

template<typename KV>
__device__ __forceinline__ void attention_split_group_shared_impl(
    const float *q, const KV *keys, const KV *values, float *partial, int dim,
    int heads, int kv_heads, int tokens, int prefix_len) {
    int kv_head = blockIdx.x, group = heads / kv_heads;
    int lane = threadIdx.x % 32, head = kv_head * group + threadIdx.x / 32;
    int t0 = blockIdx.z * ATTENTION_SHARED_TOK_TILE;
    int t_cnt = min(ATTENTION_SHARED_TOK_TILE, tokens - t0);
    if (t_cnt <= 0) return;

    int total_count = prefix_len + tokens;
    int chunks = gridDim.y;
    int chunk = attention_chunk(total_count, chunks, ATTENTION_GROUP_GRANULE);
    int begin = blockIdx.y * chunk;
    int max_count = prefix_len + t0 + t_cnt;
    int end = min(max_count, begin + chunk);
    if (begin >= end) return;

    bool active = 4 * lane < dim;
    float4 query[ATTENTION_SHARED_TOK_TILE];
    float4 acc[ATTENTION_SHARED_TOK_TILE];
    float maximum[ATTENTION_SHARED_TOK_TILE];
    float total[ATTENTION_SHARED_TOK_TILE];
    const float neg_inf = -__int_as_float(0x7f800000);
    #pragma unroll
    for (int t = 0; t < ATTENTION_SHARED_TOK_TILE; ++t) {
        if (t < t_cnt) {
            const float *q_tok = q + ((u64)(t0 + t) * heads + head) * dim;
            float4 qt = active ? *(const float4 *)(q_tok + 4 * lane)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (sizeof(KV) == sizeof(kv_q4)) qt = fwht32_float4(qt);
            query[t] = qt;
        } else {
            query[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        acc[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        maximum[t] = neg_inf;
        total[t] = 0.0f;
    }

    float scale = sqrtf((float)dim);
    for (int base = begin; base < end; base += 32) {
        int n = min(32, end - base);
        float mine[ATTENTION_SHARED_TOK_TILE];
        #pragma unroll
        for (int t = 0; t < ATTENTION_SHARED_TOK_TILE; ++t) mine[t] = neg_inf;

        bool full_prefix = (base + n <= prefix_len);
        if (full_prefix) {
            for (int u = 0; u < n; ++u) {
                float4 kv = active
                    ? kv_load4(keys, ((u64)(base + u) * kv_heads + kv_head) * dim + 4 * lane)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int t = 0; t < ATTENTION_SHARED_TOK_TILE; ++t) {
                    if (t < t_cnt) {
                        float sum = warp_sum(query[t].x * kv.x + query[t].y * kv.y
                                           + query[t].z * kv.z + query[t].w * kv.w);
                        if (lane == u) mine[t] = sum / scale;
                    }
                }
            }
        } else {
            for (int u = 0; u < n; ++u) {
                float4 kv = active
                    ? kv_load4(keys, ((u64)(base + u) * kv_heads + kv_head) * dim + 4 * lane)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                int idx = base + u;
                #pragma unroll
                for (int t = 0; t < ATTENTION_SHARED_TOK_TILE; ++t) {
                    if (t < t_cnt && idx < prefix_len + t0 + t + 1) {
                        float sum = warp_sum(query[t].x * kv.x + query[t].y * kv.y
                                           + query[t].z * kv.z + query[t].w * kv.w);
                        if (lane == u) mine[t] = sum / scale;
                    }
                }
            }
        }

        float p[ATTENTION_SHARED_TOK_TILE];
        #pragma unroll
        for (int t = 0; t < ATTENTION_SHARED_TOK_TILE; ++t) {
            if (t < t_cnt) {
                int count_t = prefix_len + t0 + t + 1;
                if (base < count_t) {
                    float step = mine[t];
                    #pragma unroll
                    for (int offset = 16; offset > 0; offset /= 2)
                        step = fmaxf(step, __shfl_xor_sync(0xffffffff, step, offset));
                    float updated = fmaxf(maximum[t], step);
                    float rescale = expf(maximum[t] - updated);
                    float pt = (lane < n && base + lane < count_t) ? expf(mine[t] - updated) : 0.0f;
                    total[t] = total[t] * rescale + warp_sum(pt);
                    maximum[t] = updated;
                    acc[t].x *= rescale;
                    acc[t].y *= rescale;
                    acc[t].z *= rescale;
                    acc[t].w *= rescale;
                    p[t] = pt;
                } else {
                    p[t] = 0.0f;
                }
            } else {
                p[t] = 0.0f;
            }
        }

        if (full_prefix) {
            for (int u = 0; u < n; ++u) {
                float4 vv = active
                    ? kv_load4(values, ((u64)(base + u) * kv_heads + kv_head) * dim + 4 * lane)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                #pragma unroll
                for (int t = 0; t < ATTENTION_SHARED_TOK_TILE; ++t) {
                    if (t < t_cnt) {
                        float pj = __shfl_sync(0xffffffff, p[t], u);
                        acc[t].x = fmaf(pj, vv.x, acc[t].x);
                        acc[t].y = fmaf(pj, vv.y, acc[t].y);
                        acc[t].z = fmaf(pj, vv.z, acc[t].z);
                        acc[t].w = fmaf(pj, vv.w, acc[t].w);
                    }
                }
            }
        } else {
            for (int u = 0; u < n; ++u) {
                float4 vv = active
                    ? kv_load4(values, ((u64)(base + u) * kv_heads + kv_head) * dim + 4 * lane)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                int idx = base + u;
                #pragma unroll
                for (int t = 0; t < ATTENTION_SHARED_TOK_TILE; ++t) {
                    if (t < t_cnt && idx < prefix_len + t0 + t + 1) {
                        float pj = __shfl_sync(0xffffffff, p[t], u);
                        acc[t].x = fmaf(pj, vv.x, acc[t].x);
                        acc[t].y = fmaf(pj, vv.y, acc[t].y);
                        acc[t].z = fmaf(pj, vv.z, acc[t].z);
                        acc[t].w = fmaf(pj, vv.w, acc[t].w);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < ATTENTION_SHARED_TOK_TILE; ++t) {
        if (t < t_cnt && begin < prefix_len + t0 + t + 1) {
            float4 out_acc = acc[t];
            if constexpr (sizeof(KV) == sizeof(kv_q4)) out_acc = fwht32_float4(out_acc);
            int tok = t0 + t;
            float *out = partial + (((u64)tok * heads + head) * chunks + blockIdx.y) * (dim + 2);
            if (active) {
                out[4 * lane] = out_acc.x;
                out[4 * lane + 1] = out_acc.y;
                out[4 * lane + 2] = out_acc.z;
                out[4 * lane + 3] = out_acc.w;
            }
            if (lane == 0) {
                out[dim] = maximum[t];
                out[dim + 1] = total[t];
            }
        }
    }
}

extern "C" __global__ void attention_split_group_shared(
    const float *q, const float *keys, const float *values, float *partial, int dim,
    int heads, int kv_heads, int tokens, int prefix_len) {
    attention_split_group_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tokens,
                                      prefix_len);
}

extern "C" __global__ void attention_split_group_shared_graph(
    const float *q, const float *keys, const float *values, float *partial, int dim,
    int heads, int kv_heads, int tokens, const int *control) {
    attention_split_group_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tokens,
                                      control[1]);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void attention_split_group_shared_f16(
    const float *q, const kv_f16 *keys, const kv_f16 *values, float *partial, int dim,
    int heads, int kv_heads, int tokens, int prefix_len) {
    attention_split_group_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tokens,
                                      prefix_len);
}

extern "C" __global__ void attention_split_group_shared_graph_f16(
    const float *q, const kv_f16 *keys, const kv_f16 *values, float *partial, int dim,
    int heads, int kv_heads, int tokens, const int *control) {
    attention_split_group_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tokens,
                                      control[1]);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void attention_split_group_shared_q8(
    const float *q, const kv_q8 *keys, const kv_q8 *values, float *partial, int dim,
    int heads, int kv_heads, int tokens, int prefix_len) {
    attention_split_group_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tokens,
                                      prefix_len);
}

extern "C" __global__ void attention_split_group_shared_graph_q8(
    const float *q, const kv_q8 *keys, const kv_q8 *values, float *partial, int dim,
    int heads, int kv_heads, int tokens, const int *control) {
    attention_split_group_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tokens,
                                      control[1]);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void attention_split_group_shared_q4(
    const float *q, const kv_q4 *keys, const kv_q4 *values, float *partial, int dim,
    int heads, int kv_heads, int tokens, int prefix_len) {
    attention_split_group_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tokens,
                                      prefix_len);
}

extern "C" __global__ void attention_split_group_shared_graph_q4(
    const float *q, const kv_q4 *keys, const kv_q4 *values, float *partial, int dim,
    int heads, int kv_heads, int tokens, const int *control) {
    attention_split_group_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tokens,
                                      control[1]);
}
#endif

// Causal prefill attention (flash style) for dim == 128 and GQA groups <= 8:
// grid = (kv_heads, ceil(tokens / PREFILL_TOKENS)), block = 32 * PREFILL_TOKENS.
// Warp w owns token blockIdx.y * PREFILL_TOKENS + w and all `group` query heads of
// the block's KV head, so every K/V tile staged in shared memory serves
// PREFILL_TOKENS * group query rows. Scores: lane j scores key j of a 32-key tile
// for all rows; online softmax per row; values: lane l owns dims 4l..4l+3. Token t
// sees count + t keys, matching attention_fused.
#define PREFILL_TOKENS 4
#define PREFILL_KEYS 32
#define PREFILL_STRIDE 132

// Warps = PREFILL_TOKENS * Split: Split warps share a token, each owning
// ceil(group / Split) of its query rows (fewer rows per warp, more warps per SM).
template<int Split, typename KV>
__device__ __forceinline__ void attention_prefill_flash_impl(
    const float *q, const KV *keys, const KV *values, float *output, int dim, int heads,
    int kv_heads, int tokens, int count) {
    constexpr int ROWS = ATTENTION_GROUP_MAX / Split;
    __shared__ __align__(16) float tile[PREFILL_KEYS * PREFILL_STRIDE];
    __shared__ __align__(16) float query[PREFILL_TOKENS][ATTENTION_GROUP_MAX][ATTENTION_KV_DIM];
    __shared__ float probability[PREFILL_TOKENS][ATTENTION_GROUP_MAX][PREFILL_KEYS];
    int kv_head = blockIdx.x, group = heads / kv_heads;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int local = warp / Split, part = warp % Split;
    int per = (group + Split - 1) / Split, row0 = part * per;
    int first = blockIdx.y * PREFILL_TOKENS, token = first + local;
    bool active = token < tokens;
    int limit = active ? count + token : 0;
    int last = min(tokens - 1, first + PREFILL_TOKENS - 1);
    int span = count + last;
    int dim4 = dim / 4;
    for (int i = threadIdx.x; i < PREFILL_TOKENS * group * dim4; i += blockDim.x) {
        int t = i / (group * dim4), rest = i % (group * dim4);
        int r = rest / dim4, c = rest % dim4;
        float4 v = first + t < tokens
            ? *(const float4 *)(q + ((u64)(first + t) * heads + kv_head * group + r) * dim + 4 * c)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (sizeof(KV) == sizeof(kv_q4)) v = fwht32_float4(v);
        *(float4 *)&query[t][r][4 * c] = v;
    }
    float maximum[ROWS], total[ROWS];
    float4 acc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; r++) {
        maximum[r] = -__int_as_float(0x7f800000);
        total[r] = 0.0f;
        acc[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float scale = sqrtf((float)dim);
    for (int base = 0; base < span; base += PREFILL_KEYS) {
        int n = min(PREFILL_KEYS, span - base);
        __syncthreads();
        for (int i = threadIdx.x; i < PREFILL_KEYS * dim4; i += blockDim.x) {
            int key = i / dim4, c = i % dim4;
            float4 v = key < n ? kv_load4(keys, ((u64)(base + key) * kv_heads + kv_head) * dim
                                                    + 4 * c)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *(float4 *)&tile[key * PREFILL_STRIDE + 4 * c] = v;
        }
        __syncthreads();
        if (base < limit) {
            float score[ROWS];
            #pragma unroll
            for (int r = 0; r < ROWS; r++) score[r] = 0.0f;
            for (int d = 0; d < dim; d += 4) {
                float4 k = *(const float4 *)&tile[lane * PREFILL_STRIDE + d];
                #pragma unroll
                for (int r = 0; r < ROWS; r++) {
                    if (r < per && row0 + r < group) {
                        float4 x = *(const float4 *)&query[local][row0 + r][d];
                        score[r] += x.x * k.x + x.y * k.y + x.z * k.z + x.w * k.w;
                    }
                }
            }
            bool valid = base + lane < limit;
            #pragma unroll
            for (int r = 0; r < ROWS; r++) {
                if (r < per && row0 + r < group) {
                    float s = valid ? score[r] / scale : -__int_as_float(0x7f800000);
                    float step = s;
                    #pragma unroll
                    for (int offset = 16; offset > 0; offset /= 2)
                        step = fmaxf(step, __shfl_xor_sync(0xffffffff, step, offset));
                    float updated = fmaxf(maximum[r], step);
                    float rescale = expf(maximum[r] - updated);
                    float p = valid ? expf(s - updated) : 0.0f;
                    total[r] = total[r] * rescale + warp_sum(p);
                    maximum[r] = updated;
                    acc[r].x *= rescale;
                    acc[r].y *= rescale;
                    acc[r].z *= rescale;
                    acc[r].w *= rescale;
                    probability[local][row0 + r][lane] = p;
                }
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < PREFILL_KEYS * dim4; i += blockDim.x) {
            int key = i / dim4, c = i % dim4;
            float4 v = key < n ? kv_load4(values, ((u64)(base + key) * kv_heads + kv_head) * dim
                                                    + 4 * c)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *(float4 *)&tile[key * PREFILL_STRIDE + 4 * c] = v;
        }
        __syncthreads();
        if (base < limit && 4 * lane < dim) {
            int keys_here = min(n, limit - base);
            for (int j = 0; j < keys_here; j++) {
                float4 v = *(const float4 *)&tile[j * PREFILL_STRIDE + 4 * lane];
                #pragma unroll
                for (int r = 0; r < ROWS; r++) {
                    if (r < per && row0 + r < group) {
                        float p = probability[local][row0 + r][j];
                        acc[r].x += p * v.x;
                        acc[r].y += p * v.y;
                        acc[r].z += p * v.z;
                        acc[r].w += p * v.w;
                    }
                }
            }
        }
    }
    if (!active) return;
    #pragma unroll
    for (int r = 0; r < ROWS; r++) {
        if (r < per && row0 + r < group) {
            float4 v = (4 * lane < dim)
                ? make_float4(acc[r].x / total[r], acc[r].y / total[r], acc[r].z / total[r],
                              acc[r].w / total[r])
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (sizeof(KV) == sizeof(kv_q4)) v = fwht32_float4(v);
            if (4 * lane < dim) {
                *(float4 *)(output + ((u64)token * heads + kv_head * group + row0 + r) * dim
                            + 4 * lane) = v;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128 * PREFILL_TOKENS)
attention_prefill_flash4(const float *q, const float *keys, const float *values, float *output,
                         int heads, int kv_heads, int tokens, int count) {
    attention_prefill_flash_impl<4>(q, keys, values, output, ATTENTION_KV_DIM, heads, kv_heads,
                                    tokens, count);
}

extern "C" __global__ void __launch_bounds__(128 * PREFILL_TOKENS)
attention_prefill_flash4_dim(const float *q, const float *keys, const float *values, float *output,
                             int dim, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_flash_impl<4>(q, keys, values, output, dim, heads, kv_heads, tokens, count);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void __launch_bounds__(128 * PREFILL_TOKENS)
attention_prefill_flash4_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                             float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_flash_impl<4>(q, keys, values, output, ATTENTION_KV_DIM, heads, kv_heads,
                                    tokens, count);
}

extern "C" __global__ void __launch_bounds__(128 * PREFILL_TOKENS)
attention_prefill_flash4_dim_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                 float *output, int dim, int heads, int kv_heads, int tokens,
                                 int count) {
    attention_prefill_flash_impl<4>(q, keys, values, output, dim, heads, kv_heads, tokens, count);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void __launch_bounds__(128 * PREFILL_TOKENS)
attention_prefill_flash4_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                            float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_flash_impl<4>(q, keys, values, output, ATTENTION_KV_DIM, heads, kv_heads,
                                    tokens, count);
}

extern "C" __global__ void __launch_bounds__(128 * PREFILL_TOKENS)
attention_prefill_flash4_dim_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                                float *output, int dim, int heads, int kv_heads, int tokens,
                                int count) {
    attention_prefill_flash_impl<4>(q, keys, values, output, dim, heads, kv_heads, tokens, count);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void __launch_bounds__(128 * PREFILL_TOKENS)
attention_prefill_flash4_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                            float *output, int heads, int kv_heads, int tokens, int count) {
    attention_prefill_flash_impl<4>(q, keys, values, output, ATTENTION_KV_DIM, heads, kv_heads,
                                    tokens, count);
}

extern "C" __global__ void __launch_bounds__(128 * PREFILL_TOKENS)
attention_prefill_flash4_dim_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                                float *output, int dim, int heads, int kv_heads, int tokens,
                                int count) {
    attention_prefill_flash_impl<4>(q, keys, values, output, dim, heads, kv_heads, tokens, count);
}
#endif

// Combine for the chunked split passes, parallel over chunks: grid=(heads),
// block=256, dim % 4 == 0 and dim <= 128. Warp w accumulates chunks w, w + 8, ...
// with float4 loads; partials are reduced in shared memory.
__device__ __forceinline__ void attention_combine_wide_impl(const float *partial,
                                                           float *output, int dim,
                                                           int chunks, int count,
                                                           int granule,
                                                           int chunk_override = 0) {
    __shared__ float weights[1024];
    __shared__ float reduce[8][ATTENTION_KV_DIM];
    __shared__ float denominator;
    int chunk = (chunk_override > 0) ? chunk_override : attention_chunk(count, chunks, granule);
    int active = (count + chunk - 1) / chunk;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const float *base = partial + (u64)blockIdx.x * chunks * (dim + 2);
    if (warp == 0) {
        float maximum = -__int_as_float(0x7f800000);
        for (int j = lane; j < active; j += 32)
            maximum = fmaxf(maximum, base[(u64)j * (dim + 2) + dim]);
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
        float total = 0.0f;
        for (int j = lane; j < active; j += 32) {
            const float *stats = base + (u64)j * (dim + 2) + dim;
            float weight = expf(stats[0] - maximum);
            weights[j] = weight;
            total += weight * stats[1];
        }
        total = warp_sum(total);
        if (lane == 0) denominator = total;
    }
    __syncthreads();
    if (4 * lane < dim) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int j = warp; j < active; j += 8) {
            const float *split = base + (u64)j * (dim + 2) + 4 * lane;
            float weight = weights[j];
            // dim + 2 is even, so split rows are 8-byte aligned: two float2 loads.
            float2 a = *(const float2 *)split, b = *(const float2 *)(split + 2);
            acc.x += weight * a.x;
            acc.y += weight * a.y;
            acc.z += weight * b.x;
            acc.w += weight * b.y;
        }
        reduce[warp][4 * lane] = acc.x;
        reduce[warp][4 * lane + 1] = acc.y;
        reduce[warp][4 * lane + 2] = acc.z;
        reduce[warp][4 * lane + 3] = acc.w;
    }
    __syncthreads();
    if (threadIdx.x < dim) {
        float value = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) value += reduce[w][threadIdx.x];
        output[(u64)blockIdx.x * dim + threadIdx.x] = value / denominator;
    }
}

extern "C" __global__ void attention_combine_wide(const float *partial, float *output,
                                                 int dim, int chunks, int count) {
    attention_combine_wide_impl(partial, output, dim, chunks, count, ATTENTION_SPLIT);
}

extern "C" __global__ void attention_combine_wide_decode(const float *partial,
                                                        float *output, int dim, int chunks,
                                                        const int *control) {
    attention_combine_wide_impl(partial, output, dim, chunks, control[1] + 1, ATTENTION_SPLIT);
}

// Combine for attention_split_group (chunks of ATTENTION_GROUP_GRANULE keys).
extern "C" __global__ void attention_combine_group(const float *partial, float *output,
                                                  int dim, int chunks, int count) {
    attention_combine_wide_impl(partial, output, dim, chunks, count, ATTENTION_GROUP_GRANULE);
}

extern "C" __global__ void attention_combine_group_decode(const float *partial,
                                                         float *output, int dim, int chunks,
                                                         const int *control) {
    attention_combine_wide_impl(partial, output, dim, chunks, control[1] + 1,
                                ATTENTION_GROUP_GRANULE);
}

extern "C" __global__ void attention_combine_group_batch(const float *partial,
                                                         float *output, int dim, int heads,
                                                         int chunks, int prefix_len,
                                                         const unsigned long long *tree_mask) {
    int tok = blockIdx.z;
    int count = (tree_mask != nullptr) ? (prefix_len + __popcll(tree_mask[tok]))
                                       : (prefix_len + tok + 1);
    const float *p_tok = partial + (u64)tok * heads * chunks * (dim + 2);
    float *out_tok = output + (u64)tok * heads * dim;
    attention_combine_wide_impl(p_tok, out_tok, dim, chunks, count, ATTENTION_GROUP_GRANULE);
}

extern "C" __global__ void attention_combine_group_batch_graph(
    const float *partial, float *output, int dim, int heads, int chunks, const int *control,
    const unsigned long long *tree_mask) {
    int prefix_len = control[1];
    int tok = blockIdx.z;
    int count = (tree_mask != nullptr) ? (prefix_len + __popcll(tree_mask[tok]))
                                       : (prefix_len + tok + 1);
    const float *p_tok = partial + (u64)tok * heads * chunks * (dim + 2);
    float *out_tok = output + (u64)tok * heads * dim;
    attention_combine_wide_impl(p_tok, out_tok, dim, chunks, count, ATTENTION_GROUP_GRANULE);
}

extern "C" __global__ void attention_combine_group_shared(
    const float *partial, float *output, int dim, int heads, int chunks, int tokens,
    int prefix_len) {
    int tok = blockIdx.z;
    int count = prefix_len + tok + 1;
    int chunk = attention_chunk(prefix_len + tokens, chunks, ATTENTION_GROUP_GRANULE);
    const float *p_tok = partial + (u64)tok * heads * chunks * (dim + 2);
    float *out_tok = output + (u64)tok * heads * dim;
    attention_combine_wide_impl(p_tok, out_tok, dim, chunks, count, ATTENTION_GROUP_GRANULE, chunk);
}

extern "C" __global__ void attention_combine_group_shared_graph(
    const float *partial, float *output, int dim, int heads, int chunks, int tokens,
    const int *control) {
    int prefix_len = control[1];
    int tok = blockIdx.z;
    int count = prefix_len + tok + 1;
    int chunk = attention_chunk(prefix_len + tokens, chunks, ATTENTION_GROUP_GRANULE);
    const float *p_tok = partial + (u64)tok * heads * chunks * (dim + 2);
    float *out_tok = output + (u64)tok * heads * dim;
    attention_combine_wide_impl(p_tok, out_tok, dim, chunks, count, ATTENTION_GROUP_GRANULE, chunk);
}

// Keys per pipeline stage of attention_decode_mma / attention_tree_prefix; split
// chunks are multiples of ATTENTION_ROW_BATCH (32).
#define ATTENTION_ROW_BATCH 32
#define QUEST_PAGE_SIZE 64

__device__ __forceinline__ int attention_row_chunk(int count, int chunks) {
    int per = (count + chunks - 1) / chunks;
    return max(ATTENTION_ROW_BATCH,
               (per + ATTENTION_ROW_BATCH - 1) / ATTENTION_ROW_BATCH * ATTENTION_ROW_BATCH);
}

// Effective virtual KV count when Quest 64-token page-sparse selection is active:
// - When count <= budget_tokens, all ceil(count / 64) pages are selected -> eff_count == count.
// - When count > budget_tokens, (budget_pages - 1) full 64-token pages + the active tail page
//   (which has ((count - 1) & 63) + 1 valid tokens) are selected.
__device__ __forceinline__ int quest_effective_count(int count, int budget_tokens) {
    if (count <= budget_tokens) return count;
    int budget_pages = budget_tokens >> 6;
    int tail = ((count - 1) & 63) + 1;
    return ((budget_pages - 1) << 6) + tail;
}

// Outward-directed IEEE-754 f16 rounding for mathematically sound hyper-rectangle bounds
// [k_min_f16 <= k_min_f32 <= K_{t,i} <= k_max_f32 <= k_max_f16]. Exact no-op on f16 KV.
__device__ __forceinline__ unsigned short quest_f32_to_f16_down(float v) {
    unsigned short h = kv_f32_to_f16(v);
    if (kv_f16_to_f32(h) > v) {
        if (h == 0x0000u || h == 0x8000u) {
            h = 0x8001u;
        } else if ((h & 0x8000u) == 0u) {
            h -= 1u;
        } else {
            h += 1u;
        }
    }
    return h;
}

__device__ __forceinline__ unsigned short quest_f32_to_f16_up(float v) {
    unsigned short h = kv_f32_to_f16(v);
    if (kv_f16_to_f32(h) < v) {
        if (h == 0x0000u || h == 0x8000u) {
            h = 0x0001u;
        } else if ((h & 0x8000u) == 0u) {
            h += 1u;
        } else {
            h -= 1u;
        }
    }
    return h;
}

// Builds coordinate-wise [k_min, k_max] in f16 for one completed 64-token page `page`
// and KV head `kv_head`: k_bounds layout is [page][kv_head][2][dim] (`2 * dim` u16s).
// Block = 128 (4 warps x 16 keys) or 256 (8 warps x 8 keys), dim % 4 == 0 && dim <= 128.
template<int WARPS = 4, typename KV>
__device__ __forceinline__ void quest_build_page_one_impl(
    const KV *keys, unsigned short *k_bounds, int dim, int kv_heads, int page, int kv_head) {
    constexpr int KEYS_PER_WARP = 64 / WARPS;
    __shared__ __align__(16) float s_min[WARPS][128];
    __shared__ __align__(16) float s_max[WARPS][128];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int dim4 = dim >> 2;
    if (warp < WARPS && lane < dim4) {
        const float pos_inf = __int_as_float(0x7f800000);
        const float neg_inf = -pos_inf;
        float4 vmin = make_float4(pos_inf, pos_inf, pos_inf, pos_inf);
        float4 vmax = make_float4(neg_inf, neg_inf, neg_inf, neg_inf);
        int base_tok = (page << 6) + warp * KEYS_PER_WARP;
        #pragma unroll
        for (int r = 0; r < KEYS_PER_WARP; r++) {
            float4 kv = kv_load4(keys, ((u64)(base_tok + r) * kv_heads + kv_head) * dim + 4 * lane);
            vmin.x = fminf(vmin.x, kv.x);
            vmin.y = fminf(vmin.y, kv.y);
            vmin.z = fminf(vmin.z, kv.z);
            vmin.w = fminf(vmin.w, kv.w);
            vmax.x = fmaxf(vmax.x, kv.x);
            vmax.y = fmaxf(vmax.y, kv.y);
            vmax.z = fmaxf(vmax.z, kv.z);
            vmax.w = fmaxf(vmax.w, kv.w);
        }
        *(float4 *)&s_min[warp][4 * lane] = vmin;
        *(float4 *)&s_max[warp][4 * lane] = vmax;
    }
    __syncthreads();
    if (tid < dim) {
        float mn = s_min[0][tid], mx = s_max[0][tid];
        #pragma unroll
        for (int w = 1; w < WARPS; w++) {
            mn = fminf(mn, s_min[w][tid]);
            mx = fmaxf(mx, s_max[w][tid]);
        }
        u64 out_off = ((u64)page * kv_heads + kv_head) * (2 * dim);
        k_bounds[out_off + tid] = quest_f32_to_f16_down(mn);
        k_bounds[out_off + dim + tid] = quest_f32_to_f16_up(mx);
    }
}

extern "C" __global__ void __launch_bounds__(128)
quest_build_page_bounds(const float *keys, unsigned short *k_bounds, int dim, int kv_heads,
                        int start_page, int num_pages) {
    if ((int)blockIdx.y < num_pages)
        quest_build_page_one_impl(keys, k_bounds, dim, kv_heads, start_page + (int)blockIdx.y,
                                  (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(128)
quest_update_page_on_boundary(const float *keys, unsigned short *k_bounds, int dim, int kv_heads,
                              const int *control) {
    int pos = control[1];
    if (((pos + 1) & 63) != 0) return;
    quest_build_page_one_impl(keys, k_bounds, dim, kv_heads, pos >> 6, (int)blockIdx.x);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void __launch_bounds__(128)
quest_build_page_bounds_f16(const kv_f16 *keys, unsigned short *k_bounds, int dim, int kv_heads,
                            int start_page, int num_pages) {
    if ((int)blockIdx.y < num_pages)
        quest_build_page_one_impl(keys, k_bounds, dim, kv_heads, start_page + (int)blockIdx.y,
                                  (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(128)
quest_update_page_on_boundary_f16(const kv_f16 *keys, unsigned short *k_bounds, int dim,
                                  int kv_heads, const int *control) {
    int pos = control[1];
    if (((pos + 1) & 63) != 0) return;
    quest_build_page_one_impl(keys, k_bounds, dim, kv_heads, pos >> 6, (int)blockIdx.x);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void __launch_bounds__(128)
quest_build_page_bounds_q8(const kv_q8 *keys, unsigned short *k_bounds, int dim, int kv_heads,
                           int start_page, int num_pages) {
    if ((int)blockIdx.y < num_pages)
        quest_build_page_one_impl(keys, k_bounds, dim, kv_heads, start_page + (int)blockIdx.y,
                                  (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(128)
quest_update_page_on_boundary_q8(const kv_q8 *keys, unsigned short *k_bounds, int dim,
                                 int kv_heads, const int *control) {
    int pos = control[1];
    if (((pos + 1) & 63) != 0) return;
    quest_build_page_one_impl(keys, k_bounds, dim, kv_heads, pos >> 6, (int)blockIdx.x);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void __launch_bounds__(128)
quest_build_page_bounds_q4(const kv_q4 *keys, unsigned short *k_bounds, int dim, int kv_heads,
                           int start_page, int num_pages) {
    if ((int)blockIdx.y < num_pages)
        quest_build_page_one_impl(keys, k_bounds, dim, kv_heads, start_page + (int)blockIdx.y,
                                  (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(128)
quest_update_page_on_boundary_q4(const kv_q4 *keys, unsigned short *k_bounds, int dim,
                                 int kv_heads, const int *control) {
    int pos = control[1];
    if (((pos + 1) & 63) != 0) return;
    quest_build_page_one_impl(keys, k_bounds, dim, kv_heads, pos >> 6, (int)blockIdx.x);
}
#endif

// GQA-Unified Hyper-Rectangle Support-Function Page Selector (CUDA-Graph compatible, 0 dynamic SMEM).
// Grid = (kv_heads, 1, 1), Block = 256.
// - When total_pages <= budget_pages (count <= budget_tokens): selects [0 .. total_pages) for 100%
//   bitwise equivalence with dense attention.
// - When total_pages > budget_pages: pins sink page 0 + last `local_pages` (min(8, max(2, budget_pages/4)),
//   always covering any partial tail page) and selects Top-K_mid middle completed pages by
//   max_{g in 0..group} sum_i max(q * k_min, q * k_max) (or bilinear box bound for tree_len > 1),
//   sorted in ascending physical page order so `selected_pages[budget_pages - 1] == total_pages - 1`.
template<bool RotateQ = false>
__device__ __forceinline__ void quest_select_pages_impl(
    const float *q, const unsigned short *k_bounds, int *selected_pages, int dim, int heads,
    int kv_heads, int tree_len, int count, int budget_tokens) {
    if (count <= 0) return;
    int kv_head = blockIdx.x, group = heads / kv_heads, tid = threadIdx.x;
    int total_pages = (count + 63) >> 6;
    int budget_pages = budget_tokens >> 6;
    int *out_pages = selected_pages + (u64)kv_head * budget_pages;

    if (total_pages <= budget_pages) {
        for (int p = tid; p < total_pages; p += 256)
            out_pages[p] = p;
        return;
    }

    __shared__ __align__(16) float q_min_s[8][128];
    __shared__ __align__(16) float q_max_s[8][128];
    __shared__ __align__(16) float s_val[1024];
    __shared__ unsigned int sel_mask[32];

    if (tid < 32) sel_mask[tid] = 0u;
    int q_elems = group * dim;
    for (int i = tid; i < q_elems; i += 256) {
        int g = i / dim, d = i % dim;
        int head = kv_head * group + g;
        if (tree_len <= 1) {
            float v = q[(u64)head * dim + d];
            if constexpr (RotateQ) v = fwht32_unit(v);
            q_min_s[g][d] = v;
            q_max_s[g][d] = v;
        } else {
            float v0 = q[(u64)head * dim + d];
            if constexpr (RotateQ) v0 = fwht32_unit(v0);
            float vlo = v0, vhi = v0;
            for (int tok = 1; tok < tree_len; tok++) {
                float v = q[((u64)tok * heads + head) * dim + d];
                if constexpr (RotateQ) v = fwht32_unit(v);
                vlo = fminf(vlo, v);
                vhi = fmaxf(vhi, v);
            }
            q_min_s[g][d] = vlo;
            q_max_s[g][d] = vhi;
        }
    }
    __syncthreads();

    int local_pages = min(8, max(2, budget_pages >> 2));
    int mid_end = min(total_pages - local_pages, 1024);
    int mid_count = mid_end - 1;
    int k_mid = budget_pages - 1 - local_pages;
    const float neg_inf = -__int_as_float(0x7f800000);

    // 16 half-warp workers (16 lanes each). Specialize dim == 128 & tree_len <= 1 with
    // register-resident queries and single-instruction uint4 (8 x f16) loads with #pragma unroll
    // so acc[8] never spills to local memory.
    int warp = tid >> 5, half_in_warp = (tid >> 4) & 1, sub_lane = tid & 15;
    unsigned int half_mask = half_in_warp ? 0xffff0000u : 0x0000ffffu;
    if (dim == 128 && tree_len <= 1) {
        int d8 = 8 * sub_lane;
        float4 q_lo[8], q_hi[8];
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            if (g < group) {
                q_lo[g] = *(const float4 *)&q_min_s[g][d8];
                q_hi[g] = *(const float4 *)&q_min_s[g][d8 + 4];
            } else {
                q_lo[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                q_hi[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        for (int b_base = 1 + (warp << 1); b_base < mid_end; b_base += 16) {
            int b = b_base + half_in_warp;
            if (b < mid_end) {
                const unsigned short *b_ptr = k_bounds + ((u64)b * kv_heads + kv_head) * 256;
                uint4 mn4 = __ldg((const uint4 *)(b_ptr + d8));
                uint4 mx4 = __ldg((const uint4 *)(b_ptr + 128 + d8));
                float2 mn01 = kv_unpack2(mn4.x), mn23 = kv_unpack2(mn4.y);
                float2 mn45 = kv_unpack2(mn4.z), mn67 = kv_unpack2(mn4.w);
                float2 mx01 = kv_unpack2(mx4.x), mx23 = kv_unpack2(mx4.y);
                float2 mx45 = kv_unpack2(mx4.z), mx67 = kv_unpack2(mx4.w);
                float best = neg_inf;
                #pragma unroll
                for (int g = 0; g < 8; g++) {
                    if (g < group) {
                        float s = fmaxf(q_lo[g].x * mn01.x, q_lo[g].x * mx01.x)
                                + fmaxf(q_lo[g].y * mn01.y, q_lo[g].y * mx01.y)
                                + fmaxf(q_lo[g].z * mn23.x, q_lo[g].z * mx23.x)
                                + fmaxf(q_lo[g].w * mn23.y, q_lo[g].w * mx23.y)
                                + fmaxf(q_hi[g].x * mn45.x, q_hi[g].x * mx45.x)
                                + fmaxf(q_hi[g].y * mn45.y, q_hi[g].y * mx45.y)
                                + fmaxf(q_hi[g].z * mn67.x, q_hi[g].z * mx67.x)
                                + fmaxf(q_hi[g].w * mn67.y, q_hi[g].w * mx67.y);
                        #pragma unroll
                        for (int offset = 8; offset > 0; offset >>= 1)
                            s += __shfl_xor_sync(half_mask, s, offset);
                        best = fmaxf(best, s);
                    }
                }
                if (sub_lane == 0)
                    s_val[b - 1] = isfinite(best) ? best : neg_inf;
            }
        }
    } else {
        for (int b_base = 1 + (warp << 1); b_base < mid_end; b_base += 16) {
            int b = b_base + half_in_warp;
            if (b < mid_end) {
                const unsigned short *b_ptr = k_bounds + ((u64)b * kv_heads + kv_head) * (2 * dim);
                const unsigned short *b_min = b_ptr;
                const unsigned short *b_max = b_ptr + dim;
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int d = 4 * sub_lane; d < dim; d += 64) {
                    uint2 mn_bits = __ldg((const uint2 *)(b_min + d));
                    uint2 mx_bits = __ldg((const uint2 *)(b_max + d));
                    float2 mn01 = kv_unpack2(mn_bits.x), mn23 = kv_unpack2(mn_bits.y);
                    float2 mx01 = kv_unpack2(mx_bits.x), mx23 = kv_unpack2(mx_bits.y);
                    #pragma unroll
                    for (int g = 0; g < 8; g++) {
                        if (g < group) {
                            float4 qlo = *(const float4 *)&q_min_s[g][d];
                            float4 qhi = *(const float4 *)&q_max_s[g][d];
                            acc[g] += fmaxf(fmaxf(qlo.x * mn01.x, qlo.x * mx01.x),
                                            fmaxf(qhi.x * mn01.x, qhi.x * mx01.x))
                                    + fmaxf(fmaxf(qlo.y * mn01.y, qlo.y * mx01.y),
                                            fmaxf(qhi.y * mn01.y, qhi.y * mx01.y))
                                    + fmaxf(fmaxf(qlo.z * mn23.x, qlo.z * mx23.x),
                                            fmaxf(qhi.z * mn23.x, qhi.z * mx23.x))
                                    + fmaxf(fmaxf(qlo.w * mn23.y, qlo.w * mx23.y),
                                            fmaxf(qhi.w * mn23.y, qhi.w * mx23.y));
                        }
                    }
                }
                float best = neg_inf;
                #pragma unroll
                for (int g = 0; g < 8; g++) {
                    if (g < group) {
                        float s = acc[g];
                        #pragma unroll
                        for (int offset = 8; offset > 0; offset >>= 1)
                            s += __shfl_xor_sync(half_mask, s, offset);
                        best = fmaxf(best, s);
                    }
                }
                if (sub_lane == 0)
                    s_val[b - 1] = isfinite(best) ? best : neg_inf;
            }
        }
    }
    __syncthreads();

    // Exact early-exit parallel rank selection + 1024-bit bitmask ascending compaction (2 barriers!).
    for (int i = tid; i < mid_count; i += 256) {
        float my_val = s_val[i];
        int rank = 0;
        int j = 0;
        for (; j + 3 < mid_count; j += 4) {
            float4 v4 = *(const float4 *)&s_val[j];
            rank += (int)((v4.x > my_val) || (v4.x == my_val && (j + 0) > i));
            rank += (int)((v4.y > my_val) || (v4.y == my_val && (j + 1) > i));
            rank += (int)((v4.z > my_val) || (v4.z == my_val && (j + 2) > i));
            rank += (int)((v4.w > my_val) || (v4.w == my_val && (j + 3) > i));
            if (rank >= k_mid) break;
        }
        if (rank < k_mid) {
            for (; j < mid_count; j++) {
                float vj = s_val[j];
                if ((vj > my_val) || (vj == my_val && j > i)) {
                    rank++;
                    if (rank >= k_mid) break;
                }
            }
        }
        if (rank < k_mid)
            atomicOr(&sel_mask[i >> 5], 1u << (i & 31));
    }
    __syncthreads();

    if (tid == 0) out_pages[0] = 0;
    if (tid < 32) {
        unsigned int word = sel_mask[tid];
        int cnt = __popc(word);
        int prefix = cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, prefix, off);
            if (tid >= off) prefix += n;
        }
        int out_pos = 1 + (prefix - cnt);
        while (word != 0u) {
            int bit = __ffs(word) - 1;
            out_pages[out_pos++] = 1 + (tid << 5) + bit;
            word &= word - 1u;
        }
    }
    int local_start = total_pages - local_pages;
    for (int l = tid; l < local_pages; l += 256)
        out_pages[1 + k_mid + l] = local_start + l;
}

extern "C" __global__ void __launch_bounds__(256)
quest_select_pages(const float *q, const unsigned short *k_bounds, int *selected_pages, int dim,
                   int heads, int kv_heads, int tree_len, int count, int budget_tokens) {
    quest_select_pages_impl(q, k_bounds, selected_pages, dim, heads, kv_heads, tree_len, count,
                            budget_tokens);
}

extern "C" __global__ void __launch_bounds__(256)
quest_select_pages_decode(const float *q, const unsigned short *k_bounds, int *selected_pages,
                          int dim, int heads, int kv_heads, const int *control,
                          int budget_tokens) {
    quest_select_pages_impl(q, k_bounds, selected_pages, dim, heads, kv_heads, 1, control[1] + 1,
                            budget_tokens);
}

// Fused boundary-update + GQA page selection for CUDA-Graphed single-token decode:
// eliminates 32 separate boundary-check kernel launches per decode token!
extern "C" __global__ void __launch_bounds__(256)
quest_update_and_select_pages_decode(const float *q, const float *keys, unsigned short *k_bounds,
                                     int *selected_pages, int dim, int heads, int kv_heads,
                                     const int *control, int budget_tokens) {
    int pos = control[1];
    if (((pos + 1) & 63) == 0) {
        quest_build_page_one_impl<8>(keys, k_bounds, dim, kv_heads, pos >> 6, (int)blockIdx.x);
        __syncthreads();
    }
    quest_select_pages_impl(q, k_bounds, selected_pages, dim, heads, kv_heads, 1, pos + 1,
                            budget_tokens);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void __launch_bounds__(256)
quest_update_and_select_pages_decode_f16(const float *q, const kv_f16 *keys,
                                         unsigned short *k_bounds, int *selected_pages, int dim,
                                         int heads, int kv_heads, const int *control,
                                         int budget_tokens) {
    int pos = control[1];
    if (((pos + 1) & 63) == 0) {
        quest_build_page_one_impl<8>(keys, k_bounds, dim, kv_heads, pos >> 6, (int)blockIdx.x);
        __syncthreads();
    }
    quest_select_pages_impl(q, k_bounds, selected_pages, dim, heads, kv_heads, 1, pos + 1,
                            budget_tokens);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void __launch_bounds__(256)
quest_update_and_select_pages_decode_q8(const float *q, const kv_q8 *keys,
                                        unsigned short *k_bounds, int *selected_pages, int dim,
                                        int heads, int kv_heads, const int *control,
                                        int budget_tokens) {
    int pos = control[1];
    if (((pos + 1) & 63) == 0) {
        quest_build_page_one_impl<8>(keys, k_bounds, dim, kv_heads, pos >> 6, (int)blockIdx.x);
        __syncthreads();
    }
    quest_select_pages_impl(q, k_bounds, selected_pages, dim, heads, kv_heads, 1, pos + 1,
                            budget_tokens);
}
#endif

extern "C" __global__ void __launch_bounds__(256)
quest_select_pages_tree_graph(const float *q, const unsigned short *k_bounds, int *selected_pages,
                              int dim, int heads, int kv_heads, int tree_len, const int *control,
                              int budget_tokens) {
    quest_select_pages_impl(q, k_bounds, selected_pages, dim, heads, kv_heads, tree_len,
                            control[1], budget_tokens);
}

#ifdef CUDA_KV_Q4
extern "C" __global__ void __launch_bounds__(256)
quest_select_pages_q4(const float *q, const unsigned short *k_bounds, int *selected_pages, int dim,
                      int heads, int kv_heads, int tree_len, int count, int budget_tokens) {
    quest_select_pages_impl<true>(q, k_bounds, selected_pages, dim, heads, kv_heads, tree_len,
                                  count, budget_tokens);
}

extern "C" __global__ void __launch_bounds__(256)
quest_select_pages_decode_q4(const float *q, const unsigned short *k_bounds, int *selected_pages,
                             int dim, int heads, int kv_heads, const int *control,
                             int budget_tokens) {
    quest_select_pages_impl<true>(q, k_bounds, selected_pages, dim, heads, kv_heads, 1,
                                  control[1] + 1, budget_tokens);
}

extern "C" __global__ void __launch_bounds__(256)
quest_update_and_select_pages_decode_q4(const float *q, const kv_q4 *keys,
                                        unsigned short *k_bounds, int *selected_pages, int dim,
                                        int heads, int kv_heads, const int *control,
                                        int budget_tokens) {
    int pos = control[1];
    if (((pos + 1) & 63) == 0) {
        quest_build_page_one_impl<8>(keys, k_bounds, dim, kv_heads, pos >> 6, (int)blockIdx.x);
        __syncthreads();
    }
    quest_select_pages_impl<true>(q, k_bounds, selected_pages, dim, heads, kv_heads, 1, pos + 1,
                                  budget_tokens);
}

extern "C" __global__ void __launch_bounds__(256)
quest_select_pages_tree_graph_q4(const float *q, const unsigned short *k_bounds,
                                 int *selected_pages, int dim, int heads, int kv_heads,
                                 int tree_len, const int *control, int budget_tokens) {
    quest_select_pages_impl<true>(q, k_bounds, selected_pages, dim, heads, kv_heads, tree_len,
                                  control[1], budget_tokens);
}
#endif

// Multi-CTA Page Scorer (`grid = (kv_heads, splits=16, 1), block = 256` => 128 CTAs across all SMs!):
// Eliminates single-SM GDDR7 latency bottleneck when `k_bounds` exceeds L2 cache at 32k-64k context.
template<bool RotateQ = false>
__device__ __forceinline__ void quest_score_pages_impl(
    const float *q, const unsigned short *k_bounds, float *page_scores, int dim, int heads,
    int kv_heads, int tree_len, int count, int budget_tokens) {
    if (count <= 0) return;
    int total_pages = (count + 63) >> 6;
    int budget_pages = budget_tokens >> 6;
    if (total_pages <= budget_pages) return;

    int local_pages = min(8, max(2, budget_pages >> 2));
    int mid_end = min(total_pages - local_pages, 1024);
    int mid_count = mid_end - 1;
    int split_idx = (int)blockIdx.y, num_splits = (int)gridDim.y;
    int per_split = (mid_count + num_splits - 1) / num_splits;
    int b_start = 1 + split_idx * per_split;
    int b_stop = min(mid_end, b_start + per_split);
    if (b_start >= b_stop) return;

    int kv_head = (int)blockIdx.x, group = heads / kv_heads, tid = (int)threadIdx.x;
    __shared__ __align__(16) float q_min_s[8][128];
    __shared__ __align__(16) float q_max_s[8][128];

    int q_elems = group * dim;
    for (int i = tid; i < q_elems; i += 256) {
        int g = i / dim, d = i % dim;
        int head = kv_head * group + g;
        if (tree_len <= 1) {
            float v = q[(u64)head * dim + d];
            if constexpr (RotateQ) v = fwht32_unit(v);
            q_min_s[g][d] = v;
            q_max_s[g][d] = v;
        } else {
            float v0 = q[(u64)head * dim + d];
            if constexpr (RotateQ) v0 = fwht32_unit(v0);
            float vlo = v0, vhi = v0;
            for (int tok = 1; tok < tree_len; tok++) {
                float v = q[((u64)tok * heads + head) * dim + d];
                if constexpr (RotateQ) v = fwht32_unit(v);
                vlo = fminf(vlo, v);
                vhi = fmaxf(vhi, v);
            }
            q_min_s[g][d] = vlo;
            q_max_s[g][d] = vhi;
        }
    }
    __syncthreads();

    const float neg_inf = -__int_as_float(0x7f800000);
    float *head_scores = page_scores + (u64)kv_head * 1024;
    int warp = tid >> 5, half_in_warp = (tid >> 4) & 1, sub_lane = tid & 15;
    unsigned int half_mask = half_in_warp ? 0xffff0000u : 0x0000ffffu;

    if (dim == 128 && tree_len <= 1) {
        int d8 = 8 * sub_lane;
        float4 q_lo[8], q_hi[8];
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            if (g < group) {
                q_lo[g] = *(const float4 *)&q_min_s[g][d8];
                q_hi[g] = *(const float4 *)&q_min_s[g][d8 + 4];
            } else {
                q_lo[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                q_hi[g] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        for (int b_base = b_start + (warp << 1); b_base < b_stop; b_base += 16) {
            int b = b_base + half_in_warp;
            if (b < b_stop) {
                const unsigned short *b_ptr = k_bounds + ((u64)b * kv_heads + kv_head) * 256;
                uint4 mn4 = __ldg((const uint4 *)(b_ptr + d8));
                uint4 mx4 = __ldg((const uint4 *)(b_ptr + 128 + d8));
                float2 mn01 = kv_unpack2(mn4.x), mn23 = kv_unpack2(mn4.y);
                float2 mn45 = kv_unpack2(mn4.z), mn67 = kv_unpack2(mn4.w);
                float2 mx01 = kv_unpack2(mx4.x), mx23 = kv_unpack2(mx4.y);
                float2 mx45 = kv_unpack2(mx4.z), mx67 = kv_unpack2(mx4.w);
                float best = neg_inf;
                #pragma unroll
                for (int g = 0; g < 8; g++) {
                    if (g < group) {
                        float s = fmaxf(q_lo[g].x * mn01.x, q_lo[g].x * mx01.x)
                                + fmaxf(q_lo[g].y * mn01.y, q_lo[g].y * mx01.y)
                                + fmaxf(q_lo[g].z * mn23.x, q_lo[g].z * mx23.x)
                                + fmaxf(q_lo[g].w * mn23.y, q_lo[g].w * mx23.y)
                                + fmaxf(q_hi[g].x * mn45.x, q_hi[g].x * mx45.x)
                                + fmaxf(q_hi[g].y * mn45.y, q_hi[g].y * mx45.y)
                                + fmaxf(q_hi[g].z * mn67.x, q_hi[g].z * mx67.x)
                                + fmaxf(q_hi[g].w * mn67.y, q_hi[g].w * mx67.y);
                        #pragma unroll
                        for (int offset = 8; offset > 0; offset >>= 1)
                            s += __shfl_xor_sync(half_mask, s, offset);
                        best = fmaxf(best, s);
                    }
                }
                if (sub_lane == 0)
                    head_scores[b - 1] = isfinite(best) ? best : neg_inf;
            }
        }
    } else {
        for (int b_base = b_start + (warp << 1); b_base < b_stop; b_base += 16) {
            int b = b_base + half_in_warp;
            if (b < b_stop) {
                const unsigned short *b_ptr = k_bounds + ((u64)b * kv_heads + kv_head) * (2 * dim);
                const unsigned short *b_min = b_ptr;
                const unsigned short *b_max = b_ptr + dim;
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int d = 4 * sub_lane; d < dim; d += 64) {
                    uint2 mn_bits = __ldg((const uint2 *)(b_min + d));
                    uint2 mx_bits = __ldg((const uint2 *)(b_max + d));
                    float2 mn01 = kv_unpack2(mn_bits.x), mn23 = kv_unpack2(mn_bits.y);
                    float2 mx01 = kv_unpack2(mx_bits.x), mx23 = kv_unpack2(mx_bits.y);
                    #pragma unroll
                    for (int g = 0; g < 8; g++) {
                        if (g < group) {
                            float4 qlo = *(const float4 *)&q_min_s[g][d];
                            float4 qhi = *(const float4 *)&q_max_s[g][d];
                            acc[g] += fmaxf(fmaxf(qlo.x * mn01.x, qlo.x * mx01.x),
                                            fmaxf(qhi.x * mn01.x, qhi.x * mx01.x))
                                    + fmaxf(fmaxf(qlo.y * mn01.y, qlo.y * mx01.y),
                                            fmaxf(qhi.y * mn01.y, qhi.y * mx01.y))
                                    + fmaxf(fmaxf(qlo.z * mn23.x, qlo.z * mx23.x),
                                            fmaxf(qhi.z * mn23.x, qhi.z * mx23.x))
                                    + fmaxf(fmaxf(qlo.w * mn23.y, qlo.w * mx23.y),
                                            fmaxf(qhi.w * mn23.y, qhi.w * mx23.y));
                        }
                    }
                }
                float best = neg_inf;
                #pragma unroll
                for (int g = 0; g < 8; g++) {
                    if (g < group) {
                        float s = acc[g];
                        #pragma unroll
                        for (int offset = 8; offset > 0; offset >>= 1)
                            s += __shfl_xor_sync(half_mask, s, offset);
                        best = fmaxf(best, s);
                    }
                }
                if (sub_lane == 0)
                    head_scores[b - 1] = isfinite(best) ? best : neg_inf;
            }
        }
    }
}

__device__ __forceinline__ void quest_topk_pages_impl(
    const float *page_scores, int *selected_pages, int kv_heads, int count, int budget_tokens) {
    if (count <= 0) return;
    int kv_head = (int)blockIdx.x, tid = (int)threadIdx.x;
    int total_pages = (count + 63) >> 6;
    int budget_pages = budget_tokens >> 6;
    int *out_pages = selected_pages + (u64)kv_head * budget_pages;

    if (total_pages <= budget_pages) {
        for (int p = tid; p < total_pages; p += 256)
            out_pages[p] = p;
        return;
    }

    int local_pages = min(8, max(2, budget_pages >> 2));
    int mid_end = min(total_pages - local_pages, 1024);
    int mid_count = mid_end - 1;
    int k_mid = budget_pages - 1 - local_pages;

    __shared__ __align__(16) float s_val[1024];
    __shared__ unsigned int sel_mask[32];
    if (tid < 32) sel_mask[tid] = 0u;
    const float *head_scores = page_scores + (u64)kv_head * 1024;
    for (int i = tid; i < mid_count; i += 256)
        s_val[i] = head_scores[i];
    __syncthreads();

    for (int i = tid; i < mid_count; i += 256) {
        float my_val = s_val[i];
        int rank = 0;
        int j = 0;
        for (; j + 3 < mid_count; j += 4) {
            float4 v4 = *(const float4 *)&s_val[j];
            rank += (int)((v4.x > my_val) || (v4.x == my_val && (j + 0) > i));
            rank += (int)((v4.y > my_val) || (v4.y == my_val && (j + 1) > i));
            rank += (int)((v4.z > my_val) || (v4.z == my_val && (j + 2) > i));
            rank += (int)((v4.w > my_val) || (v4.w == my_val && (j + 3) > i));
            if (rank >= k_mid) break;
        }
        if (rank < k_mid) {
            for (; j < mid_count; j++) {
                float vj = s_val[j];
                if ((vj > my_val) || (vj == my_val && j > i)) {
                    rank++;
                    if (rank >= k_mid) break;
                }
            }
        }
        if (rank < k_mid)
            atomicOr(&sel_mask[i >> 5], 1u << (i & 31));
    }
    __syncthreads();

    if (tid == 0) out_pages[0] = 0;
    if (tid < 32) {
        unsigned int word = sel_mask[tid];
        int cnt = __popc(word);
        int prefix = cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, prefix, off);
            if (tid >= off) prefix += n;
        }
        int out_pos = 1 + (prefix - cnt);
        while (word != 0u) {
            int bit = __ffs(word) - 1;
            out_pages[out_pos++] = 1 + (tid << 5) + bit;
            word &= word - 1u;
        }
    }
    int local_start = total_pages - local_pages;
    for (int l = tid; l < local_pages; l += 256)
        out_pages[1 + k_mid + l] = local_start + l;
}

extern "C" __global__ void __launch_bounds__(256)
quest_score_pages(const float *q, const unsigned short *k_bounds, float *page_scores, int dim,
                  int heads, int kv_heads, int tree_len, int count, int budget_tokens) {
    quest_score_pages_impl(q, k_bounds, page_scores, dim, heads, kv_heads, tree_len, count,
                           budget_tokens);
}

extern "C" __global__ void __launch_bounds__(256)
quest_score_pages_tree_graph(const float *q, const unsigned short *k_bounds, float *page_scores,
                             int dim, int heads, int kv_heads, int tree_len, const int *control,
                             int budget_tokens) {
    quest_score_pages_impl(q, k_bounds, page_scores, dim, heads, kv_heads, tree_len, control[1],
                           budget_tokens);
}

extern "C" __global__ void __launch_bounds__(256)
quest_score_and_update_decode(const float *q, const float *keys, unsigned short *k_bounds,
                              float *page_scores, int dim, int heads, int kv_heads,
                              const int *control, int budget_tokens) {
    int pos = control[1];
    if (blockIdx.y == 0 && ((pos + 1) & 63) == 0) {
        quest_build_page_one_impl<8>(keys, k_bounds, dim, kv_heads, pos >> 6, (int)blockIdx.x);
        __syncthreads();
    }
    quest_score_pages_impl(q, k_bounds, page_scores, dim, heads, kv_heads, 1, pos + 1,
                           budget_tokens);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void __launch_bounds__(256)
quest_score_and_update_decode_f16(const float *q, const kv_f16 *keys, unsigned short *k_bounds,
                                  float *page_scores, int dim, int heads, int kv_heads,
                                  const int *control, int budget_tokens) {
    int pos = control[1];
    if (blockIdx.y == 0 && ((pos + 1) & 63) == 0) {
        quest_build_page_one_impl<8>(keys, k_bounds, dim, kv_heads, pos >> 6, (int)blockIdx.x);
        __syncthreads();
    }
    quest_score_pages_impl(q, k_bounds, page_scores, dim, heads, kv_heads, 1, pos + 1,
                           budget_tokens);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void __launch_bounds__(256)
quest_score_and_update_decode_q8(const float *q, const kv_q8 *keys, unsigned short *k_bounds,
                                 float *page_scores, int dim, int heads, int kv_heads,
                                 const int *control, int budget_tokens) {
    int pos = control[1];
    if (blockIdx.y == 0 && ((pos + 1) & 63) == 0) {
        quest_build_page_one_impl<8>(keys, k_bounds, dim, kv_heads, pos >> 6, (int)blockIdx.x);
        __syncthreads();
    }
    quest_score_pages_impl(q, k_bounds, page_scores, dim, heads, kv_heads, 1, pos + 1,
                           budget_tokens);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void __launch_bounds__(256)
quest_score_pages_q4(const float *q, const unsigned short *k_bounds, float *page_scores, int dim,
                     int heads, int kv_heads, int tree_len, int count, int budget_tokens) {
    quest_score_pages_impl<true>(q, k_bounds, page_scores, dim, heads, kv_heads, tree_len, count,
                                 budget_tokens);
}

extern "C" __global__ void __launch_bounds__(256)
quest_score_pages_tree_graph_q4(const float *q, const unsigned short *k_bounds, float *page_scores,
                                int dim, int heads, int kv_heads, int tree_len, const int *control,
                                int budget_tokens) {
    quest_score_pages_impl<true>(q, k_bounds, page_scores, dim, heads, kv_heads, tree_len,
                                 control[1], budget_tokens);
}

extern "C" __global__ void __launch_bounds__(256)
quest_score_and_update_decode_q4(const float *q, const kv_q4 *keys, unsigned short *k_bounds,
                                 float *page_scores, int dim, int heads, int kv_heads,
                                 const int *control, int budget_tokens) {
    int pos = control[1];
    if (blockIdx.y == 0 && ((pos + 1) & 63) == 0) {
        quest_build_page_one_impl<8>(keys, k_bounds, dim, kv_heads, pos >> 6, (int)blockIdx.x);
        __syncthreads();
    }
    quest_score_pages_impl<true>(q, k_bounds, page_scores, dim, heads, kv_heads, 1, pos + 1,
                                 budget_tokens);
}
#endif

extern "C" __global__ void __launch_bounds__(256)
quest_topk_pages(const float *page_scores, int *selected_pages, int kv_heads, int count,
                 int budget_tokens) {
    quest_topk_pages_impl(page_scores, selected_pages, kv_heads, count, budget_tokens);
}

extern "C" __global__ void __launch_bounds__(256)
quest_topk_pages_decode(const float *page_scores, int *selected_pages, int kv_heads,
                        const int *control, int budget_tokens) {
    quest_topk_pages_impl(page_scores, selected_pages, kv_heads, control[1] + 1, budget_tokens);
}

extern "C" __global__ void __launch_bounds__(256)
quest_topk_pages_tree_graph(const float *page_scores, int *selected_pages, int kv_heads,
                            const int *control, int budget_tokens) {
    quest_topk_pages_impl(page_scores, selected_pages, kv_heads, control[1], budget_tokens);
}

extern "C" __global__ void attention_split_group_sparse(
    const float *q, const float *keys, const float *values, float *partial,
    const int *selected_pages, int dim, int heads, int kv_heads, int count, int budget_tokens) {
    attention_split_group_impl(q, keys, values, partial, dim, heads, kv_heads, count,
                               selected_pages, budget_tokens);
}

extern "C" __global__ void attention_split_group_sparse_decode(
    const float *q, const float *keys, const float *values, float *partial,
    const int *selected_pages, int dim, int heads, int kv_heads, const int *control,
    int budget_tokens) {
    attention_split_group_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1,
                               selected_pages, budget_tokens);
}

extern "C" __global__ void attention_combine_group_sparse(
    const float *partial, float *output, int dim, int chunks, int count, int budget_tokens) {
    attention_combine_wide_impl(partial, output, dim, chunks,
                                quest_effective_count(count, budget_tokens),
                                ATTENTION_GROUP_GRANULE);
}

extern "C" __global__ void attention_combine_group_sparse_decode(
    const float *partial, float *output, int dim, int chunks, const int *control,
    int budget_tokens) {
    attention_combine_wide_impl(partial, output, dim, chunks,
                                quest_effective_count(control[1] + 1, budget_tokens),
                                ATTENTION_GROUP_GRANULE);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void attention_split_group_sparse_f16(
    const float *q, const kv_f16 *keys, const kv_f16 *values, float *partial,
    const int *selected_pages, int dim, int heads, int kv_heads, int count, int budget_tokens) {
    attention_split_group_impl(q, keys, values, partial, dim, heads, kv_heads, count,
                               selected_pages, budget_tokens);
}

extern "C" __global__ void attention_split_group_sparse_decode_f16(
    const float *q, const kv_f16 *keys, const kv_f16 *values, float *partial,
    const int *selected_pages, int dim, int heads, int kv_heads, const int *control,
    int budget_tokens) {
    attention_split_group_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1,
                               selected_pages, budget_tokens);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void attention_split_group_sparse_q8(
    const float *q, const kv_q8 *keys, const kv_q8 *values, float *partial,
    const int *selected_pages, int dim, int heads, int kv_heads, int count, int budget_tokens) {
    attention_split_group_impl(q, keys, values, partial, dim, heads, kv_heads, count,
                               selected_pages, budget_tokens);
}

extern "C" __global__ void attention_split_group_sparse_decode_q8(
    const float *q, const kv_q8 *keys, const kv_q8 *values, float *partial,
    const int *selected_pages, int dim, int heads, int kv_heads, const int *control,
    int budget_tokens) {
    attention_split_group_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1,
                               selected_pages, budget_tokens);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void attention_split_group_sparse_q4(
    const float *q, const kv_q4 *keys, const kv_q4 *values, float *partial,
    const int *selected_pages, int dim, int heads, int kv_heads, int count, int budget_tokens) {
    attention_split_group_impl(q, keys, values, partial, dim, heads, kv_heads, count,
                               selected_pages, budget_tokens);
}

extern "C" __global__ void attention_split_group_sparse_decode_q4(
    const float *q, const kv_q4 *keys, const kv_q4 *values, float *partial,
    const int *selected_pages, int dim, int heads, int kv_heads, const int *control,
    int budget_tokens) {
    attention_split_group_impl(q, keys, values, partial, dim, heads, kv_heads, control[1] + 1,
                               selected_pages, budget_tokens);
}
#endif

// Stage 1 (SIMT SMEM-tiled fallback for F32 KV and dim != 128, dim % 4 == 0, dim <= 128):
// Streams [0 .. prefix_len) K and V ONCE per (kv_head, split) tile into bank-conflict-free
// shared memory and evaluates up to 16 (tok, head_in_group) query rows per CTA (4 warps x 4 rows).
// Grid: (kv_heads, chunks, ceil(tree_len * group / 16)), Block: 128 threads, 0 dynamic SMEM.
template<typename KV>
__device__ __forceinline__ void attention_tree_prefix_shared_impl(
    const float *q, const KV *keys, const KV *values, float *partial, int dim,
    int heads, int kv_heads, int tree_len, int prefix_len,
    const int *selected_pages = nullptr, int budget_tokens = 0) {
    if (prefix_len <= 0) return;
    constexpr int TILE_STRIDE = 132;
    __shared__ __align__(16) float smem_kv[ATTENTION_ROW_BATCH * TILE_STRIDE];
    __shared__ __align__(16) float smem_q[16][TILE_STRIDE];
    __shared__ float smem_p[16][ATTENTION_ROW_BATCH];

    int kv_head = blockIdx.x, group = heads / kv_heads;
    int total_rows = tree_len * group;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int chunks = gridDim.y, index = blockIdx.y;
    int eff_prefix = (selected_pages != nullptr)
        ? quest_effective_count(prefix_len, budget_tokens)
        : prefix_len;
    int chunk = attention_row_chunk(eff_prefix, chunks);
    int begin = index * chunk, end = min(eff_prefix, begin + chunk);
    if (begin >= end) return;
    const int *head_pages = (selected_pages != nullptr)
        ? (selected_pages + (u64)kv_head * (budget_tokens >> 6))
        : nullptr;

    int cta_row_base = (int)blockIdx.z * 16;
    int warp_row_base = warp * 4;
    int dim4 = dim >> 2;
    for (int i = tid; i < 16 * dim4; i += 128) {
        int r_local = i / dim4, c = i % dim4;
        int r = cta_row_base + r_local;
        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < total_rows) {
            int tok = r / group, head = kv_head * group + (r % group);
            qv = *(const float4 *)(q + ((u64)tok * heads + head) * dim + 4 * c);
        }
        if constexpr (sizeof(KV) == sizeof(kv_q4)) qv = fwht32_float4(qv);
        *(float4 *)&smem_q[r_local][4 * c] = qv;
    }

    const float neg_inf = -__int_as_float(0x7f800000);
    float maximum[4] = {neg_inf, neg_inf, neg_inf, neg_inf};
    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 acc[4];
    #pragma unroll
    for (int u = 0; u < 4; u++) acc[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float inv_sqrt_d = rsqrtf((float)dim);
    bool active_dim = (4 * lane < dim);

    for (int v_base = begin; v_base < end; v_base += ATTENTION_ROW_BATCH) {
        int n = min(ATTENTION_ROW_BATCH, end - v_base);
        int base = (head_pages != nullptr)
            ? (head_pages[v_base >> 6] * 64 + (v_base & 32))
            : v_base;
        __syncthreads();
        for (int i = tid; i < ATTENTION_ROW_BATCH * dim4; i += 128) {
            int key = i / dim4, c = i % dim4;
            float4 kv = (key < n)
                ? kv_load4(keys, ((u64)(base + key) * kv_heads + kv_head) * dim + 4 * c)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *(float4 *)&smem_kv[key * TILE_STRIDE + 4 * c] = kv;
        }
        __syncthreads();

        if (cta_row_base + warp_row_base < total_rows) {
            float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int d = 0; d < dim; d += 4) {
                float4 k = *(const float4 *)&smem_kv[lane * TILE_STRIDE + d];
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    if (cta_row_base + warp_row_base + u < total_rows) {
                        float4 x = *(const float4 *)&smem_q[warp_row_base + u][d];
                        score[u] += x.x * k.x + x.y * k.y + x.z * k.z + x.w * k.w;
                    }
                }
            }
            bool valid_key = (lane < n);
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                if (cta_row_base + warp_row_base + u < total_rows) {
                    float s = valid_key ? (score[u] * inv_sqrt_d) : neg_inf;
                    float step = s;
                    #pragma unroll
                    for (int offset = 16; offset > 0; offset >>= 1)
                        step = fmaxf(step, __shfl_xor_sync(0xffffffffu, step, offset));
                    float updated = fmaxf(maximum[u], step);
                    float rescale = expf(maximum[u] - updated);
                    float p = valid_key ? expf(s - updated) : 0.0f;
                    total[u] = total[u] * rescale + warp_sum(p);
                    maximum[u] = updated;
                    acc[u].x *= rescale;
                    acc[u].y *= rescale;
                    acc[u].z *= rescale;
                    acc[u].w *= rescale;
                    smem_p[warp_row_base + u][lane] = p;
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < ATTENTION_ROW_BATCH * dim4; i += 128) {
            int key = i / dim4, c = i % dim4;
            float4 vv = (key < n)
                ? kv_load4(values, ((u64)(base + key) * kv_heads + kv_head) * dim + 4 * c)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *(float4 *)&smem_kv[key * TILE_STRIDE + 4 * c] = vv;
        }
        __syncthreads();

        if (cta_row_base + warp_row_base < total_rows && active_dim) {
            for (int j = 0; j < n; j++) {
                float4 v = *(const float4 *)&smem_kv[j * TILE_STRIDE + 4 * lane];
                #pragma unroll
                for (int u = 0; u < 4; u++) {
                    if (cta_row_base + warp_row_base + u < total_rows) {
                        float p = smem_p[warp_row_base + u][j];
                        acc[u].x = fmaf(p, v.x, acc[u].x);
                        acc[u].y = fmaf(p, v.y, acc[u].y);
                        acc[u].z = fmaf(p, v.z, acc[u].z);
                        acc[u].w = fmaf(p, v.w, acc[u].w);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int u = 0; u < 4; u++) {
        int r = cta_row_base + warp_row_base + u;
        if (r < total_rows) {
            float4 out_acc = acc[u];
            if constexpr (sizeof(KV) == sizeof(kv_q4)) out_acc = fwht32_float4(out_acc);
            int tok = r / group, head = kv_head * group + (r % group);
            float *out = partial + (((u64)tok * heads + head) * chunks + index) * (dim + 2);
            if (active_dim) {
                out[4 * lane] = out_acc.x;
                out[4 * lane + 1] = out_acc.y;
                out[4 * lane + 2] = out_acc.z;
                out[4 * lane + 3] = out_acc.w;
            }
            if (lane == 0) {
                out[dim] = maximum[u];
                out[dim + 1] = total[u];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_shared(const float *q, const float *keys, const float *values,
                             float *partial, int dim, int heads, int kv_heads, int tree_len,
                             int prefix_len) {
    attention_tree_prefix_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tree_len,
                                      prefix_len);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_shared_graph(const float *q, const float *keys, const float *values,
                                   float *partial, int dim, int heads, int kv_heads,
                                   int tree_len, const int *control) {
    attention_tree_prefix_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tree_len,
                                      control[1]);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_shared_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                 float *partial, int dim, int heads, int kv_heads, int tree_len,
                                 int prefix_len) {
    attention_tree_prefix_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tree_len,
                                      prefix_len);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_shared_graph_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                       float *partial, int dim, int heads, int kv_heads,
                                       int tree_len, const int *control) {
    attention_tree_prefix_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tree_len,
                                      control[1]);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_shared_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                                float *partial, int dim, int heads, int kv_heads, int tree_len,
                                int prefix_len) {
    attention_tree_prefix_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tree_len,
                                      prefix_len);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_shared_graph_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                                      float *partial, int dim, int heads, int kv_heads,
                                      int tree_len, const int *control) {
    attention_tree_prefix_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tree_len,
                                      control[1]);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_shared_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                                float *partial, int dim, int heads, int kv_heads, int tree_len,
                                int prefix_len) {
    attention_tree_prefix_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tree_len,
                                      prefix_len);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_shared_graph_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                                      float *partial, int dim, int heads, int kv_heads,
                                      int tree_len, const int *control) {
    attention_tree_prefix_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tree_len,
                                      control[1]);
}
#endif

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_shared_sparse(const float *q, const float *keys, const float *values,
                                    float *partial, const int *selected_pages, int dim, int heads,
                                    int kv_heads, int tree_len, int prefix_len,
                                    int budget_tokens) {
    attention_tree_prefix_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tree_len,
                                      prefix_len, selected_pages, budget_tokens);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_shared_sparse_graph(const float *q, const float *keys, const float *values,
                                          float *partial, const int *selected_pages, int dim,
                                          int heads, int kv_heads, int tree_len,
                                          const int *control, int budget_tokens) {
    attention_tree_prefix_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tree_len,
                                      control[1], selected_pages, budget_tokens);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_shared_sparse_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                        float *partial, const int *selected_pages, int dim,
                                        int heads, int kv_heads, int tree_len, int prefix_len,
                                        int budget_tokens) {
    attention_tree_prefix_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tree_len,
                                      prefix_len, selected_pages, budget_tokens);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_shared_sparse_graph_f16(const float *q, const kv_f16 *keys,
                                              const kv_f16 *values, float *partial,
                                              const int *selected_pages, int dim, int heads,
                                              int kv_heads, int tree_len, const int *control,
                                              int budget_tokens) {
    attention_tree_prefix_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tree_len,
                                      control[1], selected_pages, budget_tokens);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_shared_sparse_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                                       float *partial, const int *selected_pages, int dim,
                                       int heads, int kv_heads, int tree_len, int prefix_len,
                                       int budget_tokens) {
    attention_tree_prefix_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tree_len,
                                      prefix_len, selected_pages, budget_tokens);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_shared_sparse_graph_q8(const float *q, const kv_q8 *keys,
                                             const kv_q8 *values, float *partial,
                                             const int *selected_pages, int dim, int heads,
                                             int kv_heads, int tree_len, const int *control,
                                             int budget_tokens) {
    attention_tree_prefix_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tree_len,
                                      control[1], selected_pages, budget_tokens);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_shared_sparse_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                                       float *partial, const int *selected_pages, int dim,
                                       int heads, int kv_heads, int tree_len, int prefix_len,
                                       int budget_tokens) {
    attention_tree_prefix_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tree_len,
                                      prefix_len, selected_pages, budget_tokens);
}

extern "C" __global__ void __launch_bounds__(128)
attention_tree_prefix_shared_sparse_graph_q4(const float *q, const kv_q4 *keys,
                                             const kv_q4 *values, float *partial,
                                             const int *selected_pages, int dim, int heads,
                                             int kv_heads, int tree_len, const int *control,
                                             int budget_tokens) {
    attention_tree_prefix_shared_impl(q, keys, values, partial, dim, heads, kv_heads, tree_len,
                                      control[1], selected_pages, budget_tokens);
}
#endif

// Stage 2: Exact online-softmax reduction of Stage 1 shared-prefix splits (0 .. prefix_len)
// combined with the <= 64 masked tree/chain suffix keys [prefix_len .. prefix_len + tree_len).
// When tree_mask == nullptr, uses causal chain mask (j <= tok).
// Grid: (heads, tree_len, 1), Block: 256 threads (8 warps), dim % 4 == 0 && dim <= 128, 0 dynamic SMEM.
template<typename KV>
__device__ __forceinline__ void attention_tree_combine_impl(
    const float *q, const KV *keys, const KV *values, const float *partial, float *output,
    int dim, int heads, int kv_heads, int chunks, int prefix_len, int tree_len,
    const unsigned long long *tree_mask, int budget_tokens = 0) {
    __shared__ float split_weights[256];
    __shared__ float suffix_scores[64];
    __shared__ float suffix_weights[64];
    __shared__ __align__(16) float reduce[8][ATTENTION_KV_DIM];
    __shared__ float denominator;

    int head = blockIdx.x, tok = blockIdx.y;
    int kv_head = head / (heads / kv_heads);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int eff_prefix = (budget_tokens > 0)
        ? quest_effective_count(prefix_len, budget_tokens)
        : prefix_len;
    int chunk = (eff_prefix > 0) ? attention_row_chunk(eff_prefix, chunks) : ATTENTION_ROW_BATCH;
    int active = (eff_prefix > 0) ? ((eff_prefix + chunk - 1) / chunk) : 0;

    unsigned long long mask = (tree_mask != nullptr) ? tree_mask[tok] : 0ULL;
    bool active_dim = (4 * lane < dim);
    const float *q_tok = q + ((u64)tok * heads + head) * dim;
    float4 qv = active_dim ? *(const float4 *)(q_tok + 4 * lane)
                           : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (sizeof(KV) == sizeof(kv_q4)) qv = fwht32_float4(qv);
    float inv_sqrt_d = rsqrtf((float)dim);
    const float neg_inf = -__int_as_float(0x7f800000);

    for (int j = warp; j < tree_len; j += 8) {
        bool vis = (tree_mask != nullptr) ? (((mask >> j) & 1ULL) != 0ULL) : (j <= tok);
        float s = neg_inf;
        if (vis) {
            float4 kv = active_dim
                ? kv_load4(keys, ((u64)(prefix_len + j) * kv_heads + kv_head) * dim + 4 * lane)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            s = warp_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w) * inv_sqrt_d;
        }
        if (lane == 0) suffix_scores[j] = s;
    }
    __syncthreads();

    const float *p_base = partial + (((u64)tok * heads + head) * chunks) * (dim + 2);
    if (warp == 0) {
        float maximum = neg_inf;
        for (int s = lane; s < active; s += 32) {
            float smax = p_base[(u64)s * (dim + 2) + dim];
            maximum = fmaxf(maximum, smax);
        }
        for (int j = lane; j < tree_len; j += 32) {
            maximum = fmaxf(maximum, suffix_scores[j]);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));

        float total = 0.0f;
        for (int s = lane; s < active; s += 32) {
            const float *stats = p_base + (u64)s * (dim + 2) + dim;
            float w = (stats[1] > 0.0f && isfinite(stats[0])) ? expf(stats[0] - maximum) : 0.0f;
            split_weights[s] = w;
            total += w * stats[1];
        }
        for (int j = lane; j < tree_len; j += 32) {
            float sc = suffix_scores[j];
            float w = isfinite(sc) ? expf(sc - maximum) : 0.0f;
            suffix_weights[j] = w;
            total += w;
        }
        total = warp_sum(total);
        if (lane == 0) denominator = total;
    }
    __syncthreads();

    if constexpr (sizeof(KV) == sizeof(kv_q4)) {
        float4 suf_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int j = warp; j < tree_len; j += 8) {
            float w = suffix_weights[j];
            if (w != 0.0f && active_dim) {
                float4 vv = kv_load4(values, ((u64)(prefix_len + j) * kv_heads + kv_head) * dim
                                                 + 4 * lane);
                suf_acc.x = fmaf(w, vv.x, suf_acc.x);
                suf_acc.y = fmaf(w, vv.y, suf_acc.y);
                suf_acc.z = fmaf(w, vv.z, suf_acc.z);
                suf_acc.w = fmaf(w, vv.w, suf_acc.w);
            }
        }
        suf_acc = fwht32_float4(suf_acc);
        if (active_dim) {
            float4 acc = suf_acc;
            for (int s = warp; s < active; s += 8) {
                float w = split_weights[s];
                if (w != 0.0f) {
                    const float *sp = p_base + (u64)s * (dim + 2) + 4 * lane;
                    float2 a = *(const float2 *)sp, b = *(const float2 *)(sp + 2);
                    acc.x = fmaf(w, a.x, acc.x);
                    acc.y = fmaf(w, a.y, acc.y);
                    acc.z = fmaf(w, b.x, acc.z);
                    acc.w = fmaf(w, b.y, acc.w);
                }
            }
            *(float4 *)&reduce[warp][4 * lane] = acc;
        }
    } else if (active_dim) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = warp; s < active; s += 8) {
            float w = split_weights[s];
            if (w != 0.0f) {
                const float *sp = p_base + (u64)s * (dim + 2) + 4 * lane;
                float2 a = *(const float2 *)sp, b = *(const float2 *)(sp + 2);
                acc.x = fmaf(w, a.x, acc.x);
                acc.y = fmaf(w, a.y, acc.y);
                acc.z = fmaf(w, b.x, acc.z);
                acc.w = fmaf(w, b.y, acc.w);
            }
        }
        for (int j = warp; j < tree_len; j += 8) {
            float w = suffix_weights[j];
            if (w != 0.0f) {
                float4 vv = kv_load4(values, ((u64)(prefix_len + j) * kv_heads + kv_head) * dim
                                                 + 4 * lane);
                acc.x = fmaf(w, vv.x, acc.x);
                acc.y = fmaf(w, vv.y, acc.y);
                acc.z = fmaf(w, vv.z, acc.z);
                acc.w = fmaf(w, vv.w, acc.w);
            }
        }
        *(float4 *)&reduce[warp][4 * lane] = acc;
    }
    __syncthreads();
    if (threadIdx.x < dim) {
        float val = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) val += reduce[w][threadIdx.x];
        output[((u64)tok * heads + head) * dim + threadIdx.x] = val / denominator;
    }
}

extern "C" __global__ void __launch_bounds__(256)
attention_tree_combine(const float *q, const float *keys, const float *values,
                       const float *partial, float *output, int dim, int heads, int kv_heads,
                       int chunks, int prefix_len, int tree_len,
                       const unsigned long long *tree_mask) {
    attention_tree_combine_impl(q, keys, values, partial, output, dim, heads, kv_heads, chunks,
                                prefix_len, tree_len, tree_mask);
}

extern "C" __global__ void __launch_bounds__(256)
attention_tree_combine_graph(const float *q, const float *keys, const float *values,
                             const float *partial, float *output, int dim, int heads, int kv_heads,
                             int chunks, const int *control, int tree_len,
                             const unsigned long long *tree_mask) {
    attention_tree_combine_impl(q, keys, values, partial, output, dim, heads, kv_heads, chunks,
                                control[1], tree_len, tree_mask);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void __launch_bounds__(256)
attention_tree_combine_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                           const float *partial, float *output, int dim, int heads, int kv_heads,
                           int chunks, int prefix_len, int tree_len,
                           const unsigned long long *tree_mask) {
    attention_tree_combine_impl(q, keys, values, partial, output, dim, heads, kv_heads, chunks,
                                prefix_len, tree_len, tree_mask);
}

extern "C" __global__ void __launch_bounds__(256)
attention_tree_combine_graph_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                 const float *partial, float *output, int dim, int heads,
                                 int kv_heads, int chunks, const int *control, int tree_len,
                                 const unsigned long long *tree_mask) {
    attention_tree_combine_impl(q, keys, values, partial, output, dim, heads, kv_heads, chunks,
                                control[1], tree_len, tree_mask);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void __launch_bounds__(256)
attention_tree_combine_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                          const float *partial, float *output, int dim, int heads, int kv_heads,
                          int chunks, int prefix_len, int tree_len,
                          const unsigned long long *tree_mask) {
    attention_tree_combine_impl(q, keys, values, partial, output, dim, heads, kv_heads, chunks,
                                prefix_len, tree_len, tree_mask);
}

extern "C" __global__ void __launch_bounds__(256)
attention_tree_combine_graph_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                                const float *partial, float *output, int dim, int heads,
                                int kv_heads, int chunks, const int *control, int tree_len,
                                const unsigned long long *tree_mask) {
    attention_tree_combine_impl(q, keys, values, partial, output, dim, heads, kv_heads, chunks,
                                control[1], tree_len, tree_mask);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void __launch_bounds__(256)
attention_tree_combine_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                          const float *partial, float *output, int dim, int heads, int kv_heads,
                          int chunks, int prefix_len, int tree_len,
                          const unsigned long long *tree_mask) {
    attention_tree_combine_impl(q, keys, values, partial, output, dim, heads, kv_heads, chunks,
                                prefix_len, tree_len, tree_mask);
}

extern "C" __global__ void __launch_bounds__(256)
attention_tree_combine_graph_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                                const float *partial, float *output, int dim, int heads,
                                int kv_heads, int chunks, const int *control, int tree_len,
                                const unsigned long long *tree_mask) {
    attention_tree_combine_impl(q, keys, values, partial, output, dim, heads, kv_heads, chunks,
                                control[1], tree_len, tree_mask);
}
#endif

extern "C" __global__ void __launch_bounds__(256)
attention_tree_combine_sparse(const float *q, const float *keys, const float *values,
                              const float *partial, float *output, int dim, int heads,
                              int kv_heads, int chunks, int prefix_len, int tree_len,
                              const unsigned long long *tree_mask, int budget_tokens) {
    attention_tree_combine_impl(q, keys, values, partial, output, dim, heads, kv_heads, chunks,
                                prefix_len, tree_len, tree_mask, budget_tokens);
}

extern "C" __global__ void __launch_bounds__(256)
attention_tree_combine_sparse_graph(const float *q, const float *keys, const float *values,
                                    const float *partial, float *output, int dim, int heads,
                                    int kv_heads, int chunks, const int *control, int tree_len,
                                    const unsigned long long *tree_mask, int budget_tokens) {
    attention_tree_combine_impl(q, keys, values, partial, output, dim, heads, kv_heads, chunks,
                                control[1], tree_len, tree_mask, budget_tokens);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void __launch_bounds__(256)
attention_tree_combine_sparse_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                  const float *partial, float *output, int dim, int heads,
                                  int kv_heads, int chunks, int prefix_len, int tree_len,
                                  const unsigned long long *tree_mask, int budget_tokens) {
    attention_tree_combine_impl(q, keys, values, partial, output, dim, heads, kv_heads, chunks,
                                prefix_len, tree_len, tree_mask, budget_tokens);
}

extern "C" __global__ void __launch_bounds__(256)
attention_tree_combine_sparse_graph_f16(const float *q, const kv_f16 *keys, const kv_f16 *values,
                                        const float *partial, float *output, int dim, int heads,
                                        int kv_heads, int chunks, const int *control, int tree_len,
                                        const unsigned long long *tree_mask, int budget_tokens) {
    attention_tree_combine_impl(q, keys, values, partial, output, dim, heads, kv_heads, chunks,
                                control[1], tree_len, tree_mask, budget_tokens);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void __launch_bounds__(256)
attention_tree_combine_sparse_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                                 const float *partial, float *output, int dim, int heads,
                                 int kv_heads, int chunks, int prefix_len, int tree_len,
                                 const unsigned long long *tree_mask, int budget_tokens) {
    attention_tree_combine_impl(q, keys, values, partial, output, dim, heads, kv_heads, chunks,
                                prefix_len, tree_len, tree_mask, budget_tokens);
}

extern "C" __global__ void __launch_bounds__(256)
attention_tree_combine_sparse_graph_q8(const float *q, const kv_q8 *keys, const kv_q8 *values,
                                       const float *partial, float *output, int dim, int heads,
                                       int kv_heads, int chunks, const int *control, int tree_len,
                                       const unsigned long long *tree_mask, int budget_tokens) {
    attention_tree_combine_impl(q, keys, values, partial, output, dim, heads, kv_heads, chunks,
                                control[1], tree_len, tree_mask, budget_tokens);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void __launch_bounds__(256)
attention_tree_combine_sparse_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                                 const float *partial, float *output, int dim, int heads,
                                 int kv_heads, int chunks, int prefix_len, int tree_len,
                                 const unsigned long long *tree_mask, int budget_tokens) {
    attention_tree_combine_impl(q, keys, values, partial, output, dim, heads, kv_heads, chunks,
                                prefix_len, tree_len, tree_mask, budget_tokens);
}

extern "C" __global__ void __launch_bounds__(256)
attention_tree_combine_sparse_graph_q4(const float *q, const kv_q4 *keys, const kv_q4 *values,
                                       const float *partial, float *output, int dim, int heads,
                                       int kv_heads, int chunks, const int *control, int tree_len,
                                       const unsigned long long *tree_mask, int budget_tokens) {
    attention_tree_combine_impl(q, keys, values, partial, output, dim, heads, kv_heads, chunks,
                                control[1], tree_len, tree_mask, budget_tokens);
}
#endif
#endif

#if defined(CUDA_PACKED_DECODE) && (defined(CUDA_KV_F16) || defined(CUDA_KV_Q8) || defined(CUDA_KV_Q4))
__device__ __forceinline__ void kv_copy_async(void *shared, const void *global) {
    unsigned int address = (unsigned int)__cvta_generic_to_shared(shared);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(address), "l"(global));
}

// Combine for attention_decode_mma: 4x-ILP sequential accumulation for fallback / single-block paths.
__device__ __forceinline__ float attention_combine_elem(const float *base, const float *weights,
                                                        int dim, int active, int d) {
    const int stride = dim + 2;
    const float *col = base + d;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int j = 0;
    for (; j + 3 < active; j += 4) {
        float w0 = weights[j], w1 = weights[j + 1];
        float w2 = weights[j + 2], w3 = weights[j + 3];
        float v0 = __ldg(col + (u64)j * stride);
        float v1 = __ldg(col + (u64)(j + 1) * stride);
        float v2 = __ldg(col + (u64)(j + 2) * stride);
        float v3 = __ldg(col + (u64)(j + 3) * stride);
        acc0 = fmaf(w0, v0, acc0);
        acc1 = fmaf(w1, v1, acc1);
        acc2 = fmaf(w2, v2, acc2);
        acc3 = fmaf(w3, v3, acc3);
    }
    float value = (acc0 + acc1) + (acc2 + acc3);
    for (; j < active; j++) {
        value = fmaf(weights[j], __ldg(col + (u64)j * stride), value);
    }
    return value;
}

// High-parallelism tiled combine (grid = (heads, 4, 1), block = 256 -> 128 SMs x 8 warps = 1,024
// warps, 4x-ILP coalesced loads & float2 stats), with automatic fallback to single-block mode for
// gridDim.y == 1 callers (eagle3, slots, unit tests). Negative `chunks` signals balanced tiles.
template<bool UNROTATE_Q4 = false, bool TILED = true>
__device__ __forceinline__ void attention_combine_rows_impl(const float *partial, float *output,
                                                           int chunks, int count) {
    __shared__ float weights[1024];
    __shared__ float reduce[8][32];
    __shared__ float warp_stat[8];
    __shared__ float shared_max;
    __shared__ float inv_denom;
    const int dim = ATTENTION_KV_DIM;
    const int stride = dim + 2;
    const bool balanced = (chunks < 0);
    const int nchunks = balanced ? -chunks : chunks;
    int active;
    if (balanced) {
        active = min(nchunks, max(1, (count + 31) >> 5));
    } else {
        int chunk = attention_row_chunk(count, nchunks);
        active = (count + chunk - 1) / chunk;
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float *base = partial + (u64)blockIdx.x * nchunks * stride;

    if constexpr (TILED) {
        if (gridDim.y == 4 && blockDim.x == 256 && dim == 128) {
            const int tile = blockIdx.y;
            float local_max = -__int_as_float(0x7f800000);
            float2 st0 = make_float2(-__int_as_float(0x7f800000), 0.0f);
            if (tid < active) {
                st0 = __ldg(reinterpret_cast<const float2 *>(base + (u64)tid * stride + dim));
                local_max = st0.x;
            }
            for (int j = tid + 256; j < active; j += 256) {
                float m = __ldg(base + (u64)j * stride + dim);
                local_max = fmaxf(local_max, m);
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, offset));
            if (lane == 0) warp_stat[warp] = local_max;
            __syncthreads();
            if (warp == 0) {
                float m = (lane < 8) ? warp_stat[lane] : -__int_as_float(0x7f800000);
                #pragma unroll
                for (int offset = 4; offset > 0; offset >>= 1)
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
                if (lane == 0) shared_max = m;
            }
            __syncthreads();
            float maximum = shared_max;

            float local_sum = 0.0f;
            if (tid < active) {
                float w = expf(st0.x - maximum);
                weights[tid] = w;
                local_sum = w * st0.y;
            }
            for (int j = tid + 256; j < active; j += 256) {
                float2 st = __ldg(reinterpret_cast<const float2 *>(base + (u64)j * stride + dim));
                float w = expf(st.x - maximum);
                weights[j] = w;
                local_sum = fmaf(w, st.y, local_sum);
            }
            local_sum = warp_sum(local_sum);
            if (lane == 0) warp_stat[warp] = local_sum;
            __syncthreads();
            if (warp == 0) {
                float s = (lane < 8) ? warp_stat[lane] : 0.0f;
                #pragma unroll
                for (int offset = 4; offset > 0; offset >>= 1)
                    s += __shfl_xor_sync(0xffffffffu, s, offset);
                if (lane == 0) inv_denom = 1.0f / s;
            }
            __syncthreads();

            int d = tile * 32 + lane;
            const float *col = base + d;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            int j = warp;
            for (; j + 24 < active; j += 32) {
                float w0 = weights[j];
                float w1 = weights[j + 8];
                float w2 = weights[j + 16];
                float w3 = weights[j + 24];
                float v0 = __ldg(col + (u64)j * stride);
                float v1 = __ldg(col + (u64)(j + 8) * stride);
                float v2 = __ldg(col + (u64)(j + 16) * stride);
                float v3 = __ldg(col + (u64)(j + 24) * stride);
                acc0 = fmaf(w0, v0, acc0);
                acc1 = fmaf(w1, v1, acc1);
                acc2 = fmaf(w2, v2, acc2);
                acc3 = fmaf(w3, v3, acc3);
            }
            float acc = (acc0 + acc1) + (acc2 + acc3);
            for (; j < active; j += 8) {
                acc = fmaf(weights[j], __ldg(col + (u64)j * stride), acc);
            }
            reduce[warp][lane] = acc;
            __syncthreads();

            if (warp == 0) {
                float value = ((reduce[0][lane] + reduce[1][lane]) + (reduce[2][lane] + reduce[3][lane]))
                            + ((reduce[4][lane] + reduce[5][lane]) + (reduce[6][lane] + reduce[7][lane]));
                value *= inv_denom;
                if constexpr (UNROTATE_Q4) value = fwht32_unit(value);
                output[(u64)blockIdx.x * dim + d] = value;
            }
            return;
        }
    }

    if (warp == 0) {
        float maximum = -__int_as_float(0x7f800000);
        for (int j = lane; j < active; j += 32)
            maximum = fmaxf(maximum, __ldg(base + (u64)j * stride + dim));
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
        float total = 0.0f;
        for (int j = lane; j < active; j += 32) {
            float2 st = __ldg(reinterpret_cast<const float2 *>(base + (u64)j * stride + dim));
            float weight = expf(st.x - maximum);
            weights[j] = weight;
            total = fmaf(weight, st.y, total);
        }
        total = warp_sum(total);
        if (lane == 0) inv_denom = 1.0f / total;
    }
    __syncthreads();
    if (tid < dim) {
        float value = attention_combine_elem(base, weights, dim, active, tid) * inv_denom;
        if constexpr (UNROTATE_Q4) value = fwht32_unit(value);
        output[(u64)blockIdx.x * dim + tid] = value;
    }
}

__device__ __forceinline__ void attention_fwht256_warp(float (&v)[8]) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if ((e & span) == 0) {
                const float a = v[e], b = v[e + span];
                v[e] = __fadd_rn(a, b);
                v[e + span] = __fsub_rn(a, b);
            }
        }
    }
    #pragma unroll
    for (int span = 1; span < 32; span <<= 1) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float other = __shfl_xor_sync(0xffffffffu, v[e], span);
            v[e] = (lane & span) ? __fsub_rn(other, v[e]) : __fadd_rn(v[e], other);
        }
    }
}

// Fused B=1 attention_combine_rows + PLT1 O-projection input RHT + f16x2 packing.
// Grid: (heads / 2, 1, 1), Block: 256 (two 128-thread sub-blocks combine 2 adjacent 128-dim
// heads = one 256-dim H_256 chunk, then warp 0 packs xr_h2 once for all 8-16 O row-blocks!).
template<bool UNROTATE_Q4 = false>
__device__ __forceinline__ void attention_combine_rows_o_prep_decode_impl(
    const float *partial, unsigned int *xr_h2, const float *o_col_signs, int chunks,
    const int *control, int skip_in_rht) {
    __shared__ float weights[2][1024];
    __shared__ float denom[2];
    __shared__ float smem_att[256];
    const int dim = ATTENTION_KV_DIM;
    const int count = control[1] + 1;
    const bool balanced = (chunks < 0);
    const int nchunks = balanced ? -chunks : chunks;
    int active;
    if (balanced) {
        active = min(nchunks, max(1, (count + 31) >> 5));
    } else {
        const int chunk = attention_row_chunk(count, nchunks);
        active = (count + chunk - 1) / chunk;
    }
    const int tid = threadIdx.x;
    const int sub = tid >> 7;
    const int local_tid = tid & 127;
    const int lane = tid & 31;
    const int head = (int)blockIdx.x * 2 + sub;
    const float *base = partial + (u64)head * nchunks * (dim + 2);

    if (local_tid < 32) {
        float maximum = -__int_as_float(0x7f800000);
        for (int j = lane; j < active; j += 32)
            maximum = fmaxf(maximum, __ldg(base + (u64)j * (dim + 2) + dim));
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
        float total = 0.0f;
        for (int j = lane; j < active; j += 32) {
            float2 st = __ldg(reinterpret_cast<const float2 *>(base + (u64)j * (dim + 2) + dim));
            float weight = expf(st.x - maximum);
            weights[sub][j] = weight;
            total = fmaf(weight, st.y, total);
        }
        total = warp_sum(total);
        if (lane == 0) denom[sub] = total;
    }
    __syncthreads();

    float value = attention_combine_elem(base, weights[sub], dim, active, local_tid) / denom[sub];
    if constexpr (UNROTATE_Q4) value = fwht32_unit(value);
    smem_att[sub * 128 + local_tid] = value;
    __syncthreads();

    if (tid < 32) {
        const int c = (int)blockIdx.x * 256;
        float v[8];
        if (!skip_in_rht) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int idx = lane + 32 * e;
                v[e] = smem_att[idx] * __ldg(o_col_signs + c + idx);
            }
            attention_fwht256_warp(v);
        } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = smem_att[lane + 32 * e];
        }
        const int pair_lane = lane & ~1;
        unsigned int *dst = xr_h2 + (c >> 1) + (lane >> 1);
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float partner = __shfl_xor_sync(0xffffffffu, v[e], 1);
            if (lane == pair_lane) {
                unsigned int packed;
                asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(packed) : "f"(v[e]), "f"(partner));
                dst[16 * e] = packed;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
attention_combine_rows_o_prep_decode(const float *partial, unsigned int *xr_h2,
                                     const float *o_col_signs, int chunks,
                                     const int *control, int skip_in_rht) {
    attention_combine_rows_o_prep_decode_impl<false>(
        partial, xr_h2, o_col_signs, chunks, control, skip_in_rht);
}

extern "C" __global__ void __launch_bounds__(1024)
attention_combine_rows(const float *partial, float *output, int dim, int chunks, int count) {
    attention_combine_rows_impl<false>(partial, output, chunks, count);
}

// Combine for attention_decode_mma_slots_f16: grid = (heads, rows).
extern "C" __global__ void __launch_bounds__(1024)
attention_combine_rows_slots(const float *partial, float *output, int heads, int chunks,
                             const int *positions) {
    const int r = blockIdx.y;
    attention_combine_rows_impl<false, false>(
        partial + (u64)r * heads * chunks * (ATTENTION_KV_DIM + 2),
        output + (u64)r * heads * ATTENTION_KV_DIM, chunks, positions[r] + 1);
}

// Combine for attention_slots_prefix_f16 + attention_slots_suffix_f16: grid = (heads,
// rows). Row r's partials are prefix_chunks chunks over keys [0, prefix_len), then
// suffix_chunks chunks over [prefix_len, positions[r] + 1); only the chunks that
// received keys are read.
extern "C" __global__ void __launch_bounds__(1024)
attention_combine_rows_slots_cascade(const float *partial, float *output, int heads,
                                     int prefix_chunks, int suffix_chunks, int prefix_len,
                                     const int *positions) {
    __shared__ float weights[64];
    __shared__ float denominator;
    const int dim = ATTENTION_KV_DIM, r = blockIdx.y, stride = prefix_chunks + suffix_chunks;
    const int suffix = positions[r] + 1 - prefix_len;
    const int prefix_active = (prefix_len + attention_row_chunk(prefix_len, prefix_chunks) - 1) /
                              attention_row_chunk(prefix_len, prefix_chunks);
    const int suffix_active = (suffix + attention_row_chunk(suffix, suffix_chunks) - 1) /
                              attention_row_chunk(suffix, suffix_chunks);
    const int active = prefix_active + suffix_active;
    const float *base = partial + ((u64)r * heads + blockIdx.x) * stride * (dim + 2);
    auto chunk_at = [&](int j) -> u64 {
        return (u64)(j < prefix_active ? j : prefix_chunks + (j - prefix_active)) * (dim + 2);
    };
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (warp == 0) {
        float maximum = -__int_as_float(0x7f800000);
        for (int j = lane; j < active; j += 32) maximum = fmaxf(maximum, base[chunk_at(j) + dim]);
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
        float total = 0.0f;
        for (int j = lane; j < active; j += 32) {
            const float *stats = base + chunk_at(j) + dim;
            float weight = expf(stats[0] - maximum);
            weights[j] = weight;
            total += weight * stats[1];
        }
        total = warp_sum(total);
        if (lane == 0) denominator = total;
    }
    __syncthreads();
    if (threadIdx.x < dim) {
        float value = 0.0f;
        for (int j = 0; j < active; j++)
            value = fmaf(weights[j], base[chunk_at(j) + threadIdx.x], value);
        output[((u64)r * heads + blockIdx.x) * dim + threadIdx.x] = value / denominator;
    }
}

extern "C" __global__ void __launch_bounds__(1024)
attention_combine_rows_decode(const float *partial, float *output, int dim, int chunks,
                              const int *control) {
    attention_combine_rows_impl<false>(partial, output, chunks, control[1] + 1);
}

extern "C" __global__ void __launch_bounds__(1024)
attention_combine_rows_sparse(const float *partial, float *output, int dim, int chunks, int count,
                              int budget_tokens) {
    attention_combine_rows_impl<false>(partial, output, chunks,
                                       quest_effective_count(count, budget_tokens));
}

extern "C" __global__ void __launch_bounds__(1024)
attention_combine_rows_sparse_decode(const float *partial, float *output, int dim, int chunks,
                                     const int *control, int budget_tokens) {
    attention_combine_rows_impl<false>(partial, output, chunks,
                                       quest_effective_count(control[1] + 1, budget_tokens));
}

#ifdef CUDA_KV_Q4
extern "C" __global__ void __launch_bounds__(256)
attention_combine_rows_o_prep_decode_q4(const float *partial, unsigned int *xr_h2,
                                        const float *o_col_signs, int chunks,
                                        const int *control, int skip_in_rht) {
    attention_combine_rows_o_prep_decode_impl<true>(
        partial, xr_h2, o_col_signs, chunks, control, skip_in_rht);
}

extern "C" __global__ void __launch_bounds__(1024)
attention_combine_rows_q4(const float *partial, float *output, int dim, int chunks, int count) {
    attention_combine_rows_impl<true>(partial, output, chunks, count);
}

extern "C" __global__ void __launch_bounds__(1024)
attention_combine_rows_decode_q4(const float *partial, float *output, int dim, int chunks,
                                 const int *control) {
    attention_combine_rows_impl<true>(partial, output, chunks, control[1] + 1);
}

extern "C" __global__ void __launch_bounds__(1024)
attention_combine_rows_sparse_q4(const float *partial, float *output, int dim, int chunks,
                                 int count, int budget_tokens) {
    attention_combine_rows_impl<true>(partial, output, chunks,
                                      quest_effective_count(count, budget_tokens));
}

extern "C" __global__ void __launch_bounds__(1024)
attention_combine_rows_sparse_decode_q4(const float *partial, float *output, int dim, int chunks,
                                        const int *control, int budget_tokens) {
    attention_combine_rows_impl<true>(partial, output, chunks,
                                      quest_effective_count(control[1] + 1, budget_tokens));
}
#endif
#endif
