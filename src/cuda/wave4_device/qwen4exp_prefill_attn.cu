// Prompt attention on tensor cores: attention_gqa_mma_core.cu with an FP16 KV cache, D = 256 and
// 8 query heads per KV head. A block computes 8 tokens of one KV head, so 64 query rows share
// each key and value read. Within rounding of `w4_nope_attend_batch` / `w4_qsa_attend_indexed`,
// which compute one head of one token per block.

// Merges the selected keys of each block of 8 tokens, in place: the lists of `w4_qsa_select_tokens`
// become the pool lists of `q4e_attend_pooled`. `scratch` is [tokens][n_pool_max] (the pool
// scores, no longer needed) plus one entry, since the newest pool can be incomplete.
// Every list must hold whole pools of 4 keys, except the newest pool.
// Grid: (ceil(count / 8), 1, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) q4e_merge_pools(
    int *scratch, int *sel, int *sel_counts, int start_pos, int count, int n_pool_max,
    int sel_stride) {
    __shared__ int found[256];
    const int tid = threadIdx.x;
    const int first = blockIdx.x * 8, tokens = min(8, count - first);
    const int pools = (start_pos + first + tokens + 3) >> 2;
    int *mask = scratch + (u64)first * n_pool_max;
    for (int p = tid; p < pools; p += 256) mask[p] = 0;
    __syncthreads();
    for (int t = 0; t < tokens; ++t) {
        const int *list = sel + (u64)(first + t) * sel_stride;
        const int n = sel_counts[first + t];
        for (int i = tid * 4; i < n; i += 1024) atomicOr(&mask[list[i] >> 2], 1 << t);
    }
    __syncthreads();

    const int run = (pools + 255) >> 8;
    const int from = min(tid * run, pools), to = min(from + run, pools);
    int mine = 0;
    for (int p = from; p < to; ++p) mine += mask[p] != 0;
    found[tid] = mine;
    __syncthreads();
    int at = 0, total = 0;
    for (int i = 0; i < 256; ++i) {
        if (i < tid) at += found[i];
        total += found[i];
    }
    int *out = sel + (u64)first * sel_stride + at;
    for (int p = from; p < to; ++p)
        if (mask[p] != 0) *out++ = p << 8 | mask[p];
    if (tid == 0) sel_counts[first] = total;
}

#if __CUDA_ARCH__ >= 800
static_assert(GqaFaLayout<256>::BYTES == 48 * 1024, "PREFILL_ATTN_SHARED in qwen4exp.rs");

// Grid: (ceil(count / 8), kv_heads, 1), Block: 256, dynamic shared memory: `PREFILL_ATTN_SHARED`.
extern "C" __global__ void __launch_bounds__(256, 1) q4e_attend_dense(
    const float *q, const kv_f16 *k_cache, const kv_f16 *v_cache, float *out, int heads,
    int kv_heads, int start_pos, int count, float scale) {
    gqa_attend_prefill_mma_impl<256, 8>(q, k_cache, v_cache, out, heads, kv_heads, start_pos,
                                        count, 0x7fffffff, 0, 0, scale);
}

// Same grid; attends the pools listed by `q4e_merge_pools`.
extern "C" __global__ void __launch_bounds__(256, 1) q4e_attend_pooled(
    const float *q, const kv_f16 *k_cache, const kv_f16 *v_cache, float *out, int heads,
    int kv_heads, int start_pos, int count, float scale, const int *pools,
    const int *pool_count, int pool_stride) {
    gqa_attend_prefill_mma_impl<256, 8, true>(q, k_cache, v_cache, out, heads, kv_heads,
                                              start_pos, count, 0x7fffffff, 0, 0, scale, pools,
                                              pool_count, pool_stride);
}
#endif
