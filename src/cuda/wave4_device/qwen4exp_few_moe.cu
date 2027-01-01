// MoE experts of 1 to 4 tokens (decode and MTP verification) on int8 tensor cores.
//
// Tokens that picked the same expert share one pass over its weights: `q4e_few_moe_group` lists
// the distinct experts, and each block multiplies one of them by all 4 tokens, which is one MMA.
// As in qwen4exp_few.cu, a token gets the same bits whatever the others picked.
// Appended after qwen4exp_few.cu and qwen4exp_int8_moe.cu, whose `q4e_i8_unpack` it uses.

// groups[g]: expert (-1: none), per token its selection (-1: the token did not pick it), then 1 if
// the CPU computes the expert. After the `n_sel` groups, the same flag for every selection.
#define FEW_GROUP_INTS 8
#define FEW_ON_CPU 5
// groups[g][FEW_ADMIT] = 1: the kernels read the expert from RAM and leave it in its new slot.
#define FEW_ADMIT 6

// The VRAM cache of one layer's experts (`FewMoe::cache` in qwen4exp.rs), by gate, up and down.
struct FewCache {
    u64 *ptrs[3];   // [n_expert]: a VRAM slot, or the expert's place in RAM
    u64 *zptrs[3];  // the same with `zero` for experts in RAM; null without CPU experts
    u64 ram[3];     // expert 0 in RAM
    u64 bytes[3];   // per expert
    u64 n_expert;   // <= 256
    u64 zero;
    float *score;   // [n_expert]: how often each expert was picked, older picks counting less
    unsigned int *stats;  // selections found in VRAM, all selections
};

// What one more token takes off the weight of earlier picks.
#define FEW_SCORE_DECAY 0.99f

// ids[n_sel], `k_used` per token. With `cold_ptrs` (`OffloadTensor::bell_ptrs`, where experts
// outside VRAM are `zero` or null), the GPU reads `gpu_share` / 256 of the distinct experts
// outside VRAM itself, through PCIe, and leaves the others to the CPU: together they get more out
// of the host's memory than either alone.
// With `cache`, the experts the GPU reads also take the slots of the least used ones, so that
// each is read once and not again by a later swap. One block; n_sel <= 32.
extern "C" __global__ void q4e_few_moe_group(const int *__restrict__ ids, int *__restrict__ groups,
                                             int n_sel, int k_used,
                                             const u64 *__restrict__ cold_ptrs, u64 zero,
                                             int gpu_share, const FewCache *cache_at) {
    // Selections are bits: of `leads`, the first of each distinct expert; of `colds`, those
    // among them outside VRAM; of `hits`, all those in VRAM.
    __shared__ int first_of[256];
    __shared__ unsigned int leads, colds, hits;
    __shared__ float score[256];
    __shared__ unsigned long long victim[32];
    const int tid = threadIdx.x;
    FewCache cache;
    int n_expert = 0;
    if (cache_at) {
        cache = *cache_at;
        n_expert = (int)cache.n_expert;
    }
    first_of[tid] = 256;
    if (tid < 32) victim[tid] = ~0ull;
    if (tid == 0) leads = colds = hits = 0;
    bool in_vram = false;
    if (tid < n_expert) {
        // 0.99 to the power of 1 to 4 tokens.
        float keep = FEW_SCORE_DECAY;
        for (int i = k_used; i < n_sel; i += k_used) keep *= FEW_SCORE_DECAY;
        score[tid] = cache.score[tid] * keep;
        in_vram = cache.ptrs[0][tid] != cache.ram[0] + tid * cache.bytes[0];
    }
    int e = -1;
    bool is_cold = false;
    if (tid < n_sel) {
        e = ids[tid];
        is_cold = cache_at ? cache.ptrs[0][e] == cache.ram[0] + e * cache.bytes[0]
                           : cold_ptrs && (cold_ptrs[e] == zero || cold_ptrs[e] == 0);
#pragma unroll
        for (int i = 0; i < FEW_GROUP_INTS; i++) groups[tid * FEW_GROUP_INTS + i] = -1;
    }
    __syncthreads();
    if (tid < n_sel) {
        atomicMin(&first_of[e], tid);
        if (cache_at) atomicAdd(&score[e], 1.0f);
        if (!is_cold) atomicOr(&hits, 1u << tid);
    }
    __syncthreads();
    const int first = tid < n_sel ? first_of[e] : 0;
    if (tid < n_sel && first == tid) {
        atomicOr(&leads, 1u << tid);
        if (is_cold) atomicOr(&colds, 1u << tid);
    }
    __syncthreads();
    const unsigned int before = (1u << first) - 1;
    const int at = __popc(leads & before), cold_before = __popc(colds & before);
    const int n_gpu = (__popc(colds) * (gpu_share & 0xffff) + (gpu_share >> 16)) >> 8;
    if (cache_at) {
        // The `i`-th expert the GPU reads may take the place of the `i`-th least used one.
        unsigned long long key = ~0ull;
        if (in_vram && first_of[tid] == 256)
            key = ((unsigned long long)__float_as_uint(score[tid]) << 32) | tid;
        for (int i = 0; i < n_gpu; i++) {
            atomicMin(&victim[i], key);
            __syncthreads();
            if (victim[i] == key) key = ~0ull;
        }
        if (tid < n_expert) cache.score[tid] = score[tid];
        if (tid == 0) {
            cache.stats[0] += __popc(hits);
            cache.stats[1] += n_sel;
        }
    }
    if (tid >= n_sel) return;
    const int on_cpu = is_cold && cold_before >= n_gpu;
    int *g = groups + at * FEW_GROUP_INTS;
    if (first == tid) {
        g[0] = e;
        g[FEW_ON_CPU] = on_cpu;
        if (cache_at && is_cold && !on_cpu && victim[cold_before] != ~0ull) {
            const int out = (int)(victim[cold_before] & 0xffffffffu);
            if (score[e] > score[out]) {
                g[FEW_ADMIT] = 1;
#pragma unroll
                for (int t = 0; t < 3; t++) {
                    const u64 slot = cache.ptrs[t][out];
                    cache.ptrs[t][e] = slot;
                    cache.ptrs[t][out] = cache.ram[t] + out * cache.bytes[t];
                    if (cache.zptrs[t]) {
                        cache.zptrs[t][e] = slot;
                        cache.zptrs[t][out] = cache.zero;
                    }
                }
            }
        }
    }
    g[1 + tid / k_used] = tid;
    groups[n_sel * FEW_GROUP_INTS + tid] = on_cpu;
}

// Units of 256 values one warp multiplies. Every warp takes 16 rows: a down block has 8 of them,
// a gate+up block 4 that share 16 gate rows and 4 that share 16 up rows.
#define FEW_MOE_UNITS 2

// Waits for the weights once: reading them as they are needed costs far more than the products.
__device__ __forceinline__ void few_moe_load(char *dst, const u8 *src, int bytes, int thread,
                                             int threads) {
    for (int i = thread * 16; i < bytes; i += threads * 16) few_copy16(dst + i, src + i);
}

// Keeps weights that came from RAM in the expert's new slot.
__device__ __forceinline__ void few_moe_keep(u8 *dst, const char *src, int bytes, int thread,
                                             int threads) {
    for (int i = thread * 16; i < bytes; i += threads * 16)
        *(int4 *)(dst + i) = *(const int4 *)(src + i);
}

// 16 rows of `row_bytes` at `w` (shared memory), units [0, FEW_MOE_UNITS), times the 4 tokens at
// `x`: rows g and g + 8 for token t of lane (g, t).
template <int KIND>
__device__ __forceinline__ void few_moe_rows(const u8 *w, int row_bytes, const int4 *x, int lane,
                                             float (&sum)[2]) {
    constexpr bool HALVES = Q4eI8Kind<KIND>::half_scales;
    constexpr int bs = Q4eI8Kind<KIND>::bytes;
    const int t = lane & 3;
    const u8 *p[2] = {w + (lane >> 2) * row_bytes, w + ((lane >> 2) + 8) * row_bytes};
#pragma unroll 1
    for (int unit = 0; unit < FEW_MOE_UNITS; unit++) {
        FewX xv;
        few_load_x(xv, x + unit * FEW_UNIT_INT4, lane);
        float part[2] = {0.0f, 0.0f};
#pragma unroll
        for (int s = 0; s < 8; s++) {
            unsigned int a[2][2];
            float scale[2], minimum[2];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                int at0, at1;
                q4e_i8_unpack<KIND>(p[r] + unit * bs, s, t, a[r][0], a[r][1], at0, at1, scale[r],
                                    minimum[r]);
            }
            const unsigned int b0 = (unsigned int)few_part(xv.codes[s >> 1], 2 * (s & 1)),
                               b1 = (unsigned int)few_part(xv.codes[s >> 1], 2 * (s & 1) + 1);
#pragma unroll
            for (int h = 0; h < (HALVES ? 2 : 1); h++) {
                // Lanes t = 0, 1 hold the first 16 values, which have a scale of their own.
                const unsigned int keep = !HALVES || (t >> 1) == h ? ~0u : 0u;
                int dot[4] = {0, 0, 0, 0};
                residual_mma_group<12>(a[0][0] & keep, a[1][0] & keep, a[0][1] & keep,
                                       a[1][1] & keep, b0, b1, dot);
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const float c =
                        HALVES ? __shfl_sync(~0u, scale[r], (lane & ~3) + 2 * h) : scale[r];
                    part[r] += c * (float)(256 * dot[2 * r] + dot[2 * r + 1]);
                }
            }
            if (KIND == 12) {
                const int sums = few_part(xv.sums[s >> 2], s & 3);
                const float total = (float)(256 * (int)(short)sums + (sums >> 16));
                part[0] -= minimum[0] * total;
                part[1] -= minimum[1] * total;
            }
        }
        sum[0] += xv.scale * part[0];
        sum[1] += xv.scale * part[1];
    }
}

// acts[g][token][row] = silu(gate) * up. `ptrs`: `gate` and `up` are tables with one pointer per
// expert. `x`: 2048 values per token.
// Grid: (rows / 16, n_sel, 1).
template <int KIND>
__device__ __forceinline__ void few_moe_gate_up(const void *gate, const void *up, int ptrs,
                                                const int4 *x, float *acts, int rows,
                                                const int *groups, const FewCache *cache) {
    constexpr int UNITS = 4 * FEW_MOE_UNITS, ROW = UNITS * Q4eI8Kind<KIND>::bytes;
    const int g = blockIdx.y, expert = groups[g * FEW_GROUP_INTS];
    if (expert < 0 || groups[g * FEW_GROUP_INTS + FEW_ON_CPU]) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, side = warp >> 2;
    const void *whole = side ? up : gate;
    const u8 *w = ptrs ? ((const u8 *const *)whole)[expert]
                       : (const u8 *)whole + (u64)expert * rows * ROW;
    __shared__ __align__(16) char weights[2][16 * ROW];
    __shared__ float parts[8][2][32];
    const u64 part = (u64)blockIdx.x * 16 * ROW;
    const bool admit = cache && groups[g * FEW_GROUP_INTS + FEW_ADMIT] == 1;
    u8 *slot = (u8 *)w + part;
    if (admit) w = (const u8 *)(cache->ram[side] + expert * cache->bytes[side]);
    few_moe_load(weights[side], w + part, 16 * ROW, threadIdx.x & 127, 128);
    asm volatile("cp.async.wait_all;");
    __syncthreads();
    if (admit) few_moe_keep(slot, weights[side], 16 * ROW, threadIdx.x & 127, 128);
    const int unit = (warp & 3) * FEW_MOE_UNITS;
    float sum[2] = {0.0f, 0.0f};
    few_moe_rows<KIND>((const u8 *)weights[side] + unit * Q4eI8Kind<KIND>::bytes, ROW,
                       x + unit * FEW_UNIT_INT4, lane, sum);
    parts[warp][0][lane] = sum[0];
    parts[warp][1][lane] = sum[1];
    __syncthreads();
    if (warp > 1) return;
    const float v = parts[0][warp][lane] + parts[1][warp][lane] + parts[2][warp][lane]
        + parts[3][warp][lane];
    const float u = parts[4][warp][lane] + parts[5][warp][lane] + parts[6][warp][lane]
        + parts[7][warp][lane];
    const int token = lane & 3, row = blockIdx.x * 16 + 8 * warp + (lane >> 2);
    acts[((u64)g * FEW_TOKENS + token) * rows + row] =
        groups[g * FEW_GROUP_INTS + 1 + token] < 0 ? 0.0f : v / (1.0f + expf(-v)) * u;
}

// y[selection][row], with `x` (512 values per token) packed per group.
// Grid: (rows / 128, n_sel, 1).
template <int KIND>
__device__ __forceinline__ void few_moe_down(const void *down, int ptrs, const int4 *x,
                                             float *y, int rows, const int *groups,
                                             const FewCache *cache) {
    constexpr int ROW = FEW_MOE_UNITS * Q4eI8Kind<KIND>::bytes;
    const int g = blockIdx.y, expert = groups[g * FEW_GROUP_INTS];
    if (expert < 0) return;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const u8 *w = ptrs ? ((const u8 *const *)down)[expert]
                       : (const u8 *)down + (u64)expert * rows * ROW;
    __shared__ __align__(16) char weights[128 * ROW];
    float sum[2] = {0.0f, 0.0f};
    if (!groups[g * FEW_GROUP_INTS + FEW_ON_CPU]) {
        const u64 part = (u64)blockIdx.x * 128 * ROW;
        const bool admit = cache && groups[g * FEW_GROUP_INTS + FEW_ADMIT] == 1;
        u8 *slot = (u8 *)w + part;
        if (admit) w = (const u8 *)(cache->ram[2] + expert * cache->bytes[2]);
        few_moe_load(weights, w + part, 128 * ROW, threadIdx.x, 256);
        asm volatile("cp.async.wait_all;");
        __syncthreads();
        if (admit) few_moe_keep(slot, weights, 128 * ROW, threadIdx.x, 256);
        few_moe_rows<KIND>((const u8 *)weights + warp * 16 * ROW, ROW,
                           x + (u64)g * FEW_MOE_UNITS * FEW_UNIT_INT4, lane, sum);
    }
    const int sel = groups[g * FEW_GROUP_INTS + 1 + (lane & 3)];
    if (sel < 0) return;
    const int row = blockIdx.x * 128 + warp * 16 + (lane >> 2);
    y[(u64)sel * rows + row] = sum[0];
    y[(u64)sel * rows + row + 8] = sum[1];
}

#define FEW_MOE_KERNELS(KIND)                                                                      \
    extern "C" __global__ void __launch_bounds__(256) q4e_few_moe_gate_up_##KIND(                 \
        const void *gate, const void *up, int ptrs, const int4 *__restrict__ x,         \
        float *__restrict__ acts, int rows, const int *__restrict__ groups,\
        const FewCache *cache) {                     \
        few_moe_gate_up<KIND>(gate, up, ptrs, x, acts, rows, groups, cache);                       \
    }                                                                                             \
    extern "C" __global__ void __launch_bounds__(256) q4e_few_moe_down_##KIND(                    \
        const void *down, int ptrs, const int4 *__restrict__ x, float *__restrict__ y,  \
        int rows, const int *__restrict__ groups,\
        const FewCache *cache) {                                               \
        few_moe_down<KIND>(down, ptrs, x, y, rows, groups, cache);                                 \
    }
FEW_MOE_KERNELS(8)
FEW_MOE_KERNELS(12)
FEW_MOE_KERNELS(16)
FEW_MOE_KERNELS(17)
FEW_MOE_KERNELS(19)
FEW_MOE_KERNELS(21)
FEW_MOE_KERNELS(23)
FEW_MOE_KERNELS(29)
