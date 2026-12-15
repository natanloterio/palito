// Blackwell sm_120a CUDA kernels for native MXFP4 (E2M1 + UE8M0 block-32 scales)
// Grouped MoE with device-resident Indirect ExpertSlotDesc Table.
// Standalone NVRTC translation unit (zero host header dependencies).

typedef unsigned char mx_u8;
typedef unsigned short mx_u16;
typedef unsigned int mx_u32;
typedef unsigned long long mx_u64;

#define TIER_VRAM_HOT   0u
#define TIER_VRAM_LRU   1u
#define TIER_UVA_PINNED 2u
#define TIER_CPU_COLD   3u

#define CODEC_NVFP4_BLK16 20u
#define CODEC_MXFP4_BLK32 21u

#define MXFP4_MAX_GROUPS 64
#define MXFP4_MAX_GROUP_M 8

// Exact 56-byte device layout matching `#[repr(C)] pub struct ExpertSlotDesc` in `src/cuda/moe_cache.rs`.
struct __align__(8) ExpertSlotDesc {
    mx_u64 gate_q;
    mx_u64 up_q;
    mx_u64 down_q;
    mx_u64 gate_sf;
    mx_u64 up_sf;
    mx_u64 down_sf;
    mx_u8  codec_id;
    mx_u8  tier_flag;
    mx_u8  _pad[6];
};

// ============================================================================
// 0. Low-Level Primitives (sm_120a Hardware PTX + Portable Fallbacks)
// ============================================================================

// Single-shift UE8M0 scale decode: maps exponent byte e in 0..=254 to 2^(e - 127) (0 -> +0.0f).
__device__ __forceinline__ float ue8m0_to_float(mx_u8 e) {
    return __uint_as_float((mx_u32)e << 23);
}

__device__ __forceinline__ mx_u32 cvt_e2m1x2_to_f16x2(mx_u32 pair_byte) {
#if __CUDA_ARCH__ >= 1200
    mx_u32 out;
    asm("{\n"
        ".reg .b8 b;\n"
        "cvt.u8.u32 b, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b;\n"
        "}\n"
        : "=r"(out)
        : "r"(pair_byte));
    return out;
#else
    const mx_u32 lut[8] = {
        0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u
    };
    mx_u32 lo_nib = pair_byte & 0xFu;
    mx_u32 hi_nib = (pair_byte >> 4) & 0xFu;
    mx_u32 lo_f16 = lut[lo_nib & 7u] | ((lo_nib & 8u) << 12);
    mx_u32 hi_f16 = lut[hi_nib & 7u] | ((hi_nib & 8u) << 12);
    return lo_f16 | (hi_f16 << 16);
#endif
}

__device__ __forceinline__ float2 unpack_f16x2(mx_u32 packed) {
    float lo, hi;
    asm("{.reg .f16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h;}"
        : "=f"(lo), "=f"(hi)
        : "r"(packed));
    return make_float2(lo, hi);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// Dot product of 32 packed E2M1 weights (uint4 = 16 bytes) with 32 f32 activations (8 * float4).
__device__ __forceinline__ float mxfp4_dot32_f32(uint4 q4, const float4* __restrict__ xr4) {
    mx_u32 words[4] = {q4.x, q4.y, q4.z, q4.w};
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        mx_u32 qw = words[w];
        float4 xv0 = xr4[w * 2];
        float4 xv1 = xr4[w * 2 + 1];
        float2 w0 = unpack_f16x2(cvt_e2m1x2_to_f16x2(qw & 0xFFu));
        float2 w1 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qw >> 8) & 0xFFu));
        float2 w2 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qw >> 16) & 0xFFu));
        float2 w3 = unpack_f16x2(cvt_e2m1x2_to_f16x2((qw >> 24) & 0xFFu));
        sum = fmaf(w0.x, xv0.x, fmaf(w0.y, xv0.y, fmaf(w1.x, xv0.z, fmaf(w1.y, xv0.w, sum))));
        sum = fmaf(w2.x, xv1.x, fmaf(w2.y, xv1.y, fmaf(w3.x, xv1.z, fmaf(w3.y, xv1.w, sum))));
    }
    return sum;
}

// ============================================================================
// 1. Utility: CudaGraph-safe FP32 zeroing kernel
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 4)
mxfp4_zero_f32(float* __restrict__ dst, int n) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) {
        dst[idx] = 0.0f;
    }
}

// ============================================================================
// 2. Indirect MXFP4 Grouped MoE: Gate + Up + Inline SwiGLU
//    - Reads per-expert pointers from `slot_table[e]` (zero baked pointers -> CudaGraph safe).
//    - Schedules cold UVA CTAs (`tier_flag == TIER_UVA_PINNED`) first in `blockIdx.y`
//      to overlap PCIe 5.0 reads with GDDR7 hot-expert warps.
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 4)
mxfp4_moe_grouped_indirect_gate_up_swiglu(
    const ExpertSlotDesc* __restrict__ slot_table,
    const float* __restrict__ x,          // [m_tokens, d_model]
    const int* __restrict__ expert_ids,   // [m_tokens * top_k]
    float* __restrict__ inter_out,        // [m_tokens * top_k, inter_dim]
    int inter_dim,
    int d_model,
    int m_tokens,
    int top_k)
{
    __shared__ int s_raw_exp[MXFP4_MAX_GROUPS];
    __shared__ int s_raw_cnt[MXFP4_MAX_GROUPS];
    __shared__ int s_raw_assign[MXFP4_MAX_GROUPS][MXFP4_MAX_GROUP_M];
    __shared__ ExpertSlotDesc s_raw_desc[MXFP4_MAX_GROUPS];
    __shared__ int s_order[MXFP4_MAX_GROUPS];
    __shared__ int s_num_u;

    const int total_assigns = m_tokens * top_k;
    if (threadIdx.x == 0) {
        int raw_nu = 0;
        for (int a = 0; a < total_assigns; ++a) {
            int e = expert_ids[a];
            if (e < 0) continue;
            int found = -1;
            for (int u = 0; u < raw_nu; ++u) {
                if (s_raw_exp[u] == e && s_raw_cnt[u] < MXFP4_MAX_GROUP_M) {
                    found = u;
                    break;
                }
            }
            if (found < 0) {
                if (raw_nu >= MXFP4_MAX_GROUPS) continue;
                const ExpertSlotDesc d = slot_table[e];
                if (d.tier_flag == TIER_CPU_COLD
                    || d.gate_q == 0ull
                    || d.up_q == 0ull
                    || d.gate_sf == 0ull
                    || d.up_sf == 0ull)
                {
                    continue;
                }
                found = raw_nu++;
                s_raw_exp[found] = e;
                s_raw_cnt[found] = 0;
                s_raw_desc[found] = d;
            }
            int c = s_raw_cnt[found];
            s_raw_assign[found][c] = a;
            s_raw_cnt[found] = c + 1;
        }
        // Schedule TIER_UVA_PINNED CTAs first in blockIdx.y to overlap PCIe 5.0 latency
        // with GDDR7 hot-expert warps (using SMEM-cached descriptors, zero TOCTOU).
        int out_idx = 0;
        for (int u = 0; u < raw_nu; ++u) {
            if (s_raw_desc[u].tier_flag == TIER_UVA_PINNED) {
                s_order[out_idx++] = u;
            }
        }
        for (int u = 0; u < raw_nu; ++u) {
            if (s_raw_desc[u].tier_flag != TIER_UVA_PINNED) {
                s_order[out_idx++] = u;
            }
        }
        s_num_u = out_idx;
    }
    __syncthreads();

    const int ord = (int)blockIdx.y;
    if (ord >= s_num_u) return;

    const int warp_id = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int row = (int)blockIdx.x * 8 + warp_id;
    if (row >= inter_dim) return;

    const int u = s_order[ord];
    const int cnt = s_raw_cnt[u];
    const ExpertSlotDesc desc = s_raw_desc[u];

    float g_acc[MXFP4_MAX_GROUP_M];
    float u_acc[MXFP4_MAX_GROUP_M];
    #pragma unroll
    for (int i = 0; i < MXFP4_MAX_GROUP_M; ++i) {
        g_acc[i] = 0.0f;
        u_acc[i] = 0.0f;
    }

    const int num_vec32 = d_model >> 5;
    const mx_u8* g_row_q = reinterpret_cast<const mx_u8*>(desc.gate_q) + (mx_u64)row * (d_model >> 1);
    const mx_u8* g_row_sf = reinterpret_cast<const mx_u8*>(desc.gate_sf) + (mx_u64)row * num_vec32;
    const mx_u8* u_row_q = reinterpret_cast<const mx_u8*>(desc.up_q) + (mx_u64)row * (d_model >> 1);
    const mx_u8* u_row_sf = reinterpret_cast<const mx_u8*>(desc.up_sf) + (mx_u64)row * num_vec32;

    const uint4* g_q4 = reinterpret_cast<const uint4*>(g_row_q);
    const uint4* u_q4 = reinterpret_cast<const uint4*>(u_row_q);

    for (int v = lane; v < num_vec32; v += 32) {
        uint4 gq = g_q4[v];
        uint4 uq = u_q4[v];
        float gsf = ue8m0_to_float(g_row_sf[v]);
        float usf = ue8m0_to_float(u_row_sf[v]);

        for (int i = 0; i < cnt; ++i) {
            int tok = s_raw_assign[u][i] / top_k;
            const float4* xr4 = reinterpret_cast<const float4*>(x + (mx_u64)tok * d_model + v * 32);
            g_acc[i] = fmaf(mxfp4_dot32_f32(gq, xr4), gsf, g_acc[i]);
            u_acc[i] = fmaf(mxfp4_dot32_f32(uq, xr4), usf, u_acc[i]);
        }
    }

    for (int i = 0; i < cnt; ++i) {
        float gv = g_acc[i];
        float uv = u_acc[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            gv += __shfl_down_sync(0xffffffffu, gv, off);
            uv += __shfl_down_sync(0xffffffffu, uv, off);
        }
        if (lane == 0) {
            inter_out[(mx_u64)s_raw_assign[u][i] * inter_dim + row] = silu_f32(gv) * uv;
        }
    }
}

// ============================================================================
// 3. Indirect MXFP4 Grouped MoE: Down Projection + Weighted Accumulation
//    - Reads per-expert pointers from `slot_table[e]`.
//    - Schedules cold UVA CTAs (`tier_flag == TIER_UVA_PINNED`) first in `blockIdx.y`.
//    - Accumulates weighted expert outputs into `y_out[tok, row]` via atomicAdd.
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 4)
mxfp4_moe_grouped_indirect_down_accum(
    const ExpertSlotDesc* __restrict__ slot_table,
    const float* __restrict__ inter_in,       // [m_tokens * top_k, inter_dim]
    const int* __restrict__ expert_ids,       // [m_tokens * top_k]
    const float* __restrict__ expert_weights, // [m_tokens * top_k]
    float* __restrict__ y_out,                // [m_tokens, d_model] (zeroed prior to launch)
    int d_model,
    int inter_dim,
    int m_tokens,
    int top_k)
{
    __shared__ int s_raw_exp[MXFP4_MAX_GROUPS];
    __shared__ int s_raw_cnt[MXFP4_MAX_GROUPS];
    __shared__ int s_raw_assign[MXFP4_MAX_GROUPS][MXFP4_MAX_GROUP_M];
    __shared__ ExpertSlotDesc s_raw_desc[MXFP4_MAX_GROUPS];
    __shared__ int s_order[MXFP4_MAX_GROUPS];
    __shared__ int s_num_u;

    const int total_assigns = m_tokens * top_k;
    if (threadIdx.x == 0) {
        int raw_nu = 0;
        for (int a = 0; a < total_assigns; ++a) {
            int e = expert_ids[a];
            if (e < 0) continue;
            int found = -1;
            for (int u = 0; u < raw_nu; ++u) {
                if (s_raw_exp[u] == e && s_raw_cnt[u] < MXFP4_MAX_GROUP_M) {
                    found = u;
                    break;
                }
            }
            if (found < 0) {
                if (raw_nu >= MXFP4_MAX_GROUPS) continue;
                const ExpertSlotDesc d = slot_table[e];
                if (d.tier_flag == TIER_CPU_COLD || d.down_q == 0ull || d.down_sf == 0ull) {
                    continue;
                }
                found = raw_nu++;
                s_raw_exp[found] = e;
                s_raw_cnt[found] = 0;
                s_raw_desc[found] = d;
            }
            int c = s_raw_cnt[found];
            s_raw_assign[found][c] = a;
            s_raw_cnt[found] = c + 1;
        }
        int out_idx = 0;
        for (int u = 0; u < raw_nu; ++u) {
            if (s_raw_desc[u].tier_flag == TIER_UVA_PINNED) {
                s_order[out_idx++] = u;
            }
        }
        for (int u = 0; u < raw_nu; ++u) {
            if (s_raw_desc[u].tier_flag != TIER_UVA_PINNED) {
                s_order[out_idx++] = u;
            }
        }
        s_num_u = out_idx;
    }
    __syncthreads();

    const int ord = (int)blockIdx.y;
    if (ord >= s_num_u) return;

    const int warp_id = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int row = (int)blockIdx.x * 8 + warp_id;
    if (row >= d_model) return;

    const int u = s_order[ord];
    const int cnt = s_raw_cnt[u];
    const ExpertSlotDesc desc = s_raw_desc[u];

    float d_acc[MXFP4_MAX_GROUP_M];
    #pragma unroll
    for (int i = 0; i < MXFP4_MAX_GROUP_M; ++i) {
        d_acc[i] = 0.0f;
    }

    const int num_vec32 = inter_dim >> 5;
    const mx_u8* d_row_q = reinterpret_cast<const mx_u8*>(desc.down_q) + (mx_u64)row * (inter_dim >> 1);
    const mx_u8* d_row_sf = reinterpret_cast<const mx_u8*>(desc.down_sf) + (mx_u64)row * num_vec32;
    const uint4* d_q4 = reinterpret_cast<const uint4*>(d_row_q);

    for (int v = lane; v < num_vec32; v += 32) {
        uint4 dq = d_q4[v];
        float dsf = ue8m0_to_float(d_row_sf[v]);

        for (int i = 0; i < cnt; ++i) {
            int assign = s_raw_assign[u][i];
            const float4* hr4 = reinterpret_cast<const float4*>(inter_in + (mx_u64)assign * inter_dim + v * 32);
            d_acc[i] = fmaf(mxfp4_dot32_f32(dq, hr4), dsf, d_acc[i]);
        }
    }

    for (int i = 0; i < cnt; ++i) {
        float val = d_acc[i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, off);
        }
        if (lane == 0) {
            int assign = s_raw_assign[u][i];
            int tok = assign / top_k;
            float prob = expert_weights[assign];
            if (prob != 0.0f) {
                atomicAdd(&y_out[(mx_u64)tok * d_model + row], val * prob);
            }
        }
    }
}
