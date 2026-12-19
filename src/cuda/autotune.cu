// Standalone NVRTC CUDA kernels for Living Model Phase 2 (zero external headers).

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h));
    return v;
}

extern "C" __global__ void autotune_accum_energy_f32(
    const float* __restrict__ x,
    int count,
    int cols,
    float* __restrict__ acc
) {
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= cols) {
        return;
    }
    float sum = 0.0f;
    for (int t = 0; t < count; ++t) {
        float v = x[(size_t)t * (size_t)cols + (size_t)c];
        float sq = v * v;
        if (sq == sq && sq <= 3.402823466e38f) {
            sum += sq;
        }
    }
    acc[c] += sum;
}

extern "C" __global__ void autotune_accum_moe_hits_u32(
    const int* __restrict__ ids,
    int total_sel,
    int n_experts,
    unsigned int* __restrict__ hits
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < total_sel) {
        int e = ids[i];
        if (e >= 0 && e < n_experts) {
            atomicAdd(&hits[e], 1u);
        }
    }
}

extern "C" __global__ void bit1_gather_blocks_f32(
    const float* __restrict__ x_in,
    int count,
    int full_cols,
    const unsigned short* __restrict__ blocks,
    int n_blocks,
    float* __restrict__ x_out
) {
    size_t out_cols = (size_t)n_blocks * 256u;
    size_t total = (size_t)count * out_cols;
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total) {
        return;
    }
    size_t t = idx / out_cols;
    size_t rem = idx - t * out_cols;
    size_t b = rem >> 8;
    size_t k = rem & 255u;
    size_t src_col = ((size_t)blocks[b] << 8) + k;
    x_out[idx] = (src_col < (size_t)full_cols) ? x_in[t * (size_t)full_cols + src_col] : 0.0f;
}

extern "C" __global__ void bit1_matmul_add_f32(
    const unsigned char* __restrict__ signs,
    const unsigned short* __restrict__ row_scales,
    const unsigned short* __restrict__ col_scales,
    const float* __restrict__ x,
    int count,
    int cols,
    int rows,
    float* __restrict__ y,
    int accumulate
) {
    int warp_id = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31u);
    size_t pair_idx = (size_t)blockIdx.x * 8u + (size_t)warp_id;
    size_t total_pairs = (size_t)count * (size_t)rows;
    if (pair_idx >= total_pairs) {
        return;
    }

    size_t t = pair_idx / (size_t)rows;
    size_t r = pair_idx - t * (size_t)rows;
    int n_blocks = cols >> 8;
    size_t row_sign_base = r * (size_t)(cols >> 3);
    size_t x_tok_base = t * (size_t)cols;
    size_t row_scale_base = r * (size_t)n_blocks;

    float row_acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        unsigned char sb = signs[row_sign_base + (size_t)b * 32u + (size_t)lane];
        size_t c_base = ((size_t)b << 8) + ((size_t)lane << 3);

        float lane_sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float xv = x[x_tok_base + c_base + (size_t)k] * f16_to_f32(col_scales[c_base + (size_t)k]);
            float sv = ((sb >> k) & 1u) ? xv : -xv;
            lane_sum += sv;
        }

        lane_sum += __shfl_down_sync(0xffffffffu, lane_sum, 16);
        lane_sum += __shfl_down_sync(0xffffffffu, lane_sum, 8);
        lane_sum += __shfl_down_sync(0xffffffffu, lane_sum, 4);
        lane_sum += __shfl_down_sync(0xffffffffu, lane_sum, 2);
        lane_sum += __shfl_down_sync(0xffffffffu, lane_sum, 1);

        if (lane == 0) {
            float r_scale = f16_to_f32(row_scales[row_scale_base + (size_t)b]);
            row_acc = fmaf(lane_sum, r_scale, row_acc);
        }
    }

    if (lane == 0) {
        size_t y_idx = t * (size_t)rows + r;
        if (accumulate != 0) {
            y[y_idx] += row_acc;
        } else {
            y[y_idx] = row_acc;
        }
    }
}

extern "C" __global__ void autotune_silu_mul_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

extern "C" __global__ void autotune_gelu_mul_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        float g = gate[i];
        float inner = 0.7978845608f * (g + 0.044715f * g * g * g);
        gate[i] = 0.5f * g * (1.0f + tanhf(inner)) * up[i];
    }
}

extern "C" __global__ void autotune_axpy_f32(
    const float* __restrict__ src,
    float alpha,
    float* __restrict__ dst,
    int n
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        dst[i] = fmaf(alpha, src[i], dst[i]);
    }
}
