//! Native CUDA ViT encoder for Qwen2 / Qwen2.5 / Qwen3-VL vision projectors.
//!
//! Executes RGB bicubic resize + normalization, merged Conv2D patch embedding,
//! bilinear 2D position embeddings, LayerNorm / RMSNorm, FP16-weight Tensor Core
//! (`mma.sync.aligned.m16n8k16`) GEMMs (with scalar fallback for pre-SM80 GPUs),
//! Qwen 2D vision M-RoPE, shared-memory-tiled online-softmax bidirectional
//! multi-head attention, Deepstack mergers, and the spatial merger MLP entirely
//! on [`GpuRuntime`]'s shared `CudaContext` and a dedicated
//! `CU_STREAM_NON_BLOCKING` stream.
//!
//! Checks [`CancelFlag`] between every transformer block so Kill Switch aborts
//! cleanly without leaving CUDA stream errors.

use std::sync::{Arc, Mutex};

use cudarc::{
    driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, sys},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use half::f16;

use crate::{
    Error, Result,
    manager::GpuRuntime,
    slots::CancelFlag,
    vision::{
        EncodedImage, ImageData, VisionMetadata, VisionQkvWeights, VisionWeights,
        ops::FfnOp,
        preproc::smart_resize_qwen_vl,
    },
};

const MAX_HEAD_DIM: usize = 256;
const TILED_ATTN_MAX_HEAD_DIM: usize = 128;

const VIT_CUDA_SOURCE: &str = r#"
extern "C" {

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float v;
    asm("cvt.f32.f16 %0, %1;" : "=f"(v) : "h"(h));
    return v;
}

__device__ __forceinline__ unsigned int pack_f16x2(float a, float b) {
    unsigned int out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ double cubic_weight(double x) {
    const double A = -0.5;
    x = fabs(x);
    if (x < 1.0) {
        return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    } else if (x < 2.0) {
        return (((A * x - 5.0 * A) * x + 8.0 * A) * x) - 4.0 * A;
    } else {
        return 0.0;
    }
}

__device__ __forceinline__ float apply_act(int op, float x) {
    if (op == 0) {
        return 0.5f * x * (1.0f + tanhf(0.7978846f * x * (1.0f + 0.044715f * x * x)));
    } else if (op == 1) {
        return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    } else if (op == 2) {
        return x / (1.0f + expf(-1.702f * x));
    } else {
        return x / (1.0f + expf(-x));
    }
}

// Direct RGB u8 [H, W, 3] -> normalized CHW f32 [3, H, W] (when no resize is needed).
__global__ void vit_rgb_to_norm_chw(
    const unsigned char* __restrict__ rgb,
    float* __restrict__ chw,
    int plane,
    float m0, float m1, float m2,
    float is0, float is1, float is2
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= plane) return;
    const float inv255 = 1.0f / 255.0f;
    int base = idx * 3;
    chw[idx]             = ((float)rgb[base + 0] * inv255 - m0) * is0;
    chw[plane + idx]     = ((float)rgb[base + 1] * inv255 - m1) * is1;
    chw[2 * plane + idx] = ((float)rgb[base + 2] * inv255 - m2) * is2;
}

// Separable Pillow-style Catmull-Rom bicubic resize: horizontal pass [in_h, in_w, 3] u8 -> [in_h, out_w, 3] f32.
__global__ void vit_resize_horiz_bicubic(
    const unsigned char* __restrict__ rgb,
    float* __restrict__ horiz,
    int in_w, int in_h, int out_w
) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int y  = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= out_w || y >= in_h) return;

    double scale = (double)in_w / (double)out_w;
    double filter_scale = scale > 1.0 ? scale : 1.0;
    double ss = 2.0 * filter_scale;
    double center = ((double)dx + 0.5) * scale;
    int xmin = (int)floor(center - ss + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = (int)floor(center + ss + 0.5);
    if (xmax > in_w) xmax = in_w;

    double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0;
    double wsum = 0.0;
    int row_base = y * in_w * 3;
    for (int sx = xmin; sx < xmax; ++sx) {
        double dist = ((double)sx + 0.5 - center) / filter_scale;
        double w = cubic_weight(dist);
        wsum += w;
        int p = row_base + sx * 3;
        acc0 += (double)rgb[p + 0] * w;
        acc1 += (double)rgb[p + 1] * w;
        acc2 += (double)rgb[p + 2] * w;
    }
    double inv = (wsum != 0.0) ? (1.0 / wsum) : 0.0;
    int out_base = (y * out_w + dx) * 3;
    horiz[out_base + 0] = (float)(acc0 * inv);
    horiz[out_base + 1] = (float)(acc1 * inv);
    horiz[out_base + 2] = (float)(acc2 * inv);
}

// Separable bicubic resize: vertical pass + u8 round/clamp + CHW normalize [in_h, out_w, 3] f32 -> [3, out_h, out_w] f32.
__global__ void vit_resize_vert_bicubic_norm_chw(
    const float* __restrict__ horiz,
    float* __restrict__ chw,
    int in_h, int out_w, int out_h,
    float m0, float m1, float m2,
    float is0, float is1, float is2
) {
    int dx = blockIdx.x * blockDim.x + threadIdx.x;
    int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= out_w || dy >= out_h) return;

    double scale = (double)in_h / (double)out_h;
    double filter_scale = scale > 1.0 ? scale : 1.0;
    double ss = 2.0 * filter_scale;
    double center = ((double)dy + 0.5) * scale;
    int ymin = (int)floor(center - ss + 0.5);
    if (ymin < 0) ymin = 0;
    int ymax = (int)floor(center + ss + 0.5);
    if (ymax > in_h) ymax = in_h;

    double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0;
    double wsum = 0.0;
    for (int sy = ymin; sy < ymax; ++sy) {
        double dist = ((double)sy + 0.5 - center) / filter_scale;
        double w = cubic_weight(dist);
        wsum += w;
        int p = (sy * out_w + dx) * 3;
        acc0 += (double)horiz[p + 0] * w;
        acc1 += (double)horiz[p + 1] * w;
        acc2 += (double)horiz[p + 2] * w;
    }
    double inv = (wsum != 0.0) ? (1.0 / wsum) : 0.0;
    double v0 = floor(acc0 * inv + 0.5);
    double v1 = floor(acc1 * inv + 0.5);
    double v2 = floor(acc2 * inv + 0.5);
    v0 = v0 < 0.0 ? 0.0 : (v0 > 255.0 ? 255.0 : v0);
    v1 = v1 < 0.0 ? 0.0 : (v1 > 255.0 ? 255.0 : v1);
    v2 = v2 < 0.0 ? 0.0 : (v2 > 255.0 ? 255.0 : v2);

    const float inv255 = 1.0f / 255.0f;
    int plane = out_w * out_h;
    int idx = dy * out_w + dx;
    chw[idx]             = ((float)v0 * inv255 - m0) * is0;
    chw[plane + idx]     = ((float)v1 * inv255 - m1) * is1;
    chw[2 * plane + idx] = ((float)v2 * inv255 - m2) * is2;
}

// Extracts patches from CHW [3, out_h, out_w] directly in Qwen-VL spatial-merge block order.
__global__ void vit_extract_patches_merged(
    const float* __restrict__ chw,
    float* __restrict__ patches,
    int out_w, int out_h,
    int ps, int merge, int grid_w,
    int n_patches, int patch_dim
) {
    int total = n_patches * patch_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int dst_idx = idx / patch_dim;
    int k       = idx % patch_dim;

    int m2  = merge * merge;
    int tok = dst_idx / m2;
    int rem = dst_idx % m2;
    int ty  = tok / grid_w;
    int tx  = tok % grid_w;
    int dy  = rem / merge;
    int dx  = rem % merge;
    int py  = ty * merge + dy;
    int px  = tx * merge + dx;

    int ps2 = ps * ps;
    int c   = k / ps2;
    int rk  = k % ps2;
    int ky  = rk / ps;
    int kx  = rk % ps;

    int plane = out_w * out_h;
    patches[idx] = chw[c * plane + (py * ps + ky) * out_w + (px * ps + kx)];
}

// Adds bilinear-interpolated (align_corners = true) learned 2D position embeddings to merged hidden tokens.
__global__ void vit_add_pos_embd_bilinear(
    float* __restrict__ hidden,
    const float* __restrict__ pos_tbl,
    int side, int nx, int ny, int grid_w, int merge,
    int n_embd, int n_patches
) {
    int total = n_patches * n_embd;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int dst_idx = idx / n_embd;
    int d       = idx % n_embd;

    int m2  = merge * merge;
    int tok = dst_idx / m2;
    int rem = dst_idx % m2;
    int ty  = tok / grid_w;
    int tx  = tok % grid_w;
    int py  = ty * merge + (rem / merge);
    int px  = tx * merge + (rem % merge);

    if (side == nx && side == ny) {
        hidden[idx] += pos_tbl[(py * side + px) * n_embd + d];
        return;
    }

    float sy_scale = (ny > 1) ? ((float)(side - 1) / (float)(ny - 1)) : 0.0f;
    float sx_scale = (nx > 1) ? ((float)(side - 1) / (float)(nx - 1)) : 0.0f;
    float fy = (float)py * sy_scale;
    float fx = (float)px * sx_scale;
    int y0 = (int)floorf(fy);
    int x0 = (int)floorf(fx);
    if (y0 >= side) y0 = side - 1;
    if (x0 >= side) x0 = side - 1;
    int y1 = (y0 + 1 < side) ? (y0 + 1) : (side - 1);
    int x1 = (x0 + 1 < side) ? (x0 + 1) : (side - 1);
    float wy = fy - (float)y0;
    float wx = fx - (float)x0;

    float w00 = (1.0f - wy) * (1.0f - wx);
    float w01 = (1.0f - wy) * wx;
    float w10 = wy * (1.0f - wx);
    float w11 = wy * wx;

    float v00 = pos_tbl[(y0 * side + x0) * n_embd + d];
    float v01 = pos_tbl[(y0 * side + x1) * n_embd + d];
    float v10 = pos_tbl[(y1 * side + x0) * n_embd + d];
    float v11 = pos_tbl[(y1 * side + x1) * n_embd + d];
    hidden[idx] += w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11;
}

// Row-wise LayerNorm with f64 reduction (1 block of 256 threads per row).
__global__ void vit_layer_norm_rows(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int width,
    float eps,
    int has_weight,
    int has_bias
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* src = x + row * width;
    float* dst = out + row * width;

    __shared__ double sbuf[256];
    double sum = 0.0;
    for (int i = tid; i < width; i += 256) {
        sum += (double)src[i];
    }
    sbuf[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sbuf[tid] += sbuf[tid + s];
        __syncthreads();
    }
    float mean = (float)(sbuf[0] / (double)width);

    double var_sum = 0.0;
    for (int i = tid; i < width; i += 256) {
        double d = (double)(src[i] - mean);
        var_sum += d * d;
    }
    sbuf[tid] = var_sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sbuf[tid] += sbuf[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf((float)(sbuf[0] / (double)width) + eps);

    for (int i = tid; i < width; i += 256) {
        float v = (src[i] - mean) * inv;
        if (has_weight) v *= weight[i];
        if (has_bias)   v += bias[i];
        dst[i] = v;
    }
}

// Row-wise RMSNorm with f64 reduction (1 block of 256 threads per row).
__global__ void vit_rms_norm_rows(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int width,
    float eps,
    int has_weight
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* src = x + row * width;
    float* dst = out + row * width;

    __shared__ double sbuf[256];
    double sq_sum = 0.0;
    for (int i = tid; i < width; i += 256) {
        double v = (double)src[i];
        sq_sum += v * v;
    }
    sbuf[tid] = sq_sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sbuf[tid] += sbuf[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf((float)(sbuf[0] / (double)width) + eps);

    for (int i = tid; i < width; i += 256) {
        float v = src[i] * inv;
        if (has_weight) v *= weight[i];
        dst[i] = v;
    }
}

// Scalar register-tiled 64x64x16 shared-memory GEMM (fallback for pre-SM80 GPUs).
__global__ void vit_gemm_f32_f16(
    const float* __restrict__ A,
    const unsigned short* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K,
    int has_bias
) {
    __shared__ float As[64][17];
    __shared__ float Bs[64][17];

    int tx  = threadIdx.x;
    int ty  = threadIdx.y;
    int tid = ty * 16 + tx;

    int row_base = blockIdx.y * 64;
    int col_base = blockIdx.x * 64;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    int load_row_off = tid >> 4;
    int load_col     = tid & 15;

    for (int k0 = 0; k0 < K; k0 += 16) {
        int gk = k0 + load_col;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int r = load_row_off + s * 16;
            int gm = row_base + r;
            As[r][load_col] = (gm < M && gk < K) ? A[gm * K + gk] : 0.0f;

            int gn = col_base + r;
            Bs[r][load_col] = (gn < N && gk < K) ? f16_to_f32(B[gn * K + gk]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a0 = As[ty * 4 + 0][kk];
            float a1 = As[ty * 4 + 1][kk];
            float a2 = As[ty * 4 + 2][kk];
            float a3 = As[ty * 4 + 3][kk];

            float b0 = Bs[tx * 4 + 0][kk];
            float b1 = Bs[tx * 4 + 1][kk];
            float b2 = Bs[tx * 4 + 2][kk];
            float b3 = Bs[tx * 4 + 3][kk];

            acc[0][0] = fmaf(a0, b0, acc[0][0]);
            acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[0][2] = fmaf(a0, b2, acc[0][2]);
            acc[0][3] = fmaf(a0, b3, acc[0][3]);

            acc[1][0] = fmaf(a1, b0, acc[1][0]);
            acc[1][1] = fmaf(a1, b1, acc[1][1]);
            acc[1][2] = fmaf(a1, b2, acc[1][2]);
            acc[1][3] = fmaf(a1, b3, acc[1][3]);

            acc[2][0] = fmaf(a2, b0, acc[2][0]);
            acc[2][1] = fmaf(a2, b1, acc[2][1]);
            acc[2][2] = fmaf(a2, b2, acc[2][2]);
            acc[2][3] = fmaf(a2, b3, acc[2][3]);

            acc[3][0] = fmaf(a3, b0, acc[3][0]);
            acc[3][1] = fmaf(a3, b1, acc[3][1]);
            acc[3][2] = fmaf(a3, b2, acc[3][2]);
            acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gm = row_base + ty * 4 + i;
        if (gm < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gn = col_base + tx * 4 + j;
                if (gn < N) {
                    float val = acc[i][j];
                    if (has_bias) val += bias[gn];
                    C[gm * N + gn] = val;
                }
            }
        }
    }
}

#if __CUDA_ARCH__ >= 800
// SM80+ Tensor Core 128x64x32 GEMM (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32).
// Block: (256, 1, 1) = 8 warps (4x2 warp grid, each warp computes 32x32 of C).
__global__ void vit_gemm_f32_f16_mma(
    const float* __restrict__ A,
    const unsigned short* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K,
    int has_bias
) {
    __shared__ unsigned short As[128][40];
    __shared__ unsigned short Bs[64][40];

    int tid     = threadIdx.x; // 0..255
    int warp_id = tid >> 5;    // 0..7
    int lane    = tid & 31;    // 0..31
    int group   = lane >> 2;   // 0..7
    int t4      = lane & 3;    // 0..3

    int warp_m = warp_id >> 1; // 0..3
    int warp_n = warp_id & 1;  // 0..1

    int row_base = blockIdx.y * 128;
    int col_base = blockIdx.x * 64;

    float acc[2][4][4];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm)
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn)
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                acc[wm][wn][c] = 0.0f;

    int vec_row = tid >> 3;        // 0..31
    int vec_col = (tid & 7) << 2;  // 0, 4, ..., 28
    bool k_aligned4 = ((K & 3) == 0);

    for (int k0 = 0; k0 < K; k0 += 32) {
        int gk = k0 + vec_col;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int r  = vec_row + s * 32;
            int gm = row_base + r;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (gm < M) {
                if (k_aligned4 && gk + 3 < K) {
                    float4 v = *(const float4*)(A + gm * K + gk);
                    a0 = v.x; a1 = v.y; a2 = v.z; a3 = v.w;
                } else {
                    if (gk < K)     a0 = A[gm * K + gk];
                    if (gk + 1 < K) a1 = A[gm * K + gk + 1];
                    if (gk + 2 < K) a2 = A[gm * K + gk + 2];
                    if (gk + 3 < K) a3 = A[gm * K + gk + 3];
                }
            }
            *(unsigned int*)&As[r][vec_col]     = pack_f16x2(a0, a1);
            *(unsigned int*)&As[r][vec_col + 2] = pack_f16x2(a2, a3);
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int r  = vec_row + s * 32;
            int gn = col_base + r;
            if (gn < N && k_aligned4 && gk + 3 < K) {
                uint2 v = *(const uint2*)(B + gn * K + gk);
                *(uint2*)&Bs[r][vec_col] = v;
            } else {
                unsigned short b0 = (gn < N && gk < K)     ? B[gn * K + gk]     : 0;
                unsigned short b1 = (gn < N && gk + 1 < K) ? B[gn * K + gk + 1] : 0;
                unsigned short b2 = (gn < N && gk + 2 < K) ? B[gn * K + gk + 2] : 0;
                unsigned short b3 = (gn < N && gk + 3 < K) ? B[gn * K + gk + 3] : 0;
                *(unsigned int*)&Bs[r][vec_col]     = ((unsigned int)b1 << 16) | (unsigned int)b0;
                *(unsigned int*)&Bs[r][vec_col + 2] = ((unsigned int)b3 << 16) | (unsigned int)b2;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            unsigned int a_frag[2][4];
            #pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                int r0 = warp_m * 32 + wm * 16 + group;
                a_frag[wm][0] = *(const unsigned int*)&As[r0][ks + 2 * t4];
                a_frag[wm][1] = *(const unsigned int*)&As[r0 + 8][ks + 2 * t4];
                a_frag[wm][2] = *(const unsigned int*)&As[r0][ks + 8 + 2 * t4];
                a_frag[wm][3] = *(const unsigned int*)&As[r0 + 8][ks + 8 + 2 * t4];
            }

            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                int c0 = warp_n * 32 + wn * 8 + group;
                unsigned int b0 = *(const unsigned int*)&Bs[c0][ks + 2 * t4];
                unsigned int b1 = *(const unsigned int*)&Bs[c0][ks + 8 + 2 * t4];

                #pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[wm][wn][0]), "+f"(acc[wm][wn][1]),
                          "+f"(acc[wm][wn][2]), "+f"(acc[wm][wn][3])
                        : "r"(a_frag[wm][0]), "r"(a_frag[wm][1]),
                          "r"(a_frag[wm][2]), "r"(a_frag[wm][3]),
                          "r"(b0), "r"(b1)
                    );
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        int r0 = row_base + warp_m * 32 + wm * 16 + group;
        int r1 = r0 + 8;
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            int c0 = col_base + warp_n * 32 + wn * 8 + 2 * t4;
            int c1 = c0 + 1;
            if (r0 < M) {
                if (c0 < N) C[r0 * N + c0] = acc[wm][wn][0] + (has_bias ? bias[c0] : 0.0f);
                if (c1 < N) C[r0 * N + c1] = acc[wm][wn][1] + (has_bias ? bias[c1] : 0.0f);
            }
            if (r1 < M) {
                if (c0 < N) C[r1 * N + c0] = acc[wm][wn][2] + (has_bias ? bias[c0] : 0.0f);
                if (c1 < N) C[r1 * N + c1] = acc[wm][wn][3] + (has_bias ? bias[c1] : 0.0f);
            }
        }
    }
}
#endif

// Splits fused QKV [n_tok, 3 * n_embd] into Q, K, V [n_tok, n_embd].
__global__ void vit_split_qkv_f32(
    const float* __restrict__ qkv,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int n_tok,
    int n_embd
) {
    int total = n_tok * n_embd;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = idx / n_embd;
    int d = idx % n_embd;
    int base = t * 3 * n_embd;
    q[idx] = qkv[base + d];
    k[idx] = qkv[base + n_embd + d];
    v[idx] = qkv[base + 2 * n_embd + d];
}

// Applies Qwen2/2.5/3-VL 2D vision M-RoPE in-place to both Q and K.
__global__ void vit_apply_qwen_rope_qk(
    float* __restrict__ q,
    float* __restrict__ k,
    const int* __restrict__ pos_y,
    const int* __restrict__ pos_x,
    int n_tok,
    int n_head,
    int d_head,
    float theta
) {
    int half    = d_head >> 1;
    int quarter = d_head >> 2;
    int total   = n_tok * n_head * quarter;
    int idx     = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int i   = idx % quarter;
    int tmp = idx / quarter;
    int h   = tmp % n_head;
    int t   = tmp / n_head;

    float freq = powf(theta, -2.0f * (float)i / (float)half);
    float ang_y = (float)pos_y[t] * freq;
    float ang_x = (float)pos_x[t] * freq;
    float sy, cy, sx, cx;
    __sincosf(ang_y, &sy, &cy);
    __sincosf(ang_x, &sx, &cx);

    int base = (t * n_head + h) * d_head;
    int j = i + quarter;

    {
        float a = q[base + i];
        float b = q[base + i + half];
        q[base + i]        = a * cy - b * sy;
        q[base + i + half] = a * sy + b * cy;

        float c = q[base + j];
        float d = q[base + j + half];
        q[base + j]        = c * cx - d * sx;
        q[base + j + half] = c * sx + d * cx;
    }
    {
        float a = k[base + i];
        float b = k[base + i + half];
        k[base + i]        = a * cy - b * sy;
        k[base + i + half] = a * sy + b * cy;

        float c = k[base + j];
        float d = k[base + j + half];
        k[base + j]        = c * cx - d * sx;
        k[base + j + half] = c * sx + d * cx;
    }
}

#if __CUDA_ARCH__ >= 800
// SM80+ Tensor Core FlashAttention-2 bidirectional self-attention for d_head <= 128.
// Block: (128, 1, 1) = 4 warps, BQ = 64 queries/block (16 per warp), BK = 32 keys/tile.
// Compile-time D_TILES (10 for d_head<=80, 16 for d_head<=128) keeps o_acc 100% in registers (zero spills).
#define DEFINE_VIT_ATTN_MMA(NAME, D_TILES) \
__global__ void NAME( \
    const float* __restrict__ q, \
    const float* __restrict__ k, \
    const float* __restrict__ v, \
    const int* __restrict__ window_ids, \
    float* __restrict__ out, \
    int n_tok, \
    int n_head, \
    int d_head, \
    float kq_scale, \
    int has_window \
) { \
    extern __shared__ unsigned short smem_u16[]; \
    const int d_pad    = (D_TILES) * 8; \
    const int d_stride = d_pad + 8; \
    unsigned short* Qs   = smem_u16; \
    unsigned short* Ks   = Qs + 64 * d_stride; \
    unsigned short* Vs_t = Ks + 32 * d_stride; \
    int*            Wk   = (int*)(Vs_t + d_pad * 40); \
    int tid     = threadIdx.x; \
    int warp_id = tid >> 5; \
    int lane    = tid & 31; \
    int group   = lane >> 2; \
    int t4      = lane & 3; \
    int h       = blockIdx.y; \
    if (h >= n_head) return; \
    int stride  = n_head * d_head; \
    int q_blk   = blockIdx.x * 64; \
    const int q_pairs = 64 * (d_pad >> 1); \
    for (int idx = tid; idx < q_pairs; idx += 128) { \
        int qr = idx / (d_pad >> 1); \
        int dc = (idx % (d_pad >> 1)) << 1; \
        int qi = q_blk + qr; \
        float v0 = (qi < n_tok && dc < d_head)     ? q[qi * stride + h * d_head + dc]     : 0.0f; \
        float v1 = (qi < n_tok && dc + 1 < d_head) ? q[qi * stride + h * d_head + dc + 1] : 0.0f; \
        *(unsigned int*)&Qs[qr * d_stride + dc] = pack_f16x2(v0, v1); \
    } \
    __syncthreads(); \
    int q_warp = q_blk + warp_id * 16; \
    int qi0 = q_warp + group; \
    int qi1 = qi0 + 8; \
    int q_win0 = (has_window && qi0 < n_tok) ? window_ids[qi0] : 0; \
    int q_win1 = (has_window && qi1 < n_tok) ? window_ids[qi1] : 0; \
    float o_acc[D_TILES][4]; \
    _Pragma("unroll") \
    for (int dn = 0; dn < D_TILES; ++dn) { \
        o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f; o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f; \
    } \
    float m0 = -1e30f, m1 = -1e30f; \
    float l0 = 0.0f,   l1 = 0.0f; \
    const int kv_pairs = 32 * (d_pad >> 1); \
    const int v_elems  = 32 * d_pad; \
    for (int k0 = 0; k0 < n_tok; k0 += 32) { \
        int tile_k = n_tok - k0; \
        if (tile_k > 32) tile_k = 32; \
        for (int idx = tid; idx < kv_pairs; idx += 128) { \
            int kk = idx / (d_pad >> 1); \
            int dc = (idx % (d_pad >> 1)) << 1; \
            int ki = k0 + kk; \
            float v0 = (kk < tile_k && dc < d_head)     ? k[ki * stride + h * d_head + dc]     : 0.0f; \
            float v1 = (kk < tile_k && dc + 1 < d_head) ? k[ki * stride + h * d_head + dc + 1] : 0.0f; \
            *(unsigned int*)&Ks[kk * d_stride + dc] = pack_f16x2(v0, v1); \
        } \
        for (int idx = tid; idx < v_elems; idx += 128) { \
            int kk = idx / d_pad; \
            int dc = idx % d_pad; \
            int ki = k0 + kk; \
            float vv = (kk < tile_k && dc < d_head) ? v[ki * stride + h * d_head + dc] : 0.0f; \
            unsigned short hv; \
            asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hv) : "f"(vv)); \
            Vs_t[dc * 40 + kk] = hv; \
        } \
        if (has_window && tid < 32) { \
            Wk[tid] = (tid < tile_k) ? window_ids[k0 + tid] : -1; \
        } \
        __syncthreads(); \
        float s_acc[4][4]; \
        _Pragma("unroll") \
        for (int kn = 0; kn < 4; ++kn) { \
            s_acc[kn][0] = 0.0f; s_acc[kn][1] = 0.0f; s_acc[kn][2] = 0.0f; s_acc[kn][3] = 0.0f; \
        } \
        _Pragma("unroll") \
        for (int kd = 0; kd < d_pad; kd += 16) { \
            int qr0 = warp_id * 16 + group; \
            unsigned int a0 = *(const unsigned int*)&Qs[qr0 * d_stride + kd + 2 * t4]; \
            unsigned int a1 = *(const unsigned int*)&Qs[(qr0 + 8) * d_stride + kd + 2 * t4]; \
            unsigned int a2 = *(const unsigned int*)&Qs[qr0 * d_stride + kd + 8 + 2 * t4]; \
            unsigned int a3 = *(const unsigned int*)&Qs[(qr0 + 8) * d_stride + kd + 8 + 2 * t4]; \
            _Pragma("unroll") \
            for (int kn = 0; kn < 4; ++kn) { \
                int kr = kn * 8 + group; \
                unsigned int b0 = *(const unsigned int*)&Ks[kr * d_stride + kd + 2 * t4]; \
                unsigned int b1 = *(const unsigned int*)&Ks[kr * d_stride + kd + 8 + 2 * t4]; \
                asm volatile( \
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 " \
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" \
                    : "+f"(s_acc[kn][0]), "+f"(s_acc[kn][1]), \
                      "+f"(s_acc[kn][2]), "+f"(s_acc[kn][3]) \
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1) \
                ); \
            } \
        } \
        float rm0 = -1e30f, rm1 = -1e30f; \
        _Pragma("unroll") \
        for (int kn = 0; kn < 4; ++kn) { \
            int c0 = kn * 8 + 2 * t4; \
            int c1 = c0 + 1; \
            bool ok00 = (c0 < tile_k) && (!has_window || Wk[c0] == q_win0); \
            bool ok01 = (c1 < tile_k) && (!has_window || Wk[c1] == q_win0); \
            bool ok10 = (c0 < tile_k) && (!has_window || Wk[c0] == q_win1); \
            bool ok11 = (c1 < tile_k) && (!has_window || Wk[c1] == q_win1); \
            s_acc[kn][0] = ok00 ? (s_acc[kn][0] * kq_scale) : -1e30f; \
            s_acc[kn][1] = ok01 ? (s_acc[kn][1] * kq_scale) : -1e30f; \
            s_acc[kn][2] = ok10 ? (s_acc[kn][2] * kq_scale) : -1e30f; \
            s_acc[kn][3] = ok11 ? (s_acc[kn][3] * kq_scale) : -1e30f; \
            rm0 = fmaxf(rm0, fmaxf(s_acc[kn][0], s_acc[kn][1])); \
            rm1 = fmaxf(rm1, fmaxf(s_acc[kn][2], s_acc[kn][3])); \
        } \
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1)); \
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2)); \
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1)); \
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2)); \
        float p_val[4][4]; \
        if (rm0 > -1e29f) { \
            float new_m0 = fmaxf(m0, rm0); \
            float alpha0 = (l0 > 0.0f) ? __expf(m0 - new_m0) : 0.0f; \
            l0 *= alpha0; \
            _Pragma("unroll") \
            for (int dn = 0; dn < D_TILES; ++dn) { \
                o_acc[dn][0] *= alpha0; o_acc[dn][1] *= alpha0; \
            } \
            float sum0 = 0.0f; \
            _Pragma("unroll") \
            for (int kn = 0; kn < 4; ++kn) { \
                float p0 = (s_acc[kn][0] > -1e29f) ? __expf(s_acc[kn][0] - new_m0) : 0.0f; \
                float p1 = (s_acc[kn][1] > -1e29f) ? __expf(s_acc[kn][1] - new_m0) : 0.0f; \
                p_val[kn][0] = p0; p_val[kn][1] = p1; sum0 += p0 + p1; \
            } \
            sum0 += __shfl_xor_sync(0xffffffff, sum0, 1); \
            sum0 += __shfl_xor_sync(0xffffffff, sum0, 2); \
            l0 += sum0; m0 = new_m0; \
        } else { \
            _Pragma("unroll") \
            for (int kn = 0; kn < 4; ++kn) { p_val[kn][0] = 0.0f; p_val[kn][1] = 0.0f; } \
        } \
        if (rm1 > -1e29f) { \
            float new_m1 = fmaxf(m1, rm1); \
            float alpha1 = (l1 > 0.0f) ? __expf(m1 - new_m1) : 0.0f; \
            l1 *= alpha1; \
            _Pragma("unroll") \
            for (int dn = 0; dn < D_TILES; ++dn) { \
                o_acc[dn][2] *= alpha1; o_acc[dn][3] *= alpha1; \
            } \
            float sum1 = 0.0f; \
            _Pragma("unroll") \
            for (int kn = 0; kn < 4; ++kn) { \
                float p2 = (s_acc[kn][2] > -1e29f) ? __expf(s_acc[kn][2] - new_m1) : 0.0f; \
                float p3 = (s_acc[kn][3] > -1e29f) ? __expf(s_acc[kn][3] - new_m1) : 0.0f; \
                p_val[kn][2] = p2; p_val[kn][3] = p3; sum1 += p2 + p3; \
            } \
            sum1 += __shfl_xor_sync(0xffffffff, sum1, 1); \
            sum1 += __shfl_xor_sync(0xffffffff, sum1, 2); \
            l1 += sum1; m1 = new_m1; \
        } else { \
            _Pragma("unroll") \
            for (int kn = 0; kn < 4; ++kn) { p_val[kn][2] = 0.0f; p_val[kn][3] = 0.0f; } \
        } \
        _Pragma("unroll") \
        for (int kt = 0; kt < 2; ++kt) { \
            int kna = kt * 2, knb = kna + 1; \
            unsigned int pa0 = pack_f16x2(p_val[kna][0], p_val[kna][1]); \
            unsigned int pa1 = pack_f16x2(p_val[kna][2], p_val[kna][3]); \
            unsigned int pa2 = pack_f16x2(p_val[knb][0], p_val[knb][1]); \
            unsigned int pa3 = pack_f16x2(p_val[knb][2], p_val[knb][3]); \
            int k_off = kt * 16; \
            _Pragma("unroll") \
            for (int dn = 0; dn < D_TILES; ++dn) { \
                int dr = dn * 8 + group; \
                unsigned int vb0 = *(const unsigned int*)&Vs_t[dr * 40 + k_off + 2 * t4]; \
                unsigned int vb1 = *(const unsigned int*)&Vs_t[dr * 40 + k_off + 8 + 2 * t4]; \
                asm volatile( \
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 " \
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" \
                    : "+f"(o_acc[dn][0]), "+f"(o_acc[dn][1]), \
                      "+f"(o_acc[dn][2]), "+f"(o_acc[dn][3]) \
                    : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1) \
                ); \
            } \
        } \
        __syncthreads(); \
    } \
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f; \
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f; \
    _Pragma("unroll") \
    for (int dn = 0; dn < D_TILES; ++dn) { \
        int d0 = dn * 8 + 2 * t4; \
        int d1 = d0 + 1; \
        if (qi0 < n_tok) { \
            if (d0 < d_head) out[qi0 * stride + h * d_head + d0] = o_acc[dn][0] * inv_l0; \
            if (d1 < d_head) out[qi0 * stride + h * d_head + d1] = o_acc[dn][1] * inv_l0; \
        } \
        if (qi1 < n_tok) { \
            if (d0 < d_head) out[qi1 * stride + h * d_head + d0] = o_acc[dn][2] * inv_l1; \
            if (d1 < d_head) out[qi1 * stride + h * d_head + d1] = o_acc[dn][3] * inv_l1; \
        } \
    } \
}

DEFINE_VIT_ATTN_MMA(vit_bidirectional_attention_mma_d80, 10)
DEFINE_VIT_ATTN_MMA(vit_bidirectional_attention_mma_d128, 16)
#endif

// Shared-memory-tiled FlashAttention-style bidirectional self-attention for d_head <= 128.
// Block: (32, 16, 1) = 512 threads (16 warps), each warp processes 4 queries -> BQ = 64 queries/block.
// Tiles K and V in chunks of BK = 32 keys in dynamic shared memory (64x reduction in global K/V reads).
__global__ void vit_bidirectional_attention_tiled(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int* __restrict__ window_ids,
    float* __restrict__ out,
    int n_tok,
    int n_head,
    int d_head,
    float kq_scale,
    int has_window
) {
    extern __shared__ float smem[];
    // Layout: Ks[32 * d_head], Vs[32 * d_head], Wk[32] (cast as int*)
    float* Ks = smem;
    float* Vs = smem + 32 * d_head;
    int*   Wk = (int*)(smem + 64 * d_head);

    int lane    = threadIdx.x; // 0..31
    int warp_id = threadIdx.y; // 0..15
    int tid     = warp_id * 32 + lane; // 0..511
    int h       = blockIdx.y;
    if (h >= n_head) return;

    int stride  = n_head * d_head;
    int q_base  = blockIdx.x * 64 + warp_id * 4;

    float q_reg[4][4];
    float o_acc[4][4];
    float m[4];
    float l[4];
    int   seen[4];
    int   q_win[4];

    #pragma unroll
    for (int qs = 0; qs < 4; ++qs) {
        int qi = q_base + qs;
        m[qs] = -1e30f;
        l[qs] = 0.0f;
        seen[qs] = 0;
        q_win[qs] = (has_window && qi < n_tok) ? window_ids[qi] : 0;
        const float* qh = (qi < n_tok) ? (q + qi * stride + h * d_head) : 0;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int d = lane + r * 32;
            q_reg[qs][r] = (qi < n_tok && d < d_head) ? qh[d] : 0.0f;
            o_acc[qs][r] = 0.0f;
        }
    }

    int kv_elems = 32 * d_head;
    for (int k0 = 0; k0 < n_tok; k0 += 32) {
        int tile_k = n_tok - k0;
        if (tile_k > 32) tile_k = 32;

        // Cooperatively load K[k0..k0+tile_k, h, :] and V[k0..k0+tile_k, h, :] into shared memory.
        for (int idx = tid; idx < kv_elems; idx += 512) {
            int kk = idx / d_head;
            int d  = idx % d_head;
            if (kk < tile_k) {
                int off = (k0 + kk) * stride + h * d_head + d;
                Ks[idx] = k[off];
                Vs[idx] = v[off];
            } else {
                Ks[idx] = 0.0f;
                Vs[idx] = 0.0f;
            }
        }
        if (has_window && tid < 32) {
            Wk[tid] = (tid < tile_k) ? window_ids[k0 + tid] : -1;
        }
        __syncthreads();

        for (int kk = 0; kk < tile_k; ++kk) {
            const float* kh = Ks + kk * d_head;
            const float* vh = Vs + kk * d_head;
            int kw = has_window ? Wk[kk] : 0;

            float k_val[4];
            float v_val[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int d = lane + r * 32;
                k_val[r] = (d < d_head) ? kh[d] : 0.0f;
                v_val[r] = (d < d_head) ? vh[d] : 0.0f;
            }

            #pragma unroll
            for (int qs = 0; qs < 4; ++qs) {
                int qi = q_base + qs;
                if (qi >= n_tok) continue;
                if (has_window && kw != q_win[qs]) continue;

                float dot = 0.0f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    dot = fmaf(q_reg[qs][r], k_val[r], dot);
                }
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    dot += __shfl_xor_sync(0xffffffff, dot, offset);
                }
                float score = dot * kq_scale;
                if (!seen[qs]) {
                    m[qs] = score;
                    l[qs] = 1.0f;
                    seen[qs] = 1;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) o_acc[qs][r] = v_val[r];
                } else {
                    float new_m = fmaxf(m[qs], score);
                    float alpha = expf(m[qs] - new_m);
                    float p     = expf(score - new_m);
                    l[qs] = l[qs] * alpha + p;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        o_acc[qs][r] = fmaf(o_acc[qs][r], alpha, p * v_val[r]);
                    }
                    m[qs] = new_m;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int qs = 0; qs < 4; ++qs) {
        int qi = q_base + qs;
        if (qi >= n_tok) continue;
        float inv_l = (l[qs] > 0.0f) ? (1.0f / l[qs]) : 0.0f;
        float* oh = out + qi * stride + h * d_head;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int d = lane + r * 32;
            if (d < d_head) oh[d] = o_acc[qs][r] * inv_l;
        }
    }
}

// Fallback warp-per-(qi, h) online-softmax bidirectional self-attention for 128 < d_head <= 256.
__global__ void vit_bidirectional_attention(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int* __restrict__ window_ids,
    float* __restrict__ out,
    int n_tok,
    int n_head,
    int d_head,
    float kq_scale,
    int has_window
) {
    int lane = threadIdx.x;
    int qi   = blockIdx.x * blockDim.y + threadIdx.y;
    int h    = blockIdx.y;
    if (qi >= n_tok || h >= n_head) return;

    int stride = n_head * d_head;
    const float* qh = q + qi * stride + h * d_head;
    int q_win = has_window ? window_ids[qi] : 0;

    float q_reg[8];
    float o_acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int d = lane + r * 32;
        q_reg[r] = (d < d_head) ? qh[d] : 0.0f;
        o_acc[r] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;
    int seen = 0;

    for (int ki = 0; ki < n_tok; ++ki) {
        if (has_window && window_ids[ki] != q_win) continue;
        const float* kh = k + ki * stride + h * d_head;
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int d = lane + r * 32;
            if (d < d_head) dot = fmaf(q_reg[r], kh[d], dot);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float score = dot * kq_scale;
        const float* vh = v + ki * stride + h * d_head;
        if (!seen) {
            m = score;
            l = 1.0f;
            seen = 1;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int d = lane + r * 32;
                if (d < d_head) o_acc[r] = vh[d];
            }
        } else {
            float new_m = fmaxf(m, score);
            float alpha = expf(m - new_m);
            float p     = expf(score - new_m);
            l = l * alpha + p;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int d = lane + r * 32;
                if (d < d_head) o_acc[r] = o_acc[r] * alpha + p * vh[d];
            }
            m = new_m;
        }
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* oh = out + qi * stride + h * d_head;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int d = lane + r * 32;
        if (d < d_head) oh[d] = o_acc[r] * inv_l;
    }
}

__global__ void vit_activation_inplace(float* __restrict__ x, int n, int op) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) x[idx] = apply_act(op, x[idx]);
}

__global__ void vit_gated_activation(
    float* __restrict__ up,
    const float* __restrict__ gate,
    int n,
    int op
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) up[idx] *= apply_act(op, gate[idx]);
}

__global__ void vit_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

} // extern "C"
"#;

fn cuda_err(err: impl std::fmt::Display) -> Error {
    Error::Backend(format!("CUDA ViT: {err}"))
}

fn to_i32(v: usize, label: &str) -> Result<i32> {
    i32::try_from(v).map_err(|_| Error::Invalid(format!("CUDA ViT {label} ({v}) exceeds i32::MAX")))
}

fn to_u32(v: usize, label: &str) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Invalid(format!("CUDA ViT {label} ({v}) exceeds u32::MAX")))
}

fn ffn_op_code(op: FfnOp) -> i32 {
    match op {
        FfnOp::Gelu => 0,
        FfnOp::GeluErf => 1,
        FfnOp::GeluQuick => 2,
        FfnOp::Silu => 3,
    }
}

fn f32_to_f16_bits(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| f16::from_f32(v).to_bits()).collect()
}

struct VitKernels {
    rgb_to_norm_chw: CudaFunction,
    resize_horiz_bicubic: CudaFunction,
    resize_vert_bicubic_norm_chw: CudaFunction,
    extract_patches_merged: CudaFunction,
    add_pos_embd_bilinear: CudaFunction,
    layer_norm_rows: CudaFunction,
    rms_norm_rows: CudaFunction,
    gemm_f32_f16: CudaFunction,
    gemm_f32_f16_mma: Option<CudaFunction>,
    split_qkv_f32: CudaFunction,
    apply_qwen_rope_qk: CudaFunction,
    bidirectional_attention_mma_d80: Option<CudaFunction>,
    bidirectional_attention_mma_d128: Option<CudaFunction>,
    bidirectional_attention_tiled: CudaFunction,
    bidirectional_attention: CudaFunction,
    activation_inplace: CudaFunction,
    gated_activation: CudaFunction,
    add_inplace: CudaFunction,
}

impl VitKernels {
    fn compile(ctx: &Arc<CudaContext>) -> Result<Self> {
        let major = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(cuda_err)?;
        let minor = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(cuda_err)?;
        let ptx = compile_ptx_with_opts(
            VIT_CUDA_SOURCE,
            CompileOptions {
                fmad: Some(true),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )
        .map_err(cuda_err)?;
        let module = ctx.load_module(ptx).map_err(cuda_err)?;
        let load = |name: &str| module.load_function(name).map_err(cuda_err);
        let (gemm_f32_f16_mma, bidirectional_attention_mma_d80, bidirectional_attention_mma_d128) =
            if major >= 8 {
                (
                    Some(load("vit_gemm_f32_f16_mma")?),
                    Some(load("vit_bidirectional_attention_mma_d80")?),
                    Some(load("vit_bidirectional_attention_mma_d128")?),
                )
            } else {
                (None, None, None)
            };
        Ok(Self {
            rgb_to_norm_chw: load("vit_rgb_to_norm_chw")?,
            resize_horiz_bicubic: load("vit_resize_horiz_bicubic")?,
            resize_vert_bicubic_norm_chw: load("vit_resize_vert_bicubic_norm_chw")?,
            extract_patches_merged: load("vit_extract_patches_merged")?,
            add_pos_embd_bilinear: load("vit_add_pos_embd_bilinear")?,
            layer_norm_rows: load("vit_layer_norm_rows")?,
            rms_norm_rows: load("vit_rms_norm_rows")?,
            gemm_f32_f16: load("vit_gemm_f32_f16")?,
            gemm_f32_f16_mma,
            split_qkv_f32: load("vit_split_qkv_f32")?,
            apply_qwen_rope_qk: load("vit_apply_qwen_rope_qk")?,
            bidirectional_attention_mma_d80,
            bidirectional_attention_mma_d128,
            bidirectional_attention_tiled: load("vit_bidirectional_attention_tiled")?,
            bidirectional_attention: load("vit_bidirectional_attention")?,
            activation_inplace: load("vit_activation_inplace")?,
            gated_activation: load("vit_gated_activation")?,
            add_inplace: load("vit_add_inplace")?,
        })
    }
}

struct DeviceLinear {
    w_f16: CudaSlice<u16>,
    b: Option<CudaSlice<f32>>,
    in_dim: usize,
    out_dim: usize,
}

impl DeviceLinear {
    fn upload(
        stream: &Arc<CudaStream>,
        w: &[f32],
        b: Option<&[f32]>,
        in_dim: usize,
        out_dim: usize,
        name: &str,
    ) -> Result<Self> {
        let expected = in_dim * out_dim;
        if w.len() != expected {
            return Err(Error::Invalid(format!(
                "CUDA ViT {name}: expected {expected} weight elements ({out_dim}x{in_dim}), got {}",
                w.len()
            )));
        }
        let w_bits = f32_to_f16_bits(w);
        let w_f16 = stream.clone_htod(&w_bits).map_err(cuda_err)?;
        let b_dev = match b {
            Some(bv) => {
                if bv.len() != out_dim {
                    return Err(Error::Invalid(format!(
                        "CUDA ViT {name}.bias: expected {out_dim} elements, got {}",
                        bv.len()
                    )));
                }
                Some(stream.clone_htod(bv).map_err(cuda_err)?)
            }
            None => None,
        };
        Ok(Self {
            w_f16,
            b: b_dev,
            in_dim,
            out_dim,
        })
    }
}

struct DeviceDeepstack {
    norm_w: CudaSlice<f32>,
    norm_b: Option<CudaSlice<f32>>,
    fc1: DeviceLinear,
    fc2: DeviceLinear,
}

enum DeviceQkv {
    Fused(DeviceLinear),
    Split {
        q: DeviceLinear,
        k: DeviceLinear,
        v: DeviceLinear,
    },
}

struct DeviceLayer {
    ln1_w: CudaSlice<f32>,
    ln1_b: Option<CudaSlice<f32>>,
    qkv: DeviceQkv,
    o: DeviceLinear,
    ln2_w: CudaSlice<f32>,
    ln2_b: Option<CudaSlice<f32>>,
    ff_up: DeviceLinear,
    ff_gate: Option<DeviceLinear>,
    ff_down: DeviceLinear,
    deepstack: Option<DeviceDeepstack>,
}

/// Reusable per-resolution device workspace to avoid per-frame `cuMemAlloc` / `cuMemset`.
struct VitWorkspace {
    n_patches: usize,
    ow: usize,
    oh: usize,
    d_chw: CudaSlice<f32>,
    d_patches: CudaSlice<f32>,
    d_hidden: CudaSlice<f32>,
    d_normed: CudaSlice<f32>,
    d_qkv: CudaSlice<f32>,
    d_q: CudaSlice<f32>,
    d_k: CudaSlice<f32>,
    d_v: CudaSlice<f32>,
    d_attn_out: CudaSlice<f32>,
    d_proj_out: CudaSlice<f32>,
    d_ff_up: CudaSlice<f32>,
    d_ff_gate: Option<CudaSlice<f32>>,
    d_mid: CudaSlice<f32>,
    d_out: CudaSlice<f32>,
    d_pos_y: CudaSlice<i32>,
    d_pos_x: CudaSlice<i32>,
    d_win_ids: Option<CudaSlice<i32>>,
}

/// Native CUDA ViT encoder executing on [`GpuRuntime`]'s shared `CudaContext`
/// and a dedicated non-blocking stream.
pub struct CudaVitEncoder {
    runtime: Arc<GpuRuntime>,
    stream: Arc<CudaStream>,
    kernels: VitKernels,
    meta: VisionMetadata,
    use_rms_norm: bool,
    n_wa_pattern: usize,
    has_any_gate: bool,
    dummy_f32: CudaSlice<f32>,
    dummy_i32: CudaSlice<i32>,
    patch_proj: DeviceLinear,
    pos_embd: Option<(CudaSlice<f32>, usize)>,
    pre_ln_w: Option<CudaSlice<f32>>,
    pre_ln_b: Option<CudaSlice<f32>>,
    layers: Vec<DeviceLayer>,
    post_ln_w: Option<CudaSlice<f32>>,
    post_ln_b: Option<CudaSlice<f32>>,
    mm_0: DeviceLinear,
    mm_1: DeviceLinear,
    workspace: Mutex<Option<VitWorkspace>>,
}

impl CudaVitEncoder {
    /// Uploads FP16 ViT weights + FP32 norms/biases to GPU and compiles the NVRTC vision kernels.
    pub fn new(runtime: Arc<GpuRuntime>, weights: &VisionWeights) -> Result<Self> {
        let meta = weights.meta.clone();
        if meta.d_head == 0 || meta.d_head > MAX_HEAD_DIM || !meta.d_head.is_multiple_of(4) {
            return Err(Error::Invalid(format!(
                "CUDA ViT requires d_head in 4..={MAX_HEAD_DIM} and divisible by 4, got {}",
                meta.d_head
            )));
        }
        if meta.n_head * meta.d_head != meta.n_embd {
            return Err(Error::Invalid(format!(
                "CUDA ViT requires n_head * d_head == n_embd, got {} * {} != {}",
                meta.n_head, meta.d_head, meta.n_embd
            )));
        }

        let ctx = runtime.context();
        ctx.bind_to_thread().map_err(cuda_err)?;
        let stream = runtime.new_non_blocking_stream()?;
        let kernels = VitKernels::compile(ctx)?;

        let dummy_f32 = stream.alloc_zeros::<f32>(1).map_err(cuda_err)?;
        let dummy_i32 = stream.alloc_zeros::<i32>(1).map_err(cuda_err)?;

        let n_embd = meta.n_embd;
        let n_ff = meta.n_ff;
        let merge_dim = n_embd * meta.n_merge * meta.n_merge;
        let proj_dim = meta.projection_dim;
        let patch_dim = 3 * meta.patch_size * meta.patch_size;

        let patch_proj = DeviceLinear::upload(
            &stream,
            &weights.patch_kernel,
            weights.patch_bias.as_deref(),
            patch_dim,
            n_embd,
            "patch_embd",
        )?;

        let pos_embd = match &weights.pos_embd {
            Some((data, side)) => {
                if data.len() != side * side * n_embd {
                    return Err(Error::Invalid(format!(
                        "CUDA ViT pos_embd: expected {} floats for side={side}, got {}",
                        side * side * n_embd,
                        data.len()
                    )));
                }
                Some((stream.clone_htod(data).map_err(cuda_err)?, *side))
            }
            None => None,
        };

        let upload_opt = |opt: &Option<Vec<f32>>| -> Result<Option<CudaSlice<f32>>> {
            match opt {
                Some(v) => Ok(Some(stream.clone_htod(v).map_err(cuda_err)?)),
                None => Ok(None),
            }
        };

        let pre_ln_w = upload_opt(&weights.pre_ln_w)?;
        let pre_ln_b = upload_opt(&weights.pre_ln_b)?;
        let post_ln_w = upload_opt(&weights.post_ln_w)?;
        let post_ln_b = upload_opt(&weights.post_ln_b)?;

        let mut layers = Vec::with_capacity(weights.layers.len());
        let mut has_any_gate = false;
        for (il, l) in weights.layers.iter().enumerate() {
            let qkv = match &l.qkv {
                VisionQkvWeights::Fused { w, b } => DeviceQkv::Fused(DeviceLinear::upload(
                    &stream,
                    w,
                    b.as_deref(),
                    n_embd,
                    3 * n_embd,
                    &format!("blk.{il}.qkv"),
                )?),
                VisionQkvWeights::Split {
                    q_w,
                    q_b,
                    k_w,
                    k_b,
                    v_w,
                    v_b,
                } => DeviceQkv::Split {
                    q: DeviceLinear::upload(
                        &stream,
                        q_w,
                        q_b.as_deref(),
                        n_embd,
                        n_embd,
                        &format!("blk.{il}.q"),
                    )?,
                    k: DeviceLinear::upload(
                        &stream,
                        k_w,
                        k_b.as_deref(),
                        n_embd,
                        n_embd,
                        &format!("blk.{il}.k"),
                    )?,
                    v: DeviceLinear::upload(
                        &stream,
                        v_w,
                        v_b.as_deref(),
                        n_embd,
                        n_embd,
                        &format!("blk.{il}.v"),
                    )?,
                },
            };

            let deepstack = match &l.deepstack {
                Some(ds) => Some(DeviceDeepstack {
                    norm_w: stream.clone_htod(&ds.norm_w).map_err(cuda_err)?,
                    norm_b: upload_opt(&ds.norm_b)?,
                    fc1: DeviceLinear::upload(
                        &stream,
                        &ds.fc1_w,
                        ds.fc1_b.as_deref(),
                        merge_dim,
                        merge_dim,
                        &format!("ds.{il}.fc1"),
                    )?,
                    fc2: DeviceLinear::upload(
                        &stream,
                        &ds.fc2_w,
                        ds.fc2_b.as_deref(),
                        merge_dim,
                        proj_dim,
                        &format!("ds.{il}.fc2"),
                    )?,
                }),
                None => None,
            };

            let ff_gate = match &l.ff_gate_w {
                Some(gw) => {
                    has_any_gate = true;
                    Some(DeviceLinear::upload(
                        &stream,
                        gw,
                        l.ff_gate_b.as_deref(),
                        n_embd,
                        n_ff,
                        &format!("blk.{il}.ff_gate"),
                    )?)
                }
                None => None,
            };

            layers.push(DeviceLayer {
                ln1_w: stream.clone_htod(&l.ln1_w).map_err(cuda_err)?,
                ln1_b: upload_opt(&l.ln1_b)?,
                qkv,
                o: DeviceLinear::upload(
                    &stream,
                    &l.o_w,
                    l.o_b.as_deref(),
                    n_embd,
                    n_embd,
                    &format!("blk.{il}.o"),
                )?,
                ln2_w: stream.clone_htod(&l.ln2_w).map_err(cuda_err)?,
                ln2_b: upload_opt(&l.ln2_b)?,
                ff_up: DeviceLinear::upload(
                    &stream,
                    &l.ff_up_w,
                    l.ff_up_b.as_deref(),
                    n_embd,
                    n_ff,
                    &format!("blk.{il}.ff_up"),
                )?,
                ff_gate,
                ff_down: DeviceLinear::upload(
                    &stream,
                    &l.ff_down_w,
                    l.ff_down_b.as_deref(),
                    n_ff,
                    n_embd,
                    &format!("blk.{il}.ff_down"),
                )?,
                deepstack,
            });
        }

        let mm_0 = DeviceLinear::upload(
            &stream,
            &weights.mm_0_w,
            weights.mm_0_b.as_deref(),
            merge_dim,
            merge_dim,
            "mm.0",
        )?;
        let mm_1 = DeviceLinear::upload(
            &stream,
            &weights.mm_1_w,
            weights.mm_1_b.as_deref(),
            merge_dim,
            proj_dim,
            "mm.2",
        )?;

        stream.synchronize().map_err(cuda_err)?;

        Ok(Self {
            runtime,
            stream,
            kernels,
            meta,
            use_rms_norm: weights.use_rms_norm,
            n_wa_pattern: weights.n_wa_pattern,
            has_any_gate,
            dummy_f32,
            dummy_i32,
            patch_proj,
            pos_embd,
            pre_ln_w,
            pre_ln_b,
            layers,
            post_ln_w,
            post_ln_b,
            mm_0,
            mm_1,
            workspace: Mutex::new(None),
        })
    }

    pub fn metadata(&self) -> &VisionMetadata {
        &self.meta
    }

    pub fn runtime(&self) -> &Arc<GpuRuntime> {
        &self.runtime
    }

    /// Encodes a raw row-major 8-bit RGB frame (`width * height * 3` bytes) into a full
    /// [`EncodedImage`] (including grid dims & deepstack), checking `cancel` between ViT blocks.
    pub fn encode_rgb_image(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        cancel: &CancelFlag,
    ) -> Result<EncodedImage> {
        self.encode_rgb_full(rgb, width, height, cancel, |_| {})
    }

    /// Encodes a raw row-major 8-bit RGB frame (`width * height * 3` bytes) into projected
    /// LLM vision embeddings (`[n_tokens * projection_dim]`), checking `cancel` between ViT blocks.
    pub fn encode_rgb(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        cancel: &CancelFlag,
    ) -> Result<Vec<f32>> {
        let encoded = self.encode_rgb_image(rgb, width, height, cancel)?;
        Ok(encoded.embeddings)
    }

    /// Encodes a decoded [`ImageData`] into a full [`EncodedImage`] (including grid dims & deepstack).
    pub fn encode_image(&self, img: &ImageData, cancel: &CancelFlag) -> Result<EncodedImage> {
        self.encode_rgb_image(&img.rgb, img.width, img.height, cancel)
    }

    /// Encodes a decoded [`ImageData`], invoking `on_block(layer_idx)` at the start of each
    /// transformer block before checking `cancel`. Useful for deterministic mid-encode tests.
    pub fn encode_image_with_block_hook<F>(
        &self,
        img: &ImageData,
        cancel: &CancelFlag,
        on_block: F,
    ) -> Result<EncodedImage>
    where
        F: FnMut(usize),
    {
        self.encode_rgb_full(&img.rgb, img.width, img.height, cancel, on_block)
    }

    fn check_cancel(&self, cancel: &CancelFlag) -> Result<()> {
        if cancel.is_cancelled() {
            let _ = self.stream.synchronize();
            return Err(Error::Cancelled);
        }
        Ok(())
    }

    fn allocate_workspace(&self, ow: usize, oh: usize) -> Result<VitWorkspace> {
        let ps = self.meta.patch_size;
        let merge = self.meta.n_merge;
        let nx = ow / ps;
        let ny = oh / ps;
        let n_patches = nx * ny;
        let grid_w = nx / merge;
        let grid_h = ny / merge;
        let n_tokens = grid_w * grid_h;
        let n_embd = self.meta.n_embd;
        let n_ff = self.meta.n_ff;
        let merge_dim = n_embd * merge * merge;
        let proj_dim = self.meta.projection_dim;
        let patch_dim = 3 * ps * ps;

        let mut pos_y = Vec::with_capacity(n_patches);
        let mut pos_x = Vec::with_capacity(n_patches);
        let mut win_ids_host = if self.n_wa_pattern > 0 {
            Some(Vec::with_capacity(n_patches))
        } else {
            None
        };
        let win_blocks = 4usize;
        let win_cols = grid_w.div_ceil(win_blocks);
        for ty in 0..grid_h {
            for tx in 0..grid_w {
                let wid = ((ty / win_blocks) * win_cols + (tx / win_blocks)) as i32;
                for dy in 0..merge {
                    for dx in 0..merge {
                        pos_y.push((ty * merge + dy) as i32);
                        pos_x.push((tx * merge + dx) as i32);
                        if let Some(w) = &mut win_ids_host {
                            w.push(wid);
                        }
                    }
                }
            }
        }

        let alloc = |n: usize| self.stream.alloc_zeros::<f32>(n).map_err(cuda_err);
        Ok(VitWorkspace {
            n_patches,
            ow,
            oh,
            d_chw: alloc(3 * ow * oh)?,
            d_patches: alloc(n_patches * patch_dim)?,
            d_hidden: alloc(n_patches * n_embd)?,
            d_normed: alloc(n_patches * n_embd)?,
            d_qkv: alloc(n_patches * 3 * n_embd)?,
            d_q: alloc(n_patches * n_embd)?,
            d_k: alloc(n_patches * n_embd)?,
            d_v: alloc(n_patches * n_embd)?,
            d_attn_out: alloc(n_patches * n_embd)?,
            d_proj_out: alloc(n_patches * n_embd)?,
            d_ff_up: alloc(n_patches * n_ff)?,
            d_ff_gate: if self.has_any_gate {
                Some(alloc(n_patches * n_ff)?)
            } else {
                None
            },
            d_mid: alloc(n_tokens * merge_dim)?,
            d_out: alloc(n_tokens * proj_dim)?,
            d_pos_y: self.stream.clone_htod(&pos_y).map_err(cuda_err)?,
            d_pos_x: self.stream.clone_htod(&pos_x).map_err(cuda_err)?,
            d_win_ids: match &win_ids_host {
                Some(w) => Some(self.stream.clone_htod(w).map_err(cuda_err)?),
                None => None,
            },
        })
    }

    fn launch_norm(
        &self,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n_rows: usize,
        width: usize,
        weight: Option<&CudaSlice<f32>>,
        bias: Option<&CudaSlice<f32>>,
        force_layer_norm: bool,
    ) -> Result<()> {
        let cfg = LaunchConfig {
            grid_dim: (to_u32(n_rows, "norm rows")?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let width_i = to_i32(width, "norm width")?;
        let eps = self.meta.eps;
        let has_w: i32 = i32::from(weight.is_some());
        let w_ref = weight.unwrap_or(&self.dummy_f32);

        if self.use_rms_norm && !force_layer_norm {
            let mut launch = self.stream.launch_builder(&self.kernels.rms_norm_rows);
            launch.arg(x);
            launch.arg(w_ref);
            launch.arg(out);
            launch.arg(&width_i);
            launch.arg(&eps);
            launch.arg(&has_w);
            unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        } else {
            let has_b: i32 = i32::from(bias.is_some());
            let b_ref = bias.unwrap_or(&self.dummy_f32);
            let mut launch = self.stream.launch_builder(&self.kernels.layer_norm_rows);
            launch.arg(x);
            launch.arg(w_ref);
            launch.arg(b_ref);
            launch.arg(out);
            launch.arg(&width_i);
            launch.arg(&eps);
            launch.arg(&has_w);
            launch.arg(&has_b);
            unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        }
        Ok(())
    }

    fn launch_linear(
        &self,
        x: &CudaSlice<f32>,
        n_rows: usize,
        lin: &DeviceLinear,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let m_i = to_i32(n_rows, "gemm M")?;
        let n_i = to_i32(lin.out_dim, "gemm N")?;
        let k_i = to_i32(lin.in_dim, "gemm K")?;
        let has_b: i32 = i32::from(lin.b.is_some());
        let b_ref = lin.b.as_ref().unwrap_or(&self.dummy_f32);
        if let Some(mma_fn) = &self.kernels.gemm_f32_f16_mma {
            let cfg = LaunchConfig {
                grid_dim: (
                    to_u32(lin.out_dim.div_ceil(64), "gemm mma grid x")?,
                    to_u32(n_rows.div_ceil(128), "gemm mma grid y")?,
                    1,
                ),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = self.stream.launch_builder(mma_fn);
            launch.arg(x);
            launch.arg(&lin.w_f16);
            launch.arg(b_ref);
            launch.arg(out);
            launch.arg(&m_i);
            launch.arg(&n_i);
            launch.arg(&k_i);
            launch.arg(&has_b);
            unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        } else {
            let grid_x = to_u32(lin.out_dim.div_ceil(64), "gemm grid x")?;
            let grid_y = to_u32(n_rows.div_ceil(64), "gemm grid y")?;
            let cfg = LaunchConfig {
                grid_dim: (grid_x, grid_y, 1),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = self.stream.launch_builder(&self.kernels.gemm_f32_f16);
            launch.arg(x);
            launch.arg(&lin.w_f16);
            launch.arg(b_ref);
            launch.arg(out);
            launch.arg(&m_i);
            launch.arg(&n_i);
            launch.arg(&k_i);
            launch.arg(&has_b);
            unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        }
        Ok(())
    }

    fn launch_activation(&self, buf: &mut CudaSlice<f32>, n: usize, op: FfnOp) -> Result<()> {
        let n_i = to_i32(n, "act n")?;
        let op_i = ffn_op_code(op);
        let cfg = LaunchConfig {
            grid_dim: (to_u32(n.div_ceil(256), "act grid")?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.activation_inplace);
        launch.arg(buf);
        launch.arg(&n_i);
        launch.arg(&op_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_gated_activation(
        &self,
        up: &mut CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        n: usize,
        op: FfnOp,
    ) -> Result<()> {
        let n_i = to_i32(n, "gated act n")?;
        let op_i = ffn_op_code(op);
        let cfg = LaunchConfig {
            grid_dim: (to_u32(n.div_ceil(256), "gated act grid")?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.gated_activation);
        launch.arg(up);
        launch.arg(gate);
        launch.arg(&n_i);
        launch.arg(&op_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn launch_add_inplace(
        &self,
        dst: &mut CudaSlice<f32>,
        src: &CudaSlice<f32>,
        n: usize,
    ) -> Result<()> {
        let n_i = to_i32(n, "add n")?;
        let cfg = LaunchConfig {
            grid_dim: (to_u32(n.div_ceil(256), "add grid")?, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.kernels.add_inplace);
        launch.arg(dst);
        launch.arg(src);
        launch.arg(&n_i);
        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        Ok(())
    }

    fn encode_rgb_full<F>(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        cancel: &CancelFlag,
        mut on_block: F,
    ) -> Result<EncodedImage>
    where
        F: FnMut(usize),
    {
        if width == 0 || height == 0 {
            return Err(Error::Invalid("CUDA ViT: image has zero dimension".into()));
        }
        let expected_rgb = (width as usize)
            .checked_mul(height as usize)
            .and_then(|p| p.checked_mul(3))
            .ok_or_else(|| Error::Invalid("CUDA ViT: image dimensions overflow".into()))?;
        if rgb.len() != expected_rgb {
            return Err(Error::Invalid(format!(
                "CUDA ViT: expected {expected_rgb} RGB bytes for {width}x{height}, got {}",
                rgb.len()
            )));
        }

        self.check_cancel(cancel)?;
        self.runtime.context().bind_to_thread().map_err(cuda_err)?;

        let ps = self.meta.patch_size;
        let merge = self.meta.n_merge;
        let factor = (ps * merge) as u32;
        let (out_w, out_h) = smart_resize_qwen_vl(
            width,
            height,
            factor,
            self.meta.image_min_pixels,
            self.meta.image_max_pixels,
        );

        let ow = out_w as usize;
        let oh = out_h as usize;
        let nx = ow / ps;
        let ny = oh / ps;
        let n_patches = nx * ny;
        let grid_w = nx / merge;
        let grid_h = ny / merge;
        let n_tokens = grid_w * grid_h;
        let n_embd = self.meta.n_embd;
        let n_head = self.meta.n_head;
        let d_head = self.meta.d_head;
        let n_ff = self.meta.n_ff;
        let merge_dim = n_embd * merge * merge;
        let proj_dim = self.meta.projection_dim;
        let patch_dim = 3 * ps * ps;

        let mut ws_guard = self.workspace.lock().expect("CUDA ViT workspace poisoned");
        let need_alloc = match ws_guard.as_ref() {
            Some(w) => w.ow != ow || w.oh != oh || w.n_patches != n_patches,
            None => true,
        };
        if need_alloc {
            *ws_guard = Some(self.allocate_workspace(ow, oh)?);
        }
        let ws = ws_guard.as_mut().expect("workspace initialized above");

        // 1. Upload raw RGB and run GPU resize + CHW normalization.
        let d_rgb = self.stream.clone_htod(rgb).map_err(cuda_err)?;

        let m = self.meta.image_mean;
        let is = [
            1.0 / self.meta.image_std[0],
            1.0 / self.meta.image_std[1],
            1.0 / self.meta.image_std[2],
        ];
        if width == out_w && height == out_h {
            let plane = ow * oh;
            let plane_i = to_i32(plane, "plane")?;
            let cfg = LaunchConfig {
                grid_dim: (to_u32(plane.div_ceil(256), "norm chw grid")?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut launch = self.stream.launch_builder(&self.kernels.rgb_to_norm_chw);
            launch.arg(&d_rgb);
            launch.arg(&mut ws.d_chw);
            launch.arg(&plane_i);
            launch.arg(&m[0]);
            launch.arg(&m[1]);
            launch.arg(&m[2]);
            launch.arg(&is[0]);
            launch.arg(&is[1]);
            launch.arg(&is[2]);
            unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        } else {
            let in_w_i = to_i32(width as usize, "in_w")?;
            let in_h_i = to_i32(height as usize, "in_h")?;
            let ow_i = to_i32(ow, "out_w")?;
            let oh_i = to_i32(oh, "out_h")?;
            let mut d_horiz = self
                .stream
                .alloc_zeros::<f32>(height as usize * ow * 3)
                .map_err(cuda_err)?;
            {
                let cfg = LaunchConfig {
                    grid_dim: (
                        to_u32(ow.div_ceil(16), "resize horiz gx")?,
                        to_u32((height as usize).div_ceil(16), "resize horiz gy")?,
                        1,
                    ),
                    block_dim: (16, 16, 1),
                    shared_mem_bytes: 0,
                };
                let mut launch = self
                    .stream
                    .launch_builder(&self.kernels.resize_horiz_bicubic);
                launch.arg(&d_rgb);
                launch.arg(&mut d_horiz);
                launch.arg(&in_w_i);
                launch.arg(&in_h_i);
                launch.arg(&ow_i);
                unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
            }
            {
                let cfg = LaunchConfig {
                    grid_dim: (
                        to_u32(ow.div_ceil(16), "resize vert gx")?,
                        to_u32(oh.div_ceil(16), "resize vert gy")?,
                        1,
                    ),
                    block_dim: (16, 16, 1),
                    shared_mem_bytes: 0,
                };
                let mut launch = self
                    .stream
                    .launch_builder(&self.kernels.resize_vert_bicubic_norm_chw);
                launch.arg(&d_horiz);
                launch.arg(&mut ws.d_chw);
                launch.arg(&in_h_i);
                launch.arg(&ow_i);
                launch.arg(&oh_i);
                launch.arg(&m[0]);
                launch.arg(&m[1]);
                launch.arg(&m[2]);
                launch.arg(&is[0]);
                launch.arg(&is[1]);
                launch.arg(&is[2]);
                unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
            }
        }
        drop(d_rgb);

        // 2. Extract patches in spatial-merge order and run patch embedding projection.
        {
            let total = n_patches * patch_dim;
            let cfg = LaunchConfig {
                grid_dim: (to_u32(total.div_ceil(256), "extract patches grid")?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let ow_i = to_i32(ow, "ow")?;
            let oh_i = to_i32(oh, "oh")?;
            let ps_i = to_i32(ps, "ps")?;
            let merge_i = to_i32(merge, "merge")?;
            let gw_i = to_i32(grid_w, "grid_w")?;
            let np_i = to_i32(n_patches, "n_patches")?;
            let pd_i = to_i32(patch_dim, "patch_dim")?;
            let mut launch = self
                .stream
                .launch_builder(&self.kernels.extract_patches_merged);
            launch.arg(&ws.d_chw);
            launch.arg(&mut ws.d_patches);
            launch.arg(&ow_i);
            launch.arg(&oh_i);
            launch.arg(&ps_i);
            launch.arg(&merge_i);
            launch.arg(&gw_i);
            launch.arg(&np_i);
            launch.arg(&pd_i);
            unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        }

        self.launch_linear(&ws.d_patches, n_patches, &self.patch_proj, &mut ws.d_hidden)?;

        // 3. Optional bilinear-interpolated learned 2D position embeddings.
        if let Some((d_pos_tbl, side)) = &self.pos_embd {
            let total = n_patches * n_embd;
            let cfg = LaunchConfig {
                grid_dim: (to_u32(total.div_ceil(256), "pos embd grid")?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let side_i = to_i32(*side, "side")?;
            let nx_i = to_i32(nx, "nx")?;
            let ny_i = to_i32(ny, "ny")?;
            let gw_i = to_i32(grid_w, "grid_w")?;
            let merge_i = to_i32(merge, "merge")?;
            let ne_i = to_i32(n_embd, "n_embd")?;
            let np_i = to_i32(n_patches, "n_patches")?;
            let mut launch = self
                .stream
                .launch_builder(&self.kernels.add_pos_embd_bilinear);
            launch.arg(&mut ws.d_hidden);
            launch.arg(d_pos_tbl);
            launch.arg(&side_i);
            launch.arg(&nx_i);
            launch.arg(&ny_i);
            launch.arg(&gw_i);
            launch.arg(&merge_i);
            launch.arg(&ne_i);
            launch.arg(&np_i);
            unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
        }

        if let Some(pre_w) = &self.pre_ln_w {
            self.launch_norm(
                &ws.d_hidden,
                &mut ws.d_normed,
                n_patches,
                n_embd,
                Some(pre_w),
                self.pre_ln_b.as_ref(),
                false,
            )?;
            std::mem::swap(&mut ws.d_hidden, &mut ws.d_normed);
        }

        let np_i = to_i32(n_patches, "n_patches")?;
        let ne_i = to_i32(n_embd, "n_embd")?;
        let nh_i = to_i32(n_head, "n_head")?;
        let dh_i = to_i32(d_head, "d_head")?;
        let kq_scale = (d_head as f32).sqrt().recip();
        let rope_theta = self.meta.rope_theta;

        let mut deepstack_out = Vec::new();

        // 4. Transformer blocks (checking CancelFlag before every block).
        for (il, layer) in self.layers.iter().enumerate() {
            on_block(il);
            self.check_cancel(cancel)?;

            self.launch_norm(
                &ws.d_hidden,
                &mut ws.d_normed,
                n_patches,
                n_embd,
                Some(&layer.ln1_w),
                layer.ln1_b.as_ref(),
                false,
            )?;

            match &layer.qkv {
                DeviceQkv::Fused(qkv_lin) => {
                    self.launch_linear(&ws.d_normed, n_patches, qkv_lin, &mut ws.d_qkv)?;
                    let total = n_patches * n_embd;
                    let cfg = LaunchConfig {
                        grid_dim: (to_u32(total.div_ceil(256), "split qkv grid")?, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut launch = self.stream.launch_builder(&self.kernels.split_qkv_f32);
                    launch.arg(&ws.d_qkv);
                    launch.arg(&mut ws.d_q);
                    launch.arg(&mut ws.d_k);
                    launch.arg(&mut ws.d_v);
                    launch.arg(&np_i);
                    launch.arg(&ne_i);
                    unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
                }
                DeviceQkv::Split { q, k, v } => {
                    self.launch_linear(&ws.d_normed, n_patches, q, &mut ws.d_q)?;
                    self.launch_linear(&ws.d_normed, n_patches, k, &mut ws.d_k)?;
                    self.launch_linear(&ws.d_normed, n_patches, v, &mut ws.d_v)?;
                }
            }

            // 2D Vision M-RoPE on Q and K.
            {
                let total = n_patches * n_head * (d_head / 4);
                let cfg = LaunchConfig {
                    grid_dim: (to_u32(total.div_ceil(256), "rope grid")?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut launch = self.stream.launch_builder(&self.kernels.apply_qwen_rope_qk);
                launch.arg(&mut ws.d_q);
                launch.arg(&mut ws.d_k);
                launch.arg(&ws.d_pos_y);
                launch.arg(&ws.d_pos_x);
                launch.arg(&np_i);
                launch.arg(&nh_i);
                launch.arg(&dh_i);
                launch.arg(&rope_theta);
                unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
            }

            // Bidirectional multi-head attention (shared-memory tiled for d_head <= 128).
            {
                let full_attn = self.n_wa_pattern == 0 || (il + 1) % self.n_wa_pattern == 0;
                let has_window: i32 = i32::from(!full_attn && ws.d_win_ids.is_some());
                let win_ref = if has_window != 0 {
                    ws.d_win_ids.as_ref().unwrap_or(&self.dummy_i32)
                } else {
                    &self.dummy_i32
                };
                if d_head <= TILED_ATTN_MAX_HEAD_DIM {
                    let mma_choice = if d_head <= 80 {
                        self.kernels
                            .bidirectional_attention_mma_d80
                            .as_ref()
                            .map(|f| (f, 80usize))
                    } else {
                        self.kernels
                            .bidirectional_attention_mma_d128
                            .as_ref()
                            .map(|f| (f, 128usize))
                    };
                    if let Some((mma_attn, d_pad)) = mma_choice {
                        let d_stride = d_pad + 8;
                        let smem_u16 = (64 + 32) * d_stride + d_pad * 40;
                        let shared_bytes = to_u32(
                            smem_u16 * std::mem::size_of::<u16>()
                                + 32 * std::mem::size_of::<i32>(),
                            "attn mma smem",
                        )?;
                        let cfg = LaunchConfig {
                            grid_dim: (
                                to_u32(n_patches.div_ceil(64), "attn mma grid x")?,
                                to_u32(n_head, "attn mma grid y")?,
                                1,
                            ),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: shared_bytes,
                        };
                        let mut launch = self.stream.launch_builder(mma_attn);
                        launch.arg(&ws.d_q);
                        launch.arg(&ws.d_k);
                        launch.arg(&ws.d_v);
                        launch.arg(win_ref);
                        launch.arg(&mut ws.d_attn_out);
                        launch.arg(&np_i);
                        launch.arg(&nh_i);
                        launch.arg(&dh_i);
                        launch.arg(&kq_scale);
                        launch.arg(&has_window);
                        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
                    } else {
                        let shared_bytes = to_u32(
                            (64 * d_head + 32) * std::mem::size_of::<f32>(),
                            "attn smem",
                        )?;
                        let cfg = LaunchConfig {
                            grid_dim: (
                                to_u32(n_patches.div_ceil(64), "attn tiled grid x")?,
                                to_u32(n_head, "attn tiled grid y")?,
                                1,
                            ),
                            block_dim: (32, 16, 1),
                            shared_mem_bytes: shared_bytes,
                        };
                        let mut launch = self
                            .stream
                            .launch_builder(&self.kernels.bidirectional_attention_tiled);
                        launch.arg(&ws.d_q);
                        launch.arg(&ws.d_k);
                        launch.arg(&ws.d_v);
                        launch.arg(win_ref);
                        launch.arg(&mut ws.d_attn_out);
                        launch.arg(&np_i);
                        launch.arg(&nh_i);
                        launch.arg(&dh_i);
                        launch.arg(&kq_scale);
                        launch.arg(&has_window);
                        unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
                    }
                } else {
                    let cfg = LaunchConfig {
                        grid_dim: (
                            to_u32(n_patches.div_ceil(4), "attn grid x")?,
                            to_u32(n_head, "attn grid y")?,
                            1,
                        ),
                        block_dim: (32, 4, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut launch = self
                        .stream
                        .launch_builder(&self.kernels.bidirectional_attention);
                    launch.arg(&ws.d_q);
                    launch.arg(&ws.d_k);
                    launch.arg(&ws.d_v);
                    launch.arg(win_ref);
                    launch.arg(&mut ws.d_attn_out);
                    launch.arg(&np_i);
                    launch.arg(&nh_i);
                    launch.arg(&dh_i);
                    launch.arg(&kq_scale);
                    launch.arg(&has_window);
                    unsafe { launch.launch(cfg) }.map_err(cuda_err)?;
                }
            }

            // Output projection + residual.
            self.launch_linear(&ws.d_attn_out, n_patches, &layer.o, &mut ws.d_proj_out)?;
            self.launch_add_inplace(&mut ws.d_hidden, &ws.d_proj_out, n_patches * n_embd)?;

            // MLP block: norm -> up / (optional gate) -> activation -> down -> residual.
            self.launch_norm(
                &ws.d_hidden,
                &mut ws.d_normed,
                n_patches,
                n_embd,
                Some(&layer.ln2_w),
                layer.ln2_b.as_ref(),
                false,
            )?;
            self.launch_linear(&ws.d_normed, n_patches, &layer.ff_up, &mut ws.d_ff_up)?;
            if let (Some(gate_lin), Some(gate_buf)) = (&layer.ff_gate, &mut ws.d_ff_gate) {
                self.launch_linear(&ws.d_normed, n_patches, gate_lin, gate_buf)?;
                self.launch_gated_activation(
                    &mut ws.d_ff_up,
                    gate_buf,
                    n_patches * n_ff,
                    self.meta.ffn_op,
                )?;
            } else {
                self.launch_activation(&mut ws.d_ff_up, n_patches * n_ff, self.meta.ffn_op)?;
            }
            self.launch_linear(&ws.d_ff_up, n_patches, &layer.ff_down, &mut ws.d_proj_out)?;
            self.launch_add_inplace(&mut ws.d_hidden, &ws.d_proj_out, n_patches * n_embd)?;

            // Optional Qwen3-VL Deepstack spatial merger head.
            if let Some(ds) = &layer.deepstack {
                let mut d_ds_normed = self
                    .stream
                    .alloc_zeros::<f32>(n_tokens * merge_dim)
                    .map_err(cuda_err)?;
                self.launch_norm(
                    &ws.d_hidden,
                    &mut d_ds_normed,
                    n_tokens,
                    merge_dim,
                    Some(&ds.norm_w),
                    ds.norm_b.as_ref(),
                    true,
                )?;
                let mut d_ds_mid = self
                    .stream
                    .alloc_zeros::<f32>(n_tokens * merge_dim)
                    .map_err(cuda_err)?;
                self.launch_linear(&d_ds_normed, n_tokens, &ds.fc1, &mut d_ds_mid)?;
                self.launch_activation(&mut d_ds_mid, n_tokens * merge_dim, FfnOp::Gelu)?;
                let mut d_ds_out = self
                    .stream
                    .alloc_zeros::<f32>(n_tokens * proj_dim)
                    .map_err(cuda_err)?;
                self.launch_linear(&d_ds_mid, n_tokens, &ds.fc2, &mut d_ds_out)?;
                let host_ds = self.stream.clone_dtoh(&d_ds_out).map_err(cuda_err)?;
                deepstack_out.push(host_ds);
            }
        }

        self.check_cancel(cancel)?;

        if let Some(post_w) = &self.post_ln_w {
            self.launch_norm(
                &ws.d_hidden,
                &mut ws.d_normed,
                n_patches,
                n_embd,
                Some(post_w),
                self.post_ln_b.as_ref(),
                false,
            )?;
            std::mem::swap(&mut ws.d_hidden, &mut ws.d_normed);
        }

        // 5. Spatial merger MLP: [n_tokens, merge_dim] -> mm.0 -> GELU -> mm.2.
        self.launch_linear(&ws.d_hidden, n_tokens, &self.mm_0, &mut ws.d_mid)?;
        self.launch_activation(&mut ws.d_mid, n_tokens * merge_dim, FfnOp::Gelu)?;
        self.launch_linear(&ws.d_mid, n_tokens, &self.mm_1, &mut ws.d_out)?;

        let embeddings = self.stream.clone_dtoh(&ws.d_out).map_err(cuda_err)?;
        if embeddings.iter().any(|v| !v.is_finite()) {
            return Err(Error::Backend(
                "non-finite vision embeddings from CUDA Qwen-VL encoder".into(),
            ));
        }

        Ok(EncodedImage {
            embeddings,
            n_tokens,
            n_embd: proj_dim,
            grid_w,
            grid_h,
            deepstack: deepstack_out,
        })
    }
}
