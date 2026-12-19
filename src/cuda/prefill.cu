// Token-major dense projections share one weight decode across four prompt rows.
template<int Kind, bool Grouped = false, int Tile = 4>
__device__ void prompt_tile_workspace(const u8 *w, const float *x, float *y,
                           int width, int rows, int tokens, float partial[][256],
                           const int *groups = nullptr, int used = 1, int batched = 0) {
    int row = blockIdx.x, first = blockIdx.y * Tile, lane = threadIdx.x;
    int expert = Grouped ? groups[blockIdx.y * 5] : 0;
    if (expert < 0) return;
    int assignments[Tile];
    #pragma unroll
    for (int t = 0; t < Tile; t++)
        assignments[t] = Grouped ? groups[blockIdx.y * 5 + t + 1]
                                : (first + t < tokens ? first + t : -1);
    float sums[Tile] = {};
    for (int i = lane; i < width; i += 256) {
        float decoded = weight(w, Kind, ((u64)expert * rows + row) * width + i);
        #pragma unroll
        for (int t = 0; t < Tile; t++) {
            if (assignments[t] >= 0) {
                int input = Grouped && !batched ? assignments[t] / used : assignments[t];
                sums[t] += decoded * x[(u64)input * width + i];
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Tile; t++) partial[t][lane] = sums[t];
    __syncthreads();
    for (int stride = 128; stride >= 64; stride /= 2) {
        if (lane < stride) {
            #pragma unroll
            for (int t = 0; t < Tile; t++)
                partial[t][lane] += partial[t][lane + stride];
        }
        __syncthreads();
    }
    if (lane < 32) {
        #pragma unroll
        for (int t = 0; t < Tile; t++) {
            float sum = partial[t][lane] + partial[t][lane + 32];
            for (int stride = 16; stride > 0; stride /= 2)
                sum += __shfl_down_sync(0xffffffff, sum, stride);
            if (lane == 0 && assignments[t] >= 0)
                y[(u64)assignments[t] * rows + row] = sum;
        }
    }
}

template<int Kind, bool Grouped = false, int Tile = 4>
__device__ void prompt_tile(const u8 *w, const float *x, float *y,
                           int width, int rows, int tokens,
                           const int *groups = nullptr, int used = 1, int batched = 0) {
    __shared__ float partial[Tile][256];
    prompt_tile_workspace<Kind, Grouped, Tile>(
        w, x, y, width, rows, tokens, partial, groups, used, batched);
}

extern "C" __global__ void prefill_matmul(const u8 *w, int kind, const float *x,
                                        float *y, int width, int rows, int tokens) {
    __shared__ float partial[4][256];
    switch (kind) {
        case 0: prompt_tile_workspace<0>(w, x, y, width, rows, tokens, partial); break;
        case 1: prompt_tile_workspace<1>(w, x, y, width, rows, tokens, partial); break;
        case 2: prompt_tile_workspace<2>(w, x, y, width, rows, tokens, partial); break;
        case 3: prompt_tile_workspace<3>(w, x, y, width, rows, tokens, partial); break;
        case 6: prompt_tile_workspace<6>(w, x, y, width, rows, tokens, partial); break;
        case 7: prompt_tile_workspace<7>(w, x, y, width, rows, tokens, partial); break;
        case 8: prompt_tile_workspace<8>(w, x, y, width, rows, tokens, partial); break;
        case 10: prompt_tile_workspace<10>(w, x, y, width, rows, tokens, partial); break;
        case 11: prompt_tile_workspace<11>(w, x, y, width, rows, tokens, partial); break;
        case 12: prompt_tile_workspace<12>(w, x, y, width, rows, tokens, partial); break;
        case 13: prompt_tile_workspace<13>(w, x, y, width, rows, tokens, partial); break;
        case 14: prompt_tile_workspace<14>(w, x, y, width, rows, tokens, partial); break;
        case 20: prompt_tile_workspace<20>(w, x, y, width, rows, tokens, partial); break;
        case 23: prompt_tile_workspace<23>(w, x, y, width, rows, tokens, partial); break;
        case 16: prompt_tile_workspace<16>(w, x, y, width, rows, tokens, partial); break;
        case 17: prompt_tile_workspace<17>(w, x, y, width, rows, tokens, partial); break;
        case 19: prompt_tile_workspace<19>(w, x, y, width, rows, tokens, partial); break;
        case 21: prompt_tile_workspace<21>(w, x, y, width, rows, tokens, partial); break;
        case 29: prompt_tile_workspace<29>(w, x, y, width, rows, tokens, partial); break;
        case 30: prompt_tile_workspace<30>(w, x, y, width, rows, tokens, partial); break;
        case 39: prompt_tile_workspace<39>(w, x, y, width, rows, tokens, partial); break;
        case 42: prompt_tile_workspace<42>(w, x, y, width, rows, tokens, partial); break;
    }
}

extern "C" __global__ void prefill_matmul_8(const u8 *w, int kind, const float *x,
                                            float *y, int width, int rows, int tokens) {
    __shared__ float partial[8][256];
    switch (kind) {
        case 0: prompt_tile_workspace<0, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 1: prompt_tile_workspace<1, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 2: prompt_tile_workspace<2, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 3: prompt_tile_workspace<3, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 6: prompt_tile_workspace<6, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 7: prompt_tile_workspace<7, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 8: prompt_tile_workspace<8, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 10: prompt_tile_workspace<10, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 11: prompt_tile_workspace<11, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 12: prompt_tile_workspace<12, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 13: prompt_tile_workspace<13, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 14: prompt_tile_workspace<14, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 20: prompt_tile_workspace<20, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 23: prompt_tile_workspace<23, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 16: prompt_tile_workspace<16, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 17: prompt_tile_workspace<17, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 19: prompt_tile_workspace<19, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 21: prompt_tile_workspace<21, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 29: prompt_tile_workspace<29, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 30: prompt_tile_workspace<30, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 39: prompt_tile_workspace<39, false, 8>(w, x, y, width, rows, tokens, partial); break;
        case 42: prompt_tile_workspace<42, false, 8>(w, x, y, width, rows, tokens, partial); break;
    }
}

extern "C" __global__ void prefill_embedding(const u8 *w, int kind, const int *tokens,
                                            float *x, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int token = blockIdx.y;
    if (i < width)
        x[(u64)token * width + i] = weight(w, kind, (u64)tokens[token] * width + i);
}

template<int Tile>
__device__ void group_expert_tiles(const int *ids, int *groups, int experts,
                                  int used, int tokens, int slots, int *tile_counts) {
    int lane = threadIdx.x, assignments = tokens * used;
    for (int i = lane; i < slots * (Tile + 1); i += 256) groups[i] = -1;
    // A block handles all experts in rounds so models with >256 experts remain valid.
    int base = 0;
    for (int first = 0; first < experts; first += 256) {
        int expert = first + lane, count = 0;
        if (expert < experts) {
            for (int i = 0; i < assignments; i++) count += ids[i] == expert;
        }
        tile_counts[lane] = (count + Tile - 1) / Tile;
        __syncthreads();
        int offset = base;
        for (int i = 0; i < lane; i++) offset += tile_counts[i];
        if (expert < experts) {
            for (int i = 0, selected = 0; i < assignments; i++) {
                if (ids[i] == expert) {
                    int tile = offset + selected / Tile;
                    groups[tile * (Tile + 1)] = expert;
                    groups[tile * (Tile + 1) + selected % Tile + 1] = i;
                    selected++;
                }
            }
        }
        for (int i = 0; i < 256; i++) base += tile_counts[i];
        // Protect shared counts before the next round and initialized padding
        // before any thread in this round writes a tile descriptor.
        __syncthreads();
    }
}

extern "C" __global__ void group_experts(const int *ids, int *groups, int experts,
                                       int used, int tokens, int slots) {
    __shared__ int tile_counts[256];
    group_expert_tiles<4>(ids, groups, experts, used, tokens, slots, tile_counts);
}

// One 256-thread block; allocate 9 * min(tokens*used, ceil(tokens*used/8)+experts-1)
// ints. Negative assignment slots and unused descriptors are initialized to -1.
extern "C" __global__ void group_experts_tiled(const int *ids, int *groups, int experts,
                                             int used, int tokens, int slots) {
    __shared__ int tile_counts[256];
    group_expert_tiles<8>(ids, groups, experts, used, tokens, slots, tile_counts);
}

extern "C" __global__ void grouped_matmul(const u8 *w, int kind, const float *x, float *y,
                                         int width, int rows, const int *groups,
                                         int used, int batched) {
    __shared__ float partial[4][256];
    switch (kind) {
        case 0: prompt_tile_workspace<0, true>(w, x, y, width, rows, 0, partial, groups, used, batched); break;
        case 1: prompt_tile_workspace<1, true>(w, x, y, width, rows, 0, partial, groups, used, batched); break;
        case 6: prompt_tile_workspace<6, true>(w, x, y, width, rows, 0, partial, groups, used, batched); break;
        case 8: prompt_tile_workspace<8, true>(w, x, y, width, rows, 0, partial, groups, used, batched); break;
        case 12: prompt_tile_workspace<12, true>(w, x, y, width, rows, 0, partial, groups, used, batched); break;
        case 14: prompt_tile_workspace<14, true>(w, x, y, width, rows, 0, partial, groups, used, batched); break;
        case 30: prompt_tile_workspace<30, true>(w, x, y, width, rows, 0, partial, groups, used, batched); break;
        case 23: prompt_tile_workspace<23, true>(w, x, y, width, rows, 0, partial, groups, used, batched); break;
        case 16: prompt_tile_workspace<16, true>(w, x, y, width, rows, 0, partial, groups, used, batched); break;
        case 17: prompt_tile_workspace<17, true>(w, x, y, width, rows, 0, partial, groups, used, batched); break;
        case 19: prompt_tile_workspace<19, true>(w, x, y, width, rows, 0, partial, groups, used, batched); break;
        case 21: prompt_tile_workspace<21, true>(w, x, y, width, rows, 0, partial, groups, used, batched); break;
        case 29: prompt_tile_workspace<29, true>(w, x, y, width, rows, 0, partial, groups, used, batched); break;
        case 39: prompt_tile_workspace<39, true>(w, x, y, width, rows, 0, partial, groups, used, batched); break;
        case 42: prompt_tile_workspace<42, true>(w, x, y, width, rows, 0, partial, groups, used, batched); break;
    }
}

// Each warp owns one row at a time and broadcasts quant-block metadata.
// The padded row stride avoids bank conflicts when compute lanes select rows.
template<int Kind, int RowTile, int KTile, int Warps = 8>
__device__ void projection_weights(const u8 *w, float weights[][KTile + 1],
                                   int width, int rows, int expert, int first_row, int first_k) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int r = warp; r < RowTile; r += Warps) {
        int row = first_row + r;
        if (row >= rows) {
            for (int k = lane; k < KTile; k += 32) weights[r][k] = 0.0f;
            continue;
        }
        if (KTile == 32 && Kind != 0 && Kind != 1 && Kind != 30) {
            u64 index = ((u64)expert * rows + row) * width + first_k;
            if (first_k + 32 <= width && index % 32 == 0) {
                // All lanes own valid weights; only decoded operands are staged.
                weights[r][lane] = warp_weight<Kind>(w, index + lane);
                continue;
            }
        }
        int column = 0;
        while (column < KTile && first_k + column < width) {
            constexpr int Block = Kind == 12 || Kind == 14 ? 256 : 32;
            constexpr int Bytes = Kind == 6 ? 22 : Kind == 8 ? 34 : Kind == 12 ? 144 : 210;
            u64 index = ((u64)expert * rows + row) * width + first_k + column;
            int first = index % Block;
            int count = min(Block - first, min(KTile - column, width - first_k - column));
            const u8 *p = w;
            float d = 0.0f, minimum = 0.0f, scale = 0.0f, offset = 0.0f;
            unsigned int high_bits = 0;
            if (Kind != 0 && Kind != 1 && Kind != 30) {
                p = w + (index / Block) * Bytes;
                if (lane == 0) d = half_value(p + (Kind == 14 ? 208 : 0));
                d = __shfl_sync(0xffffffff, d, 0);
                if (Kind == 6) {
                    if (lane == 0)
                        high_bits = (unsigned int)p[2] | ((unsigned int)p[3] << 8)
                            | ((unsigned int)p[4] << 16) | ((unsigned int)p[5] << 24);
                    high_bits = __shfl_sync(0xffffffff, high_bits, 0);
                }
                if (Kind == 12) {
                    if (lane == 0) minimum = half_value(p + 2);
                    minimum = __shfl_sync(0xffffffff, minimum, 0);
                    if (lane < 8) {
                        const u8 *s = p + 4;
                        int sc = lane < 4 ? s[lane] & 63
                            : (s[lane + 4] & 15) | ((s[lane - 4] >> 6) << 4);
                        int mn = lane < 4 ? s[lane + 4] & 63
                            : (s[lane + 4] >> 4) | ((s[lane] >> 6) << 4);
                        scale = d * (float)sc;
                        offset = minimum * (float)mn;
                    }
                }
                if (Kind == 14 && lane < 16)
                    scale = d * (float)((const signed char *)p)[192 + lane];
            }
            for (int start = 0; start < count; start += 32) {
                int i = first + start + lane;
                float sc = 0.0f, mn = 0.0f;
                if (Kind == 12) {
                    sc = __shfl_sync(0xffffffff, scale, i / 32);
                    mn = __shfl_sync(0xffffffff, offset, i / 32);
                }
                if (Kind == 14) sc = __shfl_sync(0xffffffff, scale, i / 16);
                if (start + lane < count) {
                    float value;
                    if (Kind == 0) value = ((const float *)w)[index + start + lane];
                    if (Kind == 1) value = half_value(w + (index + start + lane) * 2);
                    if (Kind == 30) value = weight(w, 30, index + start + lane);
                    if (Kind == 6) {
                        int q = ((p[6 + i % 16] >> (4 * (i / 16))) & 15)
                            + ((high_bits >> i) & 1) * 16 - 16;
                        value = d * (float)q;
                    }
                    if (Kind == 8) value = d * (float)((const signed char *)p)[2 + i];
                    if (Kind == 12) {
                        int q = (p[16 + (i / 64) * 32 + i % 32] >> (4 * ((i / 32) % 2))) & 15;
                        value = sc * (float)q - mn;
                    }
                    if (Kind == 14) {
                        int h = i / 128, l = i % 32, quarter = (i % 128) / 32;
                        int low = (p[h * 64 + l + (quarter % 2) * 32] >> (4 * (quarter / 2))) & 15;
                        int high = (p[128 + h * 32 + l] >> (2 * quarter)) & 3;
                        value = sc * (float)((low | (high << 4)) - 32);
                    }
                    weights[r][column + start + lane] = value;
                }
            }
            column += count;
        }
        for (int k = column + lane; k < KTile; k += 32) weights[r][k] = 0.0f;
    }
}

#if defined(CUDA_M8_PROTOTYPES) || defined(CUDA_REGISTER_PREFILL)
// Default mapping: eight F32 accumulators/thread, two rows by four tokens.
// Shared decoded weights preserve the existing GGUF reconstruction arithmetic;
// every output traverses K in increasing order (unlike the matvec reduction tree).
template<int Kind, int RowTile, int TokenTile, int KTile, int Threads, bool Grouped = false,
         int DescriptorTile = TokenTile, bool CoalescedInputs = false,
         int RowsPerThread = 2, int TokensPerThread = 4, int KUnroll = 1>
__device__ void projection_register_tiled(const u8 *w, const float *x, float *y,
                                          int width, int rows, int tokens,
                                          float weights[][KTile + 1],
                                          float activations[][TokenTile + 1],
                                          const int *groups = nullptr, int used = 1, int batched = 0) {
    int expert = Grouped ? groups[blockIdx.y * (DescriptorTile + 1)] : 0;
    if (expert < 0) return;
    int first_row = blockIdx.x * RowTile, first_token = blockIdx.y * TokenTile;
    int row = (threadIdx.x / (TokenTile / TokensPerThread)) * RowsPerThread;
    int token = (threadIdx.x % (TokenTile / TokensPerThread)) * TokensPerThread;
    float sums[RowsPerThread][TokensPerThread] = {};
    for (int first_k = 0; first_k < width; first_k += KTile) {
        projection_weights<Kind, RowTile, KTile, Threads / 32>(
            w, weights, width, rows, expert, first_row, first_k);
        for (int i = threadIdx.x; i < KTile * TokenTile; i += Threads) {
            int k = CoalescedInputs ? i % KTile : i / TokenTile;
            int t = CoalescedInputs ? i / KTile : i % TokenTile;
            if (Grouped) {
                int assignment = groups[blockIdx.y * (DescriptorTile + 1) + t + 1];
                int input = !batched && assignment >= 0 ? assignment / used : assignment;
                activations[k][t] = input >= 0 && first_k + k < width
                    ? x[(u64)input * width + first_k + k] : 0.0f;
            } else {
                activations[k][t] = first_token + t < tokens && first_k + k < width
                    ? x[(u64)(first_token + t) * width + first_k + k] : 0.0f;
            }
        }
        __syncthreads();
        int count = min(KTile, width - first_k);
        if (row < RowTile) {
            #pragma unroll (KUnroll)
            for (int k = 0; k < count; k++) {
                float values[TokensPerThread];
                #pragma unroll
                for (int t = 0; t < TokensPerThread; t++) values[t] = activations[k][token + t];
                #pragma unroll
                for (int r = 0; r < RowsPerThread; r++) {
                    float decoded = weights[row + r][k];
                    #pragma unroll
                    for (int t = 0; t < TokensPerThread; t++) sums[r][t] += decoded * values[t];
                }
            }
        }
        __syncthreads();
    }
    if (row >= RowTile) return;
    #pragma unroll
    for (int r = 0; r < RowsPerThread; r++) {
        #pragma unroll
        for (int t = 0; t < TokensPerThread; t++) {
            if (Grouped) {
                int assignment = groups[blockIdx.y * (DescriptorTile + 1) + token + t + 1];
                if (first_row + row + r < rows && assignment >= 0)
                    y[(u64)assignment * rows + first_row + row + r] = sums[r][t];
            } else {
                if (first_row + row + r < rows && first_token + token + t < tokens)
                    y[(u64)(first_token + token + t) * rows + first_row + row + r] = sums[r][t];
            }
        }
    }
}

template<int Kind, int RowTile, int TokenTile, int FixedWidth = 0>
__device__ void projection_reference_legacy(const u8 *w, const float *x, float *y,
                                           int width, int rows, int tokens,
                                           float partial[][TokenTile][128]) {
    int row = blockIdx.x * RowTile + threadIdx.x / 128;
    int lane = threadIdx.x % 128, first_token = blockIdx.y * TokenTile;
    if constexpr (FixedWidth != 0) width = FixedWidth;
    float sums[2][TokenTile] = {};
    for (int first_k = 0; first_k < width; first_k += 256) {
        float d = 0.0f, dm = 0.0f;
        const u8 *p = nullptr;
        int high_bits = 0;
        if constexpr (FixedWidth != 0) {
            constexpr int bytes = Kind == 12 ? 144 : Kind == 13 ? 176 : 210;
            p = w + ((u64)row * (FixedWidth / 256) + first_k / 256) * bytes;
            d = half_value(p + (Kind == 14 ? 208 : 0));
            if constexpr (Kind != 14) dm = half_value(p + 2);
            if constexpr (Kind == 13) high_bits = p[16 + lane % 32];
        }
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            int k = first_k + lane + half * 128;
            if (FixedWidth != 0 || (k < width && row < rows)) {
                float decoded;
                if constexpr (FixedWidth != 0 && (Kind == 12 || Kind == 13)) {
                    int g = lane / 32 + half * 4;
                    const u8 *s = p + 4;
                    int scale = half == 0 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
                    int minimum = half == 0 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
                    constexpr int low = Kind == 13 ? 48 : 16;
                    int q = (p[low + half * 64 + (lane / 64) * 32 + lane % 32] >> (4 * (g % 2))) & 15;
                    if constexpr (Kind == 13) q |= ((high_bits >> g) & 1) << 4;
                    decoded = d * (float)scale * (float)q - dm * (float)minimum;
                } else if constexpr (FixedWidth != 0 && Kind == 14) {
                    int quarter = lane / 32;
                    int low = (p[half * 64 + lane % 32 + (quarter % 2) * 32] >> (4 * (quarter / 2))) & 15;
                    int high = (p[128 + half * 32 + lane % 32] >> (2 * quarter)) & 3;
                    decoded = d * (float)((const signed char *)p)[192 + half * 8 + lane / 16]
                              * (float)((low | (high << 4)) - 32);
                } else {
                    decoded = weight(w, Kind, (u64)row * width + k);
                }
                #pragma unroll
                for (int t = 0; t < TokenTile; t++)
                    if (FixedWidth != 0 || first_token + t < tokens)
                        sums[half][t] += decoded * x[(u64)(first_token + t) * width + k];
            }
        }
    }
    int r = threadIdx.x / 128;
    #pragma unroll
    for (int t = 0; t < TokenTile; t++)
        partial[r][t][lane] = sums[0][t] + sums[1][t];
    __syncthreads();
    if (FixedWidth == 0 && lane < 64) {
        #pragma unroll
        for (int t = 0; t < TokenTile; t++)
            partial[r][t][lane] += partial[r][t][lane + 64];
    }
    if constexpr (FixedWidth == 0) __syncthreads();
    if (lane < 32) {
        #pragma unroll
        for (int t = 0; t < TokenTile; t++) {
            float sum;
            if constexpr (FixedWidth != 0) {
                sum = (partial[r][t][lane] + partial[r][t][lane + 64])
                    + (partial[r][t][lane + 32] + partial[r][t][lane + 96]);
            } else {
                sum = partial[r][t][lane] + partial[r][t][lane + 32];
            }
            for (int stride = 16; stride > 0; stride /= 2)
                sum += __shfl_down_sync(0xffffffff, sum, stride);
            if (lane == 0 && (FixedWidth != 0 || (row < rows && first_token + t < tokens)))
                y[(u64)(first_token + t) * rows + row] = sum;
        }
    }
}

#ifdef CUDA_M8_PROTOTYPES
// Pair the original lanes p and p+128 without changing either accumulation.
// The shared/warp reduction then reproduces the legacy 256-lane tree exactly.
template<int Kind, int RowTile, int TokenTile, int RowsPerLane = 1, bool Packed = false,
         int KUnroll = 1, bool Compact = false, int LaneGroup = 128, bool Interleaved = false>
__device__ void projection_reference_tiled(const u8 *w, const float *x, float *y,
                                          int width, int rows, int tokens,
                                          float partial[][TokenTile][Compact ? LaneGroup / 2 : LaneGroup]) {
    static_assert(RowTile % RowsPerLane == 0, "whole rows per lane group");
    static_assert(LaneGroup == 32 || LaneGroup == 64 || LaneGroup == 128, "whole warp lane groups");
    static_assert(!Interleaved || (LaneGroup == 128 && RowTile == 2 && RowsPerLane == 1),
                  "interleaved half warps own two rows");
    int group = Interleaved ? (threadIdx.x / 16) % 2 : threadIdx.x / LaneGroup;
    int first_row = blockIdx.x * RowTile + group * RowsPerLane;
    int lane = Interleaved ? threadIdx.x / 32 * 16 + threadIdx.x % 16
                          : threadIdx.x % LaneGroup;
    int first_token = blockIdx.y * TokenTile;
    float sums[RowsPerLane][256 / LaneGroup][TokenTile] = {};
    #pragma unroll (KUnroll)
    for (int first_k = 0; first_k < width; first_k += 256) {
        #pragma unroll
        for (int half = 0; half < 256 / LaneGroup; half++) {
            int k = first_k + lane + half * LaneGroup;
            if (k < width) {
                float decoded[RowsPerLane] = {};
                #pragma unroll
                for (int r = 0; r < RowsPerLane; r++) {
                    if (first_row + r < rows) {
                        u64 index = (u64)(first_row + r) * width + k;
                        decoded[r] = Packed && width % 32 == 0
                            ? warp_weight<Kind>(w, index) : weight(w, Kind, index);
                    }
                }
                #pragma unroll
                for (int t = 0; t < TokenTile; t++) {
                    if (first_token + t < tokens) {
                        float value = x[(u64)(first_token + t) * width + k];
                        #pragma unroll
                        for (int r = 0; r < RowsPerLane; r++)
                            if (first_row + r < rows) sums[r][half][t] += decoded[r] * value;
                    }
                }
            }
        }
    }
    int first_partial = group * RowsPerLane;
    // Fold whole legacy lane streams before moving the remaining partials.
    #pragma unroll
    for (int r = 0; r < RowsPerLane; r++) {
        #pragma unroll
        for (int t = 0; t < TokenTile; t++) {
            #pragma unroll
            for (int stride = 128 / LaneGroup; stride > 0; stride /= 2) {
                #pragma unroll
                for (int p = 0; p < stride; p++) sums[r][p][t] += sums[r][p + stride][t];
            }
        }
    }
    if (LaneGroup < 128) {
        if (LaneGroup == 64) {
            if (lane >= 32) {
                #pragma unroll
                for (int r = 0; r < RowsPerLane; r++) {
                    #pragma unroll
                    for (int t = 0; t < TokenTile; t++)
                        partial[first_partial + r][t][lane - 32] = sums[r][0][t];
                }
            }
            __syncthreads();
        }
        if (lane < 32) {
            #pragma unroll
            for (int r = 0; r < RowsPerLane; r++) {
                #pragma unroll
                for (int t = 0; t < TokenTile; t++) {
                    float sum = sums[r][0][t];
                    if (LaneGroup == 64) sum += partial[first_partial + r][t][lane];
                    for (int stride = 16; stride > 0; stride /= 2)
                        sum += __shfl_down_sync(0xffffffff, sum, stride);
                    if (lane == 0 && first_row + r < rows && first_token + t < tokens)
                        y[(u64)(first_token + t) * rows + first_row + r] = sum;
                }
            }
        }
        return;
    }
    #pragma unroll
    for (int r = 0; r < RowsPerLane; r++) {
        #pragma unroll
        for (int t = 0; t < TokenTile; t++) {
            if (!Compact || lane >= 64)
                partial[first_partial + r][t][Compact ? lane - 64 : lane] = sums[r][0][t];
        }
    }
    __syncthreads();
    if (lane < 64) {
        #pragma unroll
        for (int r = 0; r < RowsPerLane; r++) {
            #pragma unroll
            for (int t = 0; t < TokenTile; t++) {
                if (Compact) {
                    sums[r][0][t] += partial[first_partial + r][t][lane];
                    if (lane >= 32) partial[first_partial + r][t][lane] = sums[r][0][t];
                } else {
                    partial[first_partial + r][t][lane] += partial[first_partial + r][t][lane + 64];
                }
            }
        }
    }
    __syncthreads();
    if (Interleaved) {
        if (lane < 32) {
            #pragma unroll
            for (int t = 0; t < TokenTile; t++) {
                sums[0][0][t] = partial[first_partial][t][lane] + partial[first_partial][t][lane + 32];
                if (lane >= 16) partial[first_partial][t][lane + 64] = sums[0][0][t];
            }
        }
        __syncthreads();
        if (lane < 16) {
            #pragma unroll
            for (int t = 0; t < TokenTile; t++) {
                float sum = sums[0][0][t] + partial[first_partial][t][lane + 80];
                for (int stride = 8; stride > 0; stride /= 2)
                    sum += __shfl_down_sync(0xffffffff, sum, stride, 16);
                if (lane == 0 && first_row < rows && first_token + t < tokens)
                    y[(u64)(first_token + t) * rows + first_row] = sum;
            }
        }
        return;
    }
    if (lane < 32) {
        #pragma unroll
        for (int r = 0; r < RowsPerLane; r++) {
            #pragma unroll
            for (int t = 0; t < TokenTile; t++) {
                float sum = (Compact ? sums[r][0][t] : partial[first_partial + r][t][lane])
                    + partial[first_partial + r][t][lane + 32];
                for (int stride = 16; stride > 0; stride /= 2)
                    sum += __shfl_down_sync(0xffffffff, sum, stride);
                if (lane == 0 && first_row + r < rows && first_token + t < tokens)
                    y[(u64)(first_token + t) * rows + first_row + r] = sum;
            }
        }
    }
}

#endif
#ifdef CUDA_M8_PROTOTYPES
extern "C" __global__ void prefill_matmul_ref2x8(const u8 *w, int kind, const float *x,
                                                float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][8][128];
    if (kind == 12) projection_reference_tiled<12, 2, 8>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 2, 8>(w, x, y, width, rows, tokens, partial);
}
#endif
extern "C" __global__ void prefill_matmul_ref2x16(const u8 *w, int kind, const float *x,
                                                 float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][16][128];
    if (kind == 12) projection_reference_legacy<12, 2, 16>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_legacy<14, 2, 16>(w, x, y, width, rows, tokens, partial);
#ifdef CUDA_M8_PROTOTYPES
    if (kind == 8) projection_reference_legacy<8, 2, 16>(w, x, y, width, rows, tokens, partial);
#endif
#if defined(CUDA_M8_PROTOTYPES) || defined(QWEN35_HYBRID)
    if (kind == 13) projection_reference_legacy<13, 2, 16>(w, x, y, width, rows, tokens, partial);
#endif
}
#ifdef QWEN35_HYBRID
// Only complete row pairs and token tiles enter these fixed-width instantiations.
extern "C" __global__ void qwen35_projection_fixed(const u8 *w, int kind, const float *x,
                                                 float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][16][128];
    if (kind == 12 && width == 1024) projection_reference_legacy<12, 2, 16, 1024>(w, x, y, width, rows, tokens, partial);
    if (kind == 12 && width == 2048) projection_reference_legacy<12, 2, 16, 2048>(w, x, y, width, rows, tokens, partial);
    if (kind == 12 && width == 3584) projection_reference_legacy<12, 2, 16, 3584>(w, x, y, width, rows, tokens, partial);
    if (kind == 13 && width == 1024) projection_reference_legacy<13, 2, 16, 1024>(w, x, y, width, rows, tokens, partial);
    if (kind == 13 && width == 2048) projection_reference_legacy<13, 2, 16, 2048>(w, x, y, width, rows, tokens, partial);
    if (kind == 14 && width == 3584) projection_reference_legacy<14, 2, 16, 3584>(w, x, y, width, rows, tokens, partial);
}
#endif
#ifdef CUDA_M8_PROTOTYPES
extern "C" __global__ void prefill_matmul_refinterleave2x16(const u8 *w, int kind, const float *x,
                                                         float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][16][128];
    if (kind == 12) projection_reference_tiled<12, 2, 16, 1, false, 1, false, 128, true>(w, x, y, width, rows, tokens, partial);
    if (kind == 13) projection_reference_tiled<13, 2, 16, 1, false, 1, false, 128, true>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 2, 16, 1, false, 1, false, 128, true>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_refinterleave2x8(const u8 *w, int kind, const float *x,
                                                        float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][8][128];
    if (kind == 12) projection_reference_tiled<12, 2, 8, 1, false, 1, false, 128, true>(w, x, y, width, rows, tokens, partial);
    if (kind == 13) projection_reference_tiled<13, 2, 8, 1, false, 1, false, 128, true>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 2, 8, 1, false, 1, false, 128, true>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_ref4x16(const u8 *w, int kind, const float *x,
                                                 float *y, int width, int rows, int tokens) {
    __shared__ float partial[4][16][128];
    if (kind == 12) projection_reference_tiled<12, 4, 16>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 4, 16>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_reuse2x16(const u8 *w, int kind, const float *x,
                                                 float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][16][128];
    if (kind == 12) projection_reference_tiled<12, 2, 16, 2>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 2, 16, 2>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_reuse4x8(const u8 *w, int kind, const float *x,
                                                float *y, int width, int rows, int tokens) {
    __shared__ float partial[4][8][128];
    if (kind == 12) projection_reference_tiled<12, 4, 8, 2>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 4, 8, 2>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_reuse4x16(const u8 *w, int kind, const float *x,
                                                 float *y, int width, int rows, int tokens) {
    __shared__ float partial[4][16][128];
    if (kind == 12) projection_reference_tiled<12, 4, 16, 2>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 4, 16, 2>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_reuse4x8_r4(const u8 *w, int kind, const float *x,
                                                   float *y, int width, int rows, int tokens) {
    __shared__ float partial[4][8][128];
    if (kind == 12) projection_reference_tiled<12, 4, 8, 4>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 4, 8, 4>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_refpacked2x16(const u8 *w, int kind, const float *x,
                                                     float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][16][128];
    if (kind == 12) projection_reference_tiled<12, 2, 16, 1, true>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 2, 16, 1, true>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_ref2x16_u2(const u8 *w, int kind, const float *x,
                                                  float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][16][128];
    if (kind == 12) projection_reference_tiled<12, 2, 16, 1, false, 2>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 2, 16, 1, false, 2>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_ref2x16_u4(const u8 *w, int kind, const float *x,
                                                  float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][16][128];
    if (kind == 12) projection_reference_tiled<12, 2, 16, 1, false, 4>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 2, 16, 1, false, 4>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_ref2x16_u8(const u8 *w, int kind, const float *x,
                                                  float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][16][128];
    if (kind == 12) projection_reference_tiled<12, 2, 16, 1, false, 8>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 2, 16, 1, false, 8>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_ref2x16_u16(const u8 *w, int kind, const float *x,
                                                   float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][16][128];
    if (kind == 12) projection_reference_tiled<12, 2, 16, 1, false, 16>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 2, 16, 1, false, 16>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_ref2048(const u8 *w, int kind, const float *x,
                                               float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][16][128];
    if (kind == 12) projection_reference_tiled<12, 2, 16>(w, x, y, 2048, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 2, 16>(w, x, y, 2048, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_ref4096(const u8 *w, int kind, const float *x,
                                               float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][16][128];
    if (kind == 12) projection_reference_tiled<12, 2, 16>(w, x, y, 4096, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 2, 16>(w, x, y, 4096, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_refcompact2x16(const u8 *w, int kind, const float *x,
                                                      float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][16][64];
    if (kind == 12) projection_reference_tiled<12, 2, 16, 1, false, 1, true>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 2, 16, 1, false, 1, true>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_refcompact2x8(const u8 *w, int kind, const float *x,
                                                     float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][8][64];
    if (kind == 12) projection_reference_tiled<12, 2, 8, 1, false, 1, true>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 2, 8, 1, false, 1, true>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_ref64_2x8(const u8 *w, int kind, const float *x,
                                                 float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][8][32];
    if (kind == 12) projection_reference_tiled<12, 2, 8, 1, false, 1, true, 64>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 2, 8, 1, false, 1, true, 64>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_ref64_2x16(const u8 *w, int kind, const float *x,
                                                  float *y, int width, int rows, int tokens) {
    __shared__ float partial[2][16][32];
    if (kind == 12) projection_reference_tiled<12, 2, 16, 1, false, 1, true, 64>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 2, 16, 1, false, 1, true, 64>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_ref32_4x4(const u8 *w, int kind, const float *x,
                                                 float *y, int width, int rows, int tokens) {
    __shared__ float partial[4][4][16];
    if (kind == 12) projection_reference_tiled<12, 4, 4, 1, false, 1, true, 32>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 4, 4, 1, false, 1, true, 32>(w, x, y, width, rows, tokens, partial);
}
extern "C" __global__ void prefill_matmul_ref32_4x8(const u8 *w, int kind, const float *x,
                                                 float *y, int width, int rows, int tokens) {
    __shared__ float partial[4][8][16];
    if (kind == 12) projection_reference_tiled<12, 4, 8, 1, false, 1, true, 32>(w, x, y, width, rows, tokens, partial);
    if (kind == 14) projection_reference_tiled<14, 4, 8, 1, false, 1, true, 32>(w, x, y, width, rows, tokens, partial);
}
#endif

// Keep the 33-int descriptors; narrow only the useful compute in partial tiles.
extern "C" __global__ void grouped_matmul_reg32_counted(const u8 *w, int kind, const float *x,
                                                      float *y, int width, int rows,
                                                      const int *groups, int used, int batched) {
    if (groups[blockIdx.y * 33] < 0) return;
    __shared__ float weights[32][65], activations[64][33];
    int tile = groups[blockIdx.y * 33 + 9] < 0 ? 8
             : groups[blockIdx.y * 33 + 17] < 0 ? 16 : 32;
    if (tile == 8) {
        auto input = reinterpret_cast<float (*)[9]>(activations);
        if (kind == 12) projection_register_tiled<12, 32, 8, 64, 128, true, 32>(
            w, x, y, width, rows, 0, weights, input, groups, used, batched);
        if (kind == 14) projection_register_tiled<14, 32, 8, 64, 128, true, 32>(
            w, x, y, width, rows, 0, weights, input, groups, used, batched);
    } else if (tile == 16) {
        auto input = reinterpret_cast<float (*)[17]>(activations);
        if (kind == 12) projection_register_tiled<12, 32, 16, 64, 128, true, 32>(
            w, x, y, width, rows, 0, weights, input, groups, used, batched);
        if (kind == 14) projection_register_tiled<14, 32, 16, 64, 128, true, 32>(
            w, x, y, width, rows, 0, weights, input, groups, used, batched);
    } else {
        if (kind == 12) projection_register_tiled<12, 32, 32, 64, 128, true>(
            w, x, y, width, rows, 0, weights, activations, groups, used, batched);
        if (kind == 14) projection_register_tiled<14, 32, 32, 64, 128, true>(
            w, x, y, width, rows, 0, weights, activations, groups, used, batched);
    }
}

template<int KTile, int KUnroll = 1>
__device__ void grouped_coalesced_register(const u8 *w, int kind, const float *x,
                                           float *y, int width, int rows,
                                           const int *groups, int used, int batched) {
    if (groups[blockIdx.y * 33] < 0) return;
    __shared__ float weights[32][KTile + 1], activations[KTile][33];
    int tile = groups[blockIdx.y * 33 + 9] < 0 ? 8
             : groups[blockIdx.y * 33 + 17] < 0 ? 16 : 32;
    if (tile == 8) {
        auto input = reinterpret_cast<float (*)[9]>(activations);
        if (kind == 12) projection_register_tiled<12, 32, 8, KTile, 128, true, 32, true, 2, 4, KUnroll>(
            w, x, y, width, rows, 0, weights, input, groups, used, batched);
        if (kind == 14) projection_register_tiled<14, 32, 8, KTile, 128, true, 32, true, 2, 4, KUnroll>(
            w, x, y, width, rows, 0, weights, input, groups, used, batched);
    } else if (tile == 16) {
        auto input = reinterpret_cast<float (*)[17]>(activations);
        if (kind == 12) projection_register_tiled<12, 32, 16, KTile, 128, true, 32, true, 2, 4, KUnroll>(
            w, x, y, width, rows, 0, weights, input, groups, used, batched);
        if (kind == 14) projection_register_tiled<14, 32, 16, KTile, 128, true, 32, true, 2, 4, KUnroll>(
            w, x, y, width, rows, 0, weights, input, groups, used, batched);
    } else {
        if (kind == 12) projection_register_tiled<12, 32, 32, KTile, 128, true, 32, true, 2, 4, KUnroll>(
            w, x, y, width, rows, 0, weights, activations, groups, used, batched);
        if (kind == 14) projection_register_tiled<14, 32, 32, KTile, 128, true, 32, true, 2, 4, KUnroll>(
            w, x, y, width, rows, 0, weights, activations, groups, used, batched);
    }
}

extern "C" __global__ void grouped_matmul_coalesced_k32(const u8 *w, int kind, const float *x,
                                                       float *y, int width, int rows,
                                                       const int *groups, int used, int batched) {
    grouped_coalesced_register<32>(w, kind, x, y, width, rows, groups, used, batched);
}
#ifdef CUDA_M8_PROTOTYPES
extern "C" __global__ void grouped_matmul_unroll2(const u8 *w, int kind, const float *x,
                                                 float *y, int width, int rows,
                                                 const int *groups, int used, int batched) {
    grouped_coalesced_register<32, 2>(w, kind, x, y, width, rows, groups, used, batched);
}
extern "C" __global__ void grouped_matmul_unroll4(const u8 *w, int kind, const float *x,
                                                 float *y, int width, int rows,
                                                 const int *groups, int used, int batched) {
    grouped_coalesced_register<32, 4>(w, kind, x, y, width, rows, groups, used, batched);
}
#endif
extern "C" __global__ void grouped_matmul_unroll8(const u8 *w, int kind, const float *x,
                                                 float *y, int width, int rows,
                                                 const int *groups, int used, int batched) {
    grouped_coalesced_register<32, 8>(w, kind, x, y, width, rows, groups, used, batched);
}
#ifdef CUDA_M8_PROTOTYPES
extern "C" __global__ void grouped_matmul_unroll16(const u8 *w, int kind, const float *x,
                                                  float *y, int width, int rows,
                                                  const int *groups, int used, int batched) {
    grouped_coalesced_register<32, 16>(w, kind, x, y, width, rows, groups, used, batched);
}
extern "C" __global__ void grouped_matmul_unroll32(const u8 *w, int kind, const float *x,
                                                  float *y, int width, int rows,
                                                  const int *groups, int used, int batched) {
    grouped_coalesced_register<32, 32>(w, kind, x, y, width, rows, groups, used, batched);
}

template<int Kind, int RowTile, int TokenTile, int Threads, int TokenValues>
__device__ void grouped_balanced_tile(const u8 *w, const float *x, float *y,
                                      int width, int rows, float weights[][33],
                                      float activations[][TokenTile + 1],
                                      const int *groups, int used, int batched) {
    constexpr int RowValues = RowTile * TokenTile / (Threads * TokenValues);
    static_assert(RowValues > 0 && RowValues * TokenValues * Threads == RowTile * TokenTile,
                  "every thread must own complete outputs");
    projection_register_tiled<Kind, RowTile, TokenTile, 32, Threads, true, 32,
                              true, RowValues, TokenValues>(
        w, x, y, width, rows, 0, weights, activations, groups, used, batched);
}

template<int RowTile, int Threads>
__device__ void grouped_balanced_register(const u8 *w, int kind, const float *x,
                                          float *y, int width, int rows,
                                          const int *groups, int used, int batched) {
    if (groups[blockIdx.y * 33] < 0) return;
    __shared__ float weights[RowTile][33], activations[32][33];
    int tile = groups[blockIdx.y * 33 + 9] < 0 ? 8
             : groups[blockIdx.y * 33 + 17] < 0 ? 16 : 32;
    if (tile == 8) {
        constexpr int TokenValues = RowTile * 8 / Threads < 4 ? 2 : 4;
        auto input = reinterpret_cast<float (*)[9]>(activations);
        if (kind == 12) grouped_balanced_tile<12, RowTile, 8, Threads, TokenValues>(
            w, x, y, width, rows, weights, input, groups, used, batched);
        if (kind == 14) grouped_balanced_tile<14, RowTile, 8, Threads, TokenValues>(
            w, x, y, width, rows, weights, input, groups, used, batched);
    } else if (tile == 16) {
        auto input = reinterpret_cast<float (*)[17]>(activations);
        if (kind == 12) grouped_balanced_tile<12, RowTile, 16, Threads, 4>(
            w, x, y, width, rows, weights, input, groups, used, batched);
        if (kind == 14) grouped_balanced_tile<14, RowTile, 16, Threads, 4>(
            w, x, y, width, rows, weights, input, groups, used, batched);
    } else {
        if (kind == 12) grouped_balanced_tile<12, RowTile, 32, Threads, 4>(
            w, x, y, width, rows, weights, activations, groups, used, batched);
        if (kind == 14) grouped_balanced_tile<14, RowTile, 32, Threads, 4>(
            w, x, y, width, rows, weights, activations, groups, used, batched);
    }
}

extern "C" __global__ void grouped_matmul_balanced32(const u8 *w, int kind, const float *x,
                                                    float *y, int width, int rows,
                                                    const int *groups, int used, int batched) {
    grouped_balanced_register<32, 128>(w, kind, x, y, width, rows, groups, used, batched);
}
extern "C" __global__ void grouped_matmul_wide64(const u8 *w, int kind, const float *x,
                                                float *y, int width, int rows,
                                                const int *groups, int used, int batched) {
    grouped_balanced_register<64, 256>(w, kind, x, y, width, rows, groups, used, batched);
}
extern "C" __global__ void grouped_matmul_balanced64(const u8 *w, int kind, const float *x,
                                                    float *y, int width, int rows,
                                                    const int *groups, int used, int batched) {
    grouped_balanced_register<64, 128>(w, kind, x, y, width, rows, groups, used, batched);
}
extern "C" __global__ void grouped_matmul_balanced128(const u8 *w, int kind, const float *x,
                                                     float *y, int width, int rows,
                                                     const int *groups, int used, int batched) {
    grouped_balanced_register<128, 256>(w, kind, x, y, width, rows, groups, used, batched);
}

extern "C" __global__ void grouped_matmul_coalesced_k64(const u8 *w, int kind, const float *x,
                                                       float *y, int width, int rows,
                                                       const int *groups, int used, int batched) {
    grouped_coalesced_register<64>(w, kind, x, y, width, rows, groups, used, batched);
}
extern "C" __global__ void grouped_matmul_coalesced_k128(const u8 *w, int kind, const float *x,
                                                        float *y, int width, int rows,
                                                        const int *groups, int used, int batched) {
    grouped_coalesced_register<128>(w, kind, x, y, width, rows, groups, used, batched);
}

template<int Kind, int RowTile = 32, int TokenTile = 32, int RowsPerThread = 2,
         bool CoalescedInputs = false, int KTile = 64>
__device__ void grouped_gate_up_register(const u8 *gate, const u8 *up, const float *x,
                                         float *y, int width, int rows, const int *groups,
                                         int used, float wg[][KTile + 1], float wu[][KTile + 1],
                                         float activations[][TokenTile + 1]) {
    int expert = groups[blockIdx.y * 33];
    if (expert < 0) return;
    int first_row = blockIdx.x * RowTile;
    int row = (threadIdx.x / (TokenTile / 4)) * RowsPerThread;
    int token = (threadIdx.x % (TokenTile / 4)) * 4;
    float g[RowsPerThread][4] = {}, u[RowsPerThread][4] = {};
    for (int first_k = 0; first_k < width; first_k += KTile) {
        projection_weights<Kind, RowTile, KTile, 4>(gate, wg, width, rows, expert, first_row, first_k);
        projection_weights<Kind, RowTile, KTile, 4>(up, wu, width, rows, expert, first_row, first_k);
        for (int i = threadIdx.x; i < KTile * TokenTile; i += 128) {
            int k = CoalescedInputs ? i % KTile : i / TokenTile;
            int t = CoalescedInputs ? i / KTile : i % TokenTile;
            int assignment = groups[blockIdx.y * 33 + t + 1];
            activations[k][t] = assignment >= 0 && first_k + k < width
                ? x[(u64)(assignment / used) * width + first_k + k] : 0.0f;
        }
        __syncthreads();
        int count = min(KTile, width - first_k);
        if (row < RowTile) {
            #pragma unroll 1
            for (int k = 0; k < count; k++) {
                float values[4];
                #pragma unroll
                for (int t = 0; t < 4; t++) values[t] = activations[k][token + t];
                #pragma unroll
                for (int r = 0; r < RowsPerThread; r++) {
                    float a = wg[row + r][k], b = wu[row + r][k];
                    #pragma unroll
                    for (int t = 0; t < 4; t++) {
                        g[r][t] += a * values[t];
                        u[r][t] += b * values[t];
                    }
                }
            }
        }
        __syncthreads();
    }
    if (row >= RowTile) return;
    #pragma unroll
    for (int r = 0; r < RowsPerThread; r++) {
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            int assignment = groups[blockIdx.y * 33 + token + t + 1];
            if (first_row + row + r < rows && assignment >= 0)
                y[(u64)assignment * rows + first_row + row + r] =
                    g[r][t] / (1.0f + expf(-g[r][t])) * u[r][t];
        }
    }
}

extern "C" __global__ void grouped_gate_up_reg32x32(const u8 *gate, const u8 *up, int kind,
                                                   const float *x, float *y, int width, int rows,
                                                   const int *groups, int used) {
    __shared__ float wg[32][65], wu[32][65], activations[64][33];
    if (kind == 12) grouped_gate_up_register<12>(
        gate, up, x, y, width, rows, groups, used, wg, wu, activations);
    if (kind == 14) grouped_gate_up_register<14>(
        gate, up, x, y, width, rows, groups, used, wg, wu, activations);
}

template<int KTile>
__device__ void grouped_gate_up_counted(const u8 *gate, const u8 *up, int kind,
                                       const float *x, float *y, int width, int rows,
                                       const int *groups, int used) {
    if (groups[blockIdx.y * 33] < 0) return;
    __shared__ float wg[16][KTile + 1], wu[16][KTile + 1], activations[KTile][33];
    int tile = groups[blockIdx.y * 33 + 9] < 0 ? 8
             : groups[blockIdx.y * 33 + 17] < 0 ? 16 : 32;
    if (tile == 8) {
        auto input = reinterpret_cast<float (*)[9]>(activations);
        if (kind == 12) grouped_gate_up_register<12, 16, 8, 1, true, KTile>(
            gate, up, x, y, width, rows, groups, used, wg, wu, input);
        if (kind == 14) grouped_gate_up_register<14, 16, 8, 1, true, KTile>(
            gate, up, x, y, width, rows, groups, used, wg, wu, input);
    } else if (tile == 16) {
        auto input = reinterpret_cast<float (*)[17]>(activations);
        if (kind == 12) grouped_gate_up_register<12, 16, 16, 1, true, KTile>(
            gate, up, x, y, width, rows, groups, used, wg, wu, input);
        if (kind == 14) grouped_gate_up_register<14, 16, 16, 1, true, KTile>(
            gate, up, x, y, width, rows, groups, used, wg, wu, input);
    } else {
        if (kind == 12) grouped_gate_up_register<12, 16, 32, 1, true, KTile>(
            gate, up, x, y, width, rows, groups, used, wg, wu, activations);
        if (kind == 14) grouped_gate_up_register<14, 16, 32, 1, true, KTile>(
            gate, up, x, y, width, rows, groups, used, wg, wu, activations);
    }
}
extern "C" __global__ void grouped_gate_up_reg16_counted(const u8 *gate, const u8 *up, int kind,
                                                        const float *x, float *y, int width, int rows,
                                                        const int *groups, int used) {
    grouped_gate_up_counted<64>(gate, up, kind, x, y, width, rows, groups, used);
}
extern "C" __global__ void grouped_gate_up_reg16_k32(const u8 *gate, const u8 *up, int kind,
                                                    const float *x, float *y, int width, int rows,
                                                    const int *groups, int used) {
    grouped_gate_up_counted<32>(gate, up, kind, x, y, width, rows, groups, used);
}
#endif

// Callers dispatch only Q4_K/Q6_K. Other kinds intentionally do no work.
// Compile with fmad=false. No dynamic shared memory or persistent scratch.
// (rows,tokens,K)=(64,16,64), 128 threads, static shared=20,992 bytes.
#ifdef CUDA_M8_PROTOTYPES
extern "C" __global__ void prefill_matmul_reg64x16(const u8 *w, int kind, const float *x,
                                                 float *y, int width, int rows, int tokens) {
    __shared__ float weights[64][65], activations[64][17];
    if (kind == 12) projection_register_tiled<12, 64, 16, 64, 128>(w, x, y, width, rows, tokens, weights, activations);
    if (kind == 14) projection_register_tiled<14, 64, 16, 64, 128>(w, x, y, width, rows, tokens, weights, activations);
}
#endif

// (rows,tokens,K)=(32,32,64), 128 threads, static shared=16,768 bytes.
#ifdef CUDA_M8_PROTOTYPES
extern "C" __global__ void prefill_matmul_reg32x32(const u8 *w, int kind, const float *x,
                                                 float *y, int width, int rows, int tokens) {
    __shared__ float weights[32][65], activations[64][33];
    if (kind == 12) projection_register_tiled<12, 32, 32, 64, 128>(w, x, y, width, rows, tokens, weights, activations);
    if (kind == 14) projection_register_tiled<14, 32, 32, 64, 128>(w, x, y, width, rows, tokens, weights, activations);
}
#endif

// (rows,tokens,K)=(64,32,32), 256 threads, static shared=12,672 bytes.
#ifdef CUDA_M8_PROTOTYPES
extern "C" __global__ void prefill_matmul_reg64x32(const u8 *w, int kind, const float *x,
                                                 float *y, int width, int rows, int tokens) {
    __shared__ float weights[64][33], activations[32][33];
    if (kind == 12) projection_register_tiled<12, 64, 32, 32, 256>(w, x, y, width, rows, tokens, weights, activations);
    if (kind == 14) projection_register_tiled<14, 64, 32, 32, 256>(w, x, y, width, rows, tokens, weights, activations);
}
#endif

// 256 threads; allocate 33 * min(assignments,ceil(assignments/32)+experts-1) ints.
extern "C" __global__ void group_experts_reg32(const int *ids, int *groups, int experts,
                                             int used, int tokens, int slots) {
    __shared__ int tile_counts[256];
    group_expert_tiles<32>(ids, groups, experts, used, tokens, slots, tile_counts);
}

// 128 threads, grid=(ceil(rows/32),slots,1), static shared=16,768 bytes.
// Descriptors retain original assignment IDs, including for batched expert inputs.
extern "C" __global__ void grouped_matmul_reg32x32(const u8 *w, int kind, const float *x,
                                                 float *y, int width, int rows,
                                                 const int *groups, int used, int batched) {
    __shared__ float weights[32][65], activations[64][33];
    if (kind == 12) projection_register_tiled<12, 32, 32, 64, 128, true>(
        w, x, y, width, rows, 0, weights, activations, groups, used, batched);
    if (kind == 14) projection_register_tiled<14, 32, 32, 64, 128, true>(
        w, x, y, width, rows, 0, weights, activations, groups, used, batched);
}
#endif

template<bool Grouped>
__device__ int projection_assignment(const int *groups, int tile, int token, int tokens) {
    return Grouped ? groups[tile * 9 + token + 1]
                   : (tile * 8 + token < tokens ? tile * 8 + token : -1);
}

template<bool Grouped, int KTile>
__device__ void projection_inputs(const float *x, float activations[][8],
                                  int width, int tokens, const int *groups,
                                  int used, int batched, int first_k) {
    for (int i = threadIdx.x; i < KTile * 8; i += 256) {
        int k = i / 8, token = i % 8;
        int assignment = projection_assignment<Grouped>(groups, blockIdx.y, token, tokens);
        int input = Grouped && !batched && assignment >= 0 ? assignment / used : assignment;
        activations[k][token] = input >= 0 && first_k + k < width
            ? x[(u64)input * width + first_k + k] : 0.0f;
    }
}

// Experimental FP32 GEMM: 32 output rows x 8 assignments, staging K=256.
// Accumulation is FP32 in increasing K order, not the baseline's reduction tree.
template<int Kind, bool Grouped>
__device__ void projection_tiled(const u8 *w, const float *x, float *y,
                                 int width, int rows, int tokens, const int *groups,
                                 int used, int batched, float weights[][257],
                                 float activations[][8]) {
    int expert = Grouped ? groups[blockIdx.y * 9] : 0;
    if (expert < 0) return;
    int row = threadIdx.x / 8, token = threadIdx.x % 8;
    int first_row = blockIdx.x * 32;
    float sum = 0.0f;
    for (int first_k = 0; first_k < width; first_k += 256) {
        projection_weights<Kind, 32, 256>(w, weights, width, rows, expert, first_row, first_k);
        projection_inputs<Grouped, 256>(x, activations, width, tokens, groups, used, batched, first_k);
        __syncthreads();
        int count = min(256, width - first_k);
        for (int k = 0; k < count; k++) sum += weights[row][k] * activations[k][token];
        __syncthreads();
    }
    int assignment = projection_assignment<Grouped>(groups, blockIdx.y, token, tokens);
    if (first_row + row < rows && assignment >= 0)
        y[(u64)assignment * rows + first_row + row] = sum;
}

// Launch 256 threads, grid=(ceil(rows/32), ceil(tokens/8), 1), no dynamic scratch.
extern "C" __global__ void prefill_matmul_tiled(const u8 *w, int kind, const float *x,
                                               float *y, int width, int rows, int tokens) {
    __shared__ float weights[32][257], activations[256][8];
    switch (kind) {
        case 0: projection_tiled<0, false>(w, x, y, width, rows, tokens, nullptr, 1, 0, weights, activations); break;
        case 1: projection_tiled<1, false>(w, x, y, width, rows, tokens, nullptr, 1, 0, weights, activations); break;
        case 6: projection_tiled<6, false>(w, x, y, width, rows, tokens, nullptr, 1, 0, weights, activations); break;
        case 8: projection_tiled<8, false>(w, x, y, width, rows, tokens, nullptr, 1, 0, weights, activations); break;
        case 12: projection_tiled<12, false>(w, x, y, width, rows, tokens, nullptr, 1, 0, weights, activations); break;
        case 14: projection_tiled<14, false>(w, x, y, width, rows, tokens, nullptr, 1, 0, weights, activations); break;
        case 30: projection_tiled<30, false>(w, x, y, width, rows, tokens, nullptr, 1, 0, weights, activations); break;
    }
}

// Same block/row tile as dense; grid.y=slots and groups uses nine-int descriptors.
extern "C" __global__ void grouped_matmul_tiled(const u8 *w, int kind, const float *x,
                                               float *y, int width, int rows, const int *groups,
                                               int used, int batched) {
    __shared__ float weights[32][257], activations[256][8];
    switch (kind) {
        case 0: projection_tiled<0, true>(w, x, y, width, rows, 0, groups, used, batched, weights, activations); break;
        case 1: projection_tiled<1, true>(w, x, y, width, rows, 0, groups, used, batched, weights, activations); break;
        case 6: projection_tiled<6, true>(w, x, y, width, rows, 0, groups, used, batched, weights, activations); break;
        case 8: projection_tiled<8, true>(w, x, y, width, rows, 0, groups, used, batched, weights, activations); break;
        case 12: projection_tiled<12, true>(w, x, y, width, rows, 0, groups, used, batched, weights, activations); break;
        case 14: projection_tiled<14, true>(w, x, y, width, rows, 0, groups, used, batched, weights, activations); break;
        case 30: projection_tiled<30, true>(w, x, y, width, rows, 0, groups, used, batched, weights, activations); break;
    }
}

// ============================================================================
// High-throughput `m16n8k32.s8` + `cp.async` + XOR-swizzled Q6_K MMQ kernels!
// Unpacks Q6_K 32-element weight groups once per CTA into conflict-free `s8`
// `wq` SMEM (`wq` reuses `raw_ql + raw_qh` in-place via union -> only 40.6 KB
// SMEM for BM=64, BN=64 -> 2 CTAs / 16 warps per SM, and 81.2 KB dynamic SMEM
// for BM=128, BN=128 with 32x64 outputs/warp!), issuing ONE `m16n8k32.s8`
// instruction (838 TOPS datapath on sm_120!) per 32 K-columns instead of two
// half-rate `m16n8k16` instructions!
// ============================================================================
template<int BM, int BN>
struct MmqQ6kK32Shared {
    union StageW {
        struct Raw {
            u8 ql[BM][80];
            u8 qh[BM][48];
        } raw;
        unsigned int wq[BM][32];
    } sw[2];
    u8 raw_tl[2][BM][32];
    unsigned int xq[2][BN][32];
    float xs[2][BN][4];
    float ws[BM][4];
    u8 boff[2][BM];
    int destination[BN], source[BN];
};

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void q6k_cp_async16(void *dst, const void *src, bool valid) {
    unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(sz) : "memory");
}

__device__ __forceinline__ void q6k_cp_async8(void *dst, const void *src, bool valid) {
    unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    int sz = valid ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(d), "l"(src), "r"(sz) : "memory");
}

__device__ __forceinline__ void q6k_cp_async4(void *dst, const void *src, bool valid) {
    unsigned int d = (unsigned int)__cvta_generic_to_shared(dst);
    int sz = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(d), "l"(src), "r"(sz) : "memory");
}

__device__ __forceinline__ void mmq_q6k_ldmatrix4(unsigned int (&r)[4], const void *p) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ unsigned int q6k_smem_u32(const u8 *base, int off) {
    int aoff = off & ~3;
    unsigned int u0 = *reinterpret_cast<const unsigned int *>(base + aoff);
    unsigned int u1 = *reinterpret_cast<const unsigned int *>(base + aoff + 4);
    return __byte_perm(u0, u1, (off & 2) ? 0x5432u : 0x3210u);
}

// Exact IEEE-754 int-to-float on the full-rate INT32/FP32 ALU pipes (8x faster than
// quarter-rate `cvt.rn.f32.s32` XU pipe!) for any `|x| <= 4,194,303` (`m16n8k32.s8` max is 516,128).
__device__ __forceinline__ float fast_s22_to_f32(int x) {
    return __int_as_float(x + 0x4b400000) - 12582912.0f;
}

__device__ __forceinline__ float fast_rcp_pos(int amax) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"((float)amax));
    return r;
}

template<int BM, int BN, bool SplitK>
__device__ void mmq_q6k_k32_impl(
    const u8 *weights, const signed char *values, const float *scales,
    float *output, int width, int rows, int tokens,
    const int *groups, int used, int grouped, int assignment_major,
    int *status, MmqQ6kK32Shared<BM, BN> &sh) {
    constexpr int THREADS = 256, KS = 128;
    constexpr int M_TILES = BM / 64, NT = BN / 16;
    constexpr int W_THREADS_PER_ROW = THREADS / BM; // 4 when BM=64, 2 when BM=128
    constexpr int X_U4_PER_THREAD = (BN * 8) / THREADS;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int group = lane >> 2, thread = lane & 3;
    int expert = grouped ? groups[blockIdx.y * (BN + 1)] : 0;
    if (grouped && expert < 0) return;
    int first_row = blockIdx.x * BM;
    for (int t = tid; t < BN; t += THREADS) {
        int assignment = grouped
            ? groups[blockIdx.y * (BN + 1) + 1 + t]
            : ((int)(blockIdx.y * BN + t) < tokens ? (int)(blockIdx.y * BN + t) : -1);
        sh.destination[t] = assignment;
        sh.source[t] = (grouped && !assignment_major && assignment >= 0) ? (assignment / used) : assignment;
    }
    int warp_row = (warp >> 1) * (16 * M_TILES), warp_token = (warp & 1) * (BN / 2);
    float acc[M_TILES][NT][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; m++)
        #pragma unroll
        for (int n = 0; n < NT; n++)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;
    __syncthreads();

    int r_load = tid / W_THREADS_PER_ROW, r_sub = tid % W_THREADS_PER_ROW;
    bool valid_r = (first_row + r_load) < rows;

    auto issue = [&](int stage, int k) {
        int h = (k >> 7) & 1;
        const u8 *p = weights + (((u64)expert * rows + first_row + (valid_r ? r_load : 0)) * width + (k & ~255)) / 256 * 210;
        u64 p_addr = (u64)p;
        const u8 *b_ql = reinterpret_cast<const u8 *>((p_addr + (u64)(h * 64)) & ~15ull);
        const u8 *b_qh = reinterpret_cast<const u8 *>((p_addr + (u64)(128 + h * 32)) & ~15ull);
        const u8 *b_tl = reinterpret_cast<const u8 *>((p_addr + 192ull) & ~15ull);
        if constexpr (W_THREADS_PER_ROW == 4) {
            if (r_sub == 0) {
                sh.boff[stage][r_load] = (u8)(p_addr & 15ull);
                q6k_cp_async16(&sh.sw[stage].raw.ql[r_load][0],  b_ql + 0,  valid_r);
                q6k_cp_async16(&sh.sw[stage].raw.ql[r_load][16], b_ql + 16, valid_r);
                q6k_cp_async16(&sh.sw[stage].raw.ql[r_load][32], b_ql + 32, valid_r);
            } else if (r_sub == 1) {
                q6k_cp_async16(&sh.sw[stage].raw.ql[r_load][48], b_ql + 48, valid_r);
                q6k_cp_async16(&sh.sw[stage].raw.ql[r_load][64], b_ql + 64, valid_r);
                q6k_cp_async16(&sh.sw[stage].raw.qh[r_load][0],  b_qh + 0,  valid_r);
            } else if (r_sub == 2) {
                q6k_cp_async16(&sh.sw[stage].raw.qh[r_load][16], b_qh + 16, valid_r);
                q6k_cp_async16(&sh.sw[stage].raw.qh[r_load][32], b_qh + 32, valid_r);
            } else {
                q6k_cp_async16(&sh.raw_tl[stage][r_load][0],  b_tl + 0,  valid_r);
                q6k_cp_async16(&sh.raw_tl[stage][r_load][16], b_tl + 16, valid_r);
            }
        } else {
            if (r_sub == 0) {
                sh.boff[stage][r_load] = (u8)(p_addr & 15ull);
                q6k_cp_async16(&sh.sw[stage].raw.ql[r_load][0],  b_ql + 0,  valid_r);
                q6k_cp_async16(&sh.sw[stage].raw.ql[r_load][16], b_ql + 16, valid_r);
                q6k_cp_async16(&sh.sw[stage].raw.ql[r_load][32], b_ql + 32, valid_r);
                q6k_cp_async16(&sh.sw[stage].raw.qh[r_load][0],  b_qh + 0,  valid_r);
                q6k_cp_async16(&sh.raw_tl[stage][r_load][0],     b_tl + 0,  valid_r);
            } else {
                q6k_cp_async16(&sh.sw[stage].raw.ql[r_load][48], b_ql + 48, valid_r);
                q6k_cp_async16(&sh.sw[stage].raw.ql[r_load][64], b_ql + 64, valid_r);
                q6k_cp_async16(&sh.sw[stage].raw.qh[r_load][16], b_qh + 16, valid_r);
                q6k_cp_async16(&sh.sw[stage].raw.qh[r_load][32], b_qh + 32, valid_r);
                q6k_cp_async16(&sh.raw_tl[stage][r_load][16],    b_tl + 16, valid_r);
            }
        }
        #pragma unroll
        for (int j = 0; j < X_U4_PER_THREAD; j++) {
            int idx = tid + j * THREADS;
            int t = idx >> 3, c = idx & 7, s = sh.source[t];
            int c_swz = c ^ (t & 7);
            q6k_cp_async16(&sh.xq[stage][t][c_swz * 4], values + (u64)(s < 0 ? 0 : s) * width + k + c * 16, s >= 0);
        }
        if (tid < BN) {
            int s = sh.source[tid];
            q6k_cp_async16(sh.xs[stage][tid], scales + (((u64)(s < 0 ? 0 : s) * width + k) >> 5), s >= 0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    // 8 threads per row (`tid >> 3` = 32 rows per pass): first read raw_ql/raw_qh into
    // registers across all passes, sync once, then write quantized `s8` `wq` in-place!
    auto convert = [&](int stage, int h) {
        constexpr int PASSES = BM / 32;
        int r_in_pass = tid >> 3, col4 = tid & 7;
        int half = col4 >> 2, th = col4 & 3;
        unsigned int out_wq[PASSES][4];
        float out_ws[PASSES][4];
        #pragma unroll
        for (int p = 0; p < PASSES; p++) {
            int r = p * 32 + r_in_pass;
            int bo = (int)sh.boff[stage][r];
            const u8 *ql_p = sh.sw[stage].raw.ql[r];
            const u8 *qh_p = sh.sw[stage].raw.qh[r];
            const u8 *tl_p = sh.raw_tl[stage][r];
            unsigned int lo0 = q6k_smem_u32(ql_p, bo + col4 * 4);
            unsigned int lo1 = q6k_smem_u32(ql_p, bo + 32 + col4 * 4);
            unsigned int hi  = q6k_smem_u32(qh_p, bo + col4 * 4);
            float d = half_value_bits(*reinterpret_cast<const unsigned short *>(tl_p + bo + 16));
            unsigned int sc_lo = q6k_smem_u32(tl_p, bo + h * 8);
            unsigned int sc_hi = q6k_smem_u32(tl_p, bo + h * 8 + 4);

            unsigned int u6[4] = {
                (lo0 & 0x0f0f0f0fu) | ((hi & 0x03030303u) << 4),
                (lo1 & 0x0f0f0f0fu) | (((hi >> 2) & 0x03030303u) << 4),
                ((lo0 >> 4) & 0x0f0f0f0fu) | (((hi >> 4) & 0x03030303u) << 4),
                ((lo1 >> 4) & 0x0f0f0f0fu) | (((hi >> 6) & 0x03030303u) << 4),
            };
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                unsigned int scw = (q < 2) ? sc_lo : sc_hi;
                int ssh = ((2 * q) & 3) * 8;
                int sc0 = (int)(signed char)(scw >> ssh);
                int sc1 = (int)(signed char)(scw >> (ssh + 8));
                int sc_my = half ? sc1 : sc0;
                unsigned int s_pack = (u6[q] + 0x60606060u) ^ 0x80808080u;
                int s0 = (int)(signed char)(s_pack);
                int s1 = (int)(signed char)(s_pack >> 8);
                int s2 = (int)(signed char)(s_pack >> 16);
                int s3 = (int)(signed char)(s_pack >> 24);
                int qmax = max(max(abs(s0), abs(s1)), max(abs(s2), abs(s3)));
                qmax = max(qmax, __shfl_xor_sync(0xffffffffu, qmax, 2));
                qmax = max(qmax, __shfl_xor_sync(0xffffffffu, qmax, 1));
                int amax = qmax * abs(sc_my);
                amax = max(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                int mult = (amax > 0) ? min(8323070, __float2int_rz(8323070.0f * fast_rcp_pos(amax))) : 0;
                int sm = sc_my * mult;
                unsigned int r0 = (unsigned int)(s0 * sm + 32768);
                unsigned int r1 = (unsigned int)(s1 * sm + 32768);
                unsigned int r2 = (unsigned int)(s2 * sm + 32768);
                unsigned int r3 = (unsigned int)(s3 * sm + 32768);
                unsigned int p01 = __byte_perm(r0, r1, 0x0062u);
                unsigned int p23 = __byte_perm(r2, r3, 0x0062u);
                out_ws[p][q] = d * (fast_s22_to_f32(amax) * (1.0f / 127.0f));
                out_wq[p][q] = __byte_perm(p01, p23, 0x5410u);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < PASSES; p++) {
            int r = p * 32 + r_in_pass, r7 = r & 7;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                sh.sw[stage].wq[r][((2 * q + half) ^ r7) * 4 + th] = out_wq[p][q];
                if (col4 == 0) {
                    sh.ws[r][q] = out_ws[p][q];
                }
            }
        }
    };

    int k_begin = SplitK ? blockIdx.z * (width / gridDim.z) : 0;
    int k_end = SplitK ? k_begin + (width / gridDim.z) : width;
    if (SplitK) output += (u64)blockIdx.z * tokens * rows;
    int steps = (k_end - k_begin) / KS;

    issue(0, k_begin);
    for (int step = 0; step < steps; step++) {
        int stage = step & 1, k = k_begin + step * KS;
        int h = (k >> 7) & 1;
        if (step + 1 < steps) {
            issue(stage ^ 1, k + KS);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        convert(stage, h);
        __syncthreads();

        #pragma unroll
        for (int q = 0; q < 4; q++) {
            unsigned int a[M_TILES][4];
            float ws_r[M_TILES][2];
            #pragma unroll
            for (int m = 0; m < M_TILES; m++) {
                int r_ldm = warp_row + m * 16 + (lane & 15);
                int half_ldm = lane >> 4;
                mmq_q6k_ldmatrix4(a[m], &sh.sw[stage].wq[r_ldm][((2 * q + half_ldm) ^ (r_ldm & 7)) * 4]);
                int r0 = warp_row + m * 16 + group;
                ws_r[m][0] = sh.ws[r0][q];
                ws_r[m][1] = sh.ws[r0 + 8][q];
            }
            #pragma unroll
            for (int n = 0; n < NT; n += 2) {
                int tb = warp_token + n * 8;
                int t_ldm = tb + (lane >> 4) * 8 + (lane & 7);
                int half_ldm = (lane >> 3) & 1;
                unsigned int bx[4];
                mmq_q6k_ldmatrix4(bx, &sh.xq[stage][t_ldm][((2 * q + half_ldm) ^ (t_ldm & 7)) * 4]);
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    int t0 = tb + u * 8 + thread * 2;
                    unsigned int b0 = bx[2 * u], b1 = bx[2 * u + 1];
                    float xs0 = sh.xs[stage][t0][q], xs1 = sh.xs[stage][t0 + 1][q];
                    #pragma unroll
                    for (int m = 0; m < M_TILES; m++) {
                        int dot[4] = {0, 0, 0, 0};
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+r"(dot[0]), "+r"(dot[1]), "+r"(dot[2]), "+r"(dot[3])
                            : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]),
                              "r"(b0), "r"(b1));
                        acc[m][n + u][0] = fmaf(ws_r[m][0] * xs0, fast_s22_to_f32(dot[0]), acc[m][n + u][0]);
                        acc[m][n + u][1] = fmaf(ws_r[m][0] * xs1, fast_s22_to_f32(dot[1]), acc[m][n + u][1]);
                        acc[m][n + u][2] = fmaf(ws_r[m][1] * xs0, fast_s22_to_f32(dot[2]), acc[m][n + u][2]);
                        acc[m][n + u][3] = fmaf(ws_r[m][1] * xs1, fast_s22_to_f32(dot[3]), acc[m][n + u][3]);
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < M_TILES; m++) {
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int row = first_row + warp_row + m * 16 + group + (i >> 1) * 8;
                int assignment = sh.destination[warp_token + n * 8 + thread * 2 + (i & 1)];
                if (row < rows && assignment >= 0) {
                    float result = acc[m][n][i];
                    if (!isfinite(result)) atomicOr(status, 4);
                    output[(u64)assignment * rows + row] = result;
                }
            }
        }
    }
}
#endif

#define MMQ_Q6K_K32_STATIC(Name, BM, BN, Blocks, SK) \
extern "C" __global__ void __launch_bounds__(256, Blocks) \
Name(const u8 *weights, int kind, const signed char *values, const float *scales, \
     const int *sums, float *output, int width, int rows, int tokens, const int *groups, \
     int used, int grouped, int assignment_major, int *status) { \
    (void)kind; (void)sums; \
    MMQ_Q6K_K32_STATIC_BODY(BM, BN, SK) \
}
#if __CUDA_ARCH__ >= 800
#define MMQ_Q6K_K32_STATIC_BODY(BM, BN, SK) \
    __shared__ __align__(16) MmqQ6kK32Shared<BM, BN> sh; \
    mmq_q6k_k32_impl<BM, BN, SK>(weights, values, scales, output, width, rows, tokens, groups, used, grouped, assignment_major, status, sh);
#else
#define MMQ_Q6K_K32_STATIC_BODY(BM, BN, SK) \
    (void)weights; (void)values; (void)scales; (void)output; (void)width; (void)rows; \
    (void)tokens; (void)groups; (void)used; (void)grouped; (void)assignment_major; \
    if (threadIdx.x == 0) atomicOr(status, 16);
#endif

MMQ_Q6K_K32_STATIC(mmq_q6k_pipe32, 64, 32, 2, false)
MMQ_Q6K_K32_STATIC(mmq_q6k_pipe32_splitk, 64, 32, 2, true)

// ============================================================================
// Col-major (`sb * rows + row`) + 2-Stage `cp.async` + 8-wide L2 CTA Swizzle
// + `ldmatrix.m8n8.x4` + Zero-Convert Exact `m16n8k16.s8` with Integer Sub-Block
// Scale Combine (`sc0 * dot0 + sc1 * dot1`) and Per-Superblock `d_w` Factoring!
// - Eliminates the ~1,315-insn lossy `convert()` stage & 2 `BAR.SYNC`s per 128-K
// - Eliminates all per-32 `ws * xs` FMULs by factoring `d_w` once per 256-superblock
// - 100% bank-conflict-free `ql` (double-XOR swizzle), `qh`, and `xq` (`ldmatrix.x4`)
// - Exact bit-identical accumulation across `mmq_q6k_soa_{32, 64, 128}`!
// ============================================================================
template<int BM, int BN>
struct __align__(16) MmqQ6kSoaShared {
    unsigned int ql[2][BM][16];
    uint2 qh[2][BM][4];
    unsigned int sc[2][BM][2];
    unsigned int wd_u32[BM];
    unsigned int xq[2][BN][32];
    float xs[2][BN][4];
};

template<int BM, int BN>
struct __align__(16) MmqQ6kSoaSmallShared {
    unsigned int ql[2][BM][16];
    uint2 qh[2][BM][4];
    unsigned int sc[2][BM][2];
    unsigned int wd_u32[BM];
    unsigned int xq[2][BN][32];
    float xs[2][BN][4];
};

extern "C" __global__ void mmq_q6k_dynamic_shared(int *out_bytes) {
    out_bytes[0] = (int)sizeof(MmqQ6kSoaShared<128, 128>);
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mmq_q6k_swizzle_cta(int &tile_m, int &tile_n) {
    constexpr int GROUP_M = 8;
    int gx = (int)gridDim.x, gy = (int)gridDim.y;
    int linear = (int)blockIdx.y * gx + (int)blockIdx.x;
    int group_ctas = GROUP_M * gy;
    int group_id = linear / group_ctas;
    int first_bx = group_id * GROUP_M;
    int group_m = min(GROUP_M, gx - first_bx);
    int in_group = linear - group_id * group_ctas;
    tile_m = first_bx + (in_group % group_m);
    tile_n = in_group / group_m;
}

template<int BM, int BN, bool SplitK>
__device__ void mmq_q6k_soa_impl(
    const u8 *weights, const signed char *values, const float *scales,
    float *output, int width, int rows, int tokens, int *status,
    MmqQ6kSoaShared<BM, BN> &sh) {
    constexpr int THREADS = 256, KS = 128;
    constexpr int M_TILES = BM / 64, NT = BN / 16;
    constexpr int QL_PER_THREAD = (BM * 4) / THREADS;
    constexpr int X_U4_PER_THREAD = (BN * 8) / THREADS;
    static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
    static_assert(NT % 2 == 0, "NT must be even for ldmatrix.x4 B loads");

    int tile_m, tile_n;
    mmq_q6k_swizzle_cta(tile_m, tile_n);
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int group = lane >> 2, thread = lane & 3;
    int first_row = tile_m * BM, first_tok = tile_n * BN;
    int warp_row = (warp >> 1) * (16 * M_TILES), warp_token = (warp & 1) * (BN / 2);
    float acc[M_TILES][NT][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; m++)
        #pragma unroll
        for (int n = 0; n < NT; n++)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    int num_sb = width >> 8;
    u64 total_sb = (u64)rows * (u64)num_sb;

    auto issue = [&](int stage, int k) {
        const u8 *ql_plane = weights;
        const u8 *qh_plane = weights + total_sb * 128ull;
        const u8 *sc_plane = weights + total_sb * 192ull;
        const unsigned short *d_plane = reinterpret_cast<const unsigned short *>(weights + total_sb * 208ull);
        int sb = k >> 8, h = (k >> 7) & 1;
        u64 sb_row_base = (u64)sb * (u64)rows + (u64)first_row;
        int r0_ql = tid >> 2, g_ql = tid & 3;
        int g_swz_ql = (g_ql ^ (r0_ql & 3) ^ ((r0_ql >> 2) & 1)) * 4;
        #pragma unroll
        for (int j = 0; j < QL_PER_THREAD; j++) {
            int r = r0_ql + j * 64;
            bool valid = (first_row + r) < rows;
            u64 g_idx = (sb_row_base + (u64)(valid ? r : 0)) * 8ull + (u64)(h * 4 + g_ql);
            q6k_cp_async16(&sh.ql[stage][r][g_swz_ql], ql_plane + g_idx * 16ull, valid);
        }
        if constexpr (BM == 128) {
            int r = tid >> 1, c16 = tid & 1;
            bool valid = (first_row + r) < rows;
            u64 g_idx = (sb_row_base + (u64)(valid ? r : 0)) * 8ull + (u64)(h * 4 + c16 * 2);
            int c16_swz = c16 ^ ((r >> 2) & 1);
            q6k_cp_async16(&sh.qh[stage][r][c16_swz * 2], qh_plane + g_idx * 8ull, valid);
            if (tid < 128) {
                bool v_r = (first_row + tid) < rows;
                u64 sb_cm = sb_row_base + (u64)(v_r ? tid : 0);
                q6k_cp_async8(&sh.sc[stage][tid][0], sc_plane + sb_cm * 16ull + (u64)(h * 8), v_r);
                if (h == 1) {
                    q6k_cp_async4(&sh.wd_u32[tid], d_plane + (sb_cm & ~1ull), v_r);
                }
            }
        } else {
            if (tid < 128) {
                int r = tid >> 1, c16 = tid & 1;
                bool valid = (first_row + r) < rows;
                u64 g_idx = (sb_row_base + (u64)(valid ? r : 0)) * 8ull + (u64)(h * 4 + c16 * 2);
                int c16_swz = c16 ^ ((r >> 2) & 1);
                q6k_cp_async16(&sh.qh[stage][r][c16_swz * 2], qh_plane + g_idx * 8ull, valid);
            } else if (tid < 192) {
                int rm = tid - 128;
                bool v_r = (first_row + rm) < rows;
                u64 sb_cm = sb_row_base + (u64)(v_r ? rm : 0);
                q6k_cp_async8(&sh.sc[stage][rm][0], sc_plane + sb_cm * 16ull + (u64)(h * 8), v_r);
                if (h == 1) {
                    q6k_cp_async4(&sh.wd_u32[rm], d_plane + (sb_cm & ~1ull), v_r);
                }
            }
        }
        int t0_x = tid >> 3, c_x = tid & 7;
        int c_swz_x = (c_x ^ (t0_x & 7)) * 4;
        const signed char *val_col = values + k + c_x * 16;
        #pragma unroll
        for (int j = 0; j < X_U4_PER_THREAD; j++) {
            int t = t0_x + j * 32, tok = first_tok + t;
            bool valid_t = tok < tokens;
            q6k_cp_async16(&sh.xq[stage][t][c_swz_x], val_col + (u64)(valid_t ? tok : 0) * width, valid_t);
        }
        if (tid >= (THREADS - BN)) {
            int t_x = tid - (THREADS - BN);
            int tok = first_tok + t_x;
            bool valid_t = tok < tokens;
            q6k_cp_async16(sh.xs[stage][t_x], scales + (((u64)(valid_t ? tok : 0) * width + k) >> 5), valid_t);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    int k_begin = SplitK ? blockIdx.z * (width / gridDim.z) : 0;
    int k_end = SplitK ? k_begin + (width / gridDim.z) : width;
    if (SplitK) output += (u64)blockIdx.z * tokens * rows;
    int sb_begin = k_begin >> 8;
    int sb_end = k_end >> 8;

    issue(0, k_begin);
    for (int sb = sb_begin; sb < sb_end; sb++) {
        float sb_acc[M_TILES][NT][4];
        #pragma unroll
        for (int m = 0; m < M_TILES; m++)
            #pragma unroll
            for (int n = 0; n < NT; n++)
                sb_acc[m][n][0] = sb_acc[m][n][1] = sb_acc[m][n][2] = sb_acc[m][n][3] = 0.0f;

        #pragma unroll 1
        for (int h = 0; h < 2; h++) {
            int stage = h;
            int k = (sb << 8) + (h << 7);
            bool more = (h == 0) || (sb + 1 < sb_end);
            if (more) {
                issue(stage ^ 1, k + KS);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();

            #pragma unroll 1
            for (int g = 0; g < 4; g++) {
                unsigned int ah0[M_TILES][2], ah1[M_TILES][2];
                int isc0_0[M_TILES], isc1_0[M_TILES], isc0_8[M_TILES], isc1_8[M_TILES];
                int sc_idx = g >> 1, ssh0 = (g & 1) * 16, ssh1 = ssh0 + 8;
                #pragma unroll
                for (int m = 0; m < M_TILES; m++) {
                    int r0 = warp_row + m * 16 + group, r8 = r0 + 8;
                    int sw_ql0 = g ^ (r0 & 3) ^ ((r0 >> 2) & 1);
                    int sw_ql8 = g ^ (r8 & 3) ^ ((r8 >> 2) & 1);
                    unsigned int ql0 = sh.ql[stage][r0][sw_ql0 * 4 + thread];
                    unsigned int ql8 = sh.ql[stage][r8][sw_ql8 * 4 + thread];
                    uint2 qh0 = sh.qh[stage][r0][g ^ (((r0 >> 2) & 1) * 2)];
                    uint2 qh8 = sh.qh[stage][r8][g ^ (((r8 >> 2) & 1) * 2)];
                    ah0[m][0] = (((ql0 & 0x0f0f0f0fu) | (((qh0.x >> (2 * thread)) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
                    ah0[m][1] = (((ql8 & 0x0f0f0f0fu) | (((qh8.x >> (2 * thread)) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
                    ah1[m][0] = ((((ql0 >> 4) & 0x0f0f0f0fu) | (((qh0.y >> (2 * thread)) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
                    ah1[m][1] = ((((ql8 >> 4) & 0x0f0f0f0fu) | (((qh8.y >> (2 * thread)) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
                    unsigned int sw0 = sh.sc[stage][r0][sc_idx];
                    unsigned int sw8 = sh.sc[stage][r8][sc_idx];
                    isc0_0[m] = (int)(signed char)(sw0 >> ssh0);
                    isc1_0[m] = (int)(signed char)(sw0 >> ssh1);
                    isc0_8[m] = (int)(signed char)(sw8 >> ssh0);
                    isc1_8[m] = (int)(signed char)(sw8 >> ssh1);
                }
                #pragma unroll
                for (int n = 0; n < NT; n += 2) {
                    if constexpr (NT > 4) {
                        if (n > 0) __syncwarp();
                    }
                    int tb = warp_token + n * 8;
                    int t_ldm = tb + (lane >> 4) * 8 + (lane & 7);
                    unsigned int bx[4];
                    mmq_q6k_ldmatrix4(bx, &sh.xq[stage][t_ldm][((2 * g + ((lane >> 3) & 1)) ^ (t_ldm & 7)) * 4]);
                    #pragma unroll
                    for (int u = 0; u < 2; u++) {
                        int t0 = tb + u * 8 + thread * 2;
                        unsigned int bh0 = bx[2 * u], bh1 = bx[2 * u + 1];
                        float xs0 = sh.xs[stage][t0][g], xs1 = sh.xs[stage][t0 + 1][g];
                        #pragma unroll
                        for (int m = 0; m < M_TILES; m++) {
                            int dot0[4] = {0, 0, 0, 0}, dot1[4] = {0, 0, 0, 0};
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                                : "+r"(dot0[0]), "+r"(dot0[1]), "+r"(dot0[2]), "+r"(dot0[3])
                                : "r"(ah0[m][0]), "r"(ah0[m][1]), "r"(bh0));
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                                : "+r"(dot1[0]), "+r"(dot1[1]), "+r"(dot1[2]), "+r"(dot1[3])
                                : "r"(ah1[m][0]), "r"(ah1[m][1]), "r"(bh1));
                            int c0 = isc0_0[m] * dot0[0] + isc1_0[m] * dot1[0];
                            int c1 = isc0_0[m] * dot0[1] + isc1_0[m] * dot1[1];
                            int c2 = isc0_8[m] * dot0[2] + isc1_8[m] * dot1[2];
                            int c3 = isc0_8[m] * dot0[3] + isc1_8[m] * dot1[3];
                            sb_acc[m][n + u][0] = fmaf((float)c0, xs0, sb_acc[m][n + u][0]);
                            sb_acc[m][n + u][1] = fmaf((float)c1, xs1, sb_acc[m][n + u][1]);
                            sb_acc[m][n + u][2] = fmaf((float)c2, xs0, sb_acc[m][n + u][2]);
                            sb_acc[m][n + u][3] = fmaf((float)c3, xs1, sb_acc[m][n + u][3]);
                        }
                    }
                }
            }
            if (h == 1) {
                __syncwarp();
                #pragma unroll
                for (int m = 0; m < M_TILES; m++) {
                    int r0 = warp_row + m * 16 + group, r8 = r0 + 8;
                    u64 sb0 = (u64)sb * (u64)rows + (u64)(first_row + r0);
                    u64 sb8 = sb0 + 8ull;
                    unsigned int wd0 = sh.wd_u32[r0], wd8 = sh.wd_u32[r8];
                    float d0 = half_value_bits((unsigned short)((sb0 & 1ull) ? (wd0 >> 16) : (wd0 & 0xffffu)));
                    float d1 = half_value_bits((unsigned short)((sb8 & 1ull) ? (wd8 >> 16) : (wd8 & 0xffffu)));
                    #pragma unroll
                    for (int n = 0; n < NT; n++) {
                        acc[m][n][0] = fmaf(d0, sb_acc[m][n][0], acc[m][n][0]);
                        acc[m][n][1] = fmaf(d0, sb_acc[m][n][1], acc[m][n][1]);
                        acc[m][n][2] = fmaf(d1, sb_acc[m][n][2], acc[m][n][2]);
                        acc[m][n][3] = fmaf(d1, sb_acc[m][n][3], acc[m][n][3]);
                    }
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (int m = 0; m < M_TILES; m++) {
        #pragma unroll
        for (int n = 0; n < NT; n++) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int row = first_row + warp_row + m * 16 + group + (i >> 1) * 8;
                int assignment = first_tok + warp_token + n * 8 + thread * 2 + (i & 1);
                if (row < rows && assignment < tokens) {
                    float result = acc[m][n][i];
                    if (!isfinite(result)) atomicOr(status, 4);
                    output[(u64)assignment * rows + row] = result;
                }
            }
        }
    }
}

template<bool SplitK>
__device__ void mmq_q6k_soa_small32_impl(
    const u8 *weights, const signed char *values, const float *scales,
    float *output, int width, int rows, int tokens, int *status,
    MmqQ6kSoaSmallShared<64, 32> &sh) {
    constexpr int BM = 64, BN = 32, KS = 128, NT = 2;
    int tile_m, tile_n;
    mmq_q6k_swizzle_cta(tile_m, tile_n);
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int group = lane >> 2, thread = lane & 3;
    int first_row = tile_m * BM, first_tok = tile_n * BN;
    int warp_row = (warp >> 1) * 16, warp_token = (warp & 1) * 16;
    float acc[NT][4];
    #pragma unroll
    for (int n = 0; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;

    int num_sb = width >> 8;
    u64 total_sb = (u64)rows * (u64)num_sb;

    auto issue = [&](int stage, int k) {
        const u8 *ql_plane = weights;
        const u8 *qh_plane = weights + total_sb * 128ull;
        const u8 *sc_plane = weights + total_sb * 192ull;
        const unsigned short *d_plane = reinterpret_cast<const unsigned short *>(weights + total_sb * 208ull);
        int sb = k >> 8, h = (k >> 7) & 1;
        u64 sb_row_base = (u64)sb * (u64)rows + (u64)first_row;
        int r_ql = tid >> 2, g_ql = tid & 3;
        bool valid_ql = (first_row + r_ql) < rows;
        u64 g_idx_ql = (sb_row_base + (u64)(valid_ql ? r_ql : 0)) * 8ull + (u64)(h * 4 + g_ql);
        int sw_ql = g_ql ^ (r_ql & 3) ^ ((r_ql >> 2) & 1);
        q6k_cp_async16(&sh.ql[stage][r_ql][sw_ql * 4], ql_plane + g_idx_ql * 16ull, valid_ql);
        if (tid < 128) {
            int r = tid >> 1, c16 = tid & 1;
            bool valid = (first_row + r) < rows;
            u64 g_idx = (sb_row_base + (u64)(valid ? r : 0)) * 8ull + (u64)(h * 4 + c16 * 2);
            q6k_cp_async16(&sh.qh[stage][r][(c16 ^ ((r >> 2) & 1)) * 2], qh_plane + g_idx * 8ull, valid);
        } else if (tid < 192) {
            int r = tid - 128;
            bool valid = (first_row + r) < rows;
            u64 sb_cm = sb_row_base + (u64)(valid ? r : 0);
            q6k_cp_async8(&sh.sc[stage][r][0], sc_plane + sb_cm * 16ull + (u64)(h * 8), valid);
            if (h == 1) {
                q6k_cp_async4(&sh.wd_u32[r], d_plane + (sb_cm & ~1ull), valid);
            }
        } else if (tid < 224) {
            int t_x = tid - 192, tok = first_tok + t_x;
            bool valid_t = tok < tokens;
            q6k_cp_async16(sh.xs[stage][t_x], scales + (((u64)(valid_t ? tok : 0) * width + k) >> 5), valid_t);
        }
        int t_xq = tid >> 3, c_xq = tid & 7, tok_xq = first_tok + t_xq;
        bool valid_xq = tok_xq < tokens;
        q6k_cp_async16(&sh.xq[stage][t_xq][(c_xq ^ (t_xq & 7)) * 4],
                       values + (u64)(valid_xq ? tok_xq : 0) * width + k + c_xq * 16, valid_xq);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    int k_begin = SplitK ? blockIdx.z * (width / gridDim.z) : 0;
    int k_end = SplitK ? k_begin + (width / gridDim.z) : width;
    if (SplitK) output += (u64)blockIdx.z * tokens * rows;
    int sb_begin = k_begin >> 8;
    int sb_end = k_end >> 8;
    int hsh = 2 * thread;
    int t_ldm = warp_token + (lane >> 4) * 8 + (lane & 7);
    int half_ldm = (lane >> 3) & 1;

    issue(0, k_begin);
    for (int sb = sb_begin; sb < sb_end; sb++) {
        float sb_acc[NT][4];
        #pragma unroll
        for (int n = 0; n < NT; n++) sb_acc[n][0] = sb_acc[n][1] = sb_acc[n][2] = sb_acc[n][3] = 0.0f;

        #pragma unroll 1
        for (int h = 0; h < 2; h++) {
            int stage = h;
            int k = (sb << 8) + (h << 7);
            bool more = (h == 0) || (sb + 1 < sb_end);
            if (more) {
                issue(stage ^ 1, k + KS);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();

            int r0 = warp_row + group, r8 = r0 + 8;

            #pragma unroll 1
            for (int g = 0; g < 4; g++) {
                int sw_ql0 = g ^ (r0 & 3) ^ ((r0 >> 2) & 1);
                int sw_ql8 = g ^ (r8 & 3) ^ ((r8 >> 2) & 1);
                unsigned int ql0 = sh.ql[stage][r0][sw_ql0 * 4 + thread];
                unsigned int ql8 = sh.ql[stage][r8][sw_ql8 * 4 + thread];
                uint2 qh0 = sh.qh[stage][r0][g ^ (((r0 >> 2) & 1) * 2)];
                uint2 qh8 = sh.qh[stage][r8][g ^ (((r8 >> 2) & 1) * 2)];
                unsigned int ah0_0 = (((ql0 & 0x0f0f0f0fu) | (((qh0.x >> hsh) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
                unsigned int ah0_8 = (((ql8 & 0x0f0f0f0fu) | (((qh8.x >> hsh) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
                unsigned int ah1_0 = ((((ql0 >> 4) & 0x0f0f0f0fu) | (((qh0.y >> hsh) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
                unsigned int ah1_8 = ((((ql8 >> 4) & 0x0f0f0f0fu) | (((qh8.y >> hsh) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
                int sc_idx = g >> 1, ssh0 = (g & 1) * 16, ssh1 = ssh0 + 8;
                unsigned int scw0 = sh.sc[stage][r0][sc_idx];
                unsigned int scw8 = sh.sc[stage][r8][sc_idx];
                int isc0_0 = (int)(signed char)(scw0 >> ssh0);
                int isc1_0 = (int)(signed char)(scw0 >> ssh1);
                int isc0_8 = (int)(signed char)(scw8 >> ssh0);
                int isc1_8 = (int)(signed char)(scw8 >> ssh1);

                unsigned int bx[4];
                mmq_q6k_ldmatrix4(bx, &sh.xq[stage][t_ldm][((2 * g + half_ldm) ^ (t_ldm & 7)) * 4]);
                #pragma unroll
                for (int n = 0; n < NT; n++) {
                    int t0 = warp_token + n * 8 + thread * 2;
                    unsigned int bh0 = bx[2 * n], bh1 = bx[2 * n + 1];
                    float xs0 = sh.xs[stage][t0][g], xs1 = sh.xs[stage][t0 + 1][g];
                    int dot0[4] = {0, 0, 0, 0}, dot1[4] = {0, 0, 0, 0};
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                        : "+r"(dot0[0]), "+r"(dot0[1]), "+r"(dot0[2]), "+r"(dot0[3])
                        : "r"(ah0_0), "r"(ah0_8), "r"(bh0));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                        : "+r"(dot1[0]), "+r"(dot1[1]), "+r"(dot1[2]), "+r"(dot1[3])
                        : "r"(ah1_0), "r"(ah1_8), "r"(bh1));
                    int c0 = isc0_0 * dot0[0] + isc1_0 * dot1[0];
                    int c1 = isc0_0 * dot0[1] + isc1_0 * dot1[1];
                    int c2 = isc0_8 * dot0[2] + isc1_8 * dot1[2];
                    int c3 = isc0_8 * dot0[3] + isc1_8 * dot1[3];
                    sb_acc[n][0] = fmaf((float)c0, xs0, sb_acc[n][0]);
                    sb_acc[n][1] = fmaf((float)c1, xs1, sb_acc[n][1]);
                    sb_acc[n][2] = fmaf((float)c2, xs0, sb_acc[n][2]);
                    sb_acc[n][3] = fmaf((float)c3, xs1, sb_acc[n][3]);
                }
            }
            if (h == 1) {
                u64 sb0 = (u64)sb * (u64)rows + (u64)(first_row + r0);
                u64 sb8 = sb0 + 8ull;
                unsigned int wd0 = sh.wd_u32[r0], wd8 = sh.wd_u32[r8];
                float dr0 = half_value_bits((unsigned short)((sb0 & 1ull) ? (wd0 >> 16) : (wd0 & 0xffffu)));
                float dr8 = half_value_bits((unsigned short)((sb8 & 1ull) ? (wd8 >> 16) : (wd8 & 0xffffu)));
                #pragma unroll
                for (int n = 0; n < NT; n++) {
                    acc[n][0] = fmaf(dr0, sb_acc[n][0], acc[n][0]);
                    acc[n][1] = fmaf(dr0, sb_acc[n][1], acc[n][1]);
                    acc[n][2] = fmaf(dr8, sb_acc[n][2], acc[n][2]);
                    acc[n][3] = fmaf(dr8, sb_acc[n][3], acc[n][3]);
                }
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (int n = 0; n < NT; n++) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int row = first_row + warp_row + group + (i >> 1) * 8;
            int assignment = first_tok + warp_token + n * 8 + thread * 2 + (i & 1);
            if (row < rows && assignment < tokens) {
                float result = acc[n][i];
                if (!isfinite(result)) atomicOr(status, 4);
                output[(u64)assignment * rows + row] = result;
            }
        }
    }
}
#endif

#define MMQ_Q6K_SOA_STATIC(Name, BM, BN, Blocks, SK) \
extern "C" __global__ void __launch_bounds__(256, Blocks) \
Name(const u8 *weights, int kind, const signed char *values, const float *scales, \
     const int *sums, float *output, int width, int rows, int tokens, const int *groups, \
     int used, int grouped, int assignment_major, int *status) { \
    (void)kind; (void)sums; (void)groups; (void)used; (void)grouped; (void)assignment_major; \
    MMQ_Q6K_SOA_STATIC_BODY(BM, BN, SK) \
}
#define MMQ_Q6K_SOA_SMALL32(Name, Blocks, SK) \
extern "C" __global__ void __launch_bounds__(256, Blocks) \
Name(const u8 *weights, int kind, const signed char *values, const float *scales, \
     const int *sums, float *output, int width, int rows, int tokens, const int *groups, \
     int used, int grouped, int assignment_major, int *status) { \
    (void)kind; (void)sums; (void)groups; (void)used; (void)grouped; (void)assignment_major; \
    MMQ_Q6K_SOA_SMALL32_BODY(SK) \
}
#define MMQ_Q6K_SOA_DYNAMIC(Name, BM, BN, Blocks, SK) \
extern "C" __global__ void __launch_bounds__(256, Blocks) \
Name(const u8 *weights, int kind, const signed char *values, const float *scales, \
     const int *sums, float *output, int width, int rows, int tokens, const int *groups, \
     int used, int grouped, int assignment_major, int *status) { \
    (void)kind; (void)sums; (void)groups; (void)used; (void)grouped; (void)assignment_major; \
    MMQ_Q6K_SOA_DYNAMIC_BODY(BM, BN, SK) \
}
#if __CUDA_ARCH__ >= 800
#define MMQ_Q6K_SOA_STATIC_BODY(BM, BN, SK) \
    __shared__ __align__(16) MmqQ6kSoaShared<BM, BN> sh; \
    mmq_q6k_soa_impl<BM, BN, SK>(weights, values, scales, output, width, rows, tokens, status, sh);
#define MMQ_Q6K_SOA_SMALL32_BODY(SK) \
    __shared__ __align__(16) MmqQ6kSoaSmallShared<64, 32> sh; \
    mmq_q6k_soa_small32_impl<SK>(weights, values, scales, output, width, rows, tokens, status, sh);
#define MMQ_Q6K_SOA_DYNAMIC_BODY(BM, BN, SK) \
    extern __shared__ __align__(16) unsigned char q6k_soa_dyn[]; \
    mmq_q6k_soa_impl<BM, BN, SK>(weights, values, scales, output, width, rows, tokens, status, *reinterpret_cast<MmqQ6kSoaShared<BM, BN> *>(q6k_soa_dyn));
#else
#define MMQ_Q6K_SOA_STATIC_BODY(BM, BN, SK) \
    (void)weights; (void)values; (void)scales; (void)output; (void)width; (void)rows; \
    (void)tokens; if (threadIdx.x == 0) atomicOr(status, 16);
#define MMQ_Q6K_SOA_SMALL32_BODY(SK) MMQ_Q6K_SOA_STATIC_BODY(64, 32, SK)
#define MMQ_Q6K_SOA_DYNAMIC_BODY(BM, BN, SK) MMQ_Q6K_SOA_STATIC_BODY(BM, BN, SK)
#endif

MMQ_Q6K_SOA_DYNAMIC(mmq_q6k_soa_128, 128, 128, 1, false)
MMQ_Q6K_SOA_DYNAMIC(mmq_q6k_soa_128_splitk, 128, 128, 1, true)
MMQ_Q6K_SOA_STATIC(mmq_q6k_soa_64, 64, 64, 2, false)
MMQ_Q6K_SOA_STATIC(mmq_q6k_soa_64_splitk, 64, 64, 2, true)
MMQ_Q6K_SOA_SMALL32(mmq_q6k_soa_32, 3, false)
MMQ_Q6K_SOA_SMALL32(mmq_q6k_soa_32_splitk, 3, true)

// ============================================================================
// Small-M (2 <= tokens <= 64) FP16 / BF16 Tensor-Core GEMM with Split-K (sm_80+).
// 64 rows x 32 tokens per CTA (128 threads = 4 warps, 15 KB static SMEM -> 4 CTAs/SM),
// eliminating the 4x wasted columns and low SM occupancy of 128x128 gemm_f16 on short prompts.
// ============================================================================
#if __CUDA_ARCH__ >= 800
template<bool IsBf16, bool SplitK>
__device__ __forceinline__ void gemm_f16_small_impl(
    const u8 *w, const float *x, float *y, int width, int rows, int tokens,
    unsigned short (&a_tile)[2][64][40],
    unsigned short (&b_tile)[2][32][40]) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, thread = lane & 3;
    const int row0 = blockIdx.x * 64, token0 = blockIdx.y * 32;
    const int warp_row = (warp & 1) * 32, warp_token = (warp >> 1) * 16;
    const unsigned short *weights = reinterpret_cast<const unsigned short *>(w);
    const int k_begin = SplitK ? blockIdx.z * (width / gridDim.z) : 0;
    const int k_end = SplitK ? k_begin + (width / gridDim.z) : width;
    if (SplitK) y += (u64)blockIdx.z * tokens * rows;

    auto sh_addr = [](const void *p) -> unsigned int {
        return (unsigned int)__cvta_generic_to_shared(p);
    };
    auto ldmat4 = [&](unsigned int (&r)[4], const unsigned short *p) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sh_addr(p)));
    };
    auto pack_f16 = [](float lo, float hi) -> unsigned int {
        unsigned int pair;
        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(hi), "f"(lo));
        return pair;
    };
    auto pack_bf16 = [](float lo, float hi) -> unsigned int {
        unsigned int pair;
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(hi), "f"(lo));
        return pair;
    };
    auto load_weights = [&](int k, int buffer) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            int chunk = tid + j * 128, row = chunk >> 2, column = (chunk & 3) * 8;
            bool valid = (row0 + row) < rows;
            const unsigned short *source = valid ? weights + (u64)(row0 + row) * width + k + column : weights;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                :: "r"(sh_addr(&a_tile[buffer][row][column])), "l"(source), "r"(valid ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float4 staged[2];
    auto fetch_inputs = [&](int k) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            int item = tid + j * 128, token = item >> 3, column = (item & 7) * 4;
            staged[j] = (token0 + token < tokens)
                ? *reinterpret_cast<const float4 *>(x + (u64)(token0 + token) * width + k + column)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    auto store_inputs = [&](int buffer) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            int item = tid + j * 128, token = item >> 3, column = (item & 7) * 4;
            if constexpr (IsBf16) {
                *reinterpret_cast<uint2 *>(&b_tile[buffer][token][column]) = make_uint2(
                    pack_bf16(staged[j].x, staged[j].y), pack_bf16(staged[j].z, staged[j].w));
            } else {
                *reinterpret_cast<uint2 *>(&b_tile[buffer][token][column]) = make_uint2(
                    pack_f16(staged[j].x, staged[j].y), pack_f16(staged[j].z, staged[j].w));
            }
        }
    };

    float acc[2][2][4];
    #pragma unroll
    for (int m = 0; m < 2; m++)
        #pragma unroll
        for (int n = 0; n < 2; n++)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    load_weights(k_begin, 0);
    fetch_inputs(k_begin);
    store_inputs(0);
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    for (int k = k_begin; k < k_end; k += 32) {
        const int current = ((k - k_begin) >> 5) & 1;
        const bool more = (k + 32) < k_end;
        if (more) {
            load_weights(k + 32, current ^ 1);
            fetch_inputs(k + 32);
        }
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            unsigned int a[2][4], b[4];
            #pragma unroll
            for (int m = 0; m < 2; m++)
                ldmat4(a[m], &a_tile[current][warp_row + m * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
            ldmat4(b, &b_tile[current][warp_token + (lane >> 4) * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]);
            #pragma unroll
            for (int m = 0; m < 2; m++)
                #pragma unroll
                for (int n = 0; n < 2; n++) {
                    if constexpr (IsBf16) {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                                : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]),
                                  "r"(b[n * 2]), "r"(b[n * 2 + 1]));
                    } else {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(acc[m][n][0]), "+f"(acc[m][n][1]), "+f"(acc[m][n][2]), "+f"(acc[m][n][3])
                                : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]),
                                  "r"(b[n * 2]), "r"(b[n * 2 + 1]));
                    }
                }
        }
        if (more) store_inputs(current ^ 1);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
    #pragma unroll
    for (int m = 0; m < 2; m++) {
        #pragma unroll
        for (int n = 0; n < 2; n++) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int row = row0 + warp_row + m * 16 + group + (i >> 1) * 8;
                int token = token0 + warp_token + n * 8 + thread * 2 + (i & 1);
                if (row < rows && token < tokens) y[(u64)token * rows + row] = acc[m][n][i];
            }
        }
    }
}
#endif

extern "C" __global__ void __launch_bounds__(128, 4)
gemm_f16_small(const u8 *w, int kind, const float *x, float *y, int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short a_tile[2][64][40];
    __shared__ __align__(16) unsigned short b_tile[2][32][40];
    if (gridDim.z > 1) {
        if (kind == 30) gemm_f16_small_impl<true, true>(w, x, y, width, rows, tokens, a_tile, b_tile);
        else gemm_f16_small_impl<false, true>(w, x, y, width, rows, tokens, a_tile, b_tile);
    } else {
        if (kind == 30) gemm_f16_small_impl<true, false>(w, x, y, width, rows, tokens, a_tile, b_tile);
        else gemm_f16_small_impl<false, false>(w, x, y, width, rows, tokens, a_tile, b_tile);
    }
#else
    (void)w; (void)kind; (void)x; (void)y; (void)width; (void)rows; (void)tokens;
#endif
}
