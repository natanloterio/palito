typedef unsigned char u8;
typedef unsigned long long u64;

// KV cache element access. F32 caches (every profile but int8-fast) load and store
// floats unchanged; int8-fast stores FP16 bits (round to nearest, the conversion its
// FP16 prefill attention applies) and every kernel accumulates in F32.
typedef unsigned short kv_f16;

struct __align__(4) kv_q8 {
    unsigned int header; // low 16 bits: IEEE-754 f16 scale `d`; high 16 bits: 0
    unsigned int qs4[8]; // 32 signed int8 values packed 4 per u32
};
static_assert(sizeof(kv_q8) == 36, "kv_q8 must be 36 bytes (9 x u32)");

struct __align__(4) kv_q4 {
    unsigned int header; // two 16-bit halfwords: bits 4..15 = 12-bit f16 d_sub, bits 0..3 = 4-bit zero-point z_sub
    unsigned int qs[4];  // 32 x 4-bit unsigned codes (qs[w] holds 8*w .. 8*w+7 in interleaved even/odd nibbles)
};
static_assert(sizeof(kv_q4) == 20, "kv_q4 must be 20 bytes (5 x u32)");

// 8-byte-aligned 32-element quantized activation block for __dp4a Q2_0 & Q8_0 decode/prefill:
// `d` holds the exact IEEE-754 f32 scale (`max|x| / 127`), `sum_q` holds the exact signed
// sum `sum_{i=0}^{31} q_i` (used once per half-block to cancel Q2_0's `-1` offset without
// per-element subtraction or f16 overflow), and `qs4` holds 32 signed int8 values (8-byte
// aligned for single-instruction `int2` / `v2.b32` vector loads).
struct __align__(8) dp4a_q8_1 {
    float d;
    int sum_q;
    int qs4[8];
};
static_assert(sizeof(dp4a_q8_1) == 40, "dp4a_q8_1 must be 40 bytes (5 x uint2)");

__device__ __forceinline__ int palito_dp4a_s8(int a, int b, int c) {
    int res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

__device__ __forceinline__ int palito_dp4a_u8s8(unsigned int a, int b, int c) {
    int res;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

__device__ __forceinline__ void store_dp4a_q8_1_warp(
    dp4a_q8_1 *dst, u64 blk, float val, int lane, int *status) {
    if (__any_sync(0xffffffffu, !isfinite(val))) {
        if (status != nullptr && lane == 0) atomicOr(status, 1);
        if ((lane & 3) == 0) dst[blk].qs4[lane >> 2] = 0;
        if (lane == 0) {
            dst[blk].d = 0.0f;
            dst[blk].sum_q = 0;
        }
        return;
    }
    float amax = fabsf(val);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    float d = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * inv_d);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    int sum_q = q;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum_q += __shfl_down_sync(0xffffffffu, sum_q, offset);
    unsigned int b0 = (unsigned int)(q & 0xff);
    unsigned int b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    unsigned int b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    unsigned int b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    if ((lane & 3) == 0) {
        dst[blk].qs4[lane >> 2] = (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        dst[blk].d = d;
        dst[blk].sum_q = sum_q;
    }
}

extern "C" __global__ void quantize_dp4a_q8_1(
    const float *x, dp4a_q8_1 *dst, int count, int *status) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    int blk = (blockIdx.x * blockDim.x + (threadIdx.x & ~31)) >> 5;
    if ((blk << 5) >= count) return;
    float val = (i < count) ? x[i] : 0.0f;
    store_dp4a_q8_1_warp(dst, (u64)blk, val, lane, status);
}

// Normalized symmetric orthogonal 32-point Walsh-Hadamard transform W = H_32 / sqrt(32)
// (W = W^T, W^2 = I_32). Spreads channel-wise RoPE outliers uniformly across all 32 lanes.
__device__ __forceinline__ float fwht32_unit(float x) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int span = 1; span < 32; span <<= 1) {
        float other = __shfl_xor_sync(0xffffffffu, x, span);
        x = (lane & span) ? (other - x) : (x + other);
    }
    return x * 0.17677669529663689f;
}

// Same W = H_32 / sqrt(32) when each lane holds 4 contiguous elements [4*lane .. 4*lane+3].
__device__ __forceinline__ float4 fwht32_float4(float4 v) {
    const int sub = threadIdx.x & 7;
    float x0 = v.x + v.y, x1 = v.x - v.y;
    float x2 = v.z + v.w, x3 = v.z - v.w;
    float y0 = x0 + x2, y1 = x1 + x3;
    float y2 = x0 - x2, y3 = x1 - x3;
    #pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
        float o0 = __shfl_xor_sync(0xffffffffu, y0, span);
        float o1 = __shfl_xor_sync(0xffffffffu, y1, span);
        float o2 = __shfl_xor_sync(0xffffffffu, y2, span);
        float o3 = __shfl_xor_sync(0xffffffffu, y3, span);
        bool neg = (sub & span) != 0;
        y0 = neg ? (o0 - y0) : (y0 + o0);
        y1 = neg ? (o1 - y1) : (y1 + o1);
        y2 = neg ? (o2 - y2) : (y2 + o2);
        y3 = neg ? (o3 - y3) : (y3 + o3);
    }
    constexpr float S = 0.17677669529663689f;
    return make_float4(y0 * S, y1 * S, y2 * S, y3 * S);
}

__device__ __forceinline__ float kv_f16_to_f32(unsigned short bits) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ __forceinline__ unsigned short kv_f32_to_f16(float value) {
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

__device__ __forceinline__ float kv_load(const float *p, u64 i) { return p[i]; }

__device__ __forceinline__ float kv_load(const kv_f16 *p, u64 i) {
    return kv_f16_to_f32(p[i]);
}

__device__ __forceinline__ float kv_load(const kv_q8 *p, u64 i) {
    u64 blk = i >> 5;
    int elem = (int)(i & 31);
    unsigned int hdr = __ldg(&p[blk].header);
    unsigned int packed = __ldg(&p[blk].qs4[elem >> 2]);
    float d = kv_f16_to_f32((unsigned short)(hdr & 0xffffu));
    int q = (int)(signed char)((packed >> (8 * (elem & 3))) & 0xffu);
    return d * (float)q;
}

__device__ __forceinline__ float kv_load(const kv_q4 *p, u64 i) {
    u64 blk = i >> 5;
    int elem = (int)(i & 31);
    unsigned int hdr = __ldg(&p[blk].header);
    unsigned int packed = __ldg(&p[blk].qs[elem >> 3]);
    unsigned int hw = (elem < 16) ? (hdr & 0xffffu) : (hdr >> 16);
    float d = kv_f16_to_f32((unsigned short)(hw & 0xffe0u));
    float z = 0.5f * (float)(hw & 0x1fu);
    int k = elem & 7;
    int shift = ((k & 1) << 4) | ((k & 6) << 1);
    int q = (int)((packed >> shift) & 0xfu);
    return d * ((float)q - z);
}

__device__ __forceinline__ float2 kv_unpack2(unsigned int packed) {
    float lo, hi;
    asm("{.reg .f16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h;}"
        : "=f"(lo), "=f"(hi) : "r"(packed));
    return make_float2(lo, hi);
}

// Four consecutive elements; i % 4 == 0 (16-byte F32 / 8-byte F16 / 4-byte Q8 word aligned).
__device__ __forceinline__ float4 kv_load4(const float *p, u64 i) {
    return *(const float4 *)(p + i);
}

__device__ __forceinline__ float4 kv_load4(const kv_f16 *p, u64 i) {
    uint2 bits = *(const uint2 *)(p + i);
    float2 a = kv_unpack2(bits.x), b = kv_unpack2(bits.y);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float4 kv_load4(const kv_q8 *p, u64 i) {
    u64 blk = i >> 5;
    int w = (int)((i & 31) >> 2);
    unsigned int hdr = __ldg(&p[blk].header);
    unsigned int packed = __ldg(&p[blk].qs4[w]);
    float d = kv_f16_to_f32((unsigned short)(hdr & 0xffffu));
    float q0 = (float)(int)(signed char)(packed & 0xffu);
    float q1 = (float)(int)(signed char)((packed >> 8) & 0xffu);
    float q2 = (float)(int)(signed char)((packed >> 16) & 0xffu);
    float q3 = (float)(int)(signed char)(packed >> 24);
    return make_float4(d * q0, d * q1, d * q2, d * q3);
}

__device__ __forceinline__ float4 kv_load4(const kv_q4 *p, u64 i) {
    u64 blk = i >> 5;
    int elem = (int)(i & 31);
    unsigned int hdr = __ldg(&p[blk].header);
    unsigned int packed = __ldg(&p[blk].qs[elem >> 3]);
    unsigned int hw = (elem < 16) ? (hdr & 0xffffu) : (hdr >> 16);
    float d = kv_f16_to_f32((unsigned short)(hw & 0xffe0u));
    float z = 0.5f * (float)(hw & 0x1fu);
    unsigned int sub = (elem & 4) ? (packed >> 8) : packed;
    float q0 = (float)(sub & 0xfu) - z;
    float q1 = (float)((sub >> 16) & 0xfu) - z;
    float q2 = (float)((sub >> 4) & 0xfu) - z;
    float q3 = (float)((sub >> 20) & 0xfu) - z;
    return make_float4(d * q0, d * q1, d * q2, d * q3);
}

__device__ __forceinline__ void kv_store(float *p, u64 i, float value) { p[i] = value; }

__device__ __forceinline__ void kv_store(kv_f16 *p, u64 i, float value) {
    p[i] = kv_f32_to_f16(value);
}

// Cooperative warp quantization of 32 contiguous elements (lane = 0..31) into `dst[blk]`.
// Uses exact f16-rounded scale `d_exact` (`val / d_exact`) to eliminate double-rounding bias.
__device__ __forceinline__ void kv_store_q8_warp(kv_q8 *dst, u64 blk, float val, int lane) {
    if (__any_sync(0xffffffffu, !isfinite(val))) {
        if ((lane & 3) == 0) dst[blk].qs4[lane >> 2] = 0x01010101u;
        if (lane == 0) dst[blk].header = 0x7fffu;
        return;
    }
    float amax = fabsf(val);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    unsigned short h_scale = kv_f32_to_f16(amax * (1.0f / 127.0f));
    if ((h_scale & 0x7c00u) == 0x7c00u) h_scale = 0x7bffu;
    float d_exact = kv_f16_to_f32(h_scale);
    float inv_d = d_exact > 0.0f ? (1.0f / d_exact) : 0.0f;
    int q = __float2int_rn(val * inv_d);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    unsigned int byte0 = (unsigned int)(q & 0xff);
    unsigned int byte1 = __shfl_down_sync(0xffffffffu, byte0, 1);
    unsigned int byte2 = __shfl_down_sync(0xffffffffu, byte0, 2);
    unsigned int byte3 = __shfl_down_sync(0xffffffffu, byte0, 3);
    if ((lane & 3) == 0) {
        dst[blk].qs4[lane >> 2] = byte0 | (byte1 << 8) | (byte2 << 16) | (byte3 << 24);
    }
    if (lane == 0) {
        dst[blk].header = (unsigned int)h_scale;
    }
}

__device__ __forceinline__ unsigned short kv_f32_to_f16_hi11(float x) {
    unsigned int h = (unsigned int)kv_f32_to_f16(x);
    unsigned int rem = h & 0x1fu;
    if (rem > 16u || (rem == 16u && ((h & 0x20u) != 0u))) h += 0x20u;
    h &= 0xffe0u;
    if (h >= 0x7c00u) h = 0x7be0u;
    return (unsigned short)h;
}

// Cooperative warp Walsh-Hadamard rotation + 16-element asymmetric 4-bit quantization:
// each 16-bit halfword of `header` packs an 11-bit IEEE-754 f16 scale `d_sub` (bits 5..15)
// and a 5-bit half-step zero-point `z_sub = 0.5 * z_5b` in `[0.0, 15.5]` (bits 0..4,
// exact superset of symmetric mid-riser `7.5` at `z_5b=15` and integer `8.0` at `z_5b=16`).
__device__ __forceinline__ void kv_store_q4_warp(kv_q4 *dst, u64 blk, float val, int lane) {
    if (__any_sync(0xffffffffu, !isfinite(val))) {
        if ((lane & 7) == 0) dst[blk].qs[lane >> 3] = 0x11111111u;
        if (lane == 0) dst[blk].header = 0x7fe07fe0u;
        return;
    }
    val = fwht32_unit(val);
    float mn = val, mx = val;
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, offset));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, offset));
    }
    float d_raw = fmaxf((mx - mn) * (0.99f / 15.0f),
                        fmaxf(-mn * (0.99f / 15.5f), mx * (0.99f / 15.0f)));
    unsigned short hc = kv_f32_to_f16_hi11(d_raw);
    float dc = kv_f16_to_f32(hc);
    float inv_dc;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_dc) : "f"(dc));
    if (!(dc > 0.0f)) inv_dc = 0.0f;
    int zn = __float2int_rn((-2.0f * mn) * inv_dc);
    zn = zn < 0 ? 0 : (zn > 31 ? 31 : zn);
    float zv = 0.5f * (float)zn;
    int q = __float2int_rn(fmaf(val, inv_dc, zv));
    q = q < 0 ? 0 : (q > 15 ? 15 : q);
    unsigned short h_word = (dc > 0.0f) ? (hc | (unsigned short)zn) : 0u;
    if (!(dc > 0.0f)) q = 0;
    unsigned int nib = (unsigned int)q;
    unsigned int odd = __shfl_down_sync(0xffffffffu, nib, 1);
    unsigned int pair = (nib & 0xfu) | ((odd & 0xfu) << 16);
    pair |= __shfl_down_sync(0xffffffffu, pair, 2) << 4;
    pair |= __shfl_down_sync(0xffffffffu, pair, 4) << 8;
    if ((lane & 7) == 0) {
        dst[blk].qs[lane >> 3] = pair;
    }
    unsigned int h_hi = __shfl_down_sync(0xffffffffu, (unsigned int)h_word, 16);
    if (lane == 0) {
        dst[blk].header = ((unsigned int)h_word) | (h_hi << 16);
    }
}

__device__ float half_value_bits(unsigned int h) {
#ifdef CUDA_NATIVE_HALF
    // Preserve legacy reserved-exponent handling; every finite half is exact in F32.
    if ((h & 0x7c00) != 0x7c00) {
        unsigned short packed = (unsigned short)h;
        float value;
        asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(packed));
        return value;
    }
#endif
    unsigned int sign = (h & 0x8000) << 16;
    unsigned int exponent = (h >> 10) & 31;
    unsigned int fraction = h & 1023;
    if (exponent == 0) {
        float value = (float)fraction * (1.0f / 16777216.0f);
        return (sign != 0) ? -value : value;
    }
    return __uint_as_float(sign | ((exponent + 112) << 23) | (fraction << 13));
}

__device__ float half_value(const u8 *p) {
    return half_value_bits((unsigned int)p[0] | ((unsigned int)p[1] << 8));
}

__device__ __forceinline__ float weight(const u8 *data, int kind, u64 index) {
    if (kind == 0) return ((const float *)data)[index];
    if (kind == 1) return half_value(data + index * 2);
    if (kind == 30) {
        const u8 *p = data + index * 2;
        return __uint_as_float(((unsigned int)p[0] << 16) | ((unsigned int)p[1] << 24));
    }
    if (kind == 2) {
        const u8 *p = data + (index / 32) * 18;
        int i = index % 32;
        int q = ((p[2 + i % 16] >> (4 * (i / 16))) & 15) - 8;
        return half_value(p) * (float)q;
    }
    if (kind == 3 || kind == 7) {
        const u8 *p = data + (index / 32) * (kind == 7 ? 24 : 20);
        int i = index % 32;
        int q = (p[(kind == 7 ? 8 : 4) + i % 16] >> (4 * (i / 16))) & 15;
        if (kind == 7) q |= ((p[4 + i / 8] >> (i % 8)) & 1) << 4;
        return half_value(p) * (float)q + half_value(p + 2);
    }
    if (kind == 10) {
        const u8 *p = data + (index / 256) * 84;
        int i = index % 256, group = p[i / 16], shift = 2 * ((i % 128) / 32);
        int q = (p[16 + (i / 128) * 32 + i % 32] >> shift) & 3;
        return half_value(p + 80) * (float)(group & 15) * (float)q
               - half_value(p + 82) * (float)(group >> 4);
    }
    if (kind == 11) {
        const u8 *p = data + (index / 256) * 110;
        int i = index % 256, group = i / 16, shift = i / 32;
        int lo = (p[96 + group % 8] >> (4 * (group / 8))) & 15;
        int hi = (p[104 + group % 4] >> (2 * (group / 4))) & 3;
        int multiplier = (lo | (hi << 4)) - 32;
        int q = (p[32 + (i / 128) * 32 + i % 32] >> (2 * (shift % 4))) & 3;
        if (!(p[i % 32] & (1 << shift))) q -= 4;
        return half_value(p + 108) * (float)multiplier * (float)q;
    }
    if (kind == 20) {
        constexpr signed char codebook[] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                            1, 13, 25, 38, 53, 69, 89, 113};
        const u8 *p = data + (index / 32) * 18;
        int i = index % 32, code = (p[2 + i % 16] >> (4 * (i / 16))) & 15;
        return half_value(p) * (float)codebook[code];
    }
    if (kind == 23) {
        constexpr signed char codebook[] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                            1, 13, 25, 38, 53, 69, 89, 113};
        const u8 *p = data + (index / 256) * 136;
        int i = index % 256, ib = i >> 5, j = i & 31;
        unsigned int scales_h = (unsigned int)p[2] | ((unsigned int)p[3] << 8);
        int lo = (p[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
        int hi = (scales_h >> (2 * ib)) & 3;
        float dl = half_value(p) * (float)((lo | (hi << 4)) - 32);
        int code = (p[8 + ib * 16 + (j & 15)] >> (4 * (j >> 4))) & 15;
        return dl * (float)codebook[code];
    }
    if (kind == 39) {
        constexpr signed char mxfp4_lut[] = {0, 1, 2, 3, 4, 6, 8, 12,
                                             0, -1, -2, -3, -4, -6, -8, -12};
        const u8 *p = data + (index / 32) * 17;
        unsigned int e = p[0];
        unsigned int bits = (e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23);
        int i = index % 32, code = (p[1 + (i & 15)] >> (4 * (i >> 4))) & 15;
        return __uint_as_float(bits) * (float)mxfp4_lut[code];
    }
    if (kind == 42) {
        const u8 *p = data + (index / 64) * 18;
        int i = index % 64;
        int q = ((p[2 + (i >> 2)] >> (2 * (i & 3))) & 3) - 1;
        return half_value(p) * (float)q;
    }
    int block = (kind == 6 || kind == 8) ? 32 : 256;
    int size = kind == 6 ? 22 : kind == 8 ? 34 : kind == 12 ? 144 : kind == 13 ? 176 : 210;
    const u8 *p = data + (index / block) * size;
    int i = index % block;
    if (kind == 6) {
        unsigned int high = (unsigned int)p[2] | ((unsigned int)p[3] << 8)
            | ((unsigned int)p[4] << 16) | ((unsigned int)p[5] << 24);
        int q = ((p[6 + i % 16] >> (4 * (i / 16))) & 15) + ((high >> i) & 1) * 16 - 16;
        return half_value(p) * (float)q;
    }
    if (kind == 8) return half_value(p) * (float)((const signed char *)p)[2 + i];
    if (kind == 12 || kind == 13) {
        const u8 *s = p + 4;
        int g = i / 32;
        int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
        int minimum = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
        int low_offset = kind == 13 ? 48 : 16;
        int q = (p[low_offset + (i / 64) * 32 + i % 32] >> (4 * (g % 2))) & 15;
        if (kind == 13) q |= ((p[16 + i % 32] >> g) & 1) << 4;
        return half_value(p) * (float)scale * (float)q - half_value(p + 2) * (float)minimum;
    }
    int h = i / 128, lane = i % 32, quarter = (i % 128) / 32;
    int low = (p[h * 64 + lane + (quarter % 2) * 32] >> (4 * (quarter / 2))) & 15;
    int high = (p[128 + h * 32 + lane] >> (2 * quarter)) & 3;
    int q = (low | (high << 4)) - 32;
    return half_value(p + 208) * (float)((const signed char *)p)[192 + i / 16] * (float)q;
}

// Packed rows are block-aligned; every participating warp covers a whole
// 32-value sub-block. Decode shared metadata once, not once per weight.
template<int Kind>
__device__ __forceinline__ float warp_weight(const u8 *data, u64 index) {
    if (Kind == 0 || Kind == 1) return weight(data, Kind, index);
    int block = (Kind == 6 || Kind == 8) ? 32 : 256;
    int size = Kind == 6 ? 22 : Kind == 8 ? 34 : Kind == 12 ? 144 : 210;
    const u8 *p = data + (index / block) * size;
    int i = index % block, lane = threadIdx.x % 32;
    float d = lane == 0 ? half_value(p + (Kind == 14 ? 208 : 0)) : 0.0f;
    d = __shfl_sync(0xffffffff, d, 0);
    if (Kind == 6) {
        unsigned int high = lane == 0 ? (unsigned int)p[2] | ((unsigned int)p[3] << 8)
            | ((unsigned int)p[4] << 16) | ((unsigned int)p[5] << 24) : 0;
        high = __shfl_sync(0xffffffff, high, 0);
        int q = ((p[6 + i % 16] >> (4 * (i / 16))) & 15) + ((high >> i) & 1) * 16 - 16;
        return d * (float)q;
    }
    if (Kind == 8) return d * (float)((const signed char *)p)[2 + i];
    if (Kind == 12) {
        int packed = 0, g = i / 32;
        float minimum_d = lane == 0 ? half_value(p + 2) : 0.0f;
        minimum_d = __shfl_sync(0xffffffff, minimum_d, 0);
        if (lane == 0) {
            const u8 *s = p + 4;
            int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
            int minimum = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
            packed = scale | (minimum << 8);
        }
        packed = __shfl_sync(0xffffffff, packed, 0);
        int q = (p[16 + (i / 64) * 32 + i % 32] >> (4 * (g % 2))) & 15;
        return d * (float)(packed & 255) * (float)q - minimum_d * (float)(packed >> 8);
    }
    int scale = lane % 16 == 0 ? (int)((const signed char *)p)[192 + i / 16] : 0;
    scale = __shfl_sync(0xffffffff, scale, lane & 16);
    int h = i / 128, quarter = (i % 128) / 32;
    int low = (p[h * 64 + lane + (quarter % 2) * 32] >> (4 * (quarter / 2))) & 15;
    int high = (p[128 + h * 32 + lane] >> (2 * quarter)) & 3;
    return d * (float)scale * (float)((low | (high << 4)) - 32);
}

#if defined(CUDA_PACKED_REDUCTION_RESEARCH) || defined(CUDA_BLOCK_REDUCTION_RESEARCH) || defined(CUDA_M8_PROTOTYPES)
__device__ __forceinline__ float reduce_first_warp_256(const float *partial, int lane, float value) {
    // Keep the 128/64/32 addition tree before reducing the last warp.
    float a = value + partial[lane + 128];
    float b = partial[lane + 64] + partial[lane + 192];
    float c = partial[lane + 32] + partial[lane + 160];
    float d = partial[lane + 96] + partial[lane + 224];
    float sum = (a + b) + (c + d);
    #pragma unroll
    for (int stride = 16; stride > 0; stride /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, stride);
    return sum;
}
#endif

__device__ float sum_block(float value) {
    __shared__ float partial[256];
    int lane = threadIdx.x;
    partial[lane] = value;
    __syncthreads();
#ifdef CUDA_BLOCK_REDUCTION_RESEARCH
    if (blockDim.x == 256) {
        __shared__ float result;
        if (lane < 32) {
            float sum = reduce_first_warp_256(partial, lane, value);
            if (lane == 0) result = sum;
        }
        __syncthreads();
        return result;
    }
#endif
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        __syncthreads();
    }
    return partial[0];
}

__device__ __forceinline__ void embedding_impl(const u8 *w, int kind, float *x, int width, int token) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) x[i] = weight(w, kind, (u64)token * width + i);
}

extern "C" __global__ void embedding(const u8 *w, int kind, float *x, int width, int token) {
    embedding_impl(w, kind, x, width, token);
}

extern "C" __global__ void embedding_decode(const u8 *w, int kind, float *x, int width,
                                            const int *control) {
    embedding_impl(w, kind, x, width, control[0]);
}

extern "C" __global__ void check_finite(const float *x, int count, int *status) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && !isfinite(x[i])) atomicExch(status, 1);
}

template<int Kind>
__device__ float matrix_row(const u8 *w, const float *x, u64 offset, int width) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        sum += weight(w, Kind, offset + i) * x[i];
    __shared__ float partial[256];
    int lane = threadIdx.x;
    partial[lane] = sum;
    __syncthreads();
    for (int stride = 128; stride >= 64; stride /= 2) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        __syncthreads();
    }
    // Keep the original 256-lane addition tree; only its final warp drops barriers.
    if (lane < 32) {
        sum = partial[lane] + partial[lane + 32];
        for (int stride = 16; stride > 0; stride /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, stride);
    }
    return sum;
}

extern "C" __global__ void matvec(const u8 *w, int kind, const float *x, float *y,
                                 int width, int rows, const int *ids, int moe, int batched) {
    int row = blockIdx.x, selected = blockIdx.y;
    int expert = moe ? ids[selected] : 0;
    u64 offset = ((u64)expert * rows + row) * width;
    const float *input = x + (batched ? (u64)selected * width : 0);
    float sum;
    switch (kind) {
        case 0: sum = matrix_row<0>(w, input, offset, width); break;
        case 1: sum = matrix_row<1>(w, input, offset, width); break;
        case 2: sum = matrix_row<2>(w, input, offset, width); break;
        case 3: sum = matrix_row<3>(w, input, offset, width); break;
        case 6: sum = matrix_row<6>(w, input, offset, width); break;
        case 7: sum = matrix_row<7>(w, input, offset, width); break;
        case 8: sum = matrix_row<8>(w, input, offset, width); break;
        case 10: sum = matrix_row<10>(w, input, offset, width); break;
        case 11: sum = matrix_row<11>(w, input, offset, width); break;
        case 12: sum = matrix_row<12>(w, input, offset, width); break;
        case 13: sum = matrix_row<13>(w, input, offset, width); break;
        case 14: sum = matrix_row<14>(w, input, offset, width); break;
        case 20: sum = matrix_row<20>(w, input, offset, width); break;
        case 23: sum = matrix_row<23>(w, input, offset, width); break;
        case 30: sum = matrix_row<30>(w, input, offset, width); break;
        case 39: sum = matrix_row<39>(w, input, offset, width); break;
        case 42: sum = matrix_row<42>(w, input, offset, width); break;
        default: sum = __int_as_float(0x7fffffff); break;
    }
    if (threadIdx.x == 0) y[(u64)selected * rows + row] = sum;
}

#if defined(CUDA_M8_PROTOTYPES) || defined(CUDA_PACKED_DECODE)
#ifdef CUDA_PACKED_REDUCTION_RESEARCH
__device__ __forceinline__ float packed_sum_block(float value) {
    __shared__ float partial[256];
    int lane = threadIdx.x;
    partial[lane] = value;
    __syncthreads();
    if (lane >= 32) return 0.0f;
    return reduce_first_warp_256(partial, lane, value);
}
#endif

// One warp owns a complete 256-value block, with eight independent K chains.
// Q4_K blocks are 16-byte aligned; Q6_K's 210-byte stride permits only u16
// loads. Metadata stays local to the lane, without warp-wide broadcasts.
// Exact float of an integer in [0, 2^23): avoids the low-throughput I2F conversion.
__device__ __forceinline__ float small_uint_float(unsigned int value) {
    return __int_as_float(0x4b000000 | value) - 8388608.0f;
}

// Accumulates one packed 256-value block (Q4_K or Q6_K) of a row into this lane's
// eight partial sums; `x` points at the block's first input value.
template<int Kind>
__device__ __forceinline__ void packed_block_accumulate(const u8 *p, const float *x, int lane,
                                                        float *parts) {
    if (Kind == 12) {
        // 144-byte blocks are 16-byte aligned: wide loads for d/dmin, the 12 scale
        // bytes and the input; arithmetic and its order match the scalar decode.
        int g = (lane / 8) * 2, col = (lane & 7) * 4;
        unsigned int q = *(const unsigned int *)(p + 16 + (g / 2) * 32 + col);
        unsigned int dd = *(const unsigned int *)p;
        float d = half_value_bits(dd & 0xffff), dm = half_value_bits(dd >> 16);
        const unsigned int *sw = (const unsigned int *)(p + 4);
        unsigned int s0 = sw[0], s1 = sw[1], s2 = sw[2];
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            int group = g + half, shift = 8 * (group & 3);
            // Bytes s[group & 3], s[(group & 3) + 4] and s[(group & 3) + 8] of the scales.
            unsigned int lo = (s0 >> shift) & 255, mid = (s1 >> shift) & 255;
            unsigned int hi = (s2 >> shift) & 255;
            int scale = group < 4 ? lo & 63 : (hi & 15) | ((lo >> 6) << 4);
            int minimum = group < 4 ? mid & 63 : (hi >> 4) | ((mid >> 6) << 4);
            float ds = d * (float)scale, ms = dm * (float)minimum;
            float4 xv = *(const float4 *)(x + group * 32 + col);
            float xs[4] = {xv.x, xv.y, xv.z, xv.w};
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                float decoded = ds * small_uint_float((q >> (j * 8 + half * 4)) & 15) - ms;
                parts[half * 4 + j] += decoded * xs[j];
            }
        }
    } else {
        float d = half_value(p + 208);
        int h = lane / 16, col = (lane & 15) * 2;
        unsigned int lo0 = *(const unsigned short *)(p + h * 64 + col);
        unsigned int lo1 = *(const unsigned short *)(p + h * 64 + 32 + col);
        unsigned int hi = *(const unsigned short *)(p + 128 + h * 32 + col);
        #pragma unroll
        for (int quarter = 0; quarter < 4; quarter++) {
            unsigned int low = (quarter & 1) ? lo1 : lo0;
            int group = h * 8 + quarter * 2 + col / 16;
            float ds = d * (float)((const signed char *)p)[192 + group];
            float2 xv = *(const float2 *)(x + h * 128 + quarter * 32 + col);
            int ql0 = (low >> ((quarter / 2) * 4)) & 15;
            int qh0 = (hi >> (quarter * 2)) & 3;
            int ql1 = (low >> (8 + (quarter / 2) * 4)) & 15;
            int qh1 = (hi >> (8 + quarter * 2)) & 3;
            parts[quarter * 2] += ds * (small_uint_float(ql0 | (qh0 << 4)) - 32.0f) * xv.x;
            parts[quarter * 2 + 1] += ds * (small_uint_float(ql1 | (qh1 << 4)) - 32.0f) * xv.y;
        }
    }
}

__device__ __forceinline__ float fold_parts(float *parts) {
    parts[0] += parts[4];
    parts[1] += parts[5];
    parts[2] += parts[6];
    parts[3] += parts[7];
    parts[0] += parts[2];
    parts[1] += parts[3];
    return parts[0] + parts[1];
}

template<int Kind>
__device__ __forceinline__ float packed_lane_span(const u8 *w, const float *x, u64 offset,
                                                  int width, int lane, int start, int step) {
    float parts[8] = {};
    for (int first = start; first < width; first += step) {
        const u8 *p = w + ((offset + first) / 256) * (Kind == 12 ? 144 : 210);
        packed_block_accumulate<Kind>(p, x + first, lane, parts);
    }
    return fold_parts(parts);
}

__device__ __forceinline__ float warp_sum(float value) {
    #pragma unroll
    for (int stride = 16; stride > 0; stride /= 2)
        value += __shfl_xor_sync(0xffffffff, value, stride);
    return value;
}

// Q4_K with 8 lanes per 256-value block: each lane issues one 16-byte load of
// quantized values (32 values), so a warp covers 4 blocks per step. More bytes in
// flight per lane than packed_lane_span; F32 arithmetic, different summation order.
__device__ __forceinline__ void q4k_wide_block(const u8 *p, const float *x, int sub,
                                               float *parts) {
    uint4 qv = __ldg((const uint4 *)(p + 16 + sub * 16));
    unsigned int dd = __ldg((const unsigned int *)p);
    float d = half_value_bits(dd & 0xffff), dm = half_value_bits(dd >> 16);
    const unsigned int *sw = (const unsigned int *)(p + 4);
    unsigned int s0 = __ldg(sw), s1 = __ldg(sw + 1), s2 = __ldg(sw + 2);
    unsigned int qw[4] = {qv.x, qv.y, qv.z, qv.w};
    int pair = sub >> 1;
    #pragma unroll
    for (int half = 0; half < 2; half++) {
        // Bytes 16*(sub&1)..+15 of 32-byte chunk `pair`: low nibbles belong to group
        // 2*pair, high nibbles to group 2*pair+1.
        int group = 2 * pair + half, shift = 8 * (group & 3);
        unsigned int lo = (s0 >> shift) & 255, mid = (s1 >> shift) & 255;
        unsigned int hi = (s2 >> shift) & 255;
        int scale = group < 4 ? lo & 63 : (hi & 15) | ((lo >> 6) << 4);
        int minimum = group < 4 ? mid & 63 : (hi >> 4) | ((mid >> 6) << 4);
        float ds = d * (float)scale, ms = dm * (float)minimum;
        const float *xb = x + 32 * group + (sub & 1) * 16;
        #pragma unroll
        for (int word = 0; word < 4; word++) {
            float4 xv = __ldg((const float4 *)(xb + 4 * word));
            float xs[4] = {xv.x, xv.y, xv.z, xv.w};
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                float decoded = ds * small_uint_float((qw[word] >> (8 * b + 4 * half)) & 15) - ms;
                parts[half * 4 + b] += decoded * xs[b];
            }
        }
    }
}

// 16 lanes per 256-value Q4_K block (8 bytes = 16 nibbles/lane via uint2), so one
// warp covers 2 blocks (512 elements) with 100% active lanes (eliminates 50% idle
// warp lanes on width == 512 MoE ffn_down_exps projections).
__device__ __forceinline__ float q4k_half_row_512(const u8 *w, const float *x, u64 offset,
                                                  int lane) {
    int blk = lane >> 4;
    int sub = lane & 15;
    int pair = sub >> 2;
    int col8 = (sub & 3) << 3;
    int first = blk << 8;
    const u8 *p = w + ((offset + first) >> 8) * 144;
    unsigned int dd = __ldg((const unsigned int *)p);
    float d = half_value_bits(dd & 0xffffu), dm = half_value_bits(dd >> 16);
    const unsigned int *sw = (const unsigned int *)(p + 4);
    unsigned int s0 = __ldg(sw), s1 = __ldg(sw + 1), s2 = __ldg(sw + 2);
    uint2 qv = __ldg((const uint2 *)(p + 16 + (pair << 5) + col8));
    float acc = 0.0f;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        int group = 2 * pair + half, shift = 8 * (group & 3);
        unsigned int lo = (s0 >> shift) & 255u, mid = (s1 >> shift) & 255u,
                     hi = (s2 >> shift) & 255u;
        int scale = group < 4 ? (int)(lo & 63u) : (int)((hi & 15u) | ((lo >> 6) << 4));
        int minimum = group < 4 ? (int)(mid & 63u) : (int)((hi >> 4) | ((mid >> 6) << 4));
        float ds = d * (float)scale, ms = dm * (float)minimum;
        int nsh = half << 2;
        const float *xb = x + first + 32 * group + col8;
        float4 xa = __ldg((const float4 *)xb);
        float4 xc = __ldg((const float4 *)(xb + 4));
        acc += (ds * small_uint_float((qv.x >> (0 + nsh)) & 15u) - ms) * xa.x;
        acc += (ds * small_uint_float((qv.x >> (8 + nsh)) & 15u) - ms) * xa.y;
        acc += (ds * small_uint_float((qv.x >> (16 + nsh)) & 15u) - ms) * xa.z;
        acc += (ds * small_uint_float((qv.x >> (24 + nsh)) & 15u) - ms) * xa.w;
        acc += (ds * small_uint_float((qv.y >> (0 + nsh)) & 15u) - ms) * xc.x;
        acc += (ds * small_uint_float((qv.y >> (8 + nsh)) & 15u) - ms) * xc.y;
        acc += (ds * small_uint_float((qv.y >> (16 + nsh)) & 15u) - ms) * xc.z;
        acc += (ds * small_uint_float((qv.y >> (24 + nsh)) & 15u) - ms) * xc.w;
    }
    return warp_sum(acc);
}

// One warp's share (`part` of `warps`) of a Q4_K row, already warp-reduced.
__device__ __forceinline__ float q4k_wide_row_part(const u8 *w, const float *x, u64 offset,
                                                   int width, int lane, int part, int warps) {
    if (width == 256) {
        if (part != 0) return 0.0f;
        return warp_sum(packed_lane_span<12>(w, x, offset, 256, lane, 0, 256));
    }
    if (width == 512) {
        if (part != 0) return 0.0f;
        return q4k_half_row_512(w, x, offset, lane);
    }
    float parts[8] = {};
    for (int first = (part * 4 + (lane >> 3)) * 256; first < width; first += warps * 1024)
        q4k_wide_block(w + ((offset + first) / 256) * 144, x + first, lane & 7, parts);
    return warp_sum(fold_parts(parts));
}

// Vectorized Q4_K multi-vector product (1 <= tokens <= 8):
// 4 warps per output row (2 rows/block, grid = ceil(rows / 2)), reads each 144-byte
// Q4_K superblock ONCE across all `tokens <= 8` input vectors with 4x K-parallelism
// and zero atomics/memsets.
extern "C" __global__ void matvec_q4k_multi8(const u8 *w, const float *x, float *y,
                                             int width, int rows, int tokens) {
    __shared__ float smem[2][4][8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int local_row = warp >> 2;
    int part = warp & 3;
    int row = blockIdx.x * 2 + local_row;
    if (row >= rows) return;

    u64 offset = (u64)row * width;
    int sub = lane & 7;
    int pair = sub >> 1;

    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; t++) acc[t] = 0.0f;

    for (int first = (part * 4 + (lane >> 3)) * 256; first < width; first += 4096) {
        const u8 *p = w + ((offset + first) / 256) * 144;
        uint4 qv = *(const uint4 *)(p + 16 + sub * 16);
        unsigned int dd = *(const unsigned int *)p;
        float d = half_value_bits(dd & 0xffff), dm = half_value_bits(dd >> 16);
        const unsigned int *sw = (const unsigned int *)(p + 4);
        unsigned int s0 = sw[0], s1 = sw[1], s2 = sw[2];
        unsigned int qw[4] = {qv.x, qv.y, qv.z, qv.w};

        #pragma unroll
        for (int half = 0; half < 2; half++) {
            int group = 2 * pair + half, shift = 8 * (group & 3);
            unsigned int lo = (s0 >> shift) & 255, mid = (s1 >> shift) & 255;
            unsigned int hi = (s2 >> shift) & 255;
            int scale = group < 4 ? lo & 63 : (hi & 15) | ((lo >> 6) << 4);
            int minimum = group < 4 ? mid & 63 : (hi >> 4) | ((mid >> 6) << 4);
            float ds = d * (float)scale, ms = dm * (float)minimum;
            int xbase = first + 32 * group + (sub & 1) * 16;

            #pragma unroll
            for (int word = 0; word < 4; word++) {
                float wd[4];
                #pragma unroll
                for (int b = 0; b < 4; b++) {
                    wd[b] = ds * small_uint_float((qw[word] >> (8 * b + 4 * half)) & 15) - ms;
                }
                int xoff = xbase + 4 * word;
                #pragma unroll
                for (int t = 0; t < 8; t++) {
                    if (t < tokens) {
                        float4 xv = __ldg((const float4 *)(x + (u64)t * width + xoff));
                        acc[t] = fmaf(wd[0], xv.x, acc[t]);
                        acc[t] = fmaf(wd[1], xv.y, acc[t]);
                        acc[t] = fmaf(wd[2], xv.z, acc[t]);
                        acc[t] = fmaf(wd[3], xv.w, acc[t]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < 8; t++) {
        if (t < tokens) {
            float sum = warp_sum(acc[t]);
            if (lane == 0) smem[local_row][part][t] = sum;
        }
    }
    __syncthreads();
    if (part == 0 && lane < tokens) {
        float total = smem[local_row][0][lane] + smem[local_row][1][lane]
                    + smem[local_row][2][lane] + smem[local_row][3][lane];
        y[(u64)lane * rows + row] = total;
    }
}

// Q5_K with 8 lanes per 256-value block: same layout as q4k_wide_block plus the
// 32-byte high-bit array `qh` at p + 16.
__device__ __forceinline__ void q5k_wide_block(const u8 *p, const float *x, int sub,
                                               float *parts) {
    uint4 qv = *(const uint4 *)(p + 48 + sub * 16);
    uint4 qhv = *(const uint4 *)(p + 16 + (sub & 1) * 16);
    unsigned int dd = *(const unsigned int *)p;
    float d = half_value_bits(dd & 0xffff), dm = half_value_bits(dd >> 16);
    const unsigned int *sw = (const unsigned int *)(p + 4);
    unsigned int s0 = sw[0], s1 = sw[1], s2 = sw[2];
    unsigned int qw[4] = {qv.x, qv.y, qv.z, qv.w};
    unsigned int qhw[4] = {qhv.x, qhv.y, qhv.z, qhv.w};
    int pair = sub >> 1;
    #pragma unroll
    for (int half = 0; half < 2; half++) {
        int group = 2 * pair + half, shift = 8 * (group & 3);
        unsigned int lo = (s0 >> shift) & 255, mid = (s1 >> shift) & 255;
        unsigned int hi = (s2 >> shift) & 255;
        int scale = group < 4 ? lo & 63 : (hi & 15) | ((lo >> 6) << 4);
        int minimum = group < 4 ? mid & 63 : (hi >> 4) | ((mid >> 6) << 4);
        float ds = d * (float)scale, ms = dm * (float)minimum;
        const float *xb = x + 32 * group + (sub & 1) * 16;
        #pragma unroll
        for (int word = 0; word < 4; word++) {
            float4 xv = *(const float4 *)(xb + 4 * word);
            float xs[4] = {xv.x, xv.y, xv.z, xv.w};
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                unsigned int q = ((qw[word] >> (8 * b + 4 * half)) & 15)
                    | ((((qhw[word] >> (8 * b)) >> group) & 1) << 4);
                float decoded = ds * small_uint_float(q) - ms;
                parts[half * 4 + b] += decoded * xs[b];
            }
        }
    }
}

__device__ __forceinline__ float q5k_wide_row_part(const u8 *w, const float *x, u64 offset,
                                                   int width, int lane, int part, int warps) {
    float parts[8] = {};
    for (int first = (part * 4 + (lane >> 3)) * 256; first < width; first += warps * 1024)
        q5k_wide_block(w + ((offset + first) / 256) * 176, x + first, lane & 7, parts);
    return warp_sum(fold_parts(parts));
}

// Q6_K with 16 lanes per 256-value block (4 values/lane/quarter, float4 loads on x),
// so a warp covers 2 blocks (512 elements) per step.
__device__ __forceinline__ void q6k_wide_block(const u8 *p, const float *x, int sub,
                                               float *parts) {
    float d = half_value_bits(__ldg((const unsigned short *)(p + 208)));
    int h = sub >> 3, col = (sub & 7) * 4;
    const unsigned short *p_lo0 = (const unsigned short *)(p + h * 64 + col);
    const unsigned short *p_lo1 = (const unsigned short *)(p + h * 64 + 32 + col);
    const unsigned short *p_hi = (const unsigned short *)(p + 128 + h * 32 + col);
    unsigned int lo0 = (unsigned int)__ldg(p_lo0) | ((unsigned int)__ldg(p_lo0 + 1) << 16);
    unsigned int lo1 = (unsigned int)__ldg(p_lo1) | ((unsigned int)__ldg(p_lo1 + 1) << 16);
    unsigned int hi = (unsigned int)__ldg(p_hi) | ((unsigned int)__ldg(p_hi + 1) << 16);
    #pragma unroll
    for (int quarter = 0; quarter < 4; quarter++) {
        unsigned int low = (quarter & 1) ? lo1 : lo0;
        int group = h * 8 + quarter * 2 + (col >> 4);
        float ds = d * (float)__ldg(((const signed char *)p) + 192 + group);
        float4 xv = __ldg((const float4 *)(x + h * 128 + quarter * 32 + col));
        float xs[4] = {xv.x, xv.y, xv.z, xv.w};
        int lshift = (quarter >> 1) * 4;
        int hshift = quarter * 2;
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            int ql = (low >> (8 * b + lshift)) & 15;
            int qh = (hi >> (8 * b + hshift)) & 3;
            float decoded = ds * (small_uint_float(ql | (qh << 4)) - 32.0f);
            parts[(quarter & 1) * 4 + b] += decoded * xs[b];
        }
    }
}

__device__ __forceinline__ float q6k_wide_row_part(const u8 *w, const float *x, u64 offset,
                                                   int width, int lane, int part, int warps) {
    float parts[8] = {};
    for (int first = (part * 2 + (lane >> 4)) * 256; first < width; first += warps * 512)
        q6k_wide_block(w + ((offset + first) / 256) * 210, x + first, lane & 15, parts);
    return warp_sum(fold_parts(parts));
}

// Vectorized Q6_K multi-vector product for speculative LM head (1 <= tokens <= 8):
// 1 warp per output row (8 rows/block), reads each 210-byte Q6_K superblock ONCE
// and multiplies by all `tokens` input vectors in registers via L1-cached __ldg.
extern "C" __global__ void matvec_q6k_multi8(const u8 *w, const float *x, float *y,
                                             int width, int rows, int tokens) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    u64 offset = (u64)row * width;
    int sub = lane & 15;
    int h = sub >> 3;
    int col = (sub & 7) * 4;

    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; t++) acc[t] = 0.0f;

    for (int first = (lane >> 4) * 256; first < width; first += 512) {
        const u8 *p = w + ((offset + first) / 256) * 210;
        float d = half_value(p + 208);
        const unsigned short *p_lo0 = (const unsigned short *)(p + h * 64 + col);
        const unsigned short *p_lo1 = (const unsigned short *)(p + h * 64 + 32 + col);
        const unsigned short *p_hi = (const unsigned short *)(p + 128 + h * 32 + col);
        unsigned int lo0 = (unsigned int)p_lo0[0] | ((unsigned int)p_lo0[1] << 16);
        unsigned int lo1 = (unsigned int)p_lo1[0] | ((unsigned int)p_lo1[1] << 16);
        unsigned int hi = (unsigned int)p_hi[0] | ((unsigned int)p_hi[1] << 16);

        #pragma unroll
        for (int quarter = 0; quarter < 4; quarter++) {
            unsigned int low = (quarter & 1) ? lo1 : lo0;
            int group = h * 8 + quarter * 2 + (col >> 4);
            float ds = d * (float)((const signed char *)p)[192 + group];
            int lshift = (quarter >> 1) * 4;
            int hshift = quarter * 2;
            float wd[4];
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                int ql = (low >> (8 * b + lshift)) & 15;
                int qh = (hi >> (8 * b + hshift)) & 3;
                wd[b] = ds * (small_uint_float(ql | (qh << 4)) - 32.0f);
            }
            int xoff = first + h * 128 + quarter * 32 + col;
            #pragma unroll
            for (int t = 0; t < 8; t++) {
                if (t < tokens) {
                    float4 xv = __ldg((const float4 *)(x + (u64)t * width + xoff));
                    acc[t] = fmaf(wd[0], xv.x, acc[t]);
                    acc[t] = fmaf(wd[1], xv.y, acc[t]);
                    acc[t] = fmaf(wd[2], xv.z, acc[t]);
                    acc[t] = fmaf(wd[3], xv.w, acc[t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < 8; t++) {
        if (t < tokens) {
            float sum = warp_sum(acc[t]);
            if (lane == 0) y[(u64)t * rows + row] = sum;
        }
    }
}

// Batched Q6_K product on FP16 tensor cores (sm_80+) for 1 <= tokens <= 16 input
// vectors: block = 256 (8 warps of 32 output rows), grid = ceil(rows / 256). Per
// 256-wide superblock the block stages x[0..16) as FP16 hi + lo pairs (x = hi + lo
// to about 22 bits) in shared memory. Each k16 step is 16 weights of one Q6_K scale
// group (one quarter, l in [16s, 16s + 16)), so A = q - 32 is exact in FP16 and the
// step's m16n8k16 sum (FP32) is scaled by d * scale into the FP32 totals. The MMA's k
// order is permuted so that thread t holds weights l = 16s + 4t .. 4t + 3: logical
// columns 2t, 2t + 1, 2t + 8, 2t + 9 are those four, in order, for both A and B.
#define Q6M_WARPS 8
#define Q6M_TILES 2
#define Q6M_XSTRIDE (256 + 8)

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned int q6m_pack(float lo, float hi) {
    unsigned int out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ float2 q6m_unpack(unsigned int packed) {
    float lo, hi;
    asm("{.reg .f16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h;}"
        : "=f"(lo), "=f"(hi)
        : "r"(packed));
    return make_float2(lo, hi);
}

// Four bytes at a 2-byte aligned address (superblocks are 210 bytes).
__device__ __forceinline__ unsigned int q6m_word(const u8 *p) {
    const unsigned short *h = (const unsigned short *)p;
    return (unsigned int)h[0] | ((unsigned int)h[1] << 16);
}

// Weights q - 32 of bytes b, b + 1 (nibble at lshift, high bits at hshift) as FP16.
__device__ __forceinline__ unsigned int q6m_pair(unsigned int low, unsigned int high, int b,
                                                 int lshift, int hshift) {
    int q0 = ((low >> (8 * b + lshift)) & 15) | (((high >> (8 * b + hshift)) & 3) << 4);
    int q1 = ((low >> (8 * b + 8 + lshift)) & 15) | (((high >> (8 * b + 8 + hshift)) & 3) << 4);
    return q6m_pack((float)(q0 - 32), (float)(q1 - 32));
}

__device__ __forceinline__ void q6m_mma(float c[4], const unsigned int a[4], unsigned int b0,
                                        unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

extern "C" __global__ void __launch_bounds__(256)
matvec_q6k_mma16(const u8 *w, const float *x, float *y, int width, int rows, int tokens) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short xh[16 * Q6M_XSTRIDE];
    __shared__ __align__(16) unsigned short xl[16 * Q6M_XSTRIDE];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int row_base = (blockIdx.x * Q6M_WARPS + warp) * 16 * Q6M_TILES;
    int superblocks = width / 256;
    // Per tile: rows g and g + 8. Rows past the end read the last row, unwritten.
    const u8 *wr[Q6M_TILES][2];
    #pragma unroll
    for (int m = 0; m < Q6M_TILES; m++) {
        #pragma unroll
        for (int u = 0; u < 2; u++)
            wr[m][u] = w + (u64)min(row_base + 16 * m + 8 * u + g, rows - 1) * superblocks * 210;
    }
    float acc[Q6M_TILES][2][4];
    #pragma unroll
    for (int m = 0; m < Q6M_TILES; m++) {
        #pragma unroll
        for (int nt = 0; nt < 2; nt++) acc[m][nt][0] = acc[m][nt][1] = acc[m][nt][2] = acc[m][nt][3] = 0.0f;
    }
    for (int sb = 0; sb < superblocks; sb++) {
        __syncthreads();
        for (int i = tid; i < 16 * 128; i += 256) {
            int token = i >> 7, pair = i & 127;
            float2 v = token < tokens
                ? *(const float2 *)(x + (u64)token * width + sb * 256 + 2 * pair)
                : make_float2(0.0f, 0.0f);
            unsigned int hi = q6m_pack(v.x, v.y);
            float2 back = q6m_unpack(hi);
            *(unsigned int *)&xh[token * Q6M_XSTRIDE + 2 * pair] = hi;
            *(unsigned int *)&xl[token * Q6M_XSTRIDE + 2 * pair] =
                q6m_pack(v.x - back.x, v.y - back.y);
        }
        __syncthreads();
        if (row_base >= rows) continue;
        #pragma unroll
        for (int hs = 0; hs < 4; hs++) {
            // Half h, l range [16s, 16s + 16): this thread's l = 16s + 4t .. + 3.
            int h = hs >> 1, l = (hs & 1) * 16 + 4 * t;
            unsigned int low0[Q6M_TILES][2], low1[Q6M_TILES][2], high[Q6M_TILES][2];
            float d[Q6M_TILES][2];
            #pragma unroll
            for (int m = 0; m < Q6M_TILES; m++) {
                #pragma unroll
                for (int u = 0; u < 2; u++) {
                    const u8 *p = wr[m][u] + (u64)sb * 210;
                    low0[m][u] = q6m_word(p + h * 64 + l);
                    low1[m][u] = q6m_word(p + h * 64 + 32 + l);
                    high[m][u] = q6m_word(p + 128 + h * 32 + l);
                    d[m][u] = half_value(p + 208);
                }
            }
            #pragma unroll
            for (int qd = 0; qd < 4; qd++) {
                int lshift = (qd >> 1) * 4, hshift = 2 * qd;
                int column = h * 128 + qd * 32 + l;
                unsigned int bh[2][2], bl[2][2];
                #pragma unroll
                for (int nt = 0; nt < 2; nt++) {
                    const unsigned short *xr = &xh[(nt * 8 + g) * Q6M_XSTRIDE + column];
                    const unsigned short *yr = &xl[(nt * 8 + g) * Q6M_XSTRIDE + column];
                    bh[nt][0] = *(const unsigned int *)xr;
                    bh[nt][1] = *(const unsigned int *)(xr + 2);
                    bl[nt][0] = *(const unsigned int *)yr;
                    bl[nt][1] = *(const unsigned int *)(yr + 2);
                }
                int scale = 192 + h * 8 + (hs & 1) + 2 * qd;
                #pragma unroll
                for (int m = 0; m < Q6M_TILES; m++) {
                    unsigned int lo_0 = (qd & 1) ? low1[m][0] : low0[m][0];
                    unsigned int lo_1 = (qd & 1) ? low1[m][1] : low0[m][1];
                    unsigned int a[4] = {
                        q6m_pair(lo_0, high[m][0], 0, lshift, hshift),
                        q6m_pair(lo_1, high[m][1], 0, lshift, hshift),
                        q6m_pair(lo_0, high[m][0], 2, lshift, hshift),
                        q6m_pair(lo_1, high[m][1], 2, lshift, hshift),
                    };
                    const u8 *p0 = wr[m][0] + (u64)sb * 210, *p1 = wr[m][1] + (u64)sb * 210;
                    float ds0 = d[m][0] * (float)((const signed char *)p0)[scale];
                    float ds1 = d[m][1] * (float)((const signed char *)p1)[scale];
                    #pragma unroll
                    for (int nt = 0; nt < 2; nt++) {
                        float step[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        q6m_mma(step, a, bh[nt][0], bh[nt][1]);
                        q6m_mma(step, a, bl[nt][0], bl[nt][1]);
                        acc[m][nt][0] = fmaf(ds0, step[0], acc[m][nt][0]);
                        acc[m][nt][1] = fmaf(ds0, step[1], acc[m][nt][1]);
                        acc[m][nt][2] = fmaf(ds1, step[2], acc[m][nt][2]);
                        acc[m][nt][3] = fmaf(ds1, step[3], acc[m][nt][3]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < Q6M_TILES; m++) {
        #pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int row = row_base + 16 * m + g + (e >> 1) * 8, token = nt * 8 + 2 * t + (e & 1);
                if (row < rows && token < tokens) y[(u64)token * rows + row] = acc[m][nt][e];
            }
        }
    }
#endif
}

// Vectorized Q6_K multi-vector product for tree verification (1 <= tokens <= 16):
// 1 warp per output row (8 rows/block), reads each 210-byte Q6_K superblock ONCE
// and multiplies by all `tokens <= 16` input vectors in registers.
extern "C" __global__ void matvec_q6k_multi16(const u8 *w, const float *x, float *y,
                                              int width, int rows, int tokens) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    u64 offset = (u64)row * width;
    int sub = lane & 15;
    int h = sub >> 3;
    int col = (sub & 7) * 4;

    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; t++) acc[t] = 0.0f;

    for (int first = (lane >> 4) * 256; first < width; first += 512) {
        const u8 *p = w + ((offset + first) / 256) * 210;
        float d = half_value(p + 208);
        const unsigned short *p_lo0 = (const unsigned short *)(p + h * 64 + col);
        const unsigned short *p_lo1 = (const unsigned short *)(p + h * 64 + 32 + col);
        const unsigned short *p_hi = (const unsigned short *)(p + 128 + h * 32 + col);
        unsigned int lo0 = (unsigned int)p_lo0[0] | ((unsigned int)p_lo0[1] << 16);
        unsigned int lo1 = (unsigned int)p_lo1[0] | ((unsigned int)p_lo1[1] << 16);
        unsigned int hi = (unsigned int)p_hi[0] | ((unsigned int)p_hi[1] << 16);

        #pragma unroll
        for (int quarter = 0; quarter < 4; quarter++) {
            unsigned int low = (quarter & 1) ? lo1 : lo0;
            int group = h * 8 + quarter * 2 + (col >> 4);
            float ds = d * (float)((const signed char *)p)[192 + group];
            int lshift = (quarter >> 1) * 4;
            int hshift = quarter * 2;
            float wd[4];
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                int ql = (low >> (8 * b + lshift)) & 15;
                int qh = (hi >> (8 * b + hshift)) & 3;
                wd[b] = ds * (small_uint_float(ql | (qh << 4)) - 32.0f);
            }
            int xoff = first + h * 128 + quarter * 32 + col;
            #pragma unroll
            for (int t = 0; t < 16; t++) {
                if (t < tokens) {
                    float4 xv = __ldg((const float4 *)(x + (u64)t * width + xoff));
                    acc[t] = fmaf(wd[0], xv.x, acc[t]);
                    acc[t] = fmaf(wd[1], xv.y, acc[t]);
                    acc[t] = fmaf(wd[2], xv.z, acc[t]);
                    acc[t] = fmaf(wd[3], xv.w, acc[t]);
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

template<int Kind>
__device__ __forceinline__ float packed_matrix_lane(const u8 *w, const float *x,
                                                    u64 offset, int width, int tid) {
    return packed_lane_span<Kind>(w, x, offset, width, tid & 31, (tid / 32) * 256, 2048);
}

template<int Kind>
__device__ __forceinline__ float warp_scalar_row(const u8 *w, const float *x, u64 offset,
                                                 int width, int lane, int part = 0,
                                                 int warps = 1) {
    float sum = 0.0f;
    for (int i = part * 32 + lane; i < width; i += warps * 32)
        sum += weight(w, Kind, offset + i) * x[i];
    return warp_sum(sum);
}

// Warps cooperating on one output row. Narrow-row shapes keep one warp per row
// (no barrier); few-row shapes split a row's 256-value blocks across up to 8
// warps so the grid still fills the GPU. Mirrors `matvec_warps_per_row` in
// cuda.rs, which sizes the grid: grid=(ceil(rows * warps / 8), selections, 1).
// Block-aligned Q4_K rows use the wide layout, where one warp step covers 4 blocks.
__device__ __forceinline__ bool q4k_wide(int kind, int width) {
    return (kind == 12 || kind == 13) && width % 256 == 0;
}

__device__ __forceinline__ int matvec_warps_per_row(int kind, int rows, int selections,
                                                    int width) {
    int blocks = width / 256 > 0 ? width / 256 : 1, warps = 1;
    if (q4k_wide(kind, width)) {
        int target = blocks / 8 > 8 ? 8 : (blocks / 8 > 1 ? blocks / 8 : 1);
        warps = 1;
        while (warps * 2 <= target) warps *= 2;
        while (warps < 8 && warps * 4 < blocks && rows * selections * warps < 2048) warps *= 2;
        return warps;
    }
    while (warps < 8 && warps < blocks && rows * selections * warps < 16384) warps *= 2;
    return warps;
}

__device__ __forceinline__ int q8_1_warps_per_row(int kind, int rows, int selections, int width) {
    if (kind == 8 || kind == 42) {
        int blocks = width / 256 > 0 ? width / 256 : 1, warps = 1;
        while (warps < 8 && warps * 2 <= blocks && rows * selections * warps < 4096) warps *= 2;
        while (warps < 8 && warps < blocks && rows * selections * warps < 512) warps *= 2;
        return warps;
    }
    return matvec_warps_per_row(kind, rows, selections, width);
}

// Vectorized Q2_0 x Q8_1 row part using hardware dp4a.u32.s32:
// 8 lanes cooperate on each 64-element (18-byte) Q2_0 block -> 4 blocks (256 elements) per warp step!
// Each lane loads 2 qs bytes (8 weights), unpacks 4 unsigned 2-bit codes per byte via
// `(qs | (qs << 6) | (qs << 12) | (qs << 18)) & 0x03030303u` (zero bit overlap for qs < 256!),
// executes two dp4a instructions against one 8-byte `int2` load from `x_q8`, and subtracts `sum_q`
// ONCE per 32-element half-block (`pair == 0`) to eliminate `-1` per element!
__device__ __forceinline__ float q2_0_q8_1_row_part(
    const u8 *w, const dp4a_q8_1 *x_q8, u64 offset,
    int width, int lane, int part, int warps) {
    int num_blocks = width >> 6;
    const u8 *row_ptr = w + (offset >> 6) * 18;
    int sub = lane >> 3;
    int l8 = lane & 7;
    int half = l8 >> 2;
    int pair = l8 & 3;
    float acc = 0.0f;
    for (int b = part * 4 + sub; b < num_blocks; b += warps * 4) {
        const u8 *p = row_ptr + (u64)b * 18;
        float d_w = half_value_bits(__ldg((const unsigned short *)p));
        unsigned int qs16 = __ldg((const unsigned short *)(p + 2 + 2 * l8));
        unsigned int q0 = qs16 & 0xffu;
        unsigned int q1 = qs16 >> 8;
        unsigned int u4_lo = (q0 | (q0 << 6) | (q0 << 12) | (q0 << 18)) & 0x03030303u;
        unsigned int u4_hi = (q1 | (q1 << 6) | (q1 << 12) | (q1 << 18)) & 0x03030303u;
        const dp4a_q8_1 &xb = x_q8[2 * b + half];
        int2 xv = *(const int2 *)&xb.qs4[2 * pair];
        int dot = palito_dp4a_u8s8(u4_lo, xv.x, 0);
        dot = palito_dp4a_u8s8(u4_hi, xv.y, dot);
        int diff = dot - (pair == 0 ? xb.sum_q : 0);
        acc += (d_w * xb.d) * (float)diff;
    }
    return warp_sum(acc);
}

// Helper: load 8 signed int8 weights (`w_lo`, `w_hi`) + fp16 scale `d_w` from 34-byte Q8_0 block `gb`
// using 4-byte aligned u32 __ldg loads (strictly within [p, p + 34) for every block).
__device__ __forceinline__ void load_q8_0_lane8(
    const u8 *w, u64 gb, int pair, int elem, float &d_w, int &w_lo, int &w_hi) {
    const u8 *p = w + gb * 34;
    if (gb & 1u) {
        d_w = half_value_bits(__ldg((const unsigned short *)p));
        const unsigned int *wp4 = reinterpret_cast<const unsigned int *>(p + 2 + elem);
        w_lo = (int)__ldg(wp4);
        w_hi = (int)__ldg(wp4 + 1);
    } else {
        const unsigned int *u32p = reinterpret_cast<const unsigned int *>(p + elem);
        unsigned int u0 = __ldg(u32p);
        unsigned int u1 = __ldg(u32p + 1);
        unsigned int u2 = (pair < 3)
            ? __ldg(u32p + 2)
            : (unsigned int)__ldg(reinterpret_cast<const unsigned short *>(p + 32));
        d_w = (pair == 0)
            ? half_value_bits(u0 & 0xffffu)
            : half_value_bits(__ldg((const unsigned short *)p));
        w_lo = (int)__byte_perm(u0, u1, 0x5432);
        w_hi = (int)__byte_perm(u1, u2, 0x5432);
    }
}

// Vectorized Q8_0 x Q8_1 row part using hardware dp4a.s32.s32:
// 4 lanes cooperate on each 32-element (34-byte) Q8_0 block -> 8 blocks (256 elements) per warp step!
__device__ __forceinline__ float q8_0_q8_1_row_part(
    const u8 *w, const dp4a_q8_1 *x_q8, u64 offset,
    int width, int lane, int part, int warps) {
    int num_blocks = width >> 5;
    u64 base_gb = offset >> 5;
    int sub = lane >> 2;
    int pair = lane & 3;
    int elem = pair << 3;
    float acc = 0.0f;
    for (int b = part * 8 + sub; b < num_blocks; b += warps * 8) {
        float d_w;
        int w_lo, w_hi;
        load_q8_0_lane8(w, base_gb + (u64)b, pair, elem, d_w, w_lo, w_hi);
        const dp4a_q8_1 &xb = x_q8[b];
        int2 xv = *(const int2 *)&xb.qs4[2 * pair];
        int dot = palito_dp4a_s8(w_lo, xv.x, 0);
        dot = palito_dp4a_s8(w_hi, xv.y, dot);
        acc += (d_w * xb.d) * (float)dot;
    }
    return warp_sum(acc);
}

// Q2_0 row part: 16 lanes per 64-element block (4 values/lane), so one warp
// processes 2 blocks (128 elements) per step with 16-byte aligned float4 loads on x.
__device__ __forceinline__ float q2_0_row_part(const u8 *w, const float *x, u64 offset,
                                               int width, int lane, int part, int warps) {
    int num_blocks = width >> 6;
    const u8 *row_ptr = w + (offset >> 6) * 18;
    int sub = lane >> 4;
    int byte_idx = lane & 15;
    int elem = byte_idx << 2;
    float acc = 0.0f;
    for (int b = part * 2 + sub; b < num_blocks; b += warps * 2) {
        const u8 *p = row_ptr + (u64)b * 18;
        float d = half_value(p);
        unsigned int qs = p[2 + byte_idx];
        float4 xv = *(const float4 *)(x + (b << 6) + elem);
        float q0 = (float)((int)(qs & 3u) - 1);
        float q1 = (float)((int)((qs >> 2) & 3u) - 1);
        float q2 = (float)((int)((qs >> 4) & 3u) - 1);
        float q3 = (float)((int)((qs >> 6) & 3u) - 1);
        acc += d * (q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w);
    }
    return warp_sum(acc);
}

// Q8_0 row part: 8 lanes per 32-element block (4 values/lane), so one warp
// processes 4 blocks (128 elements) per step with float4 loads on x.
__device__ __forceinline__ float q8_0_row_part(const u8 *w, const float *x, u64 offset,
                                               int width, int lane, int part, int warps) {
    int num_blocks = width / 32;
    const u8 *row_ptr = w + (offset / 32) * 34;
    int sub = lane >> 3;
    int elem = (lane & 7) * 4;
    float acc = 0.0f;
    for (int b = part * 4 + sub; b < num_blocks; b += warps * 4) {
        const u8 *p = row_ptr + (u64)b * 34;
        float d = half_value(p);
        unsigned short lo = *(const unsigned short *)(p + 2 + elem);
        unsigned short hi = *(const unsigned short *)(p + 4 + elem);
        float4 xv = *(const float4 *)(x + b * 32 + elem);
        float q0 = (float)(signed char)(lo & 0xff);
        float q1 = (float)(signed char)(lo >> 8);
        float q2 = (float)(signed char)(hi & 0xff);
        float q3 = (float)(signed char)(hi >> 8);
        acc += d * (q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w);
    }
    return warp_sum(acc);
}

// F16 row part: each lane converts 8 consecutive halves from one 16-byte load
// (exact in F32), so a warp step covers 256 values. width % 256 == 0.
__device__ __forceinline__ float f16_wide_row_part(const u8 *w, const float *x, u64 offset,
                                                   int width, int lane, int part, int warps) {
    const uint4 *row = (const uint4 *)(w + offset * 2);
    float acc = 0.0f;
    for (int i = part * 256 + lane * 8; i < width; i += warps * 256) {
        uint4 packed = __ldg(row + i / 8);
        float4 xa = *(const float4 *)(x + i);
        float4 xb = *(const float4 *)(x + i + 4);
        unsigned int words[4] = {packed.x, packed.y, packed.z, packed.w};
        float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            acc += half_value_bits(words[j] & 0xffff) * xs[2 * j];
            acc += half_value_bits(words[j] >> 16) * xs[2 * j + 1];
        }
    }
    return warp_sum(acc);
}

// BF16 row part: each lane converts 8 consecutive BF16 values from one 16-byte load
// (exact in F32 via 16-bit shift), so a warp step covers 256 values. width % 256 == 0.
__device__ __forceinline__ float bf16_wide_row_part(const u8 *w, const float *x, u64 offset,
                                                    int width, int lane, int part, int warps) {
    const uint4 *row = (const uint4 *)(w + offset * 2);
    float acc = 0.0f;
    for (int i = part * 256 + lane * 8; i < width; i += warps * 256) {
        uint4 packed = __ldg(row + i / 8);
        float4 xa = *(const float4 *)(x + i);
        float4 xb = *(const float4 *)(x + i + 4);
        unsigned int words[4] = {packed.x, packed.y, packed.z, packed.w};
        float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            acc += __uint_as_float(words[j] << 16) * xs[2 * j];
            acc += __uint_as_float(words[j] & 0xffff0000u) * xs[2 * j + 1];
        }
    }
    return warp_sum(acc);
}

// F32 row part: float4 vectorized loads (16 bytes/lane = 128 floats/warp step). width % 128 == 0.
__device__ __forceinline__ float f32_wide_row_part(const u8 *w, const float *x, u64 offset,
                                                   int width, int lane, int part, int warps) {
    const float4 *row = (const float4 *)((const float *)w + offset);
    const float4 *xv = (const float4 *)x;
    float acc = 0.0f;
    int n4 = width >> 2;
    for (int i = part * 32 + lane; i < n4; i += warps * 32) {
        float4 wv = __ldg(row + i);
        float4 iv = __ldg(xv + i);
        acc = fmaf(wv.x, iv.x, acc);
        acc = fmaf(wv.y, iv.y, acc);
        acc = fmaf(wv.z, iv.z, acc);
        acc = fmaf(wv.w, iv.w, acc);
    }
    return warp_sum(acc);
}

// block=(256, 1, 1). F32 arithmetic; only the reduction order differs from matvec.
extern "C" __global__ void matvec_packed_rows(const u8 *w, int kind, const float *x, float *y,
                                             int width, int rows, const int *ids,
                                             int moe, int batched) {
    __shared__ float partial[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32, selected = blockIdx.y;
    int warps = matvec_warps_per_row(kind, rows, gridDim.y, width);
    int part = warp % warps, row = blockIdx.x * (8 / warps) + warp / warps;
    float sum = 0.0f;
    if (row < rows) {
        int expert = moe ? ids[selected] : 0;
        u64 offset = ((u64)expert * rows + row) * width;
        const float *input = x + (batched ? (u64)selected * width : 0);
        if (kind == 12 && width % 256 == 0) {
            sum = q4k_wide_row_part(w, input, offset, width, lane, part, warps);
        } else if (kind == 13 && width % 256 == 0) {
            sum = q5k_wide_row_part(w, input, offset, width, lane, part, warps);
        } else if (kind == 14 && width % 256 == 0) {
            sum = q6k_wide_row_part(w, input, offset, width, lane, part, warps);
        } else if (kind == 8 && width % 32 == 0) {
            sum = q8_0_row_part(w, input, offset, width, lane, part, warps);
        } else if (kind == 42 && width % 64 == 0) {
            sum = q2_0_row_part(w, input, offset, width, lane, part, warps);
        } else if (kind == 1 && width % 256 == 0) {
            sum = f16_wide_row_part(w, input, offset, width, lane, part, warps);
        } else if (kind == 30 && width % 8 == 0) {
            sum = bf16_wide_row_part(w, input, offset, width, lane, part, warps);
        } else if (kind == 0 && width % 128 == 0) {
            sum = f32_wide_row_part(w, input, offset, width, lane, part, warps);
        } else {
            switch (kind) {
#define SCALAR_ROW(K) warp_scalar_row<K>(w, input, offset, width, lane, part, warps)
                case 0: sum = SCALAR_ROW(0); break;
                case 1: sum = SCALAR_ROW(1); break;
                case 2: sum = SCALAR_ROW(2); break;
                case 3: sum = SCALAR_ROW(3); break;
                case 6: sum = SCALAR_ROW(6); break;
                case 7: sum = SCALAR_ROW(7); break;
                case 8: sum = SCALAR_ROW(8); break;
                case 10: sum = SCALAR_ROW(10); break;
                case 11: sum = SCALAR_ROW(11); break;
                case 12: sum = SCALAR_ROW(12); break;
                case 13: sum = SCALAR_ROW(13); break;
                case 14: sum = SCALAR_ROW(14); break;
                case 20: sum = SCALAR_ROW(20); break;
                case 23: sum = SCALAR_ROW(23); break;
                case 30: sum = SCALAR_ROW(30); break;
                case 39: sum = SCALAR_ROW(39); break;
                case 42: sum = SCALAR_ROW(42); break;
#undef SCALAR_ROW
                default: sum = __int_as_float(0x7fffffff); break;
            }
        }
    }
    if (warps > 1) {
        if (lane == 0) partial[warp] = sum;
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) sum += partial[warp + i];
    }
    if (lane == 0 && row < rows) y[(u64)selected * rows + row] = sum;
}

// Drop-in RMSNorm (grid=rows, block=32..1024 threads, multiple of 32): warp shuffles
// plus one barrier instead of the shared-memory tree. F32; only the reduction order differs.
extern "C" __global__ void normalize_warp(const float *x, const u8 *w, float *y, int n,
                                          float epsilon) {
    __shared__ float partial[32];
    x += (u64)blockIdx.x * n;
    y += (u64)blockIdx.x * n;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += x[i] * x[i];
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (int)blockDim.x / 32; i++) total += partial[i];
    float inverse = 1.0f / sqrtf(total / (float)n + epsilon);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * inverse * ((const float *)w)[i];
}

// Packs 3 tapped hidden states [t0, t1, t2] of shape [n, width] into [n, 3 * width] in 1 launch.
// Grid: (ceil(width / 256), n, 1), Block: 256 threads.
extern "C" __global__ void eagle3_concat3(const float *t0, const float *t1, const float *t2,
                                          float *out, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    int tok = blockIdx.y;
    u64 src = (u64)tok * width + i;
    u64 dst = (u64)tok * (3 * width) + i;
    out[dst] = t0[src];
    out[dst + width] = t1[src];
    out[dst + 2 * width] = t2[src];
}

// Fuses input_layernorm(emb[tok]) and hidden_norm(g[tok]) directly into
// inp_cat[tok * 2 * width .. (tok + 1) * 2 * width] in 1 launch (grid = (n, 2, 1)).
extern "C" __global__ void eagle3_norm_cat(const float *emb, const float *g,
                                           const u8 *w_emb, const u8 *w_g,
                                           float *inp_cat, int width, float epsilon) {
    __shared__ float partial[32];
    int tok = blockIdx.x;
    int which = blockIdx.y;
    const float *x = (which == 0 ? emb : g) + (u64)tok * width;
    const float *w = (const float *)(which == 0 ? w_emb : w_g);
    float *y = inp_cat + (u64)tok * (2 * width) + (u64)which * width;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int nwarps = (int)blockDim.x >> 5;
    if ((width & 3) == 0) {
        int n4 = width >> 2;
        const float4 *x4 = (const float4 *)x;
        const float4 *w4 = (const float4 *)w;
        float4 *y4 = (float4 *)y;
        float sum = 0.0f;
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 xv = __ldg(x4 + i);
            sum += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        }
        sum = warp_sum(sum);
        if (lane == 0) partial[warp] = sum;
        __syncthreads();
        float total = (lane < nwarps) ? partial[lane] : 0.0f;
        total = warp_sum(total);
        float inverse = rsqrtf(total / (float)width + epsilon);
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 xv = __ldg(x4 + i);
            float4 wv = __ldg(w4 + i);
            y4[i] = make_float4(xv.x * inverse * wv.x, xv.y * inverse * wv.y,
                                xv.z * inverse * wv.z, xv.w * inverse * wv.w);
        }
        return;
    }
    float sum = 0.0f;
    for (int i = tid; i < width; i += blockDim.x) sum += x[i] * x[i];
    sum = warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < nwarps; i++) total += partial[i];
    float inverse = rsqrtf(total / (float)width + epsilon);
    for (int i = tid; i < width; i += blockDim.x) y[i] = x[i] * inverse * w[i];
}

// Fused residual add + unit-variance RMSNorm for PLT1 folded-RMSNorm layers:
//   x[tok, i] += delta[tok, i]
//   norm_out[tok, i] = x[tok, i] * rsqrt(mean(x[tok]^2) + eps)
// Grid: (n, 1, 1), Block: up to 1024 threads. Uses float4 + register caching when aligned.
extern "C" __global__ void residual_unit_norm(float *x, const float *delta, float *norm_out,
                                              int width, float epsilon) {
    __shared__ float partial[32];
    int tok = blockIdx.x;
    float *xt = x + (u64)tok * width;
    const float *dt = delta + (u64)tok * width;
    float *yt = norm_out + (u64)tok * width;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;

    if ((width & 3) == 0 && width <= (int)blockDim.x * 4) {
        int n4 = width >> 2;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sum = 0.0f;
        if (tid < n4) {
            float4 xv = reinterpret_cast<const float4 *>(xt)[tid];
            float4 dv = reinterpret_cast<const float4 *>(dt)[tid];
            v = make_float4(xv.x + dv.x, xv.y + dv.y, xv.z + dv.z, xv.w + dv.w);
            reinterpret_cast<float4 *>(xt)[tid] = v;
            sum = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        sum = warp_sum(sum);
        if (lane == 0) partial[warp] = sum;
        __syncthreads();
        float total = (lane < nwarps) ? partial[lane] : 0.0f;
        total = warp_sum(total);
        float inverse = rsqrtf(total / (float)width + epsilon);
        if (tid < n4) {
            reinterpret_cast<float4 *>(yt)[tid] =
                make_float4(v.x * inverse, v.y * inverse, v.z * inverse, v.w * inverse);
        }
        return;
    }

    float sum = 0.0f;
    for (int i = tid; i < width; i += blockDim.x) {
        float v = xt[i] + dt[i];
        xt[i] = v;
        sum += v * v;
    }
    sum = warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    float total = (lane < nwarps) ? partial[lane] : 0.0f;
    total = warp_sum(total);
    float inverse = rsqrtf(total / (float)width + epsilon);
    for (int i = tid; i < width; i += blockDim.x) {
        yt[i] = xt[i] * inverse;
    }
}

// Fused MoE combine + unit-variance RMSNorm for PLT1 folded-RMSNorm MoE layers.
// Grid: (n, 1, 1), Block: up to 1024 threads; float4 vectorized when aligned.
extern "C" __global__ void combine_unit_norm(float *x, const float *experts,
                                             const float *weights, float *norm_out,
                                             int width, int used, float epsilon) {
    __shared__ float partial[32];
    int tok = blockIdx.x;
    float *xt = x + (u64)tok * width;
    const float *et = experts + (u64)tok * used * width;
    const float *wt = weights + (u64)tok * used;
    float *yt = norm_out + (u64)tok * width;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;

    if ((width & 3) == 0 && width <= (int)blockDim.x * 4) {
        int n4 = width >> 2;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sum = 0.0f;
        if (tid < n4) {
            float4 xv = reinterpret_cast<const float4 *>(xt)[tid];
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            const float4 *e4 = reinterpret_cast<const float4 *>(et);
            for (int s = 0; s < used; s++) {
                float w = __ldg(wt + s);
                float4 ev = __ldg(e4 + (u64)s * n4 + tid);
                c0 = fmaf(w, ev.x, c0);
                c1 = fmaf(w, ev.y, c1);
                c2 = fmaf(w, ev.z, c2);
                c3 = fmaf(w, ev.w, c3);
            }
            v = make_float4(xv.x + c0, xv.y + c1, xv.z + c2, xv.w + c3);
            reinterpret_cast<float4 *>(xt)[tid] = v;
            sum = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        sum = warp_sum(sum);
        if (lane == 0) partial[warp] = sum;
        __syncthreads();
        float total = (lane < nwarps) ? partial[lane] : 0.0f;
        total = warp_sum(total);
        float inverse = rsqrtf(total / (float)width + epsilon);
        if (tid < n4) {
            reinterpret_cast<float4 *>(yt)[tid] =
                make_float4(v.x * inverse, v.y * inverse, v.z * inverse, v.w * inverse);
        }
        return;
    }

    float sum = 0.0f;
    for (int i = tid; i < width; i += blockDim.x) {
        float c = 0.0f;
        for (int s = 0; s < used; s++) c += wt[s] * et[(u64)s * width + i];
        float v = xt[i] + c;
        xt[i] = v;
        sum += v * v;
    }
    sum = warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    float total = (lane < nwarps) ? partial[lane] : 0.0f;
    total = warp_sum(total);
    float inverse = rsqrtf(total / (float)width + epsilon);
    for (int i = tid; i < width; i += blockDim.x) {
        yt[i] = xt[i] * inverse;
    }
}

template<int Kind>
__device__ __forceinline__ float packed_row_part(const u8 *w, const float *x, u64 offset,
                                                 int width, int lane, int part, int warps) {
    if (Kind == 12) return q4k_wide_row_part(w, x, offset, width, lane, part, warps);
    if (Kind == 14) return q6k_wide_row_part(w, x, offset, width, lane, part, warps);
    return warp_sum(packed_lane_span<Kind>(w, x, offset, width, lane, part * 256, warps * 256));
}

// Q, K and V projections of one input in a single launch: rows [0, q) go to yq,
// [q, q + k) to yk and the rest to yv. All three must be block-aligned packed
// Q4_K/Q6_K with the same width. Grid as matvec_packed_rows over q + k + v rows.
extern "C" __global__ void matvec_packed_qkv_rows(
    const u8 *wq, int q_kind, int q_rows, float *yq,
    const u8 *wk, int k_kind, int k_rows, float *yk,
    const u8 *wv, int v_kind, int v_rows, float *yv,
    const float *x, int width) {
    __shared__ float partial[8];
    int total = q_rows + k_rows + v_rows;
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    int warps = matvec_warps_per_row(q_kind, total, 1, width);
    int part = warp % warps, row = blockIdx.x * (8 / warps) + warp / warps;
    const u8 *w = wq;
    int kind = q_kind, local = row;
    float *y = yq;
    if (row >= q_rows + k_rows) {
        w = wv; kind = v_kind; y = yv; local = row - q_rows - k_rows;
    } else if (row >= q_rows) {
        w = wk; kind = k_kind; y = yk; local = row - q_rows;
    }
    float sum = 0.0f;
    if (row < total) {
        u64 offset = (u64)local * width;
        sum = kind == 8  ? q8_0_row_part(w, x, offset, width, lane, part, warps)
            : kind == 42 ? q2_0_row_part(w, x, offset, width, lane, part, warps)
            : kind == 30 ? bf16_wide_row_part(w, x, offset, width, lane, part, warps)
            : kind == 1  ? f16_wide_row_part(w, x, offset, width, lane, part, warps)
            : kind == 12 ? packed_row_part<12>(w, x, offset, width, lane, part, warps)
            : kind == 13 ? q5k_wide_row_part(w, x, offset, width, lane, part, warps)
                         : packed_row_part<14>(w, x, offset, width, lane, part, warps);
    }
    if (warps > 1) {
        if (lane == 0) partial[warp] = sum;
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) sum += partial[warp + i];
    }
    if (lane == 0 && row < total) y[local] = sum;
}

// Fused gate/up projections plus SwiGLU for packed Q8_0/Q4_K/Q5_K/Q6_K/BF16/Q2_0 dense or MoE
// weights with block-aligned rows. Same grid as matvec_packed_rows; reads x once
// per row pair and drops the separate swiglu launch. y = silu(gate . x) * (up . x).
extern "C" __global__ void matvec_packed_gate_up_rows(
    const u8 *gate, int gate_kind, const u8 *up, int up_kind, const float *x, float *y,
    int width, int rows, const int *ids, int moe) {
    __shared__ float partial[2][8];
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32, selected = blockIdx.y;
    int warps = matvec_warps_per_row(gate_kind, rows, gridDim.y, width);
    int part = warp % warps, row = blockIdx.x * (8 / warps) + warp / warps;
    float g = 0.0f, u = 0.0f;
    if (row < rows) {
        int expert = moe ? ids[selected] : 0;
        u64 offset = ((u64)expert * rows + row) * width;
        g = gate_kind == 8  ? q8_0_row_part(gate, x, offset, width, lane, part, warps)
          : gate_kind == 42 ? q2_0_row_part(gate, x, offset, width, lane, part, warps)
          : gate_kind == 30 ? bf16_wide_row_part(gate, x, offset, width, lane, part, warps)
          : gate_kind == 1  ? f16_wide_row_part(gate, x, offset, width, lane, part, warps)
          : gate_kind == 12 ? packed_row_part<12>(gate, x, offset, width, lane, part, warps)
          : gate_kind == 13 ? q5k_wide_row_part(gate, x, offset, width, lane, part, warps)
                            : packed_row_part<14>(gate, x, offset, width, lane, part, warps);
        u = up_kind == 8  ? q8_0_row_part(up, x, offset, width, lane, part, warps)
          : up_kind == 42 ? q2_0_row_part(up, x, offset, width, lane, part, warps)
          : up_kind == 30 ? bf16_wide_row_part(up, x, offset, width, lane, part, warps)
          : up_kind == 1  ? f16_wide_row_part(up, x, offset, width, lane, part, warps)
          : up_kind == 12 ? packed_row_part<12>(up, x, offset, width, lane, part, warps)
          : up_kind == 13 ? q5k_wide_row_part(up, x, offset, width, lane, part, warps)
                          : packed_row_part<14>(up, x, offset, width, lane, part, warps);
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
    if (lane == 0 && row < rows) y[(u64)selected * rows + row] = g / (1.0f + expf(-g)) * u;
}

__device__ __forceinline__ float mixed_q8_1_row_part(
    const u8 *w, int kind, const float *x_f32, const dp4a_q8_1 *x_q8,
    u64 offset, int width, int lane, int part, int warps) {
    if (kind == 42 && width % 64 == 0) {
        return q2_0_q8_1_row_part(w, x_q8, offset, width, lane, part, warps);
    }
    if (kind == 8 && width >= 256 && width % 32 == 0) {
        return q8_0_q8_1_row_part(w, x_q8, offset, width, lane, part, warps);
    }
    if (kind == 8 && width % 32 == 0) {
        return q8_0_row_part(w, x_f32, offset, width, lane, part, warps);
    }
    if (kind == 12 && width % 256 == 0) {
        return q4k_wide_row_part(w, x_f32, offset, width, lane, part, warps);
    }
    if (kind == 13 && width % 256 == 0) {
        return q5k_wide_row_part(w, x_f32, offset, width, lane, part, warps);
    }
    if (kind == 14 && width % 256 == 0) {
        return q6k_wide_row_part(w, x_f32, offset, width, lane, part, warps);
    }
    if (kind == 30 && width % 8 == 0) {
        return bf16_wide_row_part(w, x_f32, offset, width, lane, part, warps);
    }
    if (kind == 1 && width % 256 == 0) {
        return f16_wide_row_part(w, x_f32, offset, width, lane, part, warps);
    }
    if (kind == 0 && width % 128 == 0) {
        return f32_wide_row_part(w, x_f32, offset, width, lane, part, warps);
    }
    switch (kind) {
        case 0: return warp_scalar_row<0>(w, x_f32, offset, width, lane, part, warps);
        case 1: return warp_scalar_row<1>(w, x_f32, offset, width, lane, part, warps);
        case 30: return warp_scalar_row<30>(w, x_f32, offset, width, lane, part, warps);
        default: return __int_as_float(0x7fffffff);
    }
}

// Shared-memory-staged Q8_1 dp4a matvec for Int8Fast decode (`width <= 10,240` stages `x_q8`
// once per CTA so all 8 warps read from broadcast SMEM with zero redundant L1/HBM x traffic!).
extern "C" __global__ void __launch_bounds__(256)
matvec_q8_1_rows(const u8 *w, int kind, const float *x_f32, const dp4a_q8_1 *x_q8,
                 float *y, int width, int rows, const int *ids, int moe, int batched) {
    __shared__ __align__(8) dp4a_q8_1 s_x[320];
    __shared__ float partial[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, selected = blockIdx.y;
    int warps = q8_1_warps_per_row(kind, rows, gridDim.y, width);
    int part = warp % warps, row = blockIdx.x * (8 / warps) + warp / warps;

    const dp4a_q8_1 *in_q8 = x_q8 + (batched ? (u64)selected * (width >> 5) : 0);
    if ((kind == 8 || kind == 42) && width <= 10240 && (width & 31) == 0) {
        int n_u2 = (width >> 5) * 5;
        const uint2 *src2 = reinterpret_cast<const uint2 *>(in_q8);
        uint2 *dst2 = reinterpret_cast<uint2 *>(s_x);
        for (int i = threadIdx.x; i < n_u2; i += 256) {
            dst2[i] = __ldg(src2 + i);
        }
        __syncthreads();
        in_q8 = s_x;
    }

    float sum = 0.0f;
    if (row < rows) {
        int expert = moe ? ids[selected] : 0;
        u64 offset = ((u64)expert * rows + row) * width;
        const float *in_f32 = x_f32 + (batched ? (u64)selected * width : 0);
        sum = mixed_q8_1_row_part(w, kind, in_f32, in_q8, offset, width, lane, part, warps);
    }
    if (warps > 1) {
        if (lane == 0) partial[warp] = sum;
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) sum += partial[warp + i];
    }
    if (lane == 0 && row < rows) y[(u64)selected * rows + row] = sum;
}

extern "C" __global__ void __launch_bounds__(256)
matvec_qkv_q8_1_rows(
    const u8 *wq, int q_kind, int q_rows, float *yq,
    const u8 *wk, int k_kind, int k_rows, float *yk,
    const u8 *wv, int v_kind, int v_rows, float *yv,
    const float *x_f32, const dp4a_q8_1 *x_q8, int width) {
    __shared__ __align__(8) dp4a_q8_1 s_x[320];
    __shared__ float partial[8];
    int total = q_rows + k_rows + v_rows;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int warps = q8_1_warps_per_row(q_kind, total, 1, width);
    int part = warp % warps, row = blockIdx.x * (8 / warps) + warp / warps;

    const dp4a_q8_1 *in_q8 = x_q8;
    bool any_q8 = (q_kind == 8 || q_kind == 42 || k_kind == 8 || k_kind == 42 || v_kind == 8 || v_kind == 42);
    if (any_q8 && width <= 10240 && (width & 31) == 0) {
        int n_u2 = (width >> 5) * 5;
        const uint2 *src2 = reinterpret_cast<const uint2 *>(x_q8);
        uint2 *dst2 = reinterpret_cast<uint2 *>(s_x);
        for (int i = threadIdx.x; i < n_u2; i += 256) {
            dst2[i] = __ldg(src2 + i);
        }
        __syncthreads();
        in_q8 = s_x;
    }

    const u8 *w = wq;
    int kind = q_kind, local = row;
    float *y = yq;
    if (row >= q_rows + k_rows) {
        w = wv; kind = v_kind; y = yv; local = row - q_rows - k_rows;
    } else if (row >= q_rows) {
        w = wk; kind = k_kind; y = yk; local = row - q_rows;
    }
    float sum = 0.0f;
    if (row < total) {
        sum = mixed_q8_1_row_part(w, kind, x_f32, in_q8, (u64)local * width, width, lane, part, warps);
    }
    if (warps > 1) {
        if (lane == 0) partial[warp] = sum;
        __syncthreads();
        if (part != 0) return;
        for (int i = 1; i < warps; i++) sum += partial[warp + i];
    }
    if (lane == 0 && row < total) y[local] = sum;
}

extern "C" __global__ void __launch_bounds__(256)
matvec_gate_up_q8_1_rows(
    const u8 *gate, int gate_kind, const u8 *up, int up_kind,
    const float *x_f32, const dp4a_q8_1 *x_q8, float *y,
    int width, int rows, const int *ids, int moe) {
    __shared__ __align__(8) dp4a_q8_1 s_x[320];
    __shared__ float partial[2][8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, selected = blockIdx.y;
    int warps = q8_1_warps_per_row(gate_kind, rows, gridDim.y, width);
    int part = warp % warps, row = blockIdx.x * (8 / warps) + warp / warps;

    const dp4a_q8_1 *in_q8 = x_q8;
    bool any_q8 = (gate_kind == 8 || gate_kind == 42 || up_kind == 8 || up_kind == 42);
    if (any_q8 && width <= 10240 && (width & 31) == 0) {
        int n_u2 = (width >> 5) * 5;
        const uint2 *src2 = reinterpret_cast<const uint2 *>(x_q8);
        uint2 *dst2 = reinterpret_cast<uint2 *>(s_x);
        for (int i = threadIdx.x; i < n_u2; i += 256) {
            dst2[i] = __ldg(src2 + i);
        }
        __syncthreads();
        in_q8 = s_x;
    }

    float g = 0.0f, u = 0.0f;
    if (row < rows) {
        int expert = moe ? ids[selected] : 0;
        u64 offset = ((u64)expert * rows + row) * width;
        if (gate_kind == 42 && up_kind == 42 && (width & 63) == 0) {
            int num_blocks = width >> 6;
            const u8 *g_row = gate + (offset >> 6) * 18;
            const u8 *u_row = up + (offset >> 6) * 18;
            int sub = lane >> 3, l8 = lane & 7, half = l8 >> 2, pair = l8 & 3;
            float g_acc = 0.0f, u_acc = 0.0f;
            for (int b = part * 4 + sub; b < num_blocks; b += warps * 4) {
                const u8 *gp = g_row + (u64)b * 18;
                const u8 *up_p = u_row + (u64)b * 18;
                float gd_w = half_value_bits(__ldg((const unsigned short *)gp));
                float ud_w = half_value_bits(__ldg((const unsigned short *)up_p));
                unsigned int gq16 = __ldg((const unsigned short *)(gp + 2 + 2 * l8));
                unsigned int uq16 = __ldg((const unsigned short *)(up_p + 2 + 2 * l8));
                unsigned int gq0 = gq16 & 0xffu, gq1 = gq16 >> 8;
                unsigned int uq0 = uq16 & 0xffu, uq1 = uq16 >> 8;
                unsigned int gu_lo = (gq0 | (gq0 << 6) | (gq0 << 12) | (gq0 << 18)) & 0x03030303u;
                unsigned int gu_hi = (gq1 | (gq1 << 6) | (gq1 << 12) | (gq1 << 18)) & 0x03030303u;
                unsigned int uu_lo = (uq0 | (uq0 << 6) | (uq0 << 12) | (uq0 << 18)) & 0x03030303u;
                unsigned int uu_hi = (uq1 | (uq1 << 6) | (uq1 << 12) | (uq1 << 18)) & 0x03030303u;
                const dp4a_q8_1 &xb = in_q8[2 * b + half];
                int2 xv = *(const int2 *)&xb.qs4[2 * pair];
                int s_sub = (pair == 0 ? xb.sum_q : 0);
                float xd = xb.d;
                int g_dot = palito_dp4a_u8s8(gu_hi, xv.y, palito_dp4a_u8s8(gu_lo, xv.x, 0)) - s_sub;
                int u_dot = palito_dp4a_u8s8(uu_hi, xv.y, palito_dp4a_u8s8(uu_lo, xv.x, 0)) - s_sub;
                g_acc += (gd_w * xd) * (float)g_dot;
                u_acc += (ud_w * xd) * (float)u_dot;
            }
            g = warp_sum(g_acc);
            u = warp_sum(u_acc);
        } else if (gate_kind == 8 && up_kind == 8 && width >= 256 && (width & 31) == 0) {
            int num_blocks = width >> 5;
            u64 base_gb = offset >> 5;
            int sub = lane >> 2, pair = lane & 3, elem = pair << 3;
            float g_acc = 0.0f, u_acc = 0.0f;
            for (int b = part * 8 + sub; b < num_blocks; b += warps * 8) {
                float gd_w, ud_w;
                int gw_lo, gw_hi, uw_lo, uw_hi;
                load_q8_0_lane8(gate, base_gb + (u64)b, pair, elem, gd_w, gw_lo, gw_hi);
                load_q8_0_lane8(up, base_gb + (u64)b, pair, elem, ud_w, uw_lo, uw_hi);
                const dp4a_q8_1 &xb = in_q8[b];
                int2 xv = *(const int2 *)&xb.qs4[2 * pair];
                float xd = xb.d;
                int g_dot = palito_dp4a_s8(gw_hi, xv.y, palito_dp4a_s8(gw_lo, xv.x, 0));
                int u_dot = palito_dp4a_s8(uw_hi, xv.y, palito_dp4a_s8(uw_lo, xv.x, 0));
                g_acc += (gd_w * xd) * (float)g_dot;
                u_acc += (ud_w * xd) * (float)u_dot;
            }
            g = warp_sum(g_acc);
            u = warp_sum(u_acc);
        } else {
            g = mixed_q8_1_row_part(gate, gate_kind, x_f32, in_q8, offset, width, lane, part, warps);
            u = mixed_q8_1_row_part(up, up_kind, x_f32, in_q8, offset, width, lane, part, warps);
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
    if (lane == 0 && row < rows) y[(u64)selected * rows + row] = g / (1.0f + expf(-g)) * u;
}

// High-bandwidth 4-rows-per-warp (32 rows/CTA) dp4a LM-head kernel for large vocabularies
// (`rows >= 32,768`, `width <= 10,240`, `width % 64 == 0`, `kind == 8` or `42`):
// Cuts CTA count, SMEM staging traffic, barrier overhead, and SMEM LDS instructions 4x
// while issuing 4 independent weight __ldg streams per warp!
extern "C" __global__ void __launch_bounds__(256)
matvec_q8_1_lmhead(const u8 *w, int kind, const dp4a_q8_1 *x_q8, float *y, int width, int rows) {
    __shared__ __align__(8) dp4a_q8_1 s_x[320];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int row_base = (blockIdx.x * 8 + warp) * 4;

    int n_u2 = (width >> 5) * 5;
    const uint2 *src2 = reinterpret_cast<const uint2 *>(x_q8);
    uint2 *dst2 = reinterpret_cast<uint2 *>(s_x);
    for (int i = threadIdx.x; i < n_u2; i += 256) {
        dst2[i] = __ldg(src2 + i);
    }
    __syncthreads();

    if (row_base >= rows) return;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (kind == 42) {
        int num_blocks = width >> 6;
        u64 row_bytes = (u64)num_blocks * 18;
        int sub = lane >> 3, l8 = lane & 7, half = l8 >> 2, pair = l8 & 3;
        if (row_base + 4 <= rows) {
            const u8 *r0 = w + (u64)row_base * row_bytes;
            for (int b = sub; b < num_blocks; b += 4) {
                const dp4a_q8_1 &xb = s_x[2 * b + half];
                int2 xv = *(const int2 *)&xb.qs4[2 * pair];
                float xd = xb.d;
                int s_sub = (pair == 0 ? xb.sum_q : 0);
                u64 boff = (u64)b * 18;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const u8 *p = r0 + (u64)r * row_bytes + boff;
                    float d_w = half_value_bits(__ldg((const unsigned short *)p));
                    unsigned int qs16 = __ldg((const unsigned short *)(p + 2 + 2 * l8));
                    unsigned int q0 = qs16 & 0xffu, q1 = qs16 >> 8;
                    unsigned int u4_lo = (q0 | (q0 << 6) | (q0 << 12) | (q0 << 18)) & 0x03030303u;
                    unsigned int u4_hi = (q1 | (q1 << 6) | (q1 << 12) | (q1 << 18)) & 0x03030303u;
                    int dot = palito_dp4a_u8s8(u4_hi, xv.y, palito_dp4a_u8s8(u4_lo, xv.x, 0)) - s_sub;
                    acc[r] += (d_w * xd) * (float)dot;
                }
            }
        } else {
            for (int r = 0; r < 4 && row_base + r < rows; ++r) {
                acc[r] = q2_0_q8_1_row_part(w, s_x, (u64)(row_base + r) * width, width, lane, 0, 1);
            }
            if (lane == 0) {
                for (int r = 0; r < 4 && row_base + r < rows; ++r) y[row_base + r] = acc[r];
            }
            return;
        }
    } else {
        int num_blocks = width >> 5;
        int sub = lane >> 2, pair = lane & 3, elem = pair << 3;
        if (row_base + 4 <= rows) {
            for (int b = sub; b < num_blocks; b += 8) {
                const dp4a_q8_1 &xb = s_x[b];
                int2 xv = *(const int2 *)&xb.qs4[2 * pair];
                float xd = xb.d;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    u64 gb = (u64)(row_base + r) * (u64)num_blocks + (u64)b;
                    float d_w;
                    int w_lo, w_hi;
                    load_q8_0_lane8(w, gb, pair, elem, d_w, w_lo, w_hi);
                    int dot = palito_dp4a_s8(w_hi, xv.y, palito_dp4a_s8(w_lo, xv.x, 0));
                    acc[r] += (d_w * xd) * (float)dot;
                }
            }
        } else {
            for (int r = 0; r < 4 && row_base + r < rows; ++r) {
                acc[r] = q8_0_q8_1_row_part(w, s_x, (u64)(row_base + r) * width, width, lane, 0, 1);
            }
            if (lane == 0) {
                for (int r = 0; r < 4 && row_base + r < rows; ++r) y[row_base + r] = acc[r];
            }
            return;
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float sum = warp_sum(acc[r]);
        if (lane == 0) y[row_base + r] = sum;
    }
}

template<int Kind>
__device__ __forceinline__ float packed_matrix_row(const u8 *w, const float *x,
                                                   u64 offset, int width) {
    float partial = packed_matrix_lane<Kind>(w, x, offset, width, threadIdx.x);
#ifdef CUDA_PACKED_REDUCTION_RESEARCH
    return packed_sum_block(partial);
#else
    return sum_block(partial);
#endif
}

// Experimental drop-in launch contract: grid=(rows, selections, 1),
// block=(256, 1, 1), no dynamic shared memory. Not production-dispatched.
extern "C" __global__ void matvec_packed_f32(const u8 *w, int kind, const float *x, float *y,
                                            int width, int rows, const int *ids,
                                            int moe, int batched) {
    int row = blockIdx.x, selected = blockIdx.y;
    if (row >= rows) return;
    int expert = moe ? ids[selected] : 0;
    u64 offset = ((u64)expert * rows + row) * width;
    const float *input = x + (batched ? (u64)selected * width : 0);
    float sum;
    // Non-block-aligned rows may share packed storage blocks. Keep their exact
    // scalar indexing, and never issue a vector load across a storage tail.
    if ((kind == 12 || kind == 14) && width % 256 == 0) {
        sum = kind == 12 ? packed_matrix_row<12>(w, input, offset, width)
                         : packed_matrix_row<14>(w, input, offset, width);
    } else {
        switch (kind) {
            case 0: sum = matrix_row<0>(w, input, offset, width); break;
            case 1: sum = matrix_row<1>(w, input, offset, width); break;
            case 6: sum = matrix_row<6>(w, input, offset, width); break;
            case 8: sum = matrix_row<8>(w, input, offset, width); break;
            case 12: sum = matrix_row<12>(w, input, offset, width); break;
            case 13: sum = matrix_row<13>(w, input, offset, width); break;
            case 14: sum = matrix_row<14>(w, input, offset, width); break;
            default: sum = __int_as_float(0x7fffffff); break;
        }
    }
    if (threadIdx.x == 0) y[(u64)selected * rows + row] = sum;
}

#if defined(CUDA_M8_PROTOTYPES) || defined(CUDA_PACKED_GATE_UP_RESEARCH)
extern "C" __global__ void matvec_packed_gate_up(const u8 *gate, int gate_kind,
    const u8 *up, int up_kind, const float *x, float *y, int rows, const int *ids) {
    __shared__ float gate_partial[256], up_partial[256];
    int tid = threadIdx.x, row = blockIdx.x, selected = blockIdx.y;
    if (row >= rows) return;
    u64 offset = ((u64)ids[selected] * rows + row) * 2048;
    float g = gate_kind == 12 ? packed_matrix_lane<12>(gate, x, offset, 2048, tid)
                              : packed_matrix_lane<14>(gate, x, offset, 2048, tid);
    float u = up_kind == 12 ? packed_matrix_lane<12>(up, x, offset, 2048, tid)
                            : packed_matrix_lane<14>(up, x, offset, 2048, tid);
    gate_partial[tid] = g;
    up_partial[tid] = u;
    __syncthreads();
    if (tid < 32) {
        g = reduce_first_warp_256(gate_partial, tid, g);
        u = reduce_first_warp_256(up_partial, tid, u);
        if (tid == 0) y[(u64)selected * rows + row] = g / (1.0f + expf(-g)) * u;
    }
}
#endif

#if defined(CUDA_M8_PROTOTYPES) || defined(CUDA_DECODE_FUSION_RESEARCH)
extern "C" __global__ void matvec_packed_qkv(
    const u8 *wq, int q_kind, int q_rows, float *yq,
    const u8 *wk, int k_kind, int k_rows, float *yk,
    const u8 *wv, int v_kind, int v_rows, float *yv,
    const float *x, int width) {
    int row = blockIdx.x;
    const u8 *w;
    int kind;
    float *y;
    if (row < q_rows) {
        w = wq;
        kind = q_kind;
        y = yq;
    } else if (row < q_rows + k_rows) {
        row -= q_rows;
        w = wk;
        kind = k_kind;
        y = yk;
    } else if (row < q_rows + k_rows + v_rows) {
        row -= q_rows + k_rows;
        w = wv;
        kind = v_kind;
        y = yv;
    } else {
        return;
    }
    u64 offset = (u64)row * width;
    float sum = kind == 12 ? packed_matrix_row<12>(w, x, offset, width)
                           : packed_matrix_row<14>(w, x, offset, width);
    if (threadIdx.x == 0) y[row] = sum;
}
#endif

#ifdef CUDA_M8_PROTOTYPES
template<int Kind>
__device__ __forceinline__ void packed_k_pair(const u8 *w, const float *x, float *y, int width) {
    __shared__ float partial[128];
    int tid = threadIdx.x, row = blockIdx.x;
    u64 offset = (u64)row * width;
    float pair = packed_matrix_lane<Kind>(w, x, offset, width, tid) +
                 packed_matrix_lane<Kind>(w, x, offset, width, tid + 128);
    partial[tid] = pair;
    __syncthreads();
    if (tid < 32) {
        float sum = (pair + partial[tid + 64]) +
                    (partial[tid + 32] + partial[tid + 96]);
        #pragma unroll
        for (int stride = 16; stride > 0; stride /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, stride);
        if (tid == 0) y[row] = sum;
    }
}

extern "C" __global__ void matvec_packed_k_pair(
    const u8 *w, int kind, const float *x, float *y, int width, int rows,
    const int *ids, int moe, int batched) {
    if (blockIdx.x >= rows || moe || batched || width % 256 != 0) return;
    if (kind == 12) packed_k_pair<12>(w, x, y, width);
    if (kind == 14) packed_k_pair<14>(w, x, y, width);
}

extern "C" __global__ void matvec_packed_down_two_row(
    const u8 *w, int kind, const float *x, float *y, int rows, const int *ids) {
    __shared__ float input[768], partial[2][96];
    int tid = threadIdx.x, selected = blockIdx.y;
    #pragma unroll
    for (int k = tid; k < 768; k += 256) input[k] = x[selected * 768 + k];
    __syncthreads();
    int local_row = tid / 128, task = tid % 128;
    int row = blockIdx.x * 2 + local_row;
    if (row < rows && task < 96) {
        u64 offset = ((u64)ids[selected] * rows + row) * 768;
        partial[local_row][task] = kind == 12
            ? packed_matrix_lane<12>(w, input, offset, 768, task)
            : packed_matrix_lane<14>(w, input, offset, 768, task);
    }
    __syncthreads();
    if (row < rows && task < 32) {
        // Logical warps 3..7 have no input blocks, but keep their zero additions.
        float a = __fadd_rn(partial[local_row][task], 0.0f);
        float b = __fadd_rn(partial[local_row][task + 64], 0.0f);
        float c = __fadd_rn(partial[local_row][task + 32], 0.0f);
        float sum = (a + b) + __fadd_rn(c, 0.0f);
        #pragma unroll
        for (int stride = 16; stride > 0; stride /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, stride);
        if (task == 0) y[(u64)selected * rows + row] = sum;
    }
}
#endif
#if defined(CUDA_M8_PROTOTYPES) || defined(CUDA_PACKED_DOWN_RESEARCH)
template<int Kind>
__device__ __forceinline__ float packed_down_warp_row(const u8 *w, const float *x,
                                                      u64 offset, int lane) {
    float a = __fadd_rn(packed_matrix_lane<Kind>(w, x, offset, 768, lane), 0.0f);
    float b = __fadd_rn(packed_matrix_lane<Kind>(w, x, offset, 768, lane + 64), 0.0f);
    float c = __fadd_rn(packed_matrix_lane<Kind>(w, x, offset, 768, lane + 32), 0.0f);
    return (a + b) + __fadd_rn(c, 0.0f);
}

extern "C" __global__ void matvec_packed_down_warp(
    const u8 *w, int kind, const float *x, float *y, int rows, const int *ids) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    int selected = blockIdx.y;
    u64 offset = ((u64)ids[selected] * rows + row) * 768;
    const float *input = x + selected * 768;
    float sum = kind == 12 ? packed_down_warp_row<12>(w, input, offset, lane)
                           : packed_down_warp_row<14>(w, input, offset, lane);
    #pragma unroll
    for (int stride = 16; stride > 0; stride /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, stride);
    if (lane == 0) y[(u64)selected * rows + row] = sum;
}
#endif
#endif

extern "C" __global__ void normalize(const float *x, const u8 *w, float *y, int n, float epsilon) {
    x += (u64)blockIdx.x * n;
    y += (u64)blockIdx.x * n;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += x[i] * x[i];
    float inverse = 1.0f / sqrtf(sum_block(sum) / (float)n + epsilon);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * inverse * ((const float *)w)[i];
}

template<bool Affine>
__device__ __forceinline__ void layer_norm_impl(const float *x, const float *w,
                                                 const float *bias, float *y, int n, float epsilon) {
    x += (u64)blockIdx.x * n;
    y += (u64)blockIdx.x * n;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += x[i];
    float mean = sum_block(sum) / (float)n;
    __syncthreads();
    sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float centered = x[i] - mean;
        sum += centered * centered;
    }
    float inverse = 1.0f / sqrtf(sum_block(sum) / (float)n + epsilon);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float centered = (x[i] - mean) * inverse;
        y[i] = Affine ? centered * w[i] + bias[i] : centered;
    }
}

extern "C" __global__ void layer_norm_affine(const float *x, const float *w,
                                              const float *bias, float *y, int n, float epsilon) {
    layer_norm_impl<true>(x, w, bias, y, n, epsilon);
}

extern "C" __global__ void layer_norm_plain(const float *x, float *y, int n, float epsilon) {
    layer_norm_impl<false>(x, nullptr, nullptr, y, n, epsilon);
}

#if defined(CUDA_M8_PROTOTYPES) && defined(CUDA_BLOCK_REDUCTION_RESEARCH)
extern "C" __global__ void normalize_retained2048(const float *x, const u8 *w, float *y, float epsilon) {
    __shared__ float partial[256], inverse;
    int lane = threadIdx.x;
    float retained[8], sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        float value = x[lane + k * 256];
        retained[k] = value;
        sum += value * value;
    }
    partial[lane] = sum;
    __syncthreads();
    if (lane < 32) {
        float total = reduce_first_warp_256(partial, lane, sum);
        if (lane == 0) inverse = 1.0f / sqrtf(total / 2048.0f + epsilon);
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int i = lane + k * 256;
        y[i] = retained[k] * inverse * ((const float *)w)[i];
    }
}
#endif

extern "C" __global__ void head_norm(float *x, const u8 *w, int dim, float epsilon) {
    x += (u64)blockIdx.x * dim;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += x[i] * x[i];
    float inverse = 1.0f / sqrtf(sum_block(sum) / (float)dim + epsilon);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) x[i] *= inverse * ((const float *)w)[i];
}

template<bool Partial = false>
__device__ __forceinline__ void rotary_impl(float *x, int n, int dim, int position, float base, int neox,
                                           const float *factors, float magnitude, int rotary_dim = 0) {
    x += (u64)blockIdx.y * n;
    position += blockIdx.y;
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int rotated = Partial ? rotary_dim : dim;
    if (p >= (Partial ? n / dim * (rotated / 2) : n / 2)) return;
    int pair = p % (rotated / 2), head = p / (rotated / 2);
    int a = head * dim + (neox ? pair : 2 * pair);
    int b = neox ? a + rotated / 2 : a + 1;
    float angle = (float)position * powf(base, -(float)(2 * pair) / (float)rotated);
    if (factors) angle /= factors[pair];
    float sine = sinf(angle) * magnitude, cosine = cosf(angle) * magnitude;
    float u = x[a], v = x[b];
    x[a] = u * cosine - v * sine;
    x[b] = u * sine + v * cosine;
}

extern "C" __global__ void rotary(float *x, int n, int dim, int position, float base, int neox) {
    rotary_impl(x, n, dim, position, base, neox, nullptr, 1.0f);
}

extern "C" __global__ void rotary_partial_neox(float *x, int n, int dim, int position,
                                               float base, int rotary_dim) {
    rotary_impl<true>(x, n, dim, position, base, 1, nullptr, 1.0f, rotary_dim);
}

extern "C" __global__ void rotary_factored(float *x, int n, int dim, int position, float base,
                                           int neox, const float *factors, float magnitude) {
    rotary_impl(x, n, dim, position, base, neox, factors, magnitude);
}

extern "C" __global__ void rotary_tree(float *x, int n, int dim, const int *positions,
                                       float base, int neox) {
    int pos = positions[blockIdx.y];
    rotary_impl(x, n, dim, pos - (int)blockIdx.y, base, neox, nullptr, 1.0f);
}

extern "C" __global__ void rotary_factored_tree(float *x, int n, int dim, const int *positions,
                                                float base, int neox, const float *factors,
                                                float magnitude) {
    int pos = positions[blockIdx.y];
    rotary_impl(x, n, dim, pos - (int)blockIdx.y, base, neox, factors, magnitude);
}

extern "C" __global__ void rotary_decode(float *x, int n, int dim, const int *control,
                                         float base, int neox) {
    rotary_impl(x, n, dim, control[1], base, neox, nullptr, 1.0f);
}

extern "C" __global__ void rotary_factored_decode(float *x, int n, int dim, const int *control,
                                                  float base, int neox, const float *factors,
                                                  float magnitude) {
    rotary_impl(x, n, dim, control[1], base, neox, factors, magnitude);
}

// Fused factored RoPE (Q and K) + KV cache store for decode graphs (e.g. Phi-3-128k, Llama 3.2).
// Grid: ceil((q_size/2 + k_size) / 256) blocks, 256 threads.
template<typename KV>
__device__ __forceinline__ void rotary_factored_cache_kv_impl(
    float *q, int q_size, float *k, const float *v, KV *keys, KV *values, int k_size, int dim,
    int position, float base, int neox, const float *factors, float magnitude) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int q_pairs = q_size / 2;
    int k_pairs = k_size / 2;
    if (tid < q_pairs) {
        int pair = tid % (dim / 2), head = tid / (dim / 2);
        int a = head * dim + (neox ? pair : 2 * pair);
        int b = neox ? a + dim / 2 : a + 1;
        float angle = (float)position * powf(base, -(float)(2 * pair) / (float)dim);
        if (factors) angle /= factors[pair];
        float sine = sinf(angle) * magnitude, cosine = cosf(angle) * magnitude;
        float u = q[a], w = q[b];
        q[a] = u * cosine - w * sine;
        q[b] = u * sine + w * cosine;
    } else if (tid < q_pairs + k_pairs) {
        int p = tid - q_pairs;
        int pair = p % (dim / 2), head = p / (dim / 2);
        int a = head * dim + (neox ? pair : 2 * pair);
        int b = neox ? a + dim / 2 : a + 1;
        float angle = (float)position * powf(base, -(float)(2 * pair) / (float)dim);
        if (factors) angle /= factors[pair];
        float sine = sinf(angle) * magnitude, cosine = cosf(angle) * magnitude;
        float u = k[a], w = k[b];
        float ra = u * cosine - w * sine;
        float rb = u * sine + w * cosine;
        k[a] = ra;
        k[b] = rb;
        u64 base_kv = (u64)position * k_size;
        kv_store(keys, base_kv + a, ra);
        kv_store(keys, base_kv + b, rb);
        kv_store(values, base_kv + a, v[a]);
        kv_store(values, base_kv + b, v[b]);
    }
}

extern "C" __global__ void rotary_factored_cache_kv_decode(
    float *q, int q_size, float *k, const float *v, float *keys, float *values, int k_size,
    int dim, const int *control, float base, int neox, const float *factors, float magnitude) {
    rotary_factored_cache_kv_impl(q, q_size, k, v, keys, values, k_size, dim, control[1], base,
                                  neox, factors, magnitude);
}

extern "C" __global__ void rotary_factored_cache_kv_batch(
    float *q, int q_size, float *k, const float *v, float *keys, float *values, int k_size,
    int dim, int position, float base, int neox, const float *factors, float magnitude) {
    int tok = blockIdx.y;
    rotary_factored_cache_kv_impl(q + (u64)tok * q_size, q_size, k + (u64)tok * k_size,
                                  v + (u64)tok * k_size, keys, values, k_size, dim,
                                  position + tok, base, neox, factors, magnitude);
}

extern "C" __global__ void rotary_factored_cache_kv_batch_graph(
    float *q, int q_size, float *k, const float *v, float *keys, float *values, int k_size,
    int dim, const int *control, float base, int neox, const float *factors, float magnitude) {
    int tok = blockIdx.y;
    rotary_factored_cache_kv_impl(q + (u64)tok * q_size, q_size, k + (u64)tok * k_size,
                                  v + (u64)tok * k_size, keys, values, k_size, dim,
                                  control[1] + tok, base, neox, factors, magnitude);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void rotary_factored_cache_kv_decode_f16(
    float *q, int q_size, float *k, const float *v, kv_f16 *keys, kv_f16 *values, int k_size,
    int dim, const int *control, float base, int neox, const float *factors, float magnitude) {
    rotary_factored_cache_kv_impl(q, q_size, k, v, keys, values, k_size, dim, control[1], base,
                                  neox, factors, magnitude);
}

extern "C" __global__ void rotary_factored_cache_kv_batch_f16(
    float *q, int q_size, float *k, const float *v, kv_f16 *keys, kv_f16 *values, int k_size,
    int dim, int position, float base, int neox, const float *factors, float magnitude) {
    int tok = blockIdx.y;
    rotary_factored_cache_kv_impl(q + (u64)tok * q_size, q_size, k + (u64)tok * k_size,
                                  v + (u64)tok * k_size, keys, values, k_size, dim,
                                  position + tok, base, neox, factors, magnitude);
}

extern "C" __global__ void rotary_factored_cache_kv_batch_graph_f16(
    float *q, int q_size, float *k, const float *v, kv_f16 *keys, kv_f16 *values, int k_size,
    int dim, const int *control, float base, int neox, const float *factors, float magnitude) {
    int tok = blockIdx.y;
    rotary_factored_cache_kv_impl(q + (u64)tok * q_size, q_size, k + (u64)tok * k_size,
                                  v + (u64)tok * k_size, keys, values, k_size, dim,
                                  control[1] + tok, base, neox, factors, magnitude);
}
#endif

#ifdef CUDA_KV_Q8
__device__ __forceinline__ void rotary_factored_cache_kv_q8_impl(
    float *q, int q_size, const float *k, const float *v, kv_q8 *keys, kv_q8 *values, int k_size,
    int dim, int position, float base, int neox, const float *factors, float magnitude) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int q_pairs = q_size / 2;
    if (tid < q_pairs) {
        int pair = tid % (dim / 2), head = tid / (dim / 2);
        int a = head * dim + (neox ? pair : 2 * pair);
        int b = neox ? a + dim / 2 : a + 1;
        float angle = (float)position * powf(base, -(float)(2 * pair) / (float)dim);
        if (factors) angle /= factors[pair];
        float sine = sinf(angle) * magnitude, cosine = cosf(angle) * magnitude;
        float u = q[a], w = q[b];
        q[a] = u * cosine - w * sine;
        q[b] = u * sine + w * cosine;
    }
    int q_warps = (q_pairs + 31) >> 5;
    int total_warps = (gridDim.x * blockDim.x) >> 5;
    int global_warp = tid >> 5;
    int lane = threadIdx.x & 31;
    int k_blocks = k_size >> 5;
    u64 base_kv_blk = ((u64)position * (u64)k_size) >> 5;
    int half = dim >> 1;
    int start_b, step_b;
    if (total_warps >= q_warps + k_blocks) {
        // Disjoint Q and K warps: zero warps execute RoPE transcendentals twice!
        start_b = global_warp - q_warps;
        step_b = k_blocks + 1;
        if (start_b < 0) return;
    } else {
        start_b = total_warps - 1 - global_warp;
        step_b = total_warps;
    }
    for (int b_idx = start_b; b_idx < k_blocks; b_idx += step_b) {
        int out_idx = (b_idx << 5) + lane;
        int head = out_idx / dim;
        int in_head = out_idx - head * dim;
        int pair, a, b;
        bool is_second;
        if (neox) {
            is_second = in_head >= half;
            pair = is_second ? (in_head - half) : in_head;
            a = head * dim + pair;
            b = a + half;
        } else {
            is_second = (in_head & 1) != 0;
            pair = in_head >> 1;
            a = head * dim + 2 * pair;
            b = a + 1;
        }
        float angle = (float)position * powf(base, -(float)(2 * pair) / (float)dim);
        if (factors) angle /= factors[pair];
        float sine = sinf(angle) * magnitude, cosine = cosf(angle) * magnitude;
        float u = __ldg(&k[a]), w = __ldg(&k[b]);
        float rk = is_second ? (u * sine + w * cosine) : (u * cosine - w * sine);
        kv_store_q8_warp(keys, base_kv_blk + b_idx, rk, lane);
        kv_store_q8_warp(values, base_kv_blk + b_idx, __ldg(&v[out_idx]), lane);
    }
}

extern "C" __global__ void rotary_factored_cache_kv_decode_q8(
    float *q, int q_size, float *k, const float *v, kv_q8 *keys, kv_q8 *values, int k_size,
    int dim, const int *control, float base, int neox, const float *factors, float magnitude) {
    rotary_factored_cache_kv_q8_impl(q, q_size, k, v, keys, values, k_size, dim, control[1], base,
                                     neox, factors, magnitude);
}

extern "C" __global__ void rotary_factored_cache_kv_batch_q8(
    float *q, int q_size, float *k, const float *v, kv_q8 *keys, kv_q8 *values, int k_size,
    int dim, int position, float base, int neox, const float *factors, float magnitude) {
    int tok = blockIdx.y;
    rotary_factored_cache_kv_q8_impl(q + (u64)tok * q_size, q_size, k + (u64)tok * k_size,
                                     v + (u64)tok * k_size, keys, values, k_size, dim,
                                     position + tok, base, neox, factors, magnitude);
}

extern "C" __global__ void rotary_factored_cache_kv_batch_graph_q8(
    float *q, int q_size, float *k, const float *v, kv_q8 *keys, kv_q8 *values, int k_size,
    int dim, const int *control, float base, int neox, const float *factors, float magnitude) {
    int tok = blockIdx.y;
    rotary_factored_cache_kv_q8_impl(q + (u64)tok * q_size, q_size, k + (u64)tok * k_size,
                                     v + (u64)tok * k_size, keys, values, k_size, dim,
                                     control[1] + tok, base, neox, factors, magnitude);
}
#endif

#ifdef CUDA_KV_Q4
__device__ __forceinline__ void rotary_factored_cache_kv_q4_impl(
    float *q, int q_size, const float *k, const float *v, kv_q4 *keys, kv_q4 *values, int k_size,
    int dim, int position, float base, int neox, const float *factors, float magnitude) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int q_pairs = q_size / 2;
    if (tid < q_pairs) {
        int pair = tid % (dim / 2), head = tid / (dim / 2);
        int a = head * dim + (neox ? pair : 2 * pair);
        int b = neox ? a + dim / 2 : a + 1;
        float angle = (float)position * powf(base, -(float)(2 * pair) / (float)dim);
        if (factors) angle /= factors[pair];
        float sine = sinf(angle) * magnitude, cosine = cosf(angle) * magnitude;
        float u = q[a], w = q[b];
        q[a] = u * cosine - w * sine;
        q[b] = u * sine + w * cosine;
    }
    int q_warps = (q_pairs + 31) >> 5;
    int total_warps = (gridDim.x * blockDim.x) >> 5;
    int global_warp = tid >> 5;
    int lane = threadIdx.x & 31;
    int k_blocks = k_size >> 5;
    u64 base_kv_blk = ((u64)position * (u64)k_size) >> 5;
    int half = dim >> 1;
    int start_b, step_b;
    if (total_warps >= q_warps + k_blocks) {
        start_b = global_warp - q_warps;
        step_b = k_blocks + 1;
        if (start_b < 0) return;
    } else {
        start_b = total_warps - 1 - global_warp;
        step_b = total_warps;
    }
    for (int b_idx = start_b; b_idx < k_blocks; b_idx += step_b) {
        int out_idx = (b_idx << 5) + lane;
        int head = out_idx / dim;
        int in_head = out_idx - head * dim;
        int pair, a, b;
        bool is_second;
        if (neox) {
            is_second = in_head >= half;
            pair = is_second ? (in_head - half) : in_head;
            a = head * dim + pair;
            b = a + half;
        } else {
            is_second = (in_head & 1) != 0;
            pair = in_head >> 1;
            a = head * dim + 2 * pair;
            b = a + 1;
        }
        float angle = (float)position * powf(base, -(float)(2 * pair) / (float)dim);
        if (factors) angle /= factors[pair];
        float sine = sinf(angle) * magnitude, cosine = cosf(angle) * magnitude;
        float u = __ldg(&k[a]), w = __ldg(&k[b]);
        float rk = is_second ? (u * sine + w * cosine) : (u * cosine - w * sine);
        kv_store_q4_warp(keys, base_kv_blk + b_idx, rk, lane);
        kv_store_q4_warp(values, base_kv_blk + b_idx, __ldg(&v[out_idx]), lane);
    }
}

extern "C" __global__ void rotary_factored_cache_kv_decode_q4(
    float *q, int q_size, float *k, const float *v, kv_q4 *keys, kv_q4 *values, int k_size,
    int dim, const int *control, float base, int neox, const float *factors, float magnitude) {
    rotary_factored_cache_kv_q4_impl(q, q_size, k, v, keys, values, k_size, dim, control[1], base,
                                     neox, factors, magnitude);
}

extern "C" __global__ void rotary_factored_cache_kv_batch_q4(
    float *q, int q_size, float *k, const float *v, kv_q4 *keys, kv_q4 *values, int k_size,
    int dim, int position, float base, int neox, const float *factors, float magnitude) {
    int tok = blockIdx.y;
    rotary_factored_cache_kv_q4_impl(q + (u64)tok * q_size, q_size, k + (u64)tok * k_size,
                                     v + (u64)tok * k_size, keys, values, k_size, dim,
                                     position + tok, base, neox, factors, magnitude);
}

extern "C" __global__ void rotary_factored_cache_kv_batch_graph_q4(
    float *q, int q_size, float *k, const float *v, kv_q4 *keys, kv_q4 *values, int k_size,
    int dim, const int *control, float base, int neox, const float *factors, float magnitude) {
    int tok = blockIdx.y;
    rotary_factored_cache_kv_q4_impl(q + (u64)tok * q_size, q_size, k + (u64)tok * k_size,
                                     v + (u64)tok * k_size, keys, values, k_size, dim,
                                     control[1] + tok, base, neox, factors, magnitude);
}
#endif

// Multi-SM float4-vectorized PLT1 QKV split-K reduction + factored RoPE + KV cache store (dim == 128).
// Grid: (heads + kv_heads, 1, 1), Block: 128. Every Q/K/V head reduces its 128 floats via
// 32-lane coalesced float4 loads across 36-40 SMs in parallel with 0-bit difference.
__device__ __forceinline__ float4 splitk_sum_float4(const float4 *base4, u64 stride4, int splits) {
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < splits; s++) {
        float4 v = __ldg(base4 + (u64)s * stride4);
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    return acc;
}

template<typename KV>
__device__ __forceinline__ void rotary_splitk_factored_cache_kv_impl(
    const float *partials, int splits, float *q, int q_size, KV *keys, KV *values, int k_size,
    int dim, int position, float base, int neox, const float *factors, float magnitude) {
    __shared__ float smem_qk[128];
    __shared__ float smem_v[128];
    const int heads = q_size >> 7;
    const int kv_heads = k_size >> 7;
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const u64 stride4 = (u64)(q_size + 2 * k_size) >> 2;
    const float4 *p4 = reinterpret_cast<const float4 *>(partials);

    if (b < heads) {
        if (tid < 32) {
            reinterpret_cast<float4 *>(smem_qk)[tid] =
                splitk_sum_float4(p4 + (u64)b * 32 + tid, stride4, splits);
        }
        __syncthreads();
        if (tid < 64) {
            int a = neox ? tid : 2 * tid;
            int b_idx = neox ? a + 64 : a + 1;
            float angle = (float)position * powf(base, -(float)(2 * tid) / 128.0f);
            if (factors) angle /= factors[tid];
            float sine = sinf(angle) * magnitude, cosine = cosf(angle) * magnitude;
            float u = smem_qk[a], w = smem_qk[b_idx];
            float *qh = q + (u64)b * 128;
            qh[a] = u * cosine - w * sine;
            qh[b_idx] = u * sine + w * cosine;
        }
    } else {
        int kh = b - heads;
        if (kh >= kv_heads) return;
        if (tid < 32) {
            reinterpret_cast<float4 *>(smem_qk)[tid] =
                splitk_sum_float4(p4 + (u64)(heads + kh) * 32 + tid, stride4, splits);
        } else if (tid < 64) {
            int lane = tid - 32;
            reinterpret_cast<float4 *>(smem_v)[lane] =
                splitk_sum_float4(p4 + (u64)(heads + kv_heads + kh) * 32 + lane, stride4, splits);
        }
        __syncthreads();
        if (tid < 64) {
            int a = neox ? tid : 2 * tid;
            int b_idx = neox ? a + 64 : a + 1;
            float angle = (float)position * powf(base, -(float)(2 * tid) / 128.0f);
            if (factors) angle /= factors[tid];
            float sine = sinf(angle) * magnitude, cosine = cosf(angle) * magnitude;
            float u = smem_qk[a], w = smem_qk[b_idx];
            float ra = u * cosine - w * sine;
            float rb = u * sine + w * cosine;
            u64 base_kv = ((u64)position * kv_heads + kh) * 128;
            kv_store(keys, base_kv + a, ra);
            kv_store(keys, base_kv + b_idx, rb);
            kv_store(values, base_kv + a, smem_v[a]);
            kv_store(values, base_kv + b_idx, smem_v[b_idx]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) rotary_splitk_factored_cache_kv_decode(
    const float *partials, int splits, float *q, int q_size, float *keys, float *values,
    int k_size, int dim, const int *control, float base, int neox, const float *factors,
    float magnitude) {
    rotary_splitk_factored_cache_kv_impl(partials, splits, q, q_size, keys, values, k_size, dim,
                                         control[1], base, neox, factors, magnitude);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void __launch_bounds__(128) rotary_splitk_factored_cache_kv_decode_f16(
    const float *partials, int splits, float *q, int q_size, kv_f16 *keys, kv_f16 *values,
    int k_size, int dim, const int *control, float base, int neox, const float *factors,
    float magnitude) {
    rotary_splitk_factored_cache_kv_impl(partials, splits, q, q_size, keys, values, k_size, dim,
                                         control[1], base, neox, factors, magnitude);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void __launch_bounds__(128) rotary_splitk_factored_cache_kv_decode_q8(
    const float *partials, int splits, float *q, int q_size, kv_q8 *keys, kv_q8 *values,
    int k_size, int dim, const int *control, float base, int neox, const float *factors,
    float magnitude) {
    __shared__ float smem_qk[128];
    __shared__ float smem_rk[128];
    __shared__ float smem_v[128];
    const int position = control[1];
    const int heads = q_size >> 7;
    const int kv_heads = k_size >> 7;
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const u64 stride4 = (u64)(q_size + 2 * k_size) >> 2;
    const float4 *p4 = reinterpret_cast<const float4 *>(partials);

    if (b < heads) {
        if (tid < 32) {
            reinterpret_cast<float4 *>(smem_qk)[tid] =
                splitk_sum_float4(p4 + (u64)b * 32 + tid, stride4, splits);
        }
        __syncthreads();
        if (tid < 64) {
            int a = neox ? tid : 2 * tid;
            int b_idx = neox ? a + 64 : a + 1;
            float angle = (float)position * powf(base, -(float)(2 * tid) / 128.0f);
            if (factors) angle /= factors[tid];
            float sine = sinf(angle) * magnitude, cosine = cosf(angle) * magnitude;
            float u = smem_qk[a], w = smem_qk[b_idx];
            float *qh = q + (u64)b * 128;
            qh[a] = u * cosine - w * sine;
            qh[b_idx] = u * sine + w * cosine;
        }
    } else {
        int kh = b - heads;
        if (kh >= kv_heads) return;
        if (tid < 32) {
            reinterpret_cast<float4 *>(smem_qk)[tid] =
                splitk_sum_float4(p4 + (u64)(heads + kh) * 32 + tid, stride4, splits);
        } else if (tid < 64) {
            int lane = tid - 32;
            reinterpret_cast<float4 *>(smem_v)[lane] =
                splitk_sum_float4(p4 + (u64)(heads + kv_heads + kh) * 32 + lane, stride4, splits);
        }
        __syncthreads();
        if (tid < 64) {
            int a = neox ? tid : 2 * tid;
            int b_idx = neox ? a + 64 : a + 1;
            float angle = (float)position * powf(base, -(float)(2 * tid) / 128.0f);
            if (factors) angle /= factors[tid];
            float sine = sinf(angle) * magnitude, cosine = cosf(angle) * magnitude;
            float u = smem_qk[a], w = smem_qk[b_idx];
            smem_rk[a] = u * cosine - w * sine;
            smem_rk[b_idx] = u * sine + w * cosine;
        }
        __syncthreads();
        int lane = tid & 31;
        int warp = tid >> 5;
        u64 kv_base_blk = (((u64)position * kv_heads + kh) * 128) >> 5;
        kv_store_q8_warp(keys, kv_base_blk + warp, smem_rk[tid], lane);
        kv_store_q8_warp(values, kv_base_blk + warp, smem_v[tid], lane);
    }
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void __launch_bounds__(256) rotary_splitk_factored_cache_kv_decode_q4(
    const float *partials, int splits, float *q, int q_size, kv_q4 *keys, kv_q4 *values,
    int k_size, int dim, const int *control, float base, int neox, const float *factors,
    float magnitude) {
    __shared__ float smem_qk[128];
    __shared__ float smem_rk[128];
    __shared__ float smem_v[128];
    __shared__ float smem_sin[64];
    __shared__ float smem_cos[64];
    const int position = control[1];
    const int heads = q_size >> 7;
    const int kv_heads = k_size >> 7;
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const u64 stride4 = (u64)(q_size + 2 * k_size) >> 2;
    const float4 *p4 = reinterpret_cast<const float4 *>(partials);

    if (b < heads) {
        if (tid < 32) {
            reinterpret_cast<float4 *>(smem_qk)[tid] =
                splitk_sum_float4(p4 + (u64)b * 32 + tid, stride4, splits);
        } else if (tid >= 64 && tid < 128) {
            int r = tid - 64;
            float angle = (float)position * powf(base, -(float)(2 * r) / 128.0f);
            if (factors) angle /= factors[r];
            smem_sin[r] = sinf(angle) * magnitude;
            smem_cos[r] = cosf(angle) * magnitude;
        }
        __syncthreads();
        if (tid < 64) {
            int a = neox ? tid : 2 * tid;
            int b_idx = neox ? a + 64 : a + 1;
            float sine = smem_sin[tid], cosine = smem_cos[tid];
            float u = smem_qk[a], w = smem_qk[b_idx];
            float *qh = q + (u64)b * 128;
            qh[a] = u * cosine - w * sine;
            qh[b_idx] = u * sine + w * cosine;
        }
    } else {
        int kh = b - heads;
        if (kh >= kv_heads) return;
        if (tid < 32) {
            reinterpret_cast<float4 *>(smem_qk)[tid] =
                splitk_sum_float4(p4 + (u64)(heads + kh) * 32 + tid, stride4, splits);
        } else if (tid < 64) {
            int lane = tid - 32;
            reinterpret_cast<float4 *>(smem_v)[lane] =
                splitk_sum_float4(p4 + (u64)(heads + kv_heads + kh) * 32 + lane, stride4, splits);
        } else if (tid < 128) {
            // Warps 2..3 precompute RoPE sin/cos while warps 0..1 fetch split-K partials!
            int r = tid - 64;
            float angle = (float)position * powf(base, -(float)(2 * r) / 128.0f);
            if (factors) angle /= factors[r];
            smem_sin[r] = sinf(angle) * magnitude;
            smem_cos[r] = cosf(angle) * magnitude;
        }
        __syncthreads();
        u64 kv_base_blk = (((u64)position * kv_heads + kh) * 128) >> 5;
        int lane = tid & 31;
        if (tid >= 128) {
            // Warps 4..7 quantize & store V concurrently while warps 0..3 apply RoPE & quantize K!
            int vidx = tid - 128;
            kv_store_q4_warp(values, kv_base_blk + (vidx >> 5), smem_v[vidx], lane);
            return;
        }
        if (tid < 64) {
            int a = neox ? tid : 2 * tid;
            int b_idx = neox ? a + 64 : a + 1;
            float sine = smem_sin[tid], cosine = smem_cos[tid];
            float u = smem_qk[a], w = smem_qk[b_idx];
            smem_rk[a] = u * cosine - w * sine;
            smem_rk[b_idx] = u * sine + w * cosine;
        }
        if (blockDim.x > 128) {
            asm volatile("bar.sync 1, 128;\n" ::);
            kv_store_q4_warp(keys, kv_base_blk + (tid >> 5), smem_rk[tid], lane);
        } else {
            __syncthreads();
            kv_store_q4_warp(keys, kv_base_blk + (tid >> 5), smem_rk[tid], lane);
            kv_store_q4_warp(values, kv_base_blk + (tid >> 5), smem_v[tid], lane);
        }
    }
}
#endif

#ifdef CUDA_PACKED_DECODE
// Fused full-vector Q/K RMSNorm + RoPE + KV cache store for OLMoE decode (grid=2, block=1024).
// Block 0 handles Q; block 1 handles K and stores K and V into the KV cache.
template<typename KV>
__device__ __forceinline__ void olmoe_qk_norm_rope_cache_impl(
    float *q, const u8 *qn, int q_size, float *k, const u8 *kn, const float *v, KV *keys,
    KV *values, int k_size, int dim, int position, float base, int neox, float epsilon) {
    __shared__ float partial[32];
    __shared__ float shared_vec[4096];
    bool is_q = blockIdx.x == 0;
    float *vec = is_q ? q : k;
    const float *nw = (const float *)(is_q ? qn : kn);
    int size = is_q ? q_size : k_size;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        float val = vec[i];
        shared_vec[i] = val;
        sum += val * val;
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (int)blockDim.x / 32; i++) total += partial[i];
    float inverse = 1.0f / sqrtf(total / (float)size + epsilon);
    for (int i = threadIdx.x; i < size; i += blockDim.x)
        shared_vec[i] = shared_vec[i] * inverse * nw[i];
    __syncthreads();
    int pairs = size / 2;
    u64 kv_base = (u64)position * k_size;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        int pair = p % (dim / 2), head = p / (dim / 2);
        int a = head * dim + (neox ? pair : 2 * pair);
        int b = neox ? a + dim / 2 : a + 1;
        float angle = (float)position * powf(base, -(float)(2 * pair) / (float)dim);
        float sine = sinf(angle), cosine = cosf(angle);
        float u = shared_vec[a], w = shared_vec[b];
        float ra = u * cosine - w * sine;
        float rb = u * sine + w * cosine;
        vec[a] = ra;
        vec[b] = rb;
        if (!is_q) {
            kv_store(keys, kv_base + a, ra);
            kv_store(keys, kv_base + b, rb);
            kv_store(values, kv_base + a, v[a]);
            kv_store(values, kv_base + b, v[b]);
        }
    }
}

extern "C" __global__ void olmoe_qk_norm_rope_cache_decode(
    float *q, const u8 *qn, int q_size, float *k, const u8 *kn, const float *v, float *keys,
    float *values, int k_size, int dim, const int *control, float base, int neox, float epsilon) {
    olmoe_qk_norm_rope_cache_impl(q, qn, q_size, k, kn, v, keys, values, k_size, dim, control[1],
                                  base, neox, epsilon);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void olmoe_qk_norm_rope_cache_decode_f16(
    float *q, const u8 *qn, int q_size, float *k, const u8 *kn, const float *v, kv_f16 *keys,
    kv_f16 *values, int k_size, int dim, const int *control, float base, int neox, float epsilon) {
    olmoe_qk_norm_rope_cache_impl(q, qn, q_size, k, kn, v, keys, values, k_size, dim, control[1],
                                  base, neox, epsilon);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void olmoe_qk_norm_rope_cache_decode_q8(
    float *q, const u8 *qn, int q_size, float *k, const u8 *kn, const float *v, kv_q8 *keys,
    kv_q8 *values, int k_size, int dim, const int *control, float base, int neox, float epsilon) {
    __shared__ float partial[32];
    __shared__ float shared_vec[4096];
    int position = control[1];
    bool is_q = blockIdx.x == 0;
    float *vec = is_q ? q : k;
    const float *nw = (const float *)(is_q ? qn : kn);
    int size = is_q ? q_size : k_size;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        float val = vec[i];
        shared_vec[i] = val;
        sum += val * val;
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (int)blockDim.x / 32; i++) total += partial[i];
    float inverse = 1.0f / sqrtf(total / (float)size + epsilon);
    for (int i = threadIdx.x; i < size; i += blockDim.x)
        shared_vec[i] = shared_vec[i] * inverse * nw[i];
    __syncthreads();
    int pairs = size / 2;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        int pair = p % (dim / 2), head = p / (dim / 2);
        int a = head * dim + (neox ? pair : 2 * pair);
        int b = neox ? a + dim / 2 : a + 1;
        float angle = (float)position * powf(base, -(float)(2 * pair) / (float)dim);
        float sine = sinf(angle), cosine = cosf(angle);
        float u = shared_vec[a], w = shared_vec[b];
        float ra = u * cosine - w * sine;
        float rb = u * sine + w * cosine;
        vec[a] = ra;
        vec[b] = rb;
        if (!is_q) {
            shared_vec[a] = ra;
            shared_vec[b] = rb;
        }
    }
    if (!is_q) {
        __syncthreads();
        int lane = threadIdx.x & 31;
        u64 kv_base = (u64)position * (u64)k_size;
        for (int base_i = (int)(threadIdx.x & ~31); base_i < k_size; base_i += blockDim.x) {
            int i = base_i + lane;
            u64 blk = (kv_base + (u64)base_i) >> 5;
            kv_store_q8_warp(keys, blk, shared_vec[i], lane);
            kv_store_q8_warp(values, blk, v[i], lane);
        }
    }
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void olmoe_qk_norm_rope_cache_decode_q4(
    float *q, const u8 *qn, int q_size, float *k, const u8 *kn, const float *v, kv_q4 *keys,
    kv_q4 *values, int k_size, int dim, const int *control, float base, int neox, float epsilon) {
    __shared__ float partial[32];
    __shared__ float shared_vec[4096];
    int position = control[1];
    bool is_q = blockIdx.x == 0;
    float *vec = is_q ? q : k;
    const float *nw = (const float *)(is_q ? qn : kn);
    int size = is_q ? q_size : k_size;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        float val = vec[i];
        shared_vec[i] = val;
        sum += val * val;
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (int)blockDim.x / 32; i++) total += partial[i];
    float inverse = 1.0f / sqrtf(total / (float)size + epsilon);
    for (int i = threadIdx.x; i < size; i += blockDim.x)
        shared_vec[i] = shared_vec[i] * inverse * nw[i];
    __syncthreads();
    int pairs = size / 2;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        int pair = p % (dim / 2), head = p / (dim / 2);
        int a = head * dim + (neox ? pair : 2 * pair);
        int b = neox ? a + dim / 2 : a + 1;
        float angle = (float)position * powf(base, -(float)(2 * pair) / (float)dim);
        float sine = sinf(angle), cosine = cosf(angle);
        float u = shared_vec[a], w = shared_vec[b];
        float ra = u * cosine - w * sine;
        float rb = u * sine + w * cosine;
        vec[a] = ra;
        vec[b] = rb;
        if (!is_q) {
            shared_vec[a] = ra;
            shared_vec[b] = rb;
        }
    }
    if (!is_q) {
        __syncthreads();
        int lane = threadIdx.x & 31;
        u64 kv_base = (u64)position * (u64)k_size;
        for (int base_i = (int)(threadIdx.x & ~31); base_i < k_size; base_i += blockDim.x) {
            int i = base_i + lane;
            u64 blk = (kv_base + (u64)base_i) >> 5;
            kv_store_q4_warp(keys, blk, shared_vec[i], lane);
            kv_store_q4_warp(values, blk, v[i], lane);
        }
    }
}
#endif
#endif

template<typename KV>
__device__ __forceinline__ void cache_kv_impl(const float *k, const float *v,
                                              KV *keys, KV *values, int width, int position) {
    k += (u64)blockIdx.y * width;
    v += (u64)blockIdx.y * width;
    position += blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        kv_store(keys, (u64)position * width + i, k[i]);
        kv_store(values, (u64)position * width + i, v[i]);
    }
}

extern "C" __global__ void cache_kv(const float *k, const float *v, float *keys, float *values,
                                   int width, int position) {
    cache_kv_impl(k, v, keys, values, width, position);
}

extern "C" __global__ void cache_kv_decode(const float *k, const float *v,
                                           float *keys, float *values, int width,
                                           const int *control) {
    cache_kv_impl(k, v, keys, values, width, control[1]);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void cache_kv_f16(const float *k, const float *v, kv_f16 *keys,
                                       kv_f16 *values, int width, int position) {
    cache_kv_impl(k, v, keys, values, width, position);
}

// Multi-slot K/V write: grid = (ceil(width / 256), rows); row r goes to its own slot's
// cache (keys[r] / values[r]) at positions[r].
extern "C" __global__ void cache_kv_slots_f16(const float *k, const float *v,
                                             const unsigned long long *keys,
                                             const unsigned long long *values, int width,
                                             const int *positions) {
    const int r = blockIdx.y;
    // cache_kv_impl adds blockIdx.y to the position.
    cache_kv_impl(k, v, (kv_f16 *)keys[r], (kv_f16 *)values[r], width, positions[r] - r);
}

extern "C" __global__ void cache_kv_decode_f16(const float *k, const float *v,
                                              kv_f16 *keys, kv_f16 *values, int width,
                                              const int *control) {
    cache_kv_impl(k, v, keys, values, width, control[1]);
}
#endif

#ifdef CUDA_KV_Q8
__device__ __forceinline__ void cache_kv_q8_impl(const float *k, const float *v,
                                                 kv_q8 *keys, kv_q8 *values,
                                                 int width, int position) {
    k += (u64)blockIdx.y * width;
    v += (u64)blockIdx.y * width;
    position += blockIdx.y;
    int lane = threadIdx.x & 31;
    int base_i = blockIdx.x * blockDim.x + (int)(threadIdx.x & ~31);
    if (base_i < width) {
        int i = base_i + lane;
        u64 blk = ((u64)position * (u64)width + (u64)base_i) >> 5;
        kv_store_q8_warp(keys, blk, k[i], lane);
        kv_store_q8_warp(values, blk, v[i], lane);
    }
}

extern "C" __global__ void cache_kv_q8(const float *k, const float *v, kv_q8 *keys,
                                       kv_q8 *values, int width, int position) {
    cache_kv_q8_impl(k, v, keys, values, width, position);
}

extern "C" __global__ void cache_kv_decode_q8(const float *k, const float *v,
                                              kv_q8 *keys, kv_q8 *values, int width,
                                              const int *control) {
    cache_kv_q8_impl(k, v, keys, values, width, control[1]);
}
#endif

#ifdef CUDA_KV_Q4
__device__ __forceinline__ void cache_kv_q4_impl(const float *k, const float *v,
                                                 kv_q4 *keys, kv_q4 *values,
                                                 int width, int position) {
    k += (u64)blockIdx.y * width;
    v += (u64)blockIdx.y * width;
    position += blockIdx.y;
    int lane = threadIdx.x & 31;
    int base_i = blockIdx.x * blockDim.x + (int)(threadIdx.x & ~31);
    if (base_i < width) {
        int i = base_i + lane;
        u64 blk = ((u64)position * (u64)width + (u64)base_i) >> 5;
        kv_store_q4_warp(keys, blk, k[i], lane);
        kv_store_q4_warp(values, blk, v[i], lane);
    }
}

extern "C" __global__ void cache_kv_q4(const float *k, const float *v, kv_q4 *keys,
                                       kv_q4 *values, int width, int position) {
    cache_kv_q4_impl(k, v, keys, values, width, position);
}

extern "C" __global__ void cache_kv_decode_q4(const float *k, const float *v,
                                              kv_q4 *keys, kv_q4 *values, int width,
                                              const int *control) {
    cache_kv_q4_impl(k, v, keys, values, width, control[1]);
}
#endif

template<bool Gemma, bool Alibi = false, typename KV = float>
__device__ __forceinline__ void attention_scores_impl(const float *q, const KV *keys,
    float *scores, int dim, int heads, int kv_heads, int context, int count, int window, float scale,
    float softcap) {
    int head = blockIdx.x, time = blockIdx.y;
    count += blockIdx.z;
    if (time >= count || (Gemma && window > 0 && time < count - window)) return;
    q += (u64)blockIdx.z * heads * dim;
    scores += (u64)blockIdx.z * heads * context;
    int kv_head = head / (heads / kv_heads);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float qi = Gemma ? q[(u64)head * dim + i] * scale : q[(u64)head * dim + i];
        if constexpr (sizeof(KV) == sizeof(kv_q4)) qi = fwht32_unit(qi);
        sum += qi * kv_load(keys, ((u64)time * kv_heads + kv_head) * dim + i);
    }
    sum = sum_block(sum);
    if (threadIdx.x == 0) {
        float score = Gemma ? sum : sum / sqrtf((float)dim);
        if (Gemma && softcap > 0.0f)
            score = isfinite(score) ? softcap * tanhf(score * (1.0f / softcap))
                                    : __int_as_float(0x7fffffff);
        if (Alibi) {
            int base_heads = 1 << (31 - __clz((unsigned int)heads));
            float slope = head < base_heads
                ? powf(exp2f(-scale / base_heads), head + 1)
                : powf(exp2f(-scale / (2 * base_heads)), 2 * (head - base_heads) + 1);
            score -= slope * (count - 1 - time);
        }
        scores[(u64)head * context + time] = score;
    }
}

extern "C" __global__ void attention_scores(const float *q, const float *keys, float *scores,
                                            int dim, int heads, int kv_heads, int context, int count) {
    attention_scores_impl<false>(q, keys, scores, dim, heads, kv_heads, context, count, 0, 1.0f, 0.0f);
}

extern "C" __global__ void alibi_attention_scores(const float *q, const float *keys, float *scores,
    int dim, int heads, int kv_heads, int context, int count, float max_bias) {
    attention_scores_impl<false, true>(q, keys, scores, dim, heads, kv_heads,
                                       context, count, 0, max_bias, 0.0f);
}

extern "C" __global__ void gemma_attention_scores(const float *q, const float *keys, float *scores,
    int dim, int heads, int kv_heads, int context, int count, int window, float scale, float softcap) {
    attention_scores_impl<true>(q, keys, scores, dim, heads, kv_heads, context, count, window, scale, softcap);
}

template<typename KV = float>
__device__ __forceinline__ void gemma_attention_scores_decode_impl(const float *q, const KV *keys,
    float *scores, int dim, int heads, int kv_heads, int context, const int *control, int window,
    float scale, float softcap) {
    int head = blockIdx.x;
    int count = control[1] + 1;
    int start = (window > 0 && count > window) ? (count - window) : 0;
    int kv_head = head / (heads / kv_heads);
    for (int time = start + blockIdx.y; time < count; time += gridDim.y) {
        float sum = 0.0f;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            float qi = q[(u64)head * dim + i] * scale;
            if constexpr (sizeof(KV) == sizeof(kv_q4)) qi = fwht32_unit(qi);
            sum += qi * kv_load(keys, ((u64)time * kv_heads + kv_head) * dim + i);
        }
        sum = sum_block(sum);
        if (threadIdx.x == 0) {
            float score = sum;
            if (softcap > 0.0f)
                score = isfinite(score) ? softcap * tanhf(score * (1.0f / softcap))
                                        : __int_as_float(0x7fffffff);
            scores[(u64)head * context + time] = score;
        }
        __syncthreads();
    }
}

extern "C" __global__ void gemma_attention_scores_decode(const float *q, const float *keys,
    float *scores, int dim, int heads, int kv_heads, int context, const int *control, int window,
    float scale, float softcap) {
    gemma_attention_scores_decode_impl(q, keys, scores, dim, heads, kv_heads, context, control,
                                       window, scale, softcap);
}

template<bool Gemma, typename KV = float>
__device__ __forceinline__ void attention_values_impl(float *scores, const KV *values,
    float *output, int dim, int heads, int kv_heads, int context, int count, int window) {
    count += blockIdx.y;
    int start = Gemma && window > 0 && count > window ? count - window : 0;
    scores += (u64)blockIdx.y * heads * context;
    output += (u64)blockIdx.y * heads * dim;
    __shared__ float maxima[256];
    int head = blockIdx.x, lane = threadIdx.x;
    float *s = scores + (u64)head * context;
    float maximum = -__int_as_float(0x7f800000);
    for (int t = start + lane; t < count; t += blockDim.x) maximum = fmaxf(maximum, s[t]);
    maxima[lane] = maximum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (lane < stride) maxima[lane] = fmaxf(maxima[lane], maxima[lane + stride]);
        __syncthreads();
    }
    maximum = maxima[0];
    float total = 0.0f;
    for (int t = start + lane; t < count; t += blockDim.x) {
        s[t] = expf(s[t] - maximum);
        total += s[t];
    }
    total = sum_block(total);
    int kv_head = head / (heads / kv_heads);
    for (int i = lane; i < dim; i += blockDim.x) {
        float value = 0.0f;
        for (int t = start; t < count; t++)
            value += s[t] / total * kv_load(values, ((u64)t * kv_heads + kv_head) * dim + i);
        if constexpr (sizeof(KV) == sizeof(kv_q4)) value = fwht32_unit(value);
        output[(u64)head * dim + i] = value;
    }
}

extern "C" __global__ void attention_values(float *scores, const float *values, float *output,
                                            int dim, int heads, int kv_heads, int context, int count) {
    attention_values_impl<false>(scores, values, output, dim, heads, kv_heads, context, count, 0);
}

extern "C" __global__ void gemma_attention_values(float *scores, const float *values, float *output,
    int dim, int heads, int kv_heads, int context, int count, int window) {
    attention_values_impl<true>(scores, values, output, dim, heads, kv_heads, context, count, window);
}

extern "C" __global__ void gemma_attention_values_decode(float *scores, const float *values,
    float *output, int dim, int heads, int kv_heads, int context, const int *control, int window) {
    attention_values_impl<true>(scores, values, output, dim, heads, kv_heads, context,
                                control[1] + 1, window);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void attention_scores_f16(const float *q, const kv_f16 *keys,
    float *scores, int dim, int heads, int kv_heads, int context, int count) {
    attention_scores_impl<false, false>(q, keys, scores, dim, heads, kv_heads, context, count, 0,
                                        1.0f, 0.0f);
}

extern "C" __global__ void alibi_attention_scores_f16(const float *q, const kv_f16 *keys,
    float *scores, int dim, int heads, int kv_heads, int context, int count, float max_bias) {
    attention_scores_impl<false, true>(q, keys, scores, dim, heads, kv_heads, context, count, 0,
                                       max_bias, 0.0f);
}

extern "C" __global__ void attention_values_f16(float *scores, const kv_f16 *values,
    float *output, int dim, int heads, int kv_heads, int context, int count) {
    attention_values_impl<false>(scores, values, output, dim, heads, kv_heads, context, count, 0);
}

extern "C" __global__ void gemma_attention_scores_f16(const float *q, const kv_f16 *keys,
    float *scores, int dim, int heads, int kv_heads, int context, int count, int window,
    float scale, float softcap) {
    attention_scores_impl<true>(q, keys, scores, dim, heads, kv_heads, context, count, window,
                                scale, softcap);
}

extern "C" __global__ void gemma_attention_values_f16(float *scores, const kv_f16 *values,
    float *output, int dim, int heads, int kv_heads, int context, int count, int window) {
    attention_values_impl<true>(scores, values, output, dim, heads, kv_heads, context, count, window);
}

extern "C" __global__ void gemma_attention_scores_decode_f16(const float *q, const kv_f16 *keys,
    float *scores, int dim, int heads, int kv_heads, int context, const int *control, int window,
    float scale, float softcap) {
    gemma_attention_scores_decode_impl(q, keys, scores, dim, heads, kv_heads, context, control,
                                       window, scale, softcap);
}

extern "C" __global__ void gemma_attention_values_decode_f16(float *scores, const kv_f16 *values,
    float *output, int dim, int heads, int kv_heads, int context, const int *control, int window) {
    attention_values_impl<true>(scores, values, output, dim, heads, kv_heads, context,
                                control[1] + 1, window);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void attention_scores_q8(const float *q, const kv_q8 *keys,
    float *scores, int dim, int heads, int kv_heads, int context, int count) {
    attention_scores_impl<false, false>(q, keys, scores, dim, heads, kv_heads, context, count, 0,
                                        1.0f, 0.0f);
}

extern "C" __global__ void alibi_attention_scores_q8(const float *q, const kv_q8 *keys,
    float *scores, int dim, int heads, int kv_heads, int context, int count, float max_bias) {
    attention_scores_impl<false, true>(q, keys, scores, dim, heads, kv_heads, context, count, 0,
                                       max_bias, 0.0f);
}

extern "C" __global__ void attention_values_q8(float *scores, const kv_q8 *values,
    float *output, int dim, int heads, int kv_heads, int context, int count) {
    attention_values_impl<false>(scores, values, output, dim, heads, kv_heads, context, count, 0);
}

extern "C" __global__ void gemma_attention_scores_q8(const float *q, const kv_q8 *keys,
    float *scores, int dim, int heads, int kv_heads, int context, int count, int window,
    float scale, float softcap) {
    attention_scores_impl<true>(q, keys, scores, dim, heads, kv_heads, context, count, window,
                                scale, softcap);
}

extern "C" __global__ void gemma_attention_values_q8(float *scores, const kv_q8 *values,
    float *output, int dim, int heads, int kv_heads, int context, int count, int window) {
    attention_values_impl<true>(scores, values, output, dim, heads, kv_heads, context, count, window);
}

extern "C" __global__ void gemma_attention_scores_decode_q8(const float *q, const kv_q8 *keys,
    float *scores, int dim, int heads, int kv_heads, int context, const int *control, int window,
    float scale, float softcap) {
    gemma_attention_scores_decode_impl(q, keys, scores, dim, heads, kv_heads, context, control,
                                       window, scale, softcap);
}

extern "C" __global__ void gemma_attention_values_decode_q8(float *scores, const kv_q8 *values,
    float *output, int dim, int heads, int kv_heads, int context, const int *control, int window) {
    attention_values_impl<true>(scores, values, output, dim, heads, kv_heads, context,
                                control[1] + 1, window);
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void attention_scores_q4(const float *q, const kv_q4 *keys,
    float *scores, int dim, int heads, int kv_heads, int context, int count) {
    attention_scores_impl<false, false>(q, keys, scores, dim, heads, kv_heads, context, count, 0,
                                        1.0f, 0.0f);
}

extern "C" __global__ void alibi_attention_scores_q4(const float *q, const kv_q4 *keys,
    float *scores, int dim, int heads, int kv_heads, int context, int count, float max_bias) {
    attention_scores_impl<false, true>(q, keys, scores, dim, heads, kv_heads, context, count, 0,
                                       max_bias, 0.0f);
}

extern "C" __global__ void attention_values_q4(float *scores, const kv_q4 *values,
    float *output, int dim, int heads, int kv_heads, int context, int count) {
    attention_values_impl<false>(scores, values, output, dim, heads, kv_heads, context, count, 0);
}

extern "C" __global__ void gemma_attention_scores_q4(const float *q, const kv_q4 *keys,
    float *scores, int dim, int heads, int kv_heads, int context, int count, int window,
    float scale, float softcap) {
    attention_scores_impl<true>(q, keys, scores, dim, heads, kv_heads, context, count, window,
                                scale, softcap);
}

extern "C" __global__ void gemma_attention_values_q4(float *scores, const kv_q4 *values,
    float *output, int dim, int heads, int kv_heads, int context, int count, int window) {
    attention_values_impl<true>(scores, values, output, dim, heads, kv_heads, context, count, window);
}

extern "C" __global__ void gemma_attention_scores_decode_q4(const float *q, const kv_q4 *keys,
    float *scores, int dim, int heads, int kv_heads, int context, const int *control, int window,
    float scale, float softcap) {
    gemma_attention_scores_decode_impl(q, keys, scores, dim, heads, kv_heads, context, control,
                                       window, scale, softcap);
}

extern "C" __global__ void gemma_attention_values_decode_q4(float *scores, const kv_q4 *values,
    float *output, int dim, int heads, int kv_heads, int context, const int *control, int window) {
    attention_values_impl<true>(scores, values, output, dim, heads, kv_heads, context,
                                control[1] + 1, window);
}
#endif

extern "C" __global__ void gemma_embedding_scale(float *x, int count, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] *= scale;
}

__device__ __forceinline__ float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978846f * x * (1.0f + 0.044715f * x * x)));
}

extern "C" __global__ void gemma_geglu(float *gate, const float *up, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) gate[i] = gelu(gate[i]) * up[i];
}

extern "C" __global__ void gelu_row_bias(float *up, const float *bias, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        u64 offset = (u64)blockIdx.y * width + i;
        up[offset] = gelu(up[offset] + bias[i]);
    }
}

extern "C" __global__ void gemma_softcap(float *logits, int count, float cap, int *status) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float x = logits[i];
        if (!isfinite(x)) atomicExch(status, 1);
        else logits[i] = cap * tanhf(x / cap);
    }
}

template<bool FullSoftmax>
__device__ __forceinline__ void router_impl(const float *scores, int count, int used,
                                            int *ids, float *weights, int *status) {
    __shared__ float best_scores[256];
    __shared__ int best_ids[256];
    __shared__ float maximum, total;
    __shared__ int invalid;
    scores += (u64)blockIdx.x * count;
    ids += (u64)blockIdx.x * used;
    weights += (u64)blockIdx.x * used;
    int lane = threadIdx.x;
    if (lane == 0) invalid = 0;
    __syncthreads();
    for (int i = lane; i < used; i += blockDim.x) { ids[i] = 0; weights[i] = 0.0f; }
    for (int i = lane; i < count; i += blockDim.x) {
        if (!isfinite(scores[i])) {
            atomicExch(status, 1);
            atomicExch(&invalid, 1);
        }
    }
    if (lane == 0) total = 0.0f;
    __syncthreads();
    if (invalid) return;
    for (int s = 0; s < used; s++) {
        int best = -1;
        float score = -__int_as_float(0x7f800000);
        for (int i = lane; i < count; i += blockDim.x) {
            bool selected = false;
            for (int j = 0; j < s; j++) if (ids[j] == i) selected = true;
            if (!selected && (best < 0 || scores[i] > score)) { best = i; score = scores[i]; }
        }
        best_ids[lane] = best;
        best_scores[lane] = score;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (lane < stride) {
                int other = best_ids[lane + stride];
                int current = best_ids[lane];
                float other_score = best_scores[lane + stride], current_score = best_scores[lane];
                if (other >= 0 && (current < 0 || other_score > current_score
                    || (other_score == current_score && other < current))) {
                    best_ids[lane] = other;
                    best_scores[lane] = other_score;
                }
            }
            __syncthreads();
        }
        if (lane == 0) {
            ids[s] = best_ids[0];
            if (s == 0) maximum = best_scores[0];
            weights[s] = expf(best_scores[0] - maximum);
            total += weights[s];
        }
        __syncthreads();
    }
    float denominator = total;
    if (FullSoftmax) {
        float local = 0.0f;
        for (int i = lane; i < count; i += blockDim.x) local += expf(scores[i] - maximum);
        denominator = sum_block(local);
    }
    for (int s = lane; s < used; s += blockDim.x) weights[s] /= denominator;
}

extern "C" __global__ void router(const float *scores, int count, int used,
                                  int *ids, float *weights, int *status) {
    router_impl<false>(scores, count, used, ids, weights, status);
}

extern "C" __global__ void router_full_softmax(const float *scores, int count, int used,
                                               int *ids, float *weights, int *status) {
    router_impl<true>(scores, count, used, ids, weights, status);
}

#ifdef CUDA_PACKED_DECODE
// One-warp full-softmax top-k router for 64 experts (OLMoE): 2 experts per lane.
extern "C" __global__ void router_warp64_full_softmax(const float *scores, int used,
                                                      int *ids, float *weights, int *status) {
    int lane = threadIdx.x;
    float v[2] = {scores[lane], scores[lane + 32]};
    if (!isfinite(v[0]) || !isfinite(v[1])) atomicExch(status, 1);
    float maximum = fmaxf(v[0], v[1]);
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
    float e0 = expf(v[0] - maximum), e1 = expf(v[1] - maximum);
    float denom = warp_sum(e0 + e1);
    int idx[2] = {lane, lane + 32};
    for (int s = 0; s < used; s++) {
        float bv = -__int_as_float(0x7f800000);
        int bi = 64;
        if (v[0] > bv || (v[0] == bv && idx[0] < bi)) { bv = v[0]; bi = idx[0]; }
        if (v[1] > bv || (v[1] == bv && idx[1] < bi)) { bv = v[1]; bi = idx[1]; }
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            float ov = __shfl_xor_sync(0xffffffff, bv, offset);
            int oi = __shfl_xor_sync(0xffffffff, bi, offset);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            ids[s] = bi;
            weights[s] = expf(bv - maximum) / denom;
        }
        if (idx[0] == bi) v[0] = -__int_as_float(0x7f800000);
        if (idx[1] == bi) v[1] = -__int_as_float(0x7f800000);
    }
}
#endif
#if defined(CUDA_M8_PROTOTYPES) || defined(CUDA_DECODE_FUSION_RESEARCH)
#define CUDA_ROUTER_WARP128 1
#endif
#if defined(CUDA_ROUTER_WARP128) || defined(CUDA_PACKED_DECODE)
// Same selection, tie-breaking and weight summation order as router(); one warp.
extern "C" __global__ void router_warp128(const float *scores, int used,
                                          int *ids, float *weights, int *status) {
    scores += (u64)blockIdx.x * 128;
    ids += (u64)blockIdx.x * used;
    weights += (u64)blockIdx.x * used;
    int lane = threadIdx.x;
    float val[4];
    bool bad = false;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        float v = scores[lane + k * 32];
        val[k] = v;
        if (!isfinite(v)) bad = true;
    }
    if (__any_sync(0xffffffffu, bad)) {
        for (int i = lane; i < used; i += 32) {
            ids[i] = 0;
            weights[i] = 0.0f;
        }
        if (lane == 0) atomicExch(status, 1);
        return;
    }
    const float neg_inf = -__int_as_float(0x7f800000);
    int my_id = 0;
    float my_score = 0.0f;
    float maximum = 0.0f;
    for (int s = 0; s < used; s++) {
        int best_id = -1;
        float best_score = neg_inf;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int idx = lane + k * 32;
            float sc = val[k];
            if (sc > best_score || (sc == best_score && best_id >= 0 && idx < best_id)
                || (best_id < 0 && sc != neg_inf)) {
                best_id = idx;
                best_score = sc;
            }
        }
        #pragma unroll
        for (int stride = 16; stride > 0; stride /= 2) {
            int other_id = __shfl_down_sync(0xffffffffu, best_id, stride);
            float other_score = __shfl_down_sync(0xffffffffu, best_score, stride);
            if (other_id >= 0 && (best_id < 0 || other_score > best_score
                || (other_score == best_score && other_id < best_id))) {
                best_id = other_id;
                best_score = other_score;
            }
        }
        int win_id = __shfl_sync(0xffffffffu, best_id, 0);
        float win_score = __shfl_sync(0xffffffffu, best_score, 0);
        if ((win_id & 31) == lane) {
            val[win_id >> 5] = neg_inf;
        }
        if (s == 0) maximum = win_score;
        if (lane == s) {
            my_id = win_id;
            my_score = win_score;
        }
    }
    float my_weight = (lane < used) ? expf(my_score - maximum) : 0.0f;
    float total = warp_sum(my_weight);
    if (lane < used) {
        ids[lane] = my_id;
        weights[lane] = my_weight / total;
    }
}
#endif

#if defined(CUDA_M8_PROTOTYPES) || defined(CUDA_DECODE_FUSION_RESEARCH) || defined(CUDA_PACKED_DECODE)
// Equals head_norm (256-lane tree) + rotary + cache_kv for dim-128 heads with
// full, unscaled RoPE; grid=(heads + kv_heads), block=256.
template<typename KV>
__device__ __forceinline__ void qkv_head_norm_rope_cache_impl(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    KV *keys, KV *values, int kv_heads,
    float epsilon, int position, float base, int neox) {
    __shared__ float normed[128];
    int b = blockIdx.x, tid = threadIdx.x;
    bool is_q = b < heads;
    int head = is_q ? b : b - heads;
    if (!is_q && head >= kv_heads) return;
    float *vec = (is_q ? q : k) + (u64)head * 128;
    const float *nw = (const float *)(is_q ? q_norm : k_norm);
    float val = tid < 128 ? vec[tid] : 0.0f;
    float sq = tid < 128 ? val * val : 0.0f;
    float inverse = 1.0f / sqrtf(sum_block(sq) / 128.0f + epsilon);
    if (tid < 128) normed[tid] = val * (inverse * nw[tid]);
    __syncthreads();
    if (tid < 64) {
        int pair = tid;
        int a = neox ? pair : 2 * pair;
        int b_idx = neox ? a + 64 : a + 1;
        float angle = (float)position * powf(base, -(float)(2 * pair) / 128.0f);
        float sine = sinf(angle), cosine = cosf(angle);
        float u = normed[a], w_val = normed[b_idx];
        float ra = u * cosine - w_val * sine;
        float rb = u * sine + w_val * cosine;
        vec[a] = ra;
        vec[b_idx] = rb;
        if (!is_q) {
            u64 kv_base = ((u64)position * kv_heads + head) * 128;
            kv_store(keys, kv_base + a, ra);
            kv_store(keys, kv_base + b_idx, rb);
        }
    }
    if (!is_q && tid >= 128) {
        int i = tid - 128;
        u64 kv_base = ((u64)position * kv_heads + head) * 128;
        kv_store(values, kv_base + i, v[(u64)head * 128 + i]);
    }
}

extern "C" __global__ void qkv_head_norm_rope_cache(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    float *keys, float *values, int kv_heads,
    float epsilon, int position, float base, int neox) {
    qkv_head_norm_rope_cache_impl(
        q, q_norm, heads, k, k_norm, v, keys, values, kv_heads, epsilon, position, base, neox);
}

extern "C" __global__ void qkv_head_norm_rope_cache_decode(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    float *keys, float *values, int kv_heads,
    float epsilon, const int *control, float base, int neox) {
    qkv_head_norm_rope_cache_impl(
        q, q_norm, heads, k, k_norm, v, keys, values, kv_heads, epsilon, control[1], base, neox);
}

extern "C" __global__ void qkv_head_norm_rope_cache_batch(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    float *keys, float *values, int kv_heads,
    float epsilon, int position, float base, int neox) {
    int tok = blockIdx.y;
    qkv_head_norm_rope_cache_impl(
        q + (u64)tok * heads * 128, q_norm, heads,
        k + (u64)tok * kv_heads * 128, k_norm,
        v + (u64)tok * kv_heads * 128,
        keys, values, kv_heads, epsilon, position + tok, base, neox);
}

extern "C" __global__ void qkv_head_norm_rope_cache_batch_graph(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    float *keys, float *values, int kv_heads,
    float epsilon, const int *control, float base, int neox) {
    int tok = blockIdx.y;
    qkv_head_norm_rope_cache_impl(
        q + (u64)tok * heads * 128, q_norm, heads,
        k + (u64)tok * kv_heads * 128, k_norm,
        v + (u64)tok * kv_heads * 128,
        keys, values, kv_heads, epsilon, control[1] + tok, base, neox);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void qkv_head_norm_rope_cache_f16(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    kv_f16 *keys, kv_f16 *values, int kv_heads,
    float epsilon, int position, float base, int neox) {
    qkv_head_norm_rope_cache_impl(
        q, q_norm, heads, k, k_norm, v, keys, values, kv_heads, epsilon, position, base, neox);
}

extern "C" __global__ void qkv_head_norm_rope_cache_decode_f16(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    kv_f16 *keys, kv_f16 *values, int kv_heads,
    float epsilon, const int *control, float base, int neox) {
    qkv_head_norm_rope_cache_impl(
        q, q_norm, heads, k, k_norm, v, keys, values, kv_heads, epsilon, control[1], base, neox);
}

extern "C" __global__ void qkv_head_norm_rope_cache_batch_f16(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    kv_f16 *keys, kv_f16 *values, int kv_heads,
    float epsilon, int position, float base, int neox) {
    int tok = blockIdx.y;
    qkv_head_norm_rope_cache_impl(
        q + (u64)tok * heads * 128, q_norm, heads,
        k + (u64)tok * kv_heads * 128, k_norm,
        v + (u64)tok * kv_heads * 128,
        keys, values, kv_heads, epsilon, position + tok, base, neox);
}

extern "C" __global__ void qkv_head_norm_rope_cache_batch_graph_f16(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    kv_f16 *keys, kv_f16 *values, int kv_heads,
    float epsilon, const int *control, float base, int neox) {
    int tok = blockIdx.y;
    qkv_head_norm_rope_cache_impl(
        q + (u64)tok * heads * 128, q_norm, heads,
        k + (u64)tok * kv_heads * 128, k_norm,
        v + (u64)tok * kv_heads * 128,
        keys, values, kv_heads, epsilon, control[1] + tok, base, neox);
}

// qkv_head_norm_rope_cache_batch_f16 with each row at its own position in its own
// slot's cache (positions[row], keys[row], values[row]).
extern "C" __global__ void qkv_head_norm_rope_cache_slots_f16(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    const unsigned long long *keys, const unsigned long long *values, int kv_heads,
    float epsilon, const int *positions, float base, int neox) {
    int tok = blockIdx.y;
    qkv_head_norm_rope_cache_impl(
        q + (u64)tok * heads * 128, q_norm, heads,
        k + (u64)tok * kv_heads * 128, k_norm,
        v + (u64)tok * kv_heads * 128,
        (kv_f16 *)keys[tok], (kv_f16 *)values[tok], kv_heads, epsilon, positions[tok],
        base, neox);
}
#endif

#ifdef CUDA_KV_Q8
__device__ __forceinline__ void qkv_head_norm_rope_cache_q8_impl(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    kv_q8 *keys, kv_q8 *values, int kv_heads,
    float epsilon, int position, float base, int neox) {
    __shared__ float normed[128];
    __shared__ float rotated_k[128];
    int b = blockIdx.x, tid = threadIdx.x;
    bool is_q = b < heads;
    int head = is_q ? b : b - heads;
    if (!is_q && head >= kv_heads) return;
    float *vec = (is_q ? q : k) + (u64)head * 128;
    const float *nw = (const float *)(is_q ? q_norm : k_norm);
    float val = tid < 128 ? vec[tid] : 0.0f;
    float sq = tid < 128 ? val * val : 0.0f;
    float inverse = 1.0f / sqrtf(sum_block(sq) / 128.0f + epsilon);
    if (tid < 128) normed[tid] = val * (inverse * nw[tid]);
    __syncthreads();
    if (tid < 64) {
        int pair = tid;
        int a = neox ? pair : 2 * pair;
        int b_idx = neox ? a + 64 : a + 1;
        float angle = (float)position * powf(base, -(float)(2 * pair) / 128.0f);
        float sine = sinf(angle), cosine = cosf(angle);
        float u = normed[a], w_val = normed[b_idx];
        float ra = u * cosine - w_val * sine;
        float rb = u * sine + w_val * cosine;
        vec[a] = ra;
        vec[b_idx] = rb;
        if (!is_q) {
            rotated_k[a] = ra;
            rotated_k[b_idx] = rb;
        }
    }
    if (!is_q) {
        __syncthreads();
        int lane = tid & 31;
        u64 kv_base_blk = (((u64)position * kv_heads + head) * 128) >> 5;
        if (tid < 128) {
            int warp = tid >> 5;
            kv_store_q8_warp(keys, kv_base_blk + warp, rotated_k[tid], lane);
        } else {
            int i = tid - 128;
            int vwarp = i >> 5;
            kv_store_q8_warp(values, kv_base_blk + vwarp, v[(u64)head * 128 + i], lane);
        }
    }
}

extern "C" __global__ void qkv_head_norm_rope_cache_q8(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    kv_q8 *keys, kv_q8 *values, int kv_heads,
    float epsilon, int position, float base, int neox) {
    qkv_head_norm_rope_cache_q8_impl(
        q, q_norm, heads, k, k_norm, v, keys, values, kv_heads, epsilon, position, base, neox);
}

extern "C" __global__ void qkv_head_norm_rope_cache_decode_q8(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    kv_q8 *keys, kv_q8 *values, int kv_heads,
    float epsilon, const int *control, float base, int neox) {
    qkv_head_norm_rope_cache_q8_impl(
        q, q_norm, heads, k, k_norm, v, keys, values, kv_heads, epsilon, control[1], base, neox);
}

extern "C" __global__ void qkv_head_norm_rope_cache_batch_q8(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    kv_q8 *keys, kv_q8 *values, int kv_heads,
    float epsilon, int position, float base, int neox) {
    int tok = blockIdx.y;
    qkv_head_norm_rope_cache_q8_impl(
        q + (u64)tok * heads * 128, q_norm, heads,
        k + (u64)tok * kv_heads * 128, k_norm,
        v + (u64)tok * kv_heads * 128,
        keys, values, kv_heads, epsilon, position + tok, base, neox);
}

extern "C" __global__ void qkv_head_norm_rope_cache_batch_graph_q8(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    kv_q8 *keys, kv_q8 *values, int kv_heads,
    float epsilon, const int *control, float base, int neox) {
    int tok = blockIdx.y;
    qkv_head_norm_rope_cache_q8_impl(
        q + (u64)tok * heads * 128, q_norm, heads,
        k + (u64)tok * kv_heads * 128, k_norm,
        v + (u64)tok * kv_heads * 128,
        keys, values, kv_heads, epsilon, control[1] + tok, base, neox);
}
#endif

#ifdef CUDA_KV_Q4
__device__ __forceinline__ void qkv_head_norm_rope_cache_q4_impl(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    kv_q4 *keys, kv_q4 *values, int kv_heads,
    float epsilon, int position, float base, int neox) {
    __shared__ float normed[128];
    __shared__ float rotated_k[128];
    int b = blockIdx.x, tid = threadIdx.x;
    bool is_q = b < heads;
    int head = is_q ? b : b - heads;
    if (!is_q && head >= kv_heads) return;
    float *vec = (is_q ? q : k) + (u64)head * 128;
    const float *nw = (const float *)(is_q ? q_norm : k_norm);
    float val = tid < 128 ? vec[tid] : 0.0f;
    float sq = tid < 128 ? val * val : 0.0f;
    float inverse = 1.0f / sqrtf(sum_block(sq) / 128.0f + epsilon);
    if (tid < 128) normed[tid] = val * (inverse * nw[tid]);
    __syncthreads();
    if (tid < 64) {
        int pair = tid;
        int a = neox ? pair : 2 * pair;
        int b_idx = neox ? a + 64 : a + 1;
        float angle = (float)position * powf(base, -(float)(2 * pair) / 128.0f);
        float sine = sinf(angle), cosine = cosf(angle);
        float u = normed[a], w_val = normed[b_idx];
        float ra = u * cosine - w_val * sine;
        float rb = u * sine + w_val * cosine;
        vec[a] = ra;
        vec[b_idx] = rb;
        if (!is_q) {
            rotated_k[a] = ra;
            rotated_k[b_idx] = rb;
        }
    }
    if (!is_q) {
        __syncthreads();
        int lane = tid & 31;
        u64 kv_base_blk = (((u64)position * kv_heads + head) * 128) >> 5;
        if (tid < 128) {
            int warp = tid >> 5;
            kv_store_q4_warp(keys, kv_base_blk + warp, rotated_k[tid], lane);
        } else {
            int i = tid - 128;
            int vwarp = i >> 5;
            kv_store_q4_warp(values, kv_base_blk + vwarp, v[(u64)head * 128 + i], lane);
        }
    }
}

extern "C" __global__ void qkv_head_norm_rope_cache_q4(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    kv_q4 *keys, kv_q4 *values, int kv_heads,
    float epsilon, int position, float base, int neox) {
    qkv_head_norm_rope_cache_q4_impl(
        q, q_norm, heads, k, k_norm, v, keys, values, kv_heads, epsilon, position, base, neox);
}

extern "C" __global__ void qkv_head_norm_rope_cache_decode_q4(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    kv_q4 *keys, kv_q4 *values, int kv_heads,
    float epsilon, const int *control, float base, int neox) {
    qkv_head_norm_rope_cache_q4_impl(
        q, q_norm, heads, k, k_norm, v, keys, values, kv_heads, epsilon, control[1], base, neox);
}

extern "C" __global__ void qkv_head_norm_rope_cache_batch_q4(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    kv_q4 *keys, kv_q4 *values, int kv_heads,
    float epsilon, int position, float base, int neox) {
    int tok = blockIdx.y;
    qkv_head_norm_rope_cache_q4_impl(
        q + (u64)tok * heads * 128, q_norm, heads,
        k + (u64)tok * kv_heads * 128, k_norm,
        v + (u64)tok * kv_heads * 128,
        keys, values, kv_heads, epsilon, position + tok, base, neox);
}

extern "C" __global__ void qkv_head_norm_rope_cache_batch_graph_q4(
    float *q, const u8 *q_norm, int heads,
    float *k, const u8 *k_norm, const float *v,
    kv_q4 *keys, kv_q4 *values, int kv_heads,
    float epsilon, const int *control, float base, int neox) {
    int tok = blockIdx.y;
    qkv_head_norm_rope_cache_q4_impl(
        q + (u64)tok * heads * 128, q_norm, heads,
        k + (u64)tok * kv_heads * 128, k_norm,
        v + (u64)tok * kv_heads * 128,
        keys, values, kv_heads, epsilon, control[1] + tok, base, neox);
}
#endif

// Multi-SM float4-vectorized PLT1 QKV split-K reduction + per-head Q/K RMSNorm + RoPE + KV store.
// Grid = (heads + kv_heads, 1, 1), Block = 256. Warp 0/1 coalesce 16-byte float4 loads across
// all 36-40 SMs in parallel while preserving exact s = 0..splits FP32 addition & sum_block order.
template<typename KV>
__device__ __forceinline__ void qkv_splitk_head_norm_rope_cache_impl(
    const float *partials, int splits, float *q, const u8 *q_norm, int heads,
    KV *keys, KV *values, const u8 *k_norm, int kv_heads,
    float epsilon, int position, float base, int neox) {
    __shared__ float raw_qk[128];
    __shared__ float normed[128];
    __shared__ float v_head[128];
    int b = blockIdx.x, tid = threadIdx.x;
    bool is_q = b < heads;
    int head = is_q ? b : b - heads;
    if (!is_q && head >= kv_heads) return;
    u64 stride4 = (u64)(heads + 2 * kv_heads) * 32;
    const float4 *p4 = reinterpret_cast<const float4 *>(partials);
    if (tid < 32) {
        int qk_base4 = (is_q ? head : (heads + head)) * 32 + tid;
        reinterpret_cast<float4 *>(raw_qk)[tid] = splitk_sum_float4(p4 + qk_base4, stride4, splits);
    } else if (!is_q && tid < 64) {
        int lane = tid - 32;
        int v_base4 = (heads + kv_heads + head) * 32 + lane;
        reinterpret_cast<float4 *>(v_head)[lane] = splitk_sum_float4(p4 + v_base4, stride4, splits);
    }
    __syncthreads();
    const float *nw = (const float *)(is_q ? q_norm : k_norm);
    float val = tid < 128 ? raw_qk[tid] : 0.0f;
    float sq = tid < 128 ? val * val : 0.0f;
    float inverse = 1.0f / sqrtf(sum_block(sq) / 128.0f + epsilon);
    if (tid < 128) normed[tid] = val * (inverse * nw[tid]);
    __syncthreads();
    if (tid < 64) {
        int pair = tid;
        int a = neox ? pair : 2 * pair;
        int b_idx = neox ? a + 64 : a + 1;
        float angle = (float)position * powf(base, -(float)(2 * pair) / 128.0f);
        float sine = sinf(angle), cosine = cosf(angle);
        float u = normed[a], w_val = normed[b_idx];
        float ra = u * cosine - w_val * sine;
        float rb = u * sine + w_val * cosine;
        if (is_q) {
            float *qvec = q + (u64)head * 128;
            qvec[a] = ra;
            qvec[b_idx] = rb;
        } else {
            u64 kv_base = ((u64)position * kv_heads + head) * 128;
            kv_store(keys, kv_base + a, ra);
            kv_store(keys, kv_base + b_idx, rb);
        }
    }
    if (!is_q && tid >= 128) {
        int i = tid - 128;
        u64 kv_base = ((u64)position * kv_heads + head) * 128;
        kv_store(values, kv_base + i, v_head[i]);
    }
}

extern "C" __global__ void __launch_bounds__(256) qkv_splitk_head_norm_rope_cache_decode(
    const float *partials, int splits, float *q, const u8 *q_norm, int heads,
    float *keys, float *values, const u8 *k_norm, int kv_heads,
    float epsilon, const int *control, float base, int neox) {
    qkv_splitk_head_norm_rope_cache_impl(
        partials, splits, q, q_norm, heads, keys, values, k_norm, kv_heads, epsilon,
        control[1], base, neox);
}

#ifdef CUDA_KV_F16
extern "C" __global__ void __launch_bounds__(256) qkv_splitk_head_norm_rope_cache_decode_f16(
    const float *partials, int splits, float *q, const u8 *q_norm, int heads,
    kv_f16 *keys, kv_f16 *values, const u8 *k_norm, int kv_heads,
    float epsilon, const int *control, float base, int neox) {
    qkv_splitk_head_norm_rope_cache_impl(
        partials, splits, q, q_norm, heads, keys, values, k_norm, kv_heads, epsilon,
        control[1], base, neox);
}
#endif

#ifdef CUDA_KV_Q8
extern "C" __global__ void __launch_bounds__(256) qkv_splitk_head_norm_rope_cache_decode_q8(
    const float *partials, int splits, float *q, const u8 *q_norm, int heads,
    kv_q8 *keys, kv_q8 *values, const u8 *k_norm, int kv_heads,
    float epsilon, const int *control, float base, int neox) {
    __shared__ float raw_qk[128];
    __shared__ float normed[128];
    __shared__ float rotated_k[128];
    __shared__ float v_head[128];
    int position = control[1];
    int b = blockIdx.x, tid = threadIdx.x;
    bool is_q = b < heads;
    int head = is_q ? b : b - heads;
    if (!is_q && head >= kv_heads) return;
    u64 stride4 = (u64)(heads + 2 * kv_heads) * 32;
    const float4 *p4 = reinterpret_cast<const float4 *>(partials);
    if (tid < 32) {
        int qk_base4 = (is_q ? head : (heads + head)) * 32 + tid;
        reinterpret_cast<float4 *>(raw_qk)[tid] = splitk_sum_float4(p4 + qk_base4, stride4, splits);
    } else if (!is_q && tid < 64) {
        int lane = tid - 32;
        int v_base4 = (heads + kv_heads + head) * 32 + lane;
        reinterpret_cast<float4 *>(v_head)[lane] = splitk_sum_float4(p4 + v_base4, stride4, splits);
    }
    __syncthreads();
    const float *nw = (const float *)(is_q ? q_norm : k_norm);
    float val = tid < 128 ? raw_qk[tid] : 0.0f;
    float sq = tid < 128 ? val * val : 0.0f;
    float inverse = 1.0f / sqrtf(sum_block(sq) / 128.0f + epsilon);
    if (tid < 128) normed[tid] = val * (inverse * nw[tid]);
    __syncthreads();
    if (tid < 64) {
        int pair = tid;
        int a = neox ? pair : 2 * pair;
        int b_idx = neox ? a + 64 : a + 1;
        float angle = (float)position * powf(base, -(float)(2 * pair) / 128.0f);
        float sine = sinf(angle), cosine = cosf(angle);
        float u = normed[a], w_val = normed[b_idx];
        float ra = u * cosine - w_val * sine;
        float rb = u * sine + w_val * cosine;
        if (is_q) {
            float *qvec = q + (u64)head * 128;
            qvec[a] = ra;
            qvec[b_idx] = rb;
        } else {
            rotated_k[a] = ra;
            rotated_k[b_idx] = rb;
        }
    }
    if (!is_q) {
        __syncthreads();
        int lane = tid & 31;
        u64 kv_base_blk = (((u64)position * kv_heads + head) * 128) >> 5;
        if (tid < 128) {
            int warp = tid >> 5;
            kv_store_q8_warp(keys, kv_base_blk + warp, rotated_k[tid], lane);
        } else {
            int i = tid - 128;
            int vwarp = i >> 5;
            kv_store_q8_warp(values, kv_base_blk + vwarp, v_head[i], lane);
        }
    }
}
#endif

#ifdef CUDA_KV_Q4
extern "C" __global__ void __launch_bounds__(256) qkv_splitk_head_norm_rope_cache_decode_q4(
    const float *partials, int splits, float *q, const u8 *q_norm, int heads,
    kv_q4 *keys, kv_q4 *values, const u8 *k_norm, int kv_heads,
    float epsilon, const int *control, float base, int neox) {
    __shared__ float raw_qk[128];
    __shared__ float normed[128];
    __shared__ float rotated_k[128];
    __shared__ float v_head[128];
    int position = control[1];
    int b = blockIdx.x, tid = threadIdx.x;
    bool is_q = b < heads;
    int head = is_q ? b : b - heads;
    if (!is_q && head >= kv_heads) return;
    u64 stride4 = (u64)(heads + 2 * kv_heads) * 32;
    const float4 *p4 = reinterpret_cast<const float4 *>(partials);
    if (tid < 32) {
        int qk_base4 = (is_q ? head : (heads + head)) * 32 + tid;
        reinterpret_cast<float4 *>(raw_qk)[tid] = splitk_sum_float4(p4 + qk_base4, stride4, splits);
    } else if (!is_q && tid < 64) {
        int lane = tid - 32;
        int v_base4 = (heads + kv_heads + head) * 32 + lane;
        reinterpret_cast<float4 *>(v_head)[lane] = splitk_sum_float4(p4 + v_base4, stride4, splits);
    }
    __syncthreads();
    const float *nw = (const float *)(is_q ? q_norm : k_norm);
    float val = tid < 128 ? raw_qk[tid] : 0.0f;
    float sq = tid < 128 ? val * val : 0.0f;
    float inverse = 1.0f / sqrtf(sum_block(sq) / 128.0f + epsilon);
    if (tid < 128) normed[tid] = val * (inverse * nw[tid]);
    __syncthreads();
    if (tid < 64) {
        int pair = tid;
        int a = neox ? pair : 2 * pair;
        int b_idx = neox ? a + 64 : a + 1;
        float angle = (float)position * powf(base, -(float)(2 * pair) / 128.0f);
        float sine = sinf(angle), cosine = cosf(angle);
        float u = normed[a], w_val = normed[b_idx];
        float ra = u * cosine - w_val * sine;
        float rb = u * sine + w_val * cosine;
        if (is_q) {
            float *qvec = q + (u64)head * 128;
            qvec[a] = ra;
            qvec[b_idx] = rb;
        } else {
            rotated_k[a] = ra;
            rotated_k[b_idx] = rb;
        }
    }
    if (!is_q) {
        __syncthreads();
        int lane = tid & 31;
        u64 kv_base_blk = (((u64)position * kv_heads + head) * 128) >> 5;
        if (tid < 128) {
            int warp = tid >> 5;
            kv_store_q4_warp(keys, kv_base_blk + warp, rotated_k[tid], lane);
        } else {
            int i = tid - 128;
            int vwarp = i >> 5;
            kv_store_q4_warp(values, kv_base_blk + vwarp, v_head[i], lane);
        }
    }
}
#endif
#endif

#ifdef CUDA_M8_PROTOTYPES
extern "C" __global__ void residual_normalize(float *x, const float *projected,
    const u8 *w, float *y, int n, float epsilon) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float xi = x[i] + projected[i];
        x[i] = xi;
        sum += xi * xi;
    }
    float inverse = 1.0f / sqrtf(sum_block(sum) / (float)n + epsilon);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        y[i] = x[i] * inverse * ((const float *)w)[i];
}
#endif

#if defined(CUDA_PACKED_DECODE)
#define NORM_ITEMS 4
// Single-block RMSNorm tail: v holds this thread's updated values (element
// threadIdx.x + k * blockDim.x) and nw the matching norm weights, both loaded up
// front so global latency overlaps. y = v * inverse * w, as normalize_warp.
__device__ __forceinline__ void block_rmsnorm(const float *v, const float *nw, float *y,
                                              int n, float epsilon) {
    __shared__ float partial[32];
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < NORM_ITEMS; k++)
        if (threadIdx.x + k * blockDim.x < n) sum += v[k] * v[k];
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (int)blockDim.x / 32; i++) total += partial[i];
    float inverse = 1.0f / sqrtf(total / (float)n + epsilon);
    #pragma unroll
    for (int k = 0; k < NORM_ITEMS; k++) {
        int i = threadIdx.x + k * blockDim.x;
        if (i < n) y[i] = v[k] * inverse * nw[k];
    }
}

// x += projected, then y = RMSNorm(x) * w. grid=1, block=1024, n <= 4 * 1024.
extern "C" __global__ void residual_rmsnorm(float *x, const float *projected, const u8 *w,
                                            float *y, int n, float epsilon) {
    float v[NORM_ITEMS], nw[NORM_ITEMS];
    #pragma unroll
    for (int k = 0; k < NORM_ITEMS; k++) {
        int i = threadIdx.x + k * blockDim.x;
        if (i < n) {
            v[k] = x[i] + projected[i];
            nw[k] = ((const float *)w)[i];
            x[i] = v[k];
        }
    }
    block_rmsnorm(v, nw, y, n, epsilon);
}

// MoE combine (x += sum_s weights[s] * experts[s]) fused with the next RMSNorm.
// grid=1, block=1024, n <= 4 * 1024.
extern "C" __global__ void combine_rmsnorm(float *x, const float *experts,
                                           const float *weights, int n, int used,
                                           const u8 *w, float *y, float epsilon) {
    float v[NORM_ITEMS], nw[NORM_ITEMS];
    #pragma unroll
    for (int k = 0; k < NORM_ITEMS; k++) {
        int i = threadIdx.x + k * blockDim.x;
        if (i < n) {
            float combined = 0.0f;
            for (int s = 0; s < used; s++) combined += weights[s] * experts[(u64)s * n + i];
            v[k] = x[i] + combined;
            nw[k] = ((const float *)w)[i];
            x[i] = v[k];
        }
    }
    block_rmsnorm(v, nw, y, n, epsilon);
}

__device__ __forceinline__ void block_rmsnorm_q8_1(
    const float *v, const float *nw, float *y, dp4a_q8_1 *y_q8,
    int n, float epsilon, int *status) {
    __shared__ float partial[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < NORM_ITEMS; k++)
        if (threadIdx.x + k * blockDim.x < n) sum += v[k] * v[k];
    sum = warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (int)blockDim.x / 32; i++) total += partial[i];
    float inverse = 1.0f / sqrtf(total / (float)n + epsilon);
    #pragma unroll
    for (int k = 0; k < NORM_ITEMS; k++) {
        int base = warp * 32 + k * blockDim.x;
        if (base < n) {
            int i = base + lane;
            float val = (i < n) ? (v[k] * inverse * nw[k]) : 0.0f;
            if (i < n) y[i] = val;
            store_dp4a_q8_1_warp(y_q8, (u64)(base >> 5), val, lane, status);
        }
    }
}

extern "C" __global__ void normalize_warp_q8_1(
    const float *x, const u8 *w, float *y, dp4a_q8_1 *y_q8,
    int n, float epsilon, int *status) {
    __shared__ float partial[32];
    u64 row_off = (u64)blockIdx.x * n;
    x += row_off;
    y += row_off;
    y_q8 += (u64)blockIdx.x * ((n + 31) >> 5);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += x[i] * x[i];
    sum = warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (int)blockDim.x / 32; i++) total += partial[i];
    float inverse = 1.0f / sqrtf(total / (float)n + epsilon);
    const float *wf = (const float *)w;
    for (int base = warp * 32; base < n; base += blockDim.x) {
        int i = base + lane;
        float val = (i < n) ? (x[i] * inverse * wf[i]) : 0.0f;
        if (i < n) y[i] = val;
        store_dp4a_q8_1_warp(y_q8, (u64)(base >> 5), val, lane, status);
    }
}

extern "C" __global__ void residual_rmsnorm_q8_1(
    float *x, const float *projected, const u8 *w,
    float *y, dp4a_q8_1 *y_q8, int n, float epsilon, int *status) {
    float v[NORM_ITEMS], nw[NORM_ITEMS];
    #pragma unroll
    for (int k = 0; k < NORM_ITEMS; k++) {
        int i = threadIdx.x + k * blockDim.x;
        if (i < n) {
            v[k] = x[i] + projected[i];
            nw[k] = ((const float *)w)[i];
            x[i] = v[k];
        }
    }
    block_rmsnorm_q8_1(v, nw, y, y_q8, n, epsilon, status);
}

extern "C" __global__ void combine_rmsnorm_q8_1(
    float *x, const float *experts, const float *weights, int n, int used,
    const u8 *w, float *y, dp4a_q8_1 *y_q8, float epsilon, int *status) {
    float v[NORM_ITEMS], nw[NORM_ITEMS];
    #pragma unroll
    for (int k = 0; k < NORM_ITEMS; k++) {
        int i = threadIdx.x + k * blockDim.x;
        if (i < n) {
            float combined = 0.0f;
            for (int s = 0; s < used; s++) combined += weights[s] * experts[(u64)s * n + i];
            v[k] = x[i] + combined;
            nw[k] = ((const float *)w)[i];
            x[i] = v[k];
        }
    }
    block_rmsnorm_q8_1(v, nw, y, y_q8, n, epsilon, status);
}
#endif

extern "C" __global__ void swiglu(float *gate, const float *up, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) gate[i] = gate[i] / (1.0f + expf(-gate[i])) * up[i];
}

extern "C" __global__ void residual(float *x, const float *projected, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) x[i] += projected[i];
}

extern "C" __global__ void add_row_bias(float *x, const float *bias, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) x[(u64)blockIdx.y * width + i] += bias[i];
}

extern "C" __global__ void add_position_embedding(float *x, const u8 *table, int kind,
                                                   int width, int position) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        u64 row = blockIdx.y;
        x[row * width + i] += weight(table, kind, ((u64)position + row) * width + i);
    }
}

extern "C" __global__ void combine(float *x, const float *experts, const float *weights, int width, int used) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        float sum = 0.0f;
        for (int s = 0; s < used; s++) sum += weights[s] * experts[(u64)s * width + i];
        x[i] += sum;
    }
}

extern "C" __global__ void combine_batch(float *x, const float *experts,
                                        const float *weights, int width, int used) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int token = blockIdx.y;
    if (i < width) {
        float sum = 0.0f;
        for (int s = 0; s < used; s++)
            sum += weights[(u64)token * used + s]
                 * experts[((u64)token * used + s) * width + i];
        x[(u64)token * width + i] += sum;
    }
}
