//! `BlockQ8K` (256-element) and `BlockQ8_32` (32-element) quantized-activation integer
//! GEMV & `8-row × 8-token` GEMM microkernels for `x86_64` `AVX-VNNI` (`vpdpbusd`) and `AVX2`.

use super::SendMutPtr;
use crate::gguf::layout;
use rayon::prelude::*;
use std::{arch::x86_64::*, mem::MaybeUninit};

/// 256-element quantized activation super-block matching GGUF K-quant super-blocks (`Q2_K..Q6_K`).
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub(crate) struct BlockQ8K {
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
    pub d: f32,
}

impl BlockQ8K {
    pub(crate) const fn zeroed() -> Self {
        Self {
            qs: [0; 256],
            bsums: [0; 16],
            d: 0.0,
        }
    }
}

/// 32-element quantized activation block matching 32-weight GGUF blocks (`Q4_0/1, Q5_0/1, Q8_0, IQ4_NL`).
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub(crate) struct BlockQ8_32 {
    pub qs: [i8; 32],
    pub d: f32,
    pub sum_i: i32,
    pub sum_f32: f32,
}

impl BlockQ8_32 {
    pub(crate) const fn zeroed() -> Self {
        Self {
            qs: [0; 32],
            d: 0.0,
            sum_i: 0,
            sum_f32: 0.0,
        }
    }
}

pub(crate) enum Q8KScratch {
    None,
    Stack {
        buf: Box_Or_StackQ8K,
        len: usize,
    },
    Heap(Vec<BlockQ8K>),
}

#[repr(C, align(32))]
pub(crate) struct Box_Or_StackQ8K(MaybeUninit<[BlockQ8K; 256]>);

impl Q8KScratch {
    #[inline(always)]
    pub(crate) fn as_slice(&self) -> &[BlockQ8K] {
        match self {
            Self::None => &[],
            Self::Stack { buf, len } => {
                // SAFETY: `build_q8k` initializes `0..*len` before constructing `Self::Stack`.
                unsafe { std::slice::from_raw_parts(buf.0.as_ptr().cast::<BlockQ8K>(), *len) }
            }
            Self::Heap(v) => v.as_slice(),
        }
    }
}

pub(crate) enum Q8_32Scratch {
    None,
    Stack {
        buf: StackQ8_32,
        len: usize,
    },
    Heap(Vec<BlockQ8_32>),
}

#[repr(C, align(32))]
pub(crate) struct StackQ8_32(MaybeUninit<[BlockQ8_32; 256]>);

impl Q8_32Scratch {
    #[inline(always)]
    pub(crate) fn as_slice(&self) -> &[BlockQ8_32] {
        match self {
            Self::None => &[],
            Self::Stack { buf, len } => {
                // SAFETY: `build_q8_32` initializes `0..*len` before constructing `Self::Stack`.
                unsafe { std::slice::from_raw_parts(buf.0.as_ptr().cast::<BlockQ8_32>(), *len) }
            }
            Self::Heap(v) => v.as_slice(),
        }
    }
}

#[inline(always)]
pub(crate) fn is_q8k_kind(kind: u32) -> bool {
    matches!(kind, 10 | 11 | 12 | 13 | 14)
}

#[inline(always)]
pub(crate) fn is_q8_32_kind(kind: u32) -> bool {
    matches!(kind, 2 | 3 | 6 | 7 | 8 | 20)
}

pub(crate) fn quantize_q8k_into(input: &[f32], count: usize, width: usize, dst: &mut [BlockQ8K]) {
    if count == 0 || width < 256 || !width.is_multiple_of(256) {
        return;
    }
    let blocks_per_tok = width / 256;
    let total = count * blocks_per_tok;
    debug_assert!(dst.len() >= total);
    let dst = &mut dst[..total];
    // SAFETY: Caller only invokes INT8 x86 paths when `avx2_available()` is true.
    unsafe {
        if count >= 8 && count * width >= 16384 && rayon::current_num_threads() > 1 {
            dst.par_chunks_exact_mut(blocks_per_tok)
                .zip(input[..count * width].par_chunks_exact(width))
                .for_each(|(out_tok, in_tok)| quantize_q8k_slice_avx2(in_tok, out_tok));
        } else {
            quantize_q8k_slice_avx2(&input[..count * width], dst);
        }
    }
}

pub(crate) fn quantize_q8_32_into(
    input: &[f32],
    count: usize,
    width: usize,
    dst: &mut [BlockQ8_32],
) {
    if count == 0 || width < 32 || !width.is_multiple_of(32) {
        return;
    }
    let blocks_per_tok = width / 32;
    let total = count * blocks_per_tok;
    debug_assert!(dst.len() >= total);
    let dst = &mut dst[..total];
    // SAFETY: Caller only invokes INT8 x86 paths when `avx2_available()` is true.
    unsafe {
        if count >= 8 && count * width >= 16384 && rayon::current_num_threads() > 1 {
            dst.par_chunks_exact_mut(blocks_per_tok)
                .zip(input[..count * width].par_chunks_exact(width))
                .for_each(|(out_tok, in_tok)| quantize_q8_32_slice_avx2(in_tok, out_tok));
        } else {
            quantize_q8_32_slice_avx2(&input[..count * width], dst);
        }
    }
}

pub(crate) fn build_q8k(input: &[f32], count: usize, width: usize) -> Q8KScratch {
    if count == 0 || width < 256 || !width.is_multiple_of(256) {
        return Q8KScratch::None;
    }
    let blocks_per_tok = width / 256;
    let total = count * blocks_per_tok;
    if total <= 256 {
        let mut raw = Box_Or_StackQ8K(MaybeUninit::uninit());
        // SAFETY: `total <= 256` fits inside `[BlockQ8K; 256]`, and `avx2_available()` was checked.
        unsafe {
            let dst = std::slice::from_raw_parts_mut(raw.0.as_mut_ptr().cast::<BlockQ8K>(), total);
            quantize_q8k_slice_avx2(&input[..count * width], dst);
        }
        return Q8KScratch::Stack {
            buf: raw,
            len: total,
        };
    }
    let mut vec: Vec<BlockQ8K> = Vec::with_capacity(total);
    // SAFETY: Every `BlockQ8K` element in `0..total` is written completely by `quantize_q8k_into`.
    unsafe {
        let dst = std::slice::from_raw_parts_mut(vec.as_mut_ptr(), total);
        quantize_q8k_into(input, count, width, dst);
        vec.set_len(total);
    }
    Q8KScratch::Heap(vec)
}

pub(crate) fn build_q8_32(input: &[f32], count: usize, width: usize) -> Q8_32Scratch {
    if count == 0 || width < 32 || !width.is_multiple_of(32) {
        return Q8_32Scratch::None;
    }
    let blocks_per_tok = width / 32;
    let total = count * blocks_per_tok;
    if total <= 256 {
        let mut raw = StackQ8_32(MaybeUninit::uninit());
        // SAFETY: `total <= 256` fits inside `[BlockQ8_32; 256]`, and `avx2_available()` was checked.
        unsafe {
            let dst =
                std::slice::from_raw_parts_mut(raw.0.as_mut_ptr().cast::<BlockQ8_32>(), total);
            quantize_q8_32_slice_avx2(input, dst);
        }
        return Q8_32Scratch::Stack {
            buf: raw,
            len: total,
        };
    }
    let mut vec: Vec<BlockQ8_32> = Vec::with_capacity(total);
    // SAFETY: Every `BlockQ8_32` element in `0..total` is written completely by `quantize_q8_32_slice_avx2`.
    unsafe {
        let dst = std::slice::from_raw_parts_mut(vec.as_mut_ptr(), total);
        if count >= 8 && count * width >= 32768 && rayon::current_num_threads() > 1 {
            dst.par_chunks_exact_mut(blocks_per_tok)
                .zip(input[..count * width].par_chunks_exact(width))
                .for_each(|(out_tok, in_tok)| quantize_q8_32_slice_avx2(in_tok, out_tok));
        } else {
            quantize_q8_32_slice_avx2(&input[..count * width], dst);
        }
        vec.set_len(total);
    }
    Q8_32Scratch::Heap(vec)
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load_f16(ptr: *const u8) -> f32 {
    let bits = unsafe { std::ptr::read_unaligned(ptr.cast::<u16>()) } as i32;
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)))
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn load_f16_pair(ptr: *const u8) -> (f32, f32) {
    let bits = unsafe { std::ptr::read_unaligned(ptr.cast::<i32>()) };
    let v = _mm_cvtph_ps(_mm_cvtsi32_si128(bits));
    (_mm_cvtss_f32(v), f32::from_bits(_mm_extract_ps::<1>(v) as u32))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn unpack_nibbles_32(ptr: *const u8) -> __m256i {
    unsafe {
        let raw = _mm_loadu_si128(ptr.cast());
        let mask = _mm_set1_epi8(0x0F);
        let lo = _mm_and_si128(raw, mask);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask);
        _mm256_setr_m128i(lo, hi)
    }
}

#[inline(always)]
unsafe fn unpack_q4k_q5k_scales(p: *const u8) -> ([u8; 8], u64) {
    unsafe {
        let sc0 = std::ptr::read_unaligned(p.add(4).cast::<u32>());
        let sc1 = std::ptr::read_unaligned(p.add(8).cast::<u32>());
        let sc2 = std::ptr::read_unaligned(p.add(12).cast::<u32>());
        let s0_3 = (sc0 & 0x3F3F_3F3F).to_le_bytes();
        let s4_7 = ((sc2 & 0x0F0F_0F0F) | ((sc0 >> 2) & 0x3030_3030)).to_le_bytes();
        let m0_3 = u64::from(sc1 & 0x3F3F_3F3F);
        let m4_7 = u64::from(((sc2 >> 4) & 0x0F0F_0F0F) | ((sc1 >> 2) & 0x3030_3030));
        (
            [
                s0_3[0], s0_3[1], s0_3[2], s0_3[3], s4_7[0], s4_7[1], s4_7[2], s4_7[3],
            ],
            m0_3 | (m4_7 << 32),
        )
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn quantize_q8k_slice_avx2(x: &[f32], dst: &mut [BlockQ8K]) {
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let min_v = _mm256_set1_ps(-127.0f32);
    let max_v = _mm256_set1_ps(127.0f32);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    let zero256 = _mm256_setzero_si256();

    unsafe {
        let xp_base = x.as_ptr();
        for (b, blk) in dst.iter_mut().enumerate() {
            let xp = xp_base.add(b * 256);
            let mut max_vec = _mm256_setzero_ps();
            for g in 0..8usize {
                let p = xp.add(g * 32);
                let a0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(p));
                let a1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(p.add(8)));
                let a2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(p.add(16)));
                let a3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(p.add(24)));
                max_vec = _mm256_max_ps(
                    max_vec,
                    _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3)),
                );
            }
            let am128 = _mm_max_ps(
                _mm256_castps256_ps128(max_vec),
                _mm256_extractf128_ps::<1>(max_vec),
            );
            let shuf64 = _mm_max_ps(am128, _mm_movehl_ps(am128, am128));
            let shuf32 = _mm_max_ss(shuf64, _mm_shuffle_ps::<1>(shuf64, shuf64));
            let amax = _mm_cvtss_f32(shuf32);

            if amax == 0.0 {
                let qp = blk.qs.as_mut_ptr().cast::<__m256i>();
                for g in 0..8usize {
                    _mm256_store_si256(qp.add(g), zero256);
                }
                _mm256_store_si256(blk.bsums.as_mut_ptr().cast::<__m256i>(), zero256);
                blk.d = 0.0;
                continue;
            }

            blk.d = amax * (1.0 / 127.0);
            let inv_v = _mm256_set1_ps(127.0 / amax);
            let qp = blk.qs.as_mut_ptr().cast::<__m256i>();

            for g in 0..8usize {
                let p = xp.add(g * 32);
                let v0 = _mm256_loadu_ps(p);
                let v1 = _mm256_loadu_ps(p.add(8));
                let v2 = _mm256_loadu_ps(p.add(16));
                let v3 = _mm256_loadu_ps(p.add(24));

                let r0 = _mm256_min_ps(
                    max_v,
                    _mm256_max_ps(
                        min_v,
                        _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                            _mm256_mul_ps(v0, inv_v),
                        ),
                    ),
                );
                let r1 = _mm256_min_ps(
                    max_v,
                    _mm256_max_ps(
                        min_v,
                        _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                            _mm256_mul_ps(v1, inv_v),
                        ),
                    ),
                );
                let r2 = _mm256_min_ps(
                    max_v,
                    _mm256_max_ps(
                        min_v,
                        _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                            _mm256_mul_ps(v2, inv_v),
                        ),
                    ),
                );
                let r3 = _mm256_min_ps(
                    max_v,
                    _mm256_max_ps(
                        min_v,
                        _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                            _mm256_mul_ps(v3, inv_v),
                        ),
                    ),
                );

                let i0 = _mm256_cvtps_epi32(r0);
                let i1 = _mm256_cvtps_epi32(r1);
                let i2 = _mm256_cvtps_epi32(r2);
                let i3 = _mm256_cvtps_epi32(r3);

                let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(i0, i1));
                let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(i2, i3));
                let q32 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
                _mm256_store_si256(qp.add(g), q32);

                let s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, q32), ones_i16);
                let lo = _mm256_castsi256_si128(s32);
                let hi = _mm256_extracti128_si256::<1>(s32);
                let hl = _mm_hadd_epi32(lo, hi);
                let hh = _mm_hadd_epi32(hl, hl);
                blk.bsums[2 * g] = _mm_cvtsi128_si32(hh) as i16;
                blk.bsums[2 * g + 1] = _mm_extract_epi32::<1>(hh) as i16;
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn quantize_q8_32_slice_avx2(x: &[f32], dst: &mut [BlockQ8_32]) {
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let min_v = _mm256_set1_ps(-127.0f32);
    let max_v = _mm256_set1_ps(127.0f32);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    let zero256 = _mm256_setzero_si256();

    unsafe {
        let xp_base = x.as_ptr();
        for (b, blk) in dst.iter_mut().enumerate() {
            let xp = xp_base.add(b * 32);
            let v0 = _mm256_loadu_ps(xp);
            let v1 = _mm256_loadu_ps(xp.add(8));
            let v2 = _mm256_loadu_ps(xp.add(16));
            let v3 = _mm256_loadu_ps(xp.add(24));

            let sum_f32 = hsum256_ps(_mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3)));
            let a01 = _mm256_max_ps(
                _mm256_andnot_ps(sign_mask, v0),
                _mm256_andnot_ps(sign_mask, v1),
            );
            let a23 = _mm256_max_ps(
                _mm256_andnot_ps(sign_mask, v2),
                _mm256_andnot_ps(sign_mask, v3),
            );
            let max_vec = _mm256_max_ps(a01, a23);
            let am128 = _mm_max_ps(
                _mm256_castps256_ps128(max_vec),
                _mm256_extractf128_ps::<1>(max_vec),
            );
            let shuf64 = _mm_max_ps(am128, _mm_movehl_ps(am128, am128));
            let shuf32 = _mm_max_ss(shuf64, _mm_shuffle_ps::<1>(shuf64, shuf64));
            let amax = _mm_cvtss_f32(shuf32);

            if amax == 0.0 {
                _mm256_store_si256(blk.qs.as_mut_ptr().cast::<__m256i>(), zero256);
                blk.d = 0.0;
                blk.sum_i = 0;
                blk.sum_f32 = 0.0;
                continue;
            }

            let inv_v = _mm256_set1_ps(127.0 / amax);
            let r0 = _mm256_min_ps(
                max_v,
                _mm256_max_ps(
                    min_v,
                    _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                        _mm256_mul_ps(v0, inv_v),
                    ),
                ),
            );
            let r1 = _mm256_min_ps(
                max_v,
                _mm256_max_ps(
                    min_v,
                    _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                        _mm256_mul_ps(v1, inv_v),
                    ),
                ),
            );
            let r2 = _mm256_min_ps(
                max_v,
                _mm256_max_ps(
                    min_v,
                    _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                        _mm256_mul_ps(v2, inv_v),
                    ),
                ),
            );
            let r3 = _mm256_min_ps(
                max_v,
                _mm256_max_ps(
                    min_v,
                    _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                        _mm256_mul_ps(v3, inv_v),
                    ),
                ),
            );

            let i0 = _mm256_cvtps_epi32(r0);
            let i1 = _mm256_cvtps_epi32(r1);
            let i2 = _mm256_cvtps_epi32(r2);
            let i3 = _mm256_cvtps_epi32(r3);

            let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(i0, i1));
            let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(i2, i3));
            let q32 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
            _mm256_store_si256(blk.qs.as_mut_ptr().cast::<__m256i>(), q32);

            let s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, q32), ones_i16);
            let sum128 = _mm_add_epi32(
                _mm256_castsi256_si128(s32),
                _mm256_extracti128_si256::<1>(s32),
            );
            let h1 = _mm_hadd_epi32(sum128, sum128);
            blk.d = amax * (1.0 / 127.0);
            blk.sum_i = _mm_cvtsi128_si32(_mm_hadd_epi32(h1, h1));
            blk.sum_f32 = sum_f32;
        }
    }
}

/// Bit-exact `AVX2` fallback for `_mm256_dpbusd_avx_epi32` when unsigned `u` is in `0..=127`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dpbusd_avx2_u7(acc: __m256i, u: __m256i, s: __m256i) -> __m256i {
    let prod16 = _mm256_maddubs_epi16(u, s);
    let prod32 = _mm256_madd_epi16(prod16, _mm256_set1_epi16(1));
    _mm256_add_epi32(acc, prod32)
}

/// Bit-exact `AVX2` fallback for `_mm256_dpbusd_avx_epi32` across full `u8` (`0..=255`).
/// Splits `u = (u & 0x7F) + 2 * ((u >> 1) & 0x40)` so neither `vpmaddubsw` can ever saturate `i16`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dpbusd_avx2_u8(acc: __m256i, u: __m256i, s: __m256i) -> __m256i {
    let u_lo = _mm256_and_si256(u, _mm256_set1_epi8(0x7F));
    let u_hi = _mm256_and_si256(_mm256_srli_epi16::<1>(u), _mm256_set1_epi8(0x40));
    let s_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(u_lo, s), _mm256_set1_epi16(1));
    let s_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(u_hi, s), _mm256_set1_epi16(2));
    _mm256_add_epi32(acc, _mm256_add_epi32(s_lo, s_hi))
}

/// Transposes 8 rows × 8 `i32` dwords (`32` bytes per row) into 8 `p` slices of `[row0_p .. row7_p]`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transpose_8x8_epi32(r: &[__m256i; 8]) -> [__m256i; 8] {
    let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
    let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
    let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
    let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
    let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
    let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
    let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
    let t7 = _mm256_unpackhi_epi32(r[6], r[7]);

    let u0 = _mm256_unpacklo_epi64(t0, t2);
    let u1 = _mm256_unpackhi_epi64(t0, t2);
    let u2 = _mm256_unpacklo_epi64(t1, t3);
    let u3 = _mm256_unpackhi_epi64(t1, t3);
    let u4 = _mm256_unpacklo_epi64(t4, t6);
    let u5 = _mm256_unpackhi_epi64(t4, t6);
    let u6 = _mm256_unpacklo_epi64(t5, t7);
    let u7 = _mm256_unpackhi_epi64(t5, t7);

    [
        _mm256_permute2x128_si256::<0x20>(u0, u4),
        _mm256_permute2x128_si256::<0x20>(u1, u5),
        _mm256_permute2x128_si256::<0x20>(u2, u6),
        _mm256_permute2x128_si256::<0x20>(u3, u7),
        _mm256_permute2x128_si256::<0x31>(u0, u4),
        _mm256_permute2x128_si256::<0x31>(u1, u5),
        _mm256_permute2x128_si256::<0x31>(u2, u6),
        _mm256_permute2x128_si256::<0x31>(u3, u7),
    ]
}

macro_rules! impl_int8_kernels {
    ($mod_name:ident, $feat:literal, $dpbusd_u7:ident, $dpbusd_u8:ident) => {
        pub(crate) mod $mod_name {
            use super::*;

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn scale_pair_32(s_even: i16, s_odd: i16) -> __m256i {
                let lo = _mm_unpacklo_epi64(_mm_set1_epi16(s_even), _mm_set1_epi16(s_odd));
                _mm256_broadcastsi128_si256(lo)
            }

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn scale_quad_16(s0: i16, s1: i16, s2: i16, s3: i16) -> __m256i {
                let lo = _mm_unpacklo_epi64(_mm_set1_epi16(s0), _mm_set1_epi16(s2));
                let hi = _mm_unpacklo_epi64(_mm_set1_epi16(s1), _mm_set1_epi16(s3));
                _mm256_set_m128i(hi, lo)
            }

            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn dot_row_q4_k<const T: usize>(
                bytes: &[u8],
                x_ptrs: [*const BlockQ8K; T],
                width: usize,
            ) -> [f32; T] {
                unsafe {
                    let mut acc_f32 = [_mm256_setzero_ps(); T];
                    let zero = _mm256_setzero_si256();
                    let mask_0f = _mm256_set1_epi8(0x0F);
                    let blocks = width / 256;
                    let bp = bytes.as_ptr();

                    for b in 0..blocks {
                        let p = bp.add(b * 144);
                        let (d, dmin) = load_f16_pair(p);
                        let (s, m_u64) = unpack_q4k_q5k_scales(p);
                        let m_8 = _mm_cvtsi64_si128(m_u64 as i64);
                        let m_dup16 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(m_8, m_8));
                        let mut acc_i32 = [zero; T];

                        for pair in 0..4usize {
                            let q32 = _mm256_loadu_si256(p.add(16 + pair * 32).cast());
                            let q_e = _mm256_and_si256(q32, mask_0f);
                            let q_o = _mm256_and_si256(_mm256_srli_epi16::<4>(q32), mask_0f);
                            let v_sc = scale_pair_32(
                                i16::from(s[2 * pair]),
                                i16::from(s[2 * pair + 1]),
                            );
                            for t in 0..T {
                                let xqp = (*x_ptrs[t].add(b))
                                    .qs
                                    .as_ptr()
                                    .add(pair * 64)
                                    .cast::<__m256i>();
                                let de = $dpbusd_u7(zero, q_e, _mm256_load_si256(xqp));
                                let do_ = $dpbusd_u7(zero, q_o, _mm256_load_si256(xqp.add(1)));
                                let p16 = _mm256_packs_epi32(de, do_);
                                acc_i32[t] =
                                    _mm256_add_epi32(acc_i32[t], _mm256_madd_epi16(p16, v_sc));
                            }
                        }

                        for t in 0..T {
                            let xb = &*x_ptrs[t].add(b);
                            let bsums = _mm256_load_si256(xb.bsums.as_ptr().cast());
                            let min_vec = _mm256_madd_epi16(m_dup16, bsums);
                            let dx = xb.d;
                            acc_f32[t] = _mm256_fmadd_ps(
                                _mm256_set1_ps(d * dx),
                                _mm256_cvtepi32_ps(acc_i32[t]),
                                acc_f32[t],
                            );
                            acc_f32[t] = _mm256_fnmadd_ps(
                                _mm256_set1_ps(dmin * dx),
                                _mm256_cvtepi32_ps(min_vec),
                                acc_f32[t],
                            );
                        }
                    }

                    let mut out = [0.0f32; T];
                    for t in 0..T {
                        out[t] = hsum256_ps(acc_f32[t]);
                    }
                    out
                }
            }

            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn dot_2rows_q4_k(
                row0: &[u8],
                row1: &[u8],
                x_q8: &[BlockQ8K],
                width: usize,
            ) -> (f32, f32) {
                unsafe {
                    let mut acc0_f = _mm256_setzero_ps();
                    let mut acc1_f = _mm256_setzero_ps();
                    let zero = _mm256_setzero_si256();
                    let mask_0f = _mm256_set1_epi8(0x0F);
                    let blocks = width / 256;
                    let bp0 = row0.as_ptr();
                    let bp1 = row1.as_ptr();

                    for (b, xb) in x_q8.iter().enumerate().take(blocks) {
                        let p0 = bp0.add(b * 144);
                        let p1 = bp1.add(b * 144);
                        let (d0, dmin0) = load_f16_pair(p0);
                        let (d1, dmin1) = load_f16_pair(p1);
                        let (s0, m0_u64) = unpack_q4k_q5k_scales(p0);
                        let (s1, m1_u64) = unpack_q4k_q5k_scales(p1);

                        let mut acc0_i = zero;
                        let mut acc1_i = zero;
                        let xqp = xb.qs.as_ptr().cast::<__m256i>();

                        for pair in 0..4usize {
                            let xe = _mm256_load_si256(xqp.add(2 * pair));
                            let xo = _mm256_load_si256(xqp.add(2 * pair + 1));

                            let qa = _mm256_loadu_si256(p0.add(16 + pair * 32).cast());
                            let qa_e = _mm256_and_si256(qa, mask_0f);
                            let qa_o = _mm256_and_si256(_mm256_srli_epi16::<4>(qa), mask_0f);
                            let sc_a = scale_pair_32(
                                i16::from(s0[2 * pair]),
                                i16::from(s0[2 * pair + 1]),
                            );
                            let pa = _mm256_packs_epi32(
                                $dpbusd_u7(zero, qa_e, xe),
                                $dpbusd_u7(zero, qa_o, xo),
                            );
                            acc0_i = _mm256_add_epi32(acc0_i, _mm256_madd_epi16(pa, sc_a));

                            let qb = _mm256_loadu_si256(p1.add(16 + pair * 32).cast());
                            let qb_e = _mm256_and_si256(qb, mask_0f);
                            let qb_o = _mm256_and_si256(_mm256_srli_epi16::<4>(qb), mask_0f);
                            let sc_b = scale_pair_32(
                                i16::from(s1[2 * pair]),
                                i16::from(s1[2 * pair + 1]),
                            );
                            let pb = _mm256_packs_epi32(
                                $dpbusd_u7(zero, qb_e, xe),
                                $dpbusd_u7(zero, qb_o, xo),
                            );
                            acc1_i = _mm256_add_epi32(acc1_i, _mm256_madd_epi16(pb, sc_b));
                        }

                        let bsums = _mm256_load_si256(xb.bsums.as_ptr().cast());
                        let m0_8 = _mm_cvtsi64_si128(m0_u64 as i64);
                        let m1_8 = _mm_cvtsi64_si128(m1_u64 as i64);
                        let min0 = _mm256_madd_epi16(
                            _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(m0_8, m0_8)),
                            bsums,
                        );
                        let min1 = _mm256_madd_epi16(
                            _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(m1_8, m1_8)),
                            bsums,
                        );
                        let dx = xb.d;
                        acc0_f = _mm256_fmadd_ps(
                            _mm256_set1_ps(d0 * dx),
                            _mm256_cvtepi32_ps(acc0_i),
                            acc0_f,
                        );
                        acc0_f = _mm256_fnmadd_ps(
                            _mm256_set1_ps(dmin0 * dx),
                            _mm256_cvtepi32_ps(min0),
                            acc0_f,
                        );
                        acc1_f = _mm256_fmadd_ps(
                            _mm256_set1_ps(d1 * dx),
                            _mm256_cvtepi32_ps(acc1_i),
                            acc1_f,
                        );
                        acc1_f = _mm256_fnmadd_ps(
                            _mm256_set1_ps(dmin1 * dx),
                            _mm256_cvtepi32_ps(min1),
                            acc1_f,
                        );
                    }
                    (hsum256_ps(acc0_f), hsum256_ps(acc1_f))
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn unpack_q5_k_pair(
                p: *const u8,
                qh: __m256i,
                pair: usize,
            ) -> (__m256i, __m256i) {
                unsafe {
                    let mask_0f = _mm256_set1_epi8(0x0F);
                    let mask_10 = _mm256_set1_epi8(0x10);
                    let ql = _mm256_loadu_si256(p.add(48 + pair * 32).cast());
                    let lo = _mm256_and_si256(ql, mask_0f);
                    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(ql), mask_0f);
                    match pair {
                        0 => (
                            _mm256_or_si256(lo, _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_10)),
                            _mm256_or_si256(hi, _mm256_and_si256(_mm256_slli_epi16::<3>(qh), mask_10)),
                        ),
                        1 => (
                            _mm256_or_si256(lo, _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_10)),
                            _mm256_or_si256(hi, _mm256_and_si256(_mm256_slli_epi16::<1>(qh), mask_10)),
                        ),
                        2 => (
                            _mm256_or_si256(lo, _mm256_and_si256(qh, mask_10)),
                            _mm256_or_si256(hi, _mm256_and_si256(_mm256_srli_epi16::<1>(qh), mask_10)),
                        ),
                        _ => (
                            _mm256_or_si256(lo, _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_10)),
                            _mm256_or_si256(hi, _mm256_and_si256(_mm256_srli_epi16::<3>(qh), mask_10)),
                        ),
                    }
                }
            }

            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn dot_row_q5_k<const T: usize>(
                bytes: &[u8],
                x_ptrs: [*const BlockQ8K; T],
                width: usize,
            ) -> [f32; T] {
                unsafe {
                    let mut acc_f32 = [_mm256_setzero_ps(); T];
                    let zero = _mm256_setzero_si256();
                    let blocks = width / 256;
                    let bp = bytes.as_ptr();

                    for b in 0..blocks {
                        let p = bp.add(b * 176);
                        let (d, dmin) = load_f16_pair(p);
                        let (s, m_u64) = unpack_q4k_q5k_scales(p);
                        let m_8 = _mm_cvtsi64_si128(m_u64 as i64);
                        let m_dup16 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(m_8, m_8));
                        let qh = _mm256_loadu_si256(p.add(16).cast());
                        let mut acc_i32 = [zero; T];

                        for pair in 0..4usize {
                            let (q_e, q_o) = unpack_q5_k_pair(p, qh, pair);
                            let v_sc = scale_pair_32(
                                i16::from(s[2 * pair]),
                                i16::from(s[2 * pair + 1]),
                            );
                            for t in 0..T {
                                let xqp = (*x_ptrs[t].add(b))
                                    .qs
                                    .as_ptr()
                                    .add(pair * 64)
                                    .cast::<__m256i>();
                                let de = $dpbusd_u7(zero, q_e, _mm256_load_si256(xqp));
                                let do_ = $dpbusd_u7(zero, q_o, _mm256_load_si256(xqp.add(1)));
                                let p16 = _mm256_packs_epi32(de, do_);
                                acc_i32[t] =
                                    _mm256_add_epi32(acc_i32[t], _mm256_madd_epi16(p16, v_sc));
                            }
                        }

                        for t in 0..T {
                            let xb = &*x_ptrs[t].add(b);
                            let bsums = _mm256_load_si256(xb.bsums.as_ptr().cast());
                            let min_vec = _mm256_madd_epi16(m_dup16, bsums);
                            let dx = xb.d;
                            acc_f32[t] = _mm256_fmadd_ps(
                                _mm256_set1_ps(d * dx),
                                _mm256_cvtepi32_ps(acc_i32[t]),
                                acc_f32[t],
                            );
                            acc_f32[t] = _mm256_fnmadd_ps(
                                _mm256_set1_ps(dmin * dx),
                                _mm256_cvtepi32_ps(min_vec),
                                acc_f32[t],
                            );
                        }
                    }

                    let mut out = [0.0f32; T];
                    for t in 0..T {
                        out[t] = hsum256_ps(acc_f32[t]);
                    }
                    out
                }
            }

            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn dot_2rows_q5_k(
                row0: &[u8],
                row1: &[u8],
                x_q8: &[BlockQ8K],
                width: usize,
            ) -> (f32, f32) {
                unsafe {
                    let mut acc0_f = _mm256_setzero_ps();
                    let mut acc1_f = _mm256_setzero_ps();
                    let zero = _mm256_setzero_si256();
                    let blocks = width / 256;
                    let bp0 = row0.as_ptr();
                    let bp1 = row1.as_ptr();

                    for (b, xb) in x_q8.iter().enumerate().take(blocks) {
                        let p0 = bp0.add(b * 176);
                        let p1 = bp1.add(b * 176);
                        let (d0, dmin0) = load_f16_pair(p0);
                        let (d1, dmin1) = load_f16_pair(p1);
                        let (s0, m0_u64) = unpack_q4k_q5k_scales(p0);
                        let (s1, m1_u64) = unpack_q4k_q5k_scales(p1);
                        let qh0 = _mm256_loadu_si256(p0.add(16).cast());
                        let qh1 = _mm256_loadu_si256(p1.add(16).cast());

                        let mut acc0_i = zero;
                        let mut acc1_i = zero;
                        let xqp = xb.qs.as_ptr().cast::<__m256i>();

                        for pair in 0..4usize {
                            let xe = _mm256_load_si256(xqp.add(2 * pair));
                            let xo = _mm256_load_si256(xqp.add(2 * pair + 1));

                            let (qa_e, qa_o) = unpack_q5_k_pair(p0, qh0, pair);
                            let sc_a = scale_pair_32(
                                i16::from(s0[2 * pair]),
                                i16::from(s0[2 * pair + 1]),
                            );
                            let pa = _mm256_packs_epi32(
                                $dpbusd_u7(zero, qa_e, xe),
                                $dpbusd_u7(zero, qa_o, xo),
                            );
                            acc0_i = _mm256_add_epi32(acc0_i, _mm256_madd_epi16(pa, sc_a));

                            let (qb_e, qb_o) = unpack_q5_k_pair(p1, qh1, pair);
                            let sc_b = scale_pair_32(
                                i16::from(s1[2 * pair]),
                                i16::from(s1[2 * pair + 1]),
                            );
                            let pb = _mm256_packs_epi32(
                                $dpbusd_u7(zero, qb_e, xe),
                                $dpbusd_u7(zero, qb_o, xo),
                            );
                            acc1_i = _mm256_add_epi32(acc1_i, _mm256_madd_epi16(pb, sc_b));
                        }

                        let bsums = _mm256_load_si256(xb.bsums.as_ptr().cast());
                        let m0_8 = _mm_cvtsi64_si128(m0_u64 as i64);
                        let m1_8 = _mm_cvtsi64_si128(m1_u64 as i64);
                        let min0 = _mm256_madd_epi16(
                            _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(m0_8, m0_8)),
                            bsums,
                        );
                        let min1 = _mm256_madd_epi16(
                            _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(m1_8, m1_8)),
                            bsums,
                        );
                        let dx = xb.d;
                        acc0_f = _mm256_fmadd_ps(
                            _mm256_set1_ps(d0 * dx),
                            _mm256_cvtepi32_ps(acc0_i),
                            acc0_f,
                        );
                        acc0_f = _mm256_fnmadd_ps(
                            _mm256_set1_ps(dmin0 * dx),
                            _mm256_cvtepi32_ps(min0),
                            acc0_f,
                        );
                        acc1_f = _mm256_fmadd_ps(
                            _mm256_set1_ps(d1 * dx),
                            _mm256_cvtepi32_ps(acc1_i),
                            acc1_f,
                        );
                        acc1_f = _mm256_fnmadd_ps(
                            _mm256_set1_ps(dmin1 * dx),
                            _mm256_cvtepi32_ps(min1),
                            acc1_f,
                        );
                    }
                    (hsum256_ps(acc0_f), hsum256_ps(acc1_f))
                }
            }

            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn dot_row_q6_k<const T: usize>(
                bytes: &[u8],
                x_ptrs: [*const BlockQ8K; T],
                width: usize,
            ) -> [f32; T] {
                unsafe {
                    let mut acc_f32 = [_mm256_setzero_ps(); T];
                    let zero = _mm256_setzero_si256();
                    let mask_0f = _mm256_set1_epi8(0x0F);
                    let mask_30 = _mm256_set1_epi8(0x30);
                    let blocks = width / 256;
                    let bp = bytes.as_ptr();

                    for b in 0..blocks {
                        let p = bp.add(b * 210);
                        let d = load_f16(p.add(208));
                        let sc_ptr = p.add(192).cast::<i8>();
                        let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(sc_ptr.cast()));
                        let mut acc_i32 = [zero; T];

                        for hb in 0..2usize {
                            let ql0 = _mm256_loadu_si256(p.add(hb * 64).cast());
                            let ql1 = _mm256_loadu_si256(p.add(hb * 64 + 32).cast());
                            let qh = _mm256_loadu_si256(p.add(128 + hb * 32).cast());
                            let sc = sc_ptr.add(hb * 8);

                            let q0 = _mm256_or_si256(
                                _mm256_and_si256(ql0, mask_0f),
                                _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_30),
                            );
                            let q1 = _mm256_or_si256(
                                _mm256_and_si256(ql1, mask_0f),
                                _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_30),
                            );
                            let q2 = _mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_0f),
                                _mm256_and_si256(qh, mask_30),
                            );
                            let q3 = _mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_0f),
                                _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_30),
                            );

                            let sc01 = scale_quad_16(
                                i16::from(*sc),
                                i16::from(*sc.add(1)),
                                i16::from(*sc.add(2)),
                                i16::from(*sc.add(3)),
                            );
                            let sc23 = scale_quad_16(
                                i16::from(*sc.add(4)),
                                i16::from(*sc.add(5)),
                                i16::from(*sc.add(6)),
                                i16::from(*sc.add(7)),
                            );

                            for t in 0..T {
                                let xqp = (*x_ptrs[t].add(b))
                                    .qs
                                    .as_ptr()
                                    .add(hb * 128)
                                    .cast::<__m256i>();
                                let d0 = $dpbusd_u7(zero, q0, _mm256_load_si256(xqp));
                                let d1 = $dpbusd_u7(zero, q1, _mm256_load_si256(xqp.add(1)));
                                let d2 = $dpbusd_u7(zero, q2, _mm256_load_si256(xqp.add(2)));
                                let d3 = $dpbusd_u7(zero, q3, _mm256_load_si256(xqp.add(3)));
                                acc_i32[t] = _mm256_add_epi32(
                                    acc_i32[t],
                                    _mm256_madd_epi16(_mm256_packs_epi32(d0, d1), sc01),
                                );
                                acc_i32[t] = _mm256_add_epi32(
                                    acc_i32[t],
                                    _mm256_madd_epi16(_mm256_packs_epi32(d2, d3), sc23),
                                );
                            }
                        }

                        for t in 0..T {
                            let xb = &*x_ptrs[t].add(b);
                            let bsums = _mm256_load_si256(xb.bsums.as_ptr().cast());
                            let bias = _mm256_slli_epi32::<5>(_mm256_madd_epi16(sc16, bsums));
                            let signed = _mm256_sub_epi32(acc_i32[t], bias);
                            acc_f32[t] = _mm256_fmadd_ps(
                                _mm256_set1_ps(d * xb.d),
                                _mm256_cvtepi32_ps(signed),
                                acc_f32[t],
                            );
                        }
                    }

                    let mut out = [0.0f32; T];
                    for t in 0..T {
                        out[t] = hsum256_ps(acc_f32[t]);
                    }
                    out
                }
            }

            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn dot_2rows_q6_k(
                row0: &[u8],
                row1: &[u8],
                x_q8: &[BlockQ8K],
                width: usize,
            ) -> (f32, f32) {
                unsafe {
                    let mut acc0_f = _mm256_setzero_ps();
                    let mut acc1_f = _mm256_setzero_ps();
                    let zero = _mm256_setzero_si256();
                    let mask_0f = _mm256_set1_epi8(0x0F);
                    let mask_30 = _mm256_set1_epi8(0x30);
                    let blocks = width / 256;
                    let bp0 = row0.as_ptr();
                    let bp1 = row1.as_ptr();

                    for (b, xb) in x_q8.iter().enumerate().take(blocks) {
                        let p0 = bp0.add(b * 210);
                        let p1 = bp1.add(b * 210);
                        let d0 = load_f16(p0.add(208));
                        let d1 = load_f16(p1.add(208));
                        let sc0_ptr = p0.add(192).cast::<i8>();
                        let sc1_ptr = p1.add(192).cast::<i8>();
                        let sc0_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(sc0_ptr.cast()));
                        let sc1_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(sc1_ptr.cast()));

                        let mut acc0_i = zero;
                        let mut acc1_i = zero;

                        for hb in 0..2usize {
                            let xqp = xb.qs.as_ptr().add(hb * 128).cast::<__m256i>();
                            let x0 = _mm256_load_si256(xqp);
                            let x1 = _mm256_load_si256(xqp.add(1));
                            let x2 = _mm256_load_si256(xqp.add(2));
                            let x3 = _mm256_load_si256(xqp.add(3));

                            for (p, sc_ptr, acc_i) in [
                                (p0, sc0_ptr, &mut acc0_i),
                                (p1, sc1_ptr, &mut acc1_i),
                            ] {
                                let ql0 = _mm256_loadu_si256(p.add(hb * 64).cast());
                                let ql1 = _mm256_loadu_si256(p.add(hb * 64 + 32).cast());
                                let qh = _mm256_loadu_si256(p.add(128 + hb * 32).cast());
                                let sc = sc_ptr.add(hb * 8);

                                let q0 = _mm256_or_si256(
                                    _mm256_and_si256(ql0, mask_0f),
                                    _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_30),
                                );
                                let q1 = _mm256_or_si256(
                                    _mm256_and_si256(ql1, mask_0f),
                                    _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_30),
                                );
                                let q2 = _mm256_or_si256(
                                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_0f),
                                    _mm256_and_si256(qh, mask_30),
                                );
                                let q3 = _mm256_or_si256(
                                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_0f),
                                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_30),
                                );

                                let sc01 = scale_quad_16(
                                    i16::from(*sc),
                                    i16::from(*sc.add(1)),
                                    i16::from(*sc.add(2)),
                                    i16::from(*sc.add(3)),
                                );
                                let sc23 = scale_quad_16(
                                    i16::from(*sc.add(4)),
                                    i16::from(*sc.add(5)),
                                    i16::from(*sc.add(6)),
                                    i16::from(*sc.add(7)),
                                );

                                let v0 = $dpbusd_u7(zero, q0, x0);
                                let v1 = $dpbusd_u7(zero, q1, x1);
                                let v2 = $dpbusd_u7(zero, q2, x2);
                                let v3 = $dpbusd_u7(zero, q3, x3);
                                *acc_i = _mm256_add_epi32(
                                    *acc_i,
                                    _mm256_madd_epi16(_mm256_packs_epi32(v0, v1), sc01),
                                );
                                *acc_i = _mm256_add_epi32(
                                    *acc_i,
                                    _mm256_madd_epi16(_mm256_packs_epi32(v2, v3), sc23),
                                );
                            }
                        }

                        let bsums = _mm256_load_si256(xb.bsums.as_ptr().cast());
                        let s0 = _mm256_sub_epi32(
                            acc0_i,
                            _mm256_slli_epi32::<5>(_mm256_madd_epi16(sc0_16, bsums)),
                        );
                        let s1 = _mm256_sub_epi32(
                            acc1_i,
                            _mm256_slli_epi32::<5>(_mm256_madd_epi16(sc1_16, bsums)),
                        );
                        acc0_f = _mm256_fmadd_ps(
                            _mm256_set1_ps(d0 * xb.d),
                            _mm256_cvtepi32_ps(s0),
                            acc0_f,
                        );
                        acc1_f = _mm256_fmadd_ps(
                            _mm256_set1_ps(d1 * xb.d),
                            _mm256_cvtepi32_ps(s1),
                            acc1_f,
                        );
                    }
                    (hsum256_ps(acc0_f), hsum256_ps(acc1_f))
                }
            }

            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn dot_row_q2_k<const T: usize>(
                bytes: &[u8],
                x_ptrs: [*const BlockQ8K; T],
                width: usize,
            ) -> [f32; T] {
                unsafe {
                    let mut acc_f32 = [_mm256_setzero_ps(); T];
                    let zero = _mm256_setzero_si256();
                    let mask_03 = _mm256_set1_epi8(0x03);
                    let mask_0f = _mm_set1_epi8(0x0F);
                    let blocks = width / 256;
                    let bp = bytes.as_ptr();

                    for b in 0..blocks {
                        let p = bp.add(b * 84);
                        let (d, dmin) = load_f16_pair(p.add(80));
                        let sc_raw = _mm_loadu_si128(p.cast());
                        let m16 = _mm256_cvtepu8_epi16(_mm_and_si128(
                            _mm_srli_epi16::<4>(sc_raw),
                            mask_0f,
                        ));
                        let mut acc_i32 = [zero; T];

                        for hb in 0..2usize {
                            let q32 = _mm256_loadu_si256(p.add(16 + hb * 32).cast());
                            let sb = hb * 8;
                            let q0 = _mm256_and_si256(q32, mask_03);
                            let q1 = _mm256_and_si256(_mm256_srli_epi16::<2>(q32), mask_03);
                            let q2 = _mm256_and_si256(_mm256_srli_epi16::<4>(q32), mask_03);
                            let q3 = _mm256_and_si256(_mm256_srli_epi16::<6>(q32), mask_03);

                            let sc01 = scale_quad_16(
                                i16::from(*p.add(sb) & 15),
                                i16::from(*p.add(sb + 1) & 15),
                                i16::from(*p.add(sb + 2) & 15),
                                i16::from(*p.add(sb + 3) & 15),
                            );
                            let sc23 = scale_quad_16(
                                i16::from(*p.add(sb + 4) & 15),
                                i16::from(*p.add(sb + 5) & 15),
                                i16::from(*p.add(sb + 6) & 15),
                                i16::from(*p.add(sb + 7) & 15),
                            );

                            for t in 0..T {
                                let xqp = (*x_ptrs[t].add(b))
                                    .qs
                                    .as_ptr()
                                    .add(hb * 128)
                                    .cast::<__m256i>();
                                let d0 = $dpbusd_u7(zero, q0, _mm256_load_si256(xqp));
                                let d1 = $dpbusd_u7(zero, q1, _mm256_load_si256(xqp.add(1)));
                                let d2 = $dpbusd_u7(zero, q2, _mm256_load_si256(xqp.add(2)));
                                let d3 = $dpbusd_u7(zero, q3, _mm256_load_si256(xqp.add(3)));
                                acc_i32[t] = _mm256_add_epi32(
                                    acc_i32[t],
                                    _mm256_madd_epi16(_mm256_packs_epi32(d0, d1), sc01),
                                );
                                acc_i32[t] = _mm256_add_epi32(
                                    acc_i32[t],
                                    _mm256_madd_epi16(_mm256_packs_epi32(d2, d3), sc23),
                                );
                            }
                        }

                        for t in 0..T {
                            let xb = &*x_ptrs[t].add(b);
                            let bsums = _mm256_load_si256(xb.bsums.as_ptr().cast());
                            let min_vec = _mm256_madd_epi16(m16, bsums);
                            let dx = xb.d;
                            acc_f32[t] = _mm256_fmadd_ps(
                                _mm256_set1_ps(d * dx),
                                _mm256_cvtepi32_ps(acc_i32[t]),
                                acc_f32[t],
                            );
                            acc_f32[t] = _mm256_fnmadd_ps(
                                _mm256_set1_ps(dmin * dx),
                                _mm256_cvtepi32_ps(min_vec),
                                acc_f32[t],
                            );
                        }
                    }

                    let mut out = [0.0f32; T];
                    for t in 0..T {
                        out[t] = hsum256_ps(acc_f32[t]);
                    }
                    out
                }
            }

            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn dot_row_q3_k<const T: usize>(
                bytes: &[u8],
                x_ptrs: [*const BlockQ8K; T],
                width: usize,
            ) -> [f32; T] {
                unsafe {
                    let mut acc_f32 = [_mm256_setzero_ps(); T];
                    let zero = _mm256_setzero_si256();
                    let mask_03 = _mm256_set1_epi8(0x03);
                    let mask_04 = _mm256_set1_epi8(0x04);
                    let blocks = width / 256;
                    let bp = bytes.as_ptr();

                    for b in 0..blocks {
                        let p = bp.add(b * 110);
                        let d = load_f16(p.add(108));
                        let a0 = std::ptr::read_unaligned(p.add(96).cast::<u32>());
                        let a1 = std::ptr::read_unaligned(p.add(100).cast::<u32>());
                        let hm = std::ptr::read_unaligned(p.add(104).cast::<u32>());
                        let sc0 = ((a0 & 0x0F0F_0F0F) | ((hm & 0x0303_0303) << 4)).to_le_bytes();
                        let sc1 =
                            ((a1 & 0x0F0F_0F0F) | (((hm >> 2) & 0x0303_0303) << 4)).to_le_bytes();
                        let sc2 = (((a0 >> 4) & 0x0F0F_0F0F) | (((hm >> 4) & 0x0303_0303) << 4))
                            .to_le_bytes();
                        let sc3 = (((a1 >> 4) & 0x0F0F_0F0F) | (((hm >> 6) & 0x0303_0303) << 4))
                            .to_le_bytes();
                        let mult: [i16; 16] = [
                            i16::from(sc0[0]) - 32,
                            i16::from(sc0[1]) - 32,
                            i16::from(sc0[2]) - 32,
                            i16::from(sc0[3]) - 32,
                            i16::from(sc1[0]) - 32,
                            i16::from(sc1[1]) - 32,
                            i16::from(sc1[2]) - 32,
                            i16::from(sc1[3]) - 32,
                            i16::from(sc2[0]) - 32,
                            i16::from(sc2[1]) - 32,
                            i16::from(sc2[2]) - 32,
                            i16::from(sc2[3]) - 32,
                            i16::from(sc3[0]) - 32,
                            i16::from(sc3[1]) - 32,
                            i16::from(sc3[2]) - 32,
                            i16::from(sc3[3]) - 32,
                        ];
                        let mult_vec = _mm256_loadu_si256(mult.as_ptr().cast());
                        let hm256 = _mm256_loadu_si256(p.cast());
                        let mut acc_i32 = [zero; T];

                        for hb in 0..2usize {
                            let q32 = _mm256_loadu_si256(p.add(32 + hb * 32).cast());
                            let sb = hb * 8;
                            let bit_base = hb * 4;

                            let q0 = _mm256_or_si256(
                                _mm256_and_si256(q32, mask_03),
                                _mm256_andnot_si256(
                                    _mm256_cmpeq_epi8(
                                        _mm256_and_si256(
                                            hm256,
                                            _mm256_set1_epi8((1u8 << bit_base) as i8),
                                        ),
                                        zero,
                                    ),
                                    mask_04,
                                ),
                            );
                            let q1 = _mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<2>(q32), mask_03),
                                _mm256_andnot_si256(
                                    _mm256_cmpeq_epi8(
                                        _mm256_and_si256(
                                            hm256,
                                            _mm256_set1_epi8((1u8 << (bit_base + 1)) as i8),
                                        ),
                                        zero,
                                    ),
                                    mask_04,
                                ),
                            );
                            let q2 = _mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(q32), mask_03),
                                _mm256_andnot_si256(
                                    _mm256_cmpeq_epi8(
                                        _mm256_and_si256(
                                            hm256,
                                            _mm256_set1_epi8((1u8 << (bit_base + 2)) as i8),
                                        ),
                                        zero,
                                    ),
                                    mask_04,
                                ),
                            );
                            let q3 = _mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<6>(q32), mask_03),
                                _mm256_andnot_si256(
                                    _mm256_cmpeq_epi8(
                                        _mm256_and_si256(
                                            hm256,
                                            _mm256_set1_epi8((1u8 << (bit_base + 3)) as i8),
                                        ),
                                        zero,
                                    ),
                                    mask_04,
                                ),
                            );

                            let sc01 =
                                scale_quad_16(mult[sb], mult[sb + 1], mult[sb + 2], mult[sb + 3]);
                            let sc23 = scale_quad_16(
                                mult[sb + 4],
                                mult[sb + 5],
                                mult[sb + 6],
                                mult[sb + 7],
                            );

                            for t in 0..T {
                                let xqp = (*x_ptrs[t].add(b))
                                    .qs
                                    .as_ptr()
                                    .add(hb * 128)
                                    .cast::<__m256i>();
                                let d0 = $dpbusd_u7(zero, q0, _mm256_load_si256(xqp));
                                let d1 = $dpbusd_u7(zero, q1, _mm256_load_si256(xqp.add(1)));
                                let d2 = $dpbusd_u7(zero, q2, _mm256_load_si256(xqp.add(2)));
                                let d3 = $dpbusd_u7(zero, q3, _mm256_load_si256(xqp.add(3)));
                                acc_i32[t] = _mm256_add_epi32(
                                    acc_i32[t],
                                    _mm256_madd_epi16(_mm256_packs_epi32(d0, d1), sc01),
                                );
                                acc_i32[t] = _mm256_add_epi32(
                                    acc_i32[t],
                                    _mm256_madd_epi16(_mm256_packs_epi32(d2, d3), sc23),
                                );
                            }
                        }

                        for t in 0..T {
                            let xb = &*x_ptrs[t].add(b);
                            let bsums = _mm256_load_si256(xb.bsums.as_ptr().cast());
                            let bias = _mm256_slli_epi32::<2>(_mm256_madd_epi16(mult_vec, bsums));
                            let signed = _mm256_sub_epi32(acc_i32[t], bias);
                            acc_f32[t] = _mm256_fmadd_ps(
                                _mm256_set1_ps(d * xb.d),
                                _mm256_cvtepi32_ps(signed),
                                acc_f32[t],
                            );
                        }
                    }

                    let mut out = [0.0f32; T];
                    for t in 0..T {
                        out[t] = hsum256_ps(acc_f32[t]);
                    }
                    out
                }
            }

            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn dot_row_q8k<const T: usize>(
                kind: u32,
                bytes: &[u8],
                x_ptrs: [*const BlockQ8K; T],
                width: usize,
            ) -> [f32; T] {
                unsafe {
                    match kind {
                        10 => dot_row_q2_k::<T>(bytes, x_ptrs, width),
                        11 => dot_row_q3_k::<T>(bytes, x_ptrs, width),
                        12 => dot_row_q4_k::<T>(bytes, x_ptrs, width),
                        13 => dot_row_q5_k::<T>(bytes, x_ptrs, width),
                        14 => dot_row_q6_k::<T>(bytes, x_ptrs, width),
                        _ => unreachable!(),
                    }
                }
            }

            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn dot_2rows_q8k(
                kind: u32,
                row0: &[u8],
                row1: &[u8],
                x_q8: &[BlockQ8K],
                width: usize,
            ) -> (f32, f32) {
                unsafe {
                    match kind {
                        12 => dot_2rows_q4_k(row0, row1, x_q8, width),
                        13 => dot_2rows_q5_k(row0, row1, x_q8, width),
                        14 => dot_2rows_q6_k(row0, row1, x_q8, width),
                        _ => {
                            let xp = [x_q8.as_ptr()];
                            (
                                dot_row_q8k::<1>(kind, row0, xp, width)[0],
                                dot_row_q8k::<1>(kind, row1, xp, width)[0],
                            )
                        }
                    }
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            unsafe fn unpack_block32_u8(kind: u32, p: *const u8) -> (__m256i, f32, f32) {
                unsafe {
                    match kind {
                        2 => {
                            let d = load_f16(p);
                            (unpack_nibbles_32(p.add(2)), d, -8.0 * d)
                        }
                        3 => {
                            let (d, m) = load_f16_pair(p);
                            (unpack_nibbles_32(p.add(4)), d, m)
                        }
                        6 => {
                            let d = load_f16(p);
                            let shuf = _mm256_setr_epi8(
                                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2,
                                2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
                            );
                            let bit_mask = _mm256_setr_epi8(
                                1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2,
                                4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
                            );
                            let qh = std::ptr::read_unaligned(p.add(2).cast::<i32>());
                            let qh_b = _mm256_shuffle_epi8(_mm256_set1_epi32(qh), shuf);
                            let is_z =
                                _mm256_cmpeq_epi8(_mm256_and_si256(qh_b, bit_mask), _mm256_setzero_si256());
                            let q = _mm256_or_si256(
                                unpack_nibbles_32(p.add(6)),
                                _mm256_andnot_si256(is_z, _mm256_set1_epi8(0x10)),
                            );
                            (q, d, -16.0 * d)
                        }
                        7 => {
                            let (d, m) = load_f16_pair(p);
                            let shuf = _mm256_setr_epi8(
                                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2,
                                2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
                            );
                            let bit_mask = _mm256_setr_epi8(
                                1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2,
                                4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
                            );
                            let qh = std::ptr::read_unaligned(p.add(4).cast::<i32>());
                            let qh_b = _mm256_shuffle_epi8(_mm256_set1_epi32(qh), shuf);
                            let is_z =
                                _mm256_cmpeq_epi8(_mm256_and_si256(qh_b, bit_mask), _mm256_setzero_si256());
                            let q = _mm256_or_si256(
                                unpack_nibbles_32(p.add(8)),
                                _mm256_andnot_si256(is_z, _mm256_set1_epi8(0x10)),
                            );
                            (q, d, m)
                        }
                        8 => {
                            let d = load_f16(p);
                            let w_i8 = _mm256_loadu_si256(p.add(2).cast());
                            let w_u8 = _mm256_xor_si256(w_i8, _mm256_set1_epi8(-128i8));
                            (w_u8, d, -128.0 * d)
                        }
                        20 => {
                            let d = load_f16(p);
                            let lut_u8 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
                                1,
                                24,
                                45,
                                63,
                                79,
                                93,
                                106,
                                118,
                                129u8 as i8,
                                141u8 as i8,
                                153u8 as i8,
                                166u8 as i8,
                                181u8 as i8,
                                197u8 as i8,
                                217u8 as i8,
                                241u8 as i8,
                            ));
                            let w_u8 = _mm256_shuffle_epi8(lut_u8, unpack_nibbles_32(p.add(2)));
                            (w_u8, d, -128.0 * d)
                        }
                        _ => unreachable!(),
                    }
                }
            }

            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn dot_row_q8_32<const T: usize>(
                kind: u32,
                bytes: &[u8],
                x_ptrs: [*const BlockQ8_32; T],
                width: usize,
            ) -> [f32; T] {
                unsafe {
                    let (_, size, _) = layout(kind).expect("validated tensor type");
                    let is_affine = matches!(kind, 3 | 7);
                    let is_full_u8 = matches!(kind, 8 | 20);
                    let blocks = width / 32;
                    let bp = bytes.as_ptr();
                    let zero = _mm256_setzero_si256();
                    let mut acc_f32 = [_mm256_setzero_ps(); T];
                    let mut bias_f32 = [0.0f32; T];

                    for b in 0..blocks {
                        let (q_u8, d_w, m_w) = unpack_block32_u8(kind, bp.add(b * size));
                        for t in 0..T {
                            let xb = &*x_ptrs[t].add(b);
                            let xv = _mm256_load_si256(xb.qs.as_ptr().cast());
                            let dot = if is_full_u8 {
                                $dpbusd_u8(zero, q_u8, xv)
                            } else {
                                $dpbusd_u7(zero, q_u8, xv)
                            };
                            acc_f32[t] = _mm256_fmadd_ps(
                                _mm256_set1_ps(d_w * xb.d),
                                _mm256_cvtepi32_ps(dot),
                                acc_f32[t],
                            );
                            let x_off = if is_affine {
                                xb.sum_f32
                            } else {
                                xb.d * (xb.sum_i as f32)
                            };
                            bias_f32[t] = m_w.mul_add(x_off, bias_f32[t]);
                        }
                    }

                    let mut out = [0.0f32; T];
                    for t in 0..T {
                        out[t] = hsum256_ps(acc_f32[t]) + bias_f32[t];
                    }
                    out
                }
            }

            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn dot_2rows_q8_32(
                kind: u32,
                row0: &[u8],
                row1: &[u8],
                x_q8: &[BlockQ8_32],
                width: usize,
            ) -> (f32, f32) {
                unsafe {
                    let (_, size, _) = layout(kind).expect("validated tensor type");
                    let is_affine = matches!(kind, 3 | 7);
                    let is_full_u8 = matches!(kind, 8 | 20);
                    let blocks = width / 32;
                    let bp0 = row0.as_ptr();
                    let bp1 = row1.as_ptr();
                    let zero = _mm256_setzero_si256();
                    let mut acc0 = _mm256_setzero_ps();
                    let mut acc1 = _mm256_setzero_ps();
                    let mut bias0 = 0.0f32;
                    let mut bias1 = 0.0f32;

                    for (b, xb) in x_q8.iter().enumerate().take(blocks) {
                        let xv = _mm256_load_si256(xb.qs.as_ptr().cast());
                        let (q0, d0, m0) = unpack_block32_u8(kind, bp0.add(b * size));
                        let (q1, d1, m1) = unpack_block32_u8(kind, bp1.add(b * size));
                        let (dot0, dot1) = if is_full_u8 {
                            ($dpbusd_u8(zero, q0, xv), $dpbusd_u8(zero, q1, xv))
                        } else {
                            ($dpbusd_u7(zero, q0, xv), $dpbusd_u7(zero, q1, xv))
                        };
                        acc0 = _mm256_fmadd_ps(
                            _mm256_set1_ps(d0 * xb.d),
                            _mm256_cvtepi32_ps(dot0),
                            acc0,
                        );
                        acc1 = _mm256_fmadd_ps(
                            _mm256_set1_ps(d1 * xb.d),
                            _mm256_cvtepi32_ps(dot1),
                            acc1,
                        );
                        let x_off = if is_affine {
                            xb.sum_f32
                        } else {
                            xb.d * (xb.sum_i as f32)
                        };
                        bias0 = m0.mul_add(x_off, bias0);
                        bias1 = m1.mul_add(x_off, bias1);
                    }
                    (hsum256_ps(acc0) + bias0, hsum256_ps(acc1) + bias1)
                }
            }

            /// `8-row × 8-token` `vpdpbusd` / `AVX2` sub-block accumulator for `32` columns (`8` dwords)
            /// with unsigned `u7` (`<= 127`) weights (`Q2_K..Q6_K`, `Q4_0/1`, `Q5_0/1`).
            #[inline]
            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            unsafe fn panel_accum_q8k_32(
                tile: &[__m256i; 8],
                v_eff_d: __m256,
                v_eff_m: __m256,
                x_q8: &[BlockQ8K],
                blocks_per_tok: usize,
                b: usize,
                g: usize,
                t_start: usize,
                tc: usize,
                acc_f32: &mut [__m256],
            ) {
                unsafe {
                    let zero = _mm256_setzero_si256();
                    let word_off = g * 8;
                    let mut t0 = 0usize;
                    while t0 + 8 <= tc {
                        let mut c0 = zero;
                        let mut c1 = zero;
                        let mut c2 = zero;
                        let mut c3 = zero;
                        let mut c4 = zero;
                        let mut c5 = zero;
                        let mut c6 = zero;
                        let mut c7 = zero;

                        let x0 = x_q8
                            .as_ptr()
                            .add((t_start + t0) * blocks_per_tok + b);
                        let x1 = x0.add(blocks_per_tok);
                        let x2 = x1.add(blocks_per_tok);
                        let x3 = x2.add(blocks_per_tok);
                        let x4 = x3.add(blocks_per_tok);
                        let x5 = x4.add(blocks_per_tok);
                        let x6 = x5.add(blocks_per_tok);
                        let x7 = x6.add(blocks_per_tok);

                        let w0p = (*x0).qs.as_ptr().cast::<i32>().add(word_off);
                        let w1p = (*x1).qs.as_ptr().cast::<i32>().add(word_off);
                        let w2p = (*x2).qs.as_ptr().cast::<i32>().add(word_off);
                        let w3p = (*x3).qs.as_ptr().cast::<i32>().add(word_off);
                        let w4p = (*x4).qs.as_ptr().cast::<i32>().add(word_off);
                        let w5p = (*x5).qs.as_ptr().cast::<i32>().add(word_off);
                        let w6p = (*x6).qs.as_ptr().cast::<i32>().add(word_off);
                        let w7p = (*x7).qs.as_ptr().cast::<i32>().add(word_off);

                        for p in 0..8usize {
                            let wv = tile[p];
                            c0 = $dpbusd_u7(c0, wv, _mm256_set1_epi32(*w0p.add(p)));
                            c1 = $dpbusd_u7(c1, wv, _mm256_set1_epi32(*w1p.add(p)));
                            c2 = $dpbusd_u7(c2, wv, _mm256_set1_epi32(*w2p.add(p)));
                            c3 = $dpbusd_u7(c3, wv, _mm256_set1_epi32(*w3p.add(p)));
                            c4 = $dpbusd_u7(c4, wv, _mm256_set1_epi32(*w4p.add(p)));
                            c5 = $dpbusd_u7(c5, wv, _mm256_set1_epi32(*w5p.add(p)));
                            c6 = $dpbusd_u7(c6, wv, _mm256_set1_epi32(*w6p.add(p)));
                            c7 = $dpbusd_u7(c7, wv, _mm256_set1_epi32(*w7p.add(p)));
                        }

                        for (dt, ci) in [c0, c1, c2, c3, c4, c5, c6, c7].into_iter().enumerate() {
                            let xb = &*x0.add(dt * blocks_per_tok);
                            let dx = xb.d;
                            let bs = (i32::from(xb.bsums[2 * g]) + i32::from(xb.bsums[2 * g + 1]))
                                as f32
                                * dx;
                            let acc = acc_f32[t0 + dt];
                            let acc = _mm256_fmadd_ps(
                                _mm256_mul_ps(v_eff_d, _mm256_set1_ps(dx)),
                                _mm256_cvtepi32_ps(ci),
                                acc,
                            );
                            acc_f32[t0 + dt] =
                                _mm256_fmadd_ps(v_eff_m, _mm256_set1_ps(bs), acc);
                        }
                        t0 += 8;
                    }
                    while t0 + 4 <= tc {
                        let mut c0 = zero;
                        let mut c1 = zero;
                        let mut c2 = zero;
                        let mut c3 = zero;

                        let x0 = x_q8
                            .as_ptr()
                            .add((t_start + t0) * blocks_per_tok + b);
                        let w0p = (*x0).qs.as_ptr().cast::<i32>().add(word_off);
                        let w1p = (*x0.add(blocks_per_tok))
                            .qs
                            .as_ptr()
                            .cast::<i32>()
                            .add(word_off);
                        let w2p = (*x0.add(2 * blocks_per_tok))
                            .qs
                            .as_ptr()
                            .cast::<i32>()
                            .add(word_off);
                        let w3p = (*x0.add(3 * blocks_per_tok))
                            .qs
                            .as_ptr()
                            .cast::<i32>()
                            .add(word_off);

                        for p in 0..8usize {
                            let wv = tile[p];
                            c0 = $dpbusd_u7(c0, wv, _mm256_set1_epi32(*w0p.add(p)));
                            c1 = $dpbusd_u7(c1, wv, _mm256_set1_epi32(*w1p.add(p)));
                            c2 = $dpbusd_u7(c2, wv, _mm256_set1_epi32(*w2p.add(p)));
                            c3 = $dpbusd_u7(c3, wv, _mm256_set1_epi32(*w3p.add(p)));
                        }

                        for (dt, ci) in [c0, c1, c2, c3].into_iter().enumerate() {
                            let xb = &*x0.add(dt * blocks_per_tok);
                            let dx = xb.d;
                            let bs = (i32::from(xb.bsums[2 * g]) + i32::from(xb.bsums[2 * g + 1]))
                                as f32
                                * dx;
                            let acc = acc_f32[t0 + dt];
                            let acc = _mm256_fmadd_ps(
                                _mm256_mul_ps(v_eff_d, _mm256_set1_ps(dx)),
                                _mm256_cvtepi32_ps(ci),
                                acc,
                            );
                            acc_f32[t0 + dt] =
                                _mm256_fmadd_ps(v_eff_m, _mm256_set1_ps(bs), acc);
                        }
                        t0 += 4;
                    }
                    while t0 < tc {
                        let xb = &x_q8[(t_start + t0) * blocks_per_tok + b];
                        let wp = xb.qs.as_ptr().cast::<i32>().add(word_off);
                        let mut ci = zero;
                        for p in 0..8usize {
                            ci = $dpbusd_u7(ci, tile[p], _mm256_set1_epi32(*wp.add(p)));
                        }
                        let dx = xb.d;
                        let bs =
                            (i32::from(xb.bsums[2 * g]) + i32::from(xb.bsums[2 * g + 1])) as f32
                                * dx;
                        let acc = _mm256_fmadd_ps(
                            _mm256_mul_ps(v_eff_d, _mm256_set1_ps(dx)),
                            _mm256_cvtepi32_ps(ci),
                            acc_f32[t0],
                        );
                        acc_f32[t0] = _mm256_fmadd_ps(v_eff_m, _mm256_set1_ps(bs), acc);
                        t0 += 1;
                    }
                }
            }

            /// `8-row × 8-token` sub-group accumulator for `16` columns (`4` dwords: `Q6_K`, `Q2_K`, `Q3_K`).
            #[inline]
            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            unsafe fn panel_accum_q8k_16(
                tile4: &[__m256i],
                v_eff_d: __m256,
                v_eff_m: __m256,
                x_q8: &[BlockQ8K],
                blocks_per_tok: usize,
                b: usize,
                g16: usize,
                t_start: usize,
                tc: usize,
                acc_f32: &mut [__m256],
            ) {
                unsafe {
                    let zero = _mm256_setzero_si256();
                    let word_off = g16 * 4;
                    let mut t0 = 0usize;
                    while t0 + 8 <= tc {
                        let mut c0 = zero;
                        let mut c1 = zero;
                        let mut c2 = zero;
                        let mut c3 = zero;
                        let mut c4 = zero;
                        let mut c5 = zero;
                        let mut c6 = zero;
                        let mut c7 = zero;

                        let x0 = x_q8
                            .as_ptr()
                            .add((t_start + t0) * blocks_per_tok + b);
                        let w0p = (*x0).qs.as_ptr().cast::<i32>().add(word_off);
                        let w1p = (*x0.add(blocks_per_tok))
                            .qs
                            .as_ptr()
                            .cast::<i32>()
                            .add(word_off);
                        let w2p = (*x0.add(2 * blocks_per_tok))
                            .qs
                            .as_ptr()
                            .cast::<i32>()
                            .add(word_off);
                        let w3p = (*x0.add(3 * blocks_per_tok))
                            .qs
                            .as_ptr()
                            .cast::<i32>()
                            .add(word_off);
                        let w4p = (*x0.add(4 * blocks_per_tok))
                            .qs
                            .as_ptr()
                            .cast::<i32>()
                            .add(word_off);
                        let w5p = (*x0.add(5 * blocks_per_tok))
                            .qs
                            .as_ptr()
                            .cast::<i32>()
                            .add(word_off);
                        let w6p = (*x0.add(6 * blocks_per_tok))
                            .qs
                            .as_ptr()
                            .cast::<i32>()
                            .add(word_off);
                        let w7p = (*x0.add(7 * blocks_per_tok))
                            .qs
                            .as_ptr()
                            .cast::<i32>()
                            .add(word_off);

                        for p in 0..4usize {
                            let wv = *tile4.get_unchecked(p);
                            c0 = $dpbusd_u7(c0, wv, _mm256_set1_epi32(*w0p.add(p)));
                            c1 = $dpbusd_u7(c1, wv, _mm256_set1_epi32(*w1p.add(p)));
                            c2 = $dpbusd_u7(c2, wv, _mm256_set1_epi32(*w2p.add(p)));
                            c3 = $dpbusd_u7(c3, wv, _mm256_set1_epi32(*w3p.add(p)));
                            c4 = $dpbusd_u7(c4, wv, _mm256_set1_epi32(*w4p.add(p)));
                            c5 = $dpbusd_u7(c5, wv, _mm256_set1_epi32(*w5p.add(p)));
                            c6 = $dpbusd_u7(c6, wv, _mm256_set1_epi32(*w6p.add(p)));
                            c7 = $dpbusd_u7(c7, wv, _mm256_set1_epi32(*w7p.add(p)));
                        }

                        for (dt, ci) in [c0, c1, c2, c3, c4, c5, c6, c7].into_iter().enumerate() {
                            let xb = &*x0.add(dt * blocks_per_tok);
                            let dx = xb.d;
                            let bs = (i32::from(xb.bsums[g16]) as f32) * dx;
                            let acc = _mm256_fmadd_ps(
                                _mm256_mul_ps(v_eff_d, _mm256_set1_ps(dx)),
                                _mm256_cvtepi32_ps(ci),
                                acc_f32[t0 + dt],
                            );
                            acc_f32[t0 + dt] =
                                _mm256_fmadd_ps(v_eff_m, _mm256_set1_ps(bs), acc);
                        }
                        t0 += 8;
                    }
                    while t0 + 4 <= tc {
                        let mut c0 = zero;
                        let mut c1 = zero;
                        let mut c2 = zero;
                        let mut c3 = zero;

                        let x0 = x_q8
                            .as_ptr()
                            .add((t_start + t0) * blocks_per_tok + b);
                        let w0p = (*x0).qs.as_ptr().cast::<i32>().add(word_off);
                        let w1p = (*x0.add(blocks_per_tok))
                            .qs
                            .as_ptr()
                            .cast::<i32>()
                            .add(word_off);
                        let w2p = (*x0.add(2 * blocks_per_tok))
                            .qs
                            .as_ptr()
                            .cast::<i32>()
                            .add(word_off);
                        let w3p = (*x0.add(3 * blocks_per_tok))
                            .qs
                            .as_ptr()
                            .cast::<i32>()
                            .add(word_off);

                        for p in 0..4usize {
                            let wv = *tile4.get_unchecked(p);
                            c0 = $dpbusd_u7(c0, wv, _mm256_set1_epi32(*w0p.add(p)));
                            c1 = $dpbusd_u7(c1, wv, _mm256_set1_epi32(*w1p.add(p)));
                            c2 = $dpbusd_u7(c2, wv, _mm256_set1_epi32(*w2p.add(p)));
                            c3 = $dpbusd_u7(c3, wv, _mm256_set1_epi32(*w3p.add(p)));
                        }

                        for (dt, ci) in [c0, c1, c2, c3].into_iter().enumerate() {
                            let xb = &*x0.add(dt * blocks_per_tok);
                            let dx = xb.d;
                            let bs = (i32::from(xb.bsums[g16]) as f32) * dx;
                            let acc = _mm256_fmadd_ps(
                                _mm256_mul_ps(v_eff_d, _mm256_set1_ps(dx)),
                                _mm256_cvtepi32_ps(ci),
                                acc_f32[t0 + dt],
                            );
                            acc_f32[t0 + dt] =
                                _mm256_fmadd_ps(v_eff_m, _mm256_set1_ps(bs), acc);
                        }
                        t0 += 4;
                    }
                    while t0 < tc {
                        let xb = &x_q8[(t_start + t0) * blocks_per_tok + b];
                        let wp = xb.qs.as_ptr().cast::<i32>().add(word_off);
                        let mut ci = zero;
                        for p in 0..4usize {
                            ci = $dpbusd_u7(
                                ci,
                                *tile4.get_unchecked(p),
                                _mm256_set1_epi32(*wp.add(p)),
                            );
                        }
                        let dx = xb.d;
                        let bs = (i32::from(xb.bsums[g16]) as f32) * dx;
                        let acc = _mm256_fmadd_ps(
                            _mm256_mul_ps(v_eff_d, _mm256_set1_ps(dx)),
                            _mm256_cvtepi32_ps(ci),
                            acc_f32[t0],
                        );
                        acc_f32[t0] = _mm256_fmadd_ps(v_eff_m, _mm256_set1_ps(bs), acc);
                        t0 += 1;
                    }
                }
            }

            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            pub(crate) unsafe fn eval_panel_int8_q8k(
                kind: u32,
                bytes: &[u8],
                first_row: usize,
                r_start: usize,
                valid_rows: usize,
                width: usize,
                x_q8: &[BlockQ8K],
                count: usize,
                out_ptr: SendMutPtr,
                dst_base: usize,
                row_stride: usize,
                token_stride: usize,
            ) {
                const TC_MAX: usize = 512;
                debug_assert!(valid_rows >= 1 && valid_rows <= 8);
                unsafe {
                    let (_, size, _) = layout(kind).expect("validated tensor type");
                    let blocks = width / 256;
                    let row_bytes = blocks * size;
                    let mut abs_rows = [first_row + r_start; 8];
                    for m in 0..valid_rows {
                        abs_rows[m] = first_row + r_start + m;
                    }

                    let mut acc_uninit = MaybeUninit::<[__m256; TC_MAX]>::uninit();
                    let acc_base = acc_uninit.as_mut_ptr().cast::<__m256>();
                    let mask_0f = _mm256_set1_epi8(0x0F);
                    let mask_30 = _mm256_set1_epi8(0x30);
                    let mask_03 = _mm256_set1_epi8(0x03);
                    let mask_04 = _mm256_set1_epi8(0x04);
                    let zero = _mm256_setzero_si256();

                    let mut t_start = 0usize;
                    while t_start < count {
                        let tc = (count - t_start).min(TC_MAX);
                        let acc_f32 = std::slice::from_raw_parts_mut(acc_base, tc);
                        acc_f32.fill(_mm256_setzero_ps());

                        match kind {
                            12 | 13 => {
                                let mut row_u8 = [[zero; 8]; 8];
                                let mut eff_d = [[0.0f32; 8]; 8];
                                let mut eff_m = [[0.0f32; 8]; 8];

                                for b in 0..blocks {
                                    for m in 0..8usize {
                                        let p =
                                            bytes.as_ptr().add(abs_rows[m] * row_bytes + b * size);
                                        let (d, dmin) = load_f16_pair(p);
                                        let (s, m_u64) = unpack_q4k_q5k_scales(p);
                                        let mb = m_u64.to_le_bytes();
                                        for g in 0..8usize {
                                            eff_d[g][m] = d * f32::from(s[g]);
                                            eff_m[g][m] = -dmin * f32::from(mb[g]);
                                        }
                                        if kind == 12 {
                                            for pair in 0..4usize {
                                                let q32 =
                                                    _mm256_loadu_si256(p.add(16 + pair * 32).cast());
                                                row_u8[m][2 * pair] =
                                                    _mm256_and_si256(q32, mask_0f);
                                                row_u8[m][2 * pair + 1] = _mm256_and_si256(
                                                    _mm256_srli_epi16::<4>(q32),
                                                    mask_0f,
                                                );
                                            }
                                        } else {
                                            let qh = _mm256_loadu_si256(p.add(16).cast());
                                            for pair in 0..4usize {
                                                let (qe, qo) = unpack_q5_k_pair(p, qh, pair);
                                                row_u8[m][2 * pair] = qe;
                                                row_u8[m][2 * pair + 1] = qo;
                                            }
                                        }
                                    }

                                    for g in 0..8usize {
                                        let r_slice = [
                                            row_u8[0][g],
                                            row_u8[1][g],
                                            row_u8[2][g],
                                            row_u8[3][g],
                                            row_u8[4][g],
                                            row_u8[5][g],
                                            row_u8[6][g],
                                            row_u8[7][g],
                                        ];
                                        let tile = transpose_8x8_epi32(&r_slice);
                                        let vd = _mm256_loadu_ps(eff_d[g].as_ptr());
                                        let vm = _mm256_loadu_ps(eff_m[g].as_ptr());
                                        panel_accum_q8k_32(
                                            &tile, vd, vm, x_q8, blocks, b, g, t_start, tc,
                                            acc_f32,
                                        );
                                    }
                                }
                            }
                            14 | 10 | 11 => {
                                let mut row_u8 = [[zero; 8]; 8];
                                let mut eff_d = [[0.0f32; 8]; 16];
                                let mut eff_m = [[0.0f32; 8]; 16];

                                for b in 0..blocks {
                                    for m in 0..8usize {
                                        let p =
                                            bytes.as_ptr().add(abs_rows[m] * row_bytes + b * size);
                                        if kind == 14 {
                                            let d = load_f16(p.add(208));
                                            let sc_ptr = p.add(192).cast::<i8>();
                                            for g16 in 0..16usize {
                                                let ed = d * f32::from(*sc_ptr.add(g16));
                                                eff_d[g16][m] = ed;
                                                eff_m[g16][m] = -32.0 * ed;
                                            }
                                            for hb in 0..2usize {
                                                let ql0 =
                                                    _mm256_loadu_si256(p.add(hb * 64).cast());
                                                let ql1 =
                                                    _mm256_loadu_si256(p.add(hb * 64 + 32).cast());
                                                let qh = _mm256_loadu_si256(
                                                    p.add(128 + hb * 32).cast(),
                                                );
                                                row_u8[m][hb * 4] = _mm256_or_si256(
                                                    _mm256_and_si256(ql0, mask_0f),
                                                    _mm256_and_si256(
                                                        _mm256_slli_epi16::<4>(qh),
                                                        mask_30,
                                                    ),
                                                );
                                                row_u8[m][hb * 4 + 1] = _mm256_or_si256(
                                                    _mm256_and_si256(ql1, mask_0f),
                                                    _mm256_and_si256(
                                                        _mm256_slli_epi16::<2>(qh),
                                                        mask_30,
                                                    ),
                                                );
                                                row_u8[m][hb * 4 + 2] = _mm256_or_si256(
                                                    _mm256_and_si256(
                                                        _mm256_srli_epi16::<4>(ql0),
                                                        mask_0f,
                                                    ),
                                                    _mm256_and_si256(qh, mask_30),
                                                );
                                                row_u8[m][hb * 4 + 3] = _mm256_or_si256(
                                                    _mm256_and_si256(
                                                        _mm256_srli_epi16::<4>(ql1),
                                                        mask_0f,
                                                    ),
                                                    _mm256_and_si256(
                                                        _mm256_srli_epi16::<2>(qh),
                                                        mask_30,
                                                    ),
                                                );
                                            }
                                        } else if kind == 10 {
                                            let (d, dmin) = load_f16_pair(p.add(80));
                                            for g16 in 0..16usize {
                                                let sb = *p.add(g16);
                                                eff_d[g16][m] = d * f32::from(sb & 15);
                                                eff_m[g16][m] = -dmin * f32::from(sb >> 4);
                                            }
                                            for hb in 0..2usize {
                                                let q32 = _mm256_loadu_si256(
                                                    p.add(16 + hb * 32).cast(),
                                                );
                                                row_u8[m][hb * 4] =
                                                    _mm256_and_si256(q32, mask_03);
                                                row_u8[m][hb * 4 + 1] = _mm256_and_si256(
                                                    _mm256_srli_epi16::<2>(q32),
                                                    mask_03,
                                                );
                                                row_u8[m][hb * 4 + 2] = _mm256_and_si256(
                                                    _mm256_srli_epi16::<4>(q32),
                                                    mask_03,
                                                );
                                                row_u8[m][hb * 4 + 3] = _mm256_and_si256(
                                                    _mm256_srli_epi16::<6>(q32),
                                                    mask_03,
                                                );
                                            }
                                        } else {
                                            let d = load_f16(p.add(108));
                                            let a0 =
                                                std::ptr::read_unaligned(p.add(96).cast::<u32>());
                                            let a1 =
                                                std::ptr::read_unaligned(p.add(100).cast::<u32>());
                                            let hm =
                                                std::ptr::read_unaligned(p.add(104).cast::<u32>());
                                            let sc0 = ((a0 & 0x0F0F_0F0F)
                                                | ((hm & 0x0303_0303) << 4))
                                                .to_le_bytes();
                                            let sc1 = ((a1 & 0x0F0F_0F0F)
                                                | (((hm >> 2) & 0x0303_0303) << 4))
                                                .to_le_bytes();
                                            let sc2 = (((a0 >> 4) & 0x0F0F_0F0F)
                                                | (((hm >> 4) & 0x0303_0303) << 4))
                                                .to_le_bytes();
                                            let sc3 = (((a1 >> 4) & 0x0F0F_0F0F)
                                                | (((hm >> 6) & 0x0303_0303) << 4))
                                                .to_le_bytes();
                                            let sc_all = [
                                                sc0[0], sc0[1], sc0[2], sc0[3], sc1[0], sc1[1],
                                                sc1[2], sc1[3], sc2[0], sc2[1], sc2[2], sc2[3],
                                                sc3[0], sc3[1], sc3[2], sc3[3],
                                            ];
                                            for g16 in 0..16usize {
                                                let ed =
                                                    d * (i32::from(sc_all[g16]) - 32) as f32;
                                                eff_d[g16][m] = ed;
                                                eff_m[g16][m] = -4.0 * ed;
                                            }
                                            let hm256 = _mm256_loadu_si256(p.cast());
                                            for hb in 0..2usize {
                                                let q32 = _mm256_loadu_si256(
                                                    p.add(32 + hb * 32).cast(),
                                                );
                                                let bb = hb * 4;
                                                row_u8[m][hb * 4] = _mm256_or_si256(
                                                    _mm256_and_si256(q32, mask_03),
                                                    _mm256_andnot_si256(
                                                        _mm256_cmpeq_epi8(
                                                            _mm256_and_si256(
                                                                hm256,
                                                                _mm256_set1_epi8(
                                                                    (1u8 << bb) as i8,
                                                                ),
                                                            ),
                                                            zero,
                                                        ),
                                                        mask_04,
                                                    ),
                                                );
                                                row_u8[m][hb * 4 + 1] = _mm256_or_si256(
                                                    _mm256_and_si256(
                                                        _mm256_srli_epi16::<2>(q32),
                                                        mask_03,
                                                    ),
                                                    _mm256_andnot_si256(
                                                        _mm256_cmpeq_epi8(
                                                            _mm256_and_si256(
                                                                hm256,
                                                                _mm256_set1_epi8(
                                                                    (1u8 << (bb + 1)) as i8,
                                                                ),
                                                            ),
                                                            zero,
                                                        ),
                                                        mask_04,
                                                    ),
                                                );
                                                row_u8[m][hb * 4 + 2] = _mm256_or_si256(
                                                    _mm256_and_si256(
                                                        _mm256_srli_epi16::<4>(q32),
                                                        mask_03,
                                                    ),
                                                    _mm256_and_si256(
                                                        _mm256_xor_si256(
                                                            _mm256_cmpeq_epi8(
                                                                _mm256_and_si256(
                                                                    hm256,
                                                                    _mm256_set1_epi8(
                                                                        (1u8 << (bb + 2)) as i8,
                                                                    ),
                                                                ),
                                                                zero,
                                                            ),
                                                            _mm256_set1_epi8(-1),
                                                        ),
                                                        mask_04,
                                                    ),
                                                );
                                                row_u8[m][hb * 4 + 3] = _mm256_or_si256(
                                                    _mm256_and_si256(
                                                        _mm256_srli_epi16::<6>(q32),
                                                        mask_03,
                                                    ),
                                                    _mm256_andnot_si256(
                                                        _mm256_cmpeq_epi8(
                                                            _mm256_and_si256(
                                                                hm256,
                                                                _mm256_set1_epi8(
                                                                    (1u8 << (bb + 3)) as i8,
                                                                ),
                                                            ),
                                                            zero,
                                                        ),
                                                        mask_04,
                                                    ),
                                                );
                                            }
                                        }
                                    }

                                    for k in 0..8usize {
                                        let r_slice = [
                                            row_u8[0][k],
                                            row_u8[1][k],
                                            row_u8[2][k],
                                            row_u8[3][k],
                                            row_u8[4][k],
                                            row_u8[5][k],
                                            row_u8[6][k],
                                            row_u8[7][k],
                                        ];
                                        let tile = transpose_8x8_epi32(&r_slice);
                                        let vd_lo = _mm256_loadu_ps(eff_d[2 * k].as_ptr());
                                        let vm_lo = _mm256_loadu_ps(eff_m[2 * k].as_ptr());
                                        panel_accum_q8k_16(
                                            &tile[0..4],
                                            vd_lo,
                                            vm_lo,
                                            x_q8,
                                            blocks,
                                            b,
                                            2 * k,
                                            t_start,
                                            tc,
                                            acc_f32,
                                        );
                                        let vd_hi = _mm256_loadu_ps(eff_d[2 * k + 1].as_ptr());
                                        let vm_hi = _mm256_loadu_ps(eff_m[2 * k + 1].as_ptr());
                                        panel_accum_q8k_16(
                                            &tile[4..8],
                                            vd_hi,
                                            vm_hi,
                                            x_q8,
                                            blocks,
                                            b,
                                            2 * k + 1,
                                            t_start,
                                            tc,
                                            acc_f32,
                                        );
                                    }
                                }
                            }
                            _ => unreachable!(),
                        }

                        if valid_rows == 8 && row_stride == 1 {
                            for (t, &acc) in acc_f32.iter().enumerate() {
                                let abs_t = t_start + t;
                                _mm256_storeu_ps(
                                    out_ptr.0.add(dst_base + abs_t * token_stride),
                                    acc,
                                );
                            }
                        } else {
                            let mut tmp = [0.0f32; 8];
                            for (t, &acc) in acc_f32.iter().enumerate() {
                                let abs_t = t_start + t;
                                _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
                                for m in 0..valid_rows {
                                    out_ptr.write(
                                        dst_base + m * row_stride + abs_t * token_stride,
                                        tmp[m],
                                    );
                                }
                            }
                        }
                        t_start += tc;
                    }
                }
            }

            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            pub(crate) unsafe fn eval_panel_int8_q8_32(
                kind: u32,
                bytes: &[u8],
                first_row: usize,
                r_start: usize,
                valid_rows: usize,
                width: usize,
                x_q8: &[BlockQ8_32],
                count: usize,
                out_ptr: SendMutPtr,
                dst_base: usize,
                row_stride: usize,
                token_stride: usize,
            ) {
                const TC_MAX: usize = 512;
                debug_assert!(valid_rows >= 1 && valid_rows <= 8);
                unsafe {
                    let (_, size, _) = layout(kind).expect("validated tensor type");
                    let is_affine = matches!(kind, 3 | 7);
                    let is_full_u8 = matches!(kind, 8 | 20);
                    let blocks = width / 32;
                    let row_bytes = blocks * size;
                    let mut abs_rows = [first_row + r_start; 8];
                    for m in 0..valid_rows {
                        abs_rows[m] = first_row + r_start + m;
                    }

                    let mut acc_uninit = MaybeUninit::<[__m256; TC_MAX]>::uninit();
                    let acc_base = acc_uninit.as_mut_ptr().cast::<__m256>();
                    let zero = _mm256_setzero_si256();

                    let mut t_start = 0usize;
                    while t_start < count {
                        let tc = (count - t_start).min(TC_MAX);
                        let acc_f32 = std::slice::from_raw_parts_mut(acc_base, tc);
                        acc_f32.fill(_mm256_setzero_ps());

                        let mut r_u8 = [zero; 8];
                        let mut eff_d = [0.0f32; 8];
                        let mut eff_m = [0.0f32; 8];

                        for b in 0..blocks {
                            for m in 0..8usize {
                                let p = bytes.as_ptr().add(abs_rows[m] * row_bytes + b * size);
                                let (qu, dw, mw) = unpack_block32_u8(kind, p);
                                r_u8[m] = qu;
                                eff_d[m] = dw;
                                eff_m[m] = mw;
                            }
                            let tile = transpose_8x8_epi32(&r_u8);
                            let vd = _mm256_loadu_ps(eff_d.as_ptr());
                            let vm = _mm256_loadu_ps(eff_m.as_ptr());

                            let mut t0 = 0usize;
                            while t0 + 8 <= tc {
                                let mut c0 = zero;
                                let mut c1 = zero;
                                let mut c2 = zero;
                                let mut c3 = zero;
                                let mut c4 = zero;
                                let mut c5 = zero;
                                let mut c6 = zero;
                                let mut c7 = zero;

                                let x0 = x_q8.as_ptr().add((t_start + t0) * blocks + b);
                                let w0p = (*x0).qs.as_ptr().cast::<i32>();
                                let w1p = (*x0.add(blocks)).qs.as_ptr().cast::<i32>();
                                let w2p = (*x0.add(2 * blocks)).qs.as_ptr().cast::<i32>();
                                let w3p = (*x0.add(3 * blocks)).qs.as_ptr().cast::<i32>();
                                let w4p = (*x0.add(4 * blocks)).qs.as_ptr().cast::<i32>();
                                let w5p = (*x0.add(5 * blocks)).qs.as_ptr().cast::<i32>();
                                let w6p = (*x0.add(6 * blocks)).qs.as_ptr().cast::<i32>();
                                let w7p = (*x0.add(7 * blocks)).qs.as_ptr().cast::<i32>();

                                if is_full_u8 {
                                    for p in 0..8usize {
                                        let wv = tile[p];
                                        c0 = $dpbusd_u8(c0, wv, _mm256_set1_epi32(*w0p.add(p)));
                                        c1 = $dpbusd_u8(c1, wv, _mm256_set1_epi32(*w1p.add(p)));
                                        c2 = $dpbusd_u8(c2, wv, _mm256_set1_epi32(*w2p.add(p)));
                                        c3 = $dpbusd_u8(c3, wv, _mm256_set1_epi32(*w3p.add(p)));
                                        c4 = $dpbusd_u8(c4, wv, _mm256_set1_epi32(*w4p.add(p)));
                                        c5 = $dpbusd_u8(c5, wv, _mm256_set1_epi32(*w5p.add(p)));
                                        c6 = $dpbusd_u8(c6, wv, _mm256_set1_epi32(*w6p.add(p)));
                                        c7 = $dpbusd_u8(c7, wv, _mm256_set1_epi32(*w7p.add(p)));
                                    }
                                } else {
                                    for p in 0..8usize {
                                        let wv = tile[p];
                                        c0 = $dpbusd_u7(c0, wv, _mm256_set1_epi32(*w0p.add(p)));
                                        c1 = $dpbusd_u7(c1, wv, _mm256_set1_epi32(*w1p.add(p)));
                                        c2 = $dpbusd_u7(c2, wv, _mm256_set1_epi32(*w2p.add(p)));
                                        c3 = $dpbusd_u7(c3, wv, _mm256_set1_epi32(*w3p.add(p)));
                                        c4 = $dpbusd_u7(c4, wv, _mm256_set1_epi32(*w4p.add(p)));
                                        c5 = $dpbusd_u7(c5, wv, _mm256_set1_epi32(*w5p.add(p)));
                                        c6 = $dpbusd_u7(c6, wv, _mm256_set1_epi32(*w6p.add(p)));
                                        c7 = $dpbusd_u7(c7, wv, _mm256_set1_epi32(*w7p.add(p)));
                                    }
                                }

                                for (dt, ci) in
                                    [c0, c1, c2, c3, c4, c5, c6, c7].into_iter().enumerate()
                                {
                                    let xb = &*x0.add(dt * blocks);
                                    let dx = xb.d;
                                    let x_off = if is_affine {
                                        xb.sum_f32
                                    } else {
                                        dx * (xb.sum_i as f32)
                                    };
                                    let acc = _mm256_fmadd_ps(
                                        _mm256_mul_ps(vd, _mm256_set1_ps(dx)),
                                        _mm256_cvtepi32_ps(ci),
                                        acc_f32[t0 + dt],
                                    );
                                    acc_f32[t0 + dt] =
                                        _mm256_fmadd_ps(vm, _mm256_set1_ps(x_off), acc);
                                }
                                t0 += 8;
                            }
                            while t0 + 4 <= tc {
                                let mut c0 = zero;
                                let mut c1 = zero;
                                let mut c2 = zero;
                                let mut c3 = zero;

                                let x0 = x_q8.as_ptr().add((t_start + t0) * blocks + b);
                                let w0p = (*x0).qs.as_ptr().cast::<i32>();
                                let w1p = (*x0.add(blocks)).qs.as_ptr().cast::<i32>();
                                let w2p = (*x0.add(2 * blocks)).qs.as_ptr().cast::<i32>();
                                let w3p = (*x0.add(3 * blocks)).qs.as_ptr().cast::<i32>();

                                if is_full_u8 {
                                    for p in 0..8usize {
                                        let wv = tile[p];
                                        c0 = $dpbusd_u8(c0, wv, _mm256_set1_epi32(*w0p.add(p)));
                                        c1 = $dpbusd_u8(c1, wv, _mm256_set1_epi32(*w1p.add(p)));
                                        c2 = $dpbusd_u8(c2, wv, _mm256_set1_epi32(*w2p.add(p)));
                                        c3 = $dpbusd_u8(c3, wv, _mm256_set1_epi32(*w3p.add(p)));
                                    }
                                } else {
                                    for p in 0..8usize {
                                        let wv = tile[p];
                                        c0 = $dpbusd_u7(c0, wv, _mm256_set1_epi32(*w0p.add(p)));
                                        c1 = $dpbusd_u7(c1, wv, _mm256_set1_epi32(*w1p.add(p)));
                                        c2 = $dpbusd_u7(c2, wv, _mm256_set1_epi32(*w2p.add(p)));
                                        c3 = $dpbusd_u7(c3, wv, _mm256_set1_epi32(*w3p.add(p)));
                                    }
                                }

                                for (dt, ci) in [c0, c1, c2, c3].into_iter().enumerate() {
                                    let xb = &*x0.add(dt * blocks);
                                    let dx = xb.d;
                                    let x_off = if is_affine {
                                        xb.sum_f32
                                    } else {
                                        dx * (xb.sum_i as f32)
                                    };
                                    let acc = _mm256_fmadd_ps(
                                        _mm256_mul_ps(vd, _mm256_set1_ps(dx)),
                                        _mm256_cvtepi32_ps(ci),
                                        acc_f32[t0 + dt],
                                    );
                                    acc_f32[t0 + dt] =
                                        _mm256_fmadd_ps(vm, _mm256_set1_ps(x_off), acc);
                                }
                                t0 += 4;
                            }
                            while t0 < tc {
                                let xb = &x_q8[(t_start + t0) * blocks + b];
                                let wp = xb.qs.as_ptr().cast::<i32>();
                                let mut ci = zero;
                                if is_full_u8 {
                                    for p in 0..8usize {
                                        ci = $dpbusd_u8(ci, tile[p], _mm256_set1_epi32(*wp.add(p)));
                                    }
                                } else {
                                    for p in 0..8usize {
                                        ci = $dpbusd_u7(ci, tile[p], _mm256_set1_epi32(*wp.add(p)));
                                    }
                                }
                                let dx = xb.d;
                                let x_off = if is_affine {
                                    xb.sum_f32
                                } else {
                                    dx * (xb.sum_i as f32)
                                };
                                let acc = _mm256_fmadd_ps(
                                    _mm256_mul_ps(vd, _mm256_set1_ps(dx)),
                                    _mm256_cvtepi32_ps(ci),
                                    acc_f32[t0],
                                );
                                acc_f32[t0] = _mm256_fmadd_ps(vm, _mm256_set1_ps(x_off), acc);
                                t0 += 1;
                            }
                        }

                        if valid_rows == 8 && row_stride == 1 {
                            for (t, &acc) in acc_f32.iter().enumerate() {
                                let abs_t = t_start + t;
                                _mm256_storeu_ps(
                                    out_ptr.0.add(dst_base + abs_t * token_stride),
                                    acc,
                                );
                            }
                        } else {
                            let mut tmp = [0.0f32; 8];
                            for (t, &acc) in acc_f32.iter().enumerate() {
                                let abs_t = t_start + t;
                                _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
                                for m in 0..valid_rows {
                                    out_ptr.write(
                                        dst_base + m * row_stride + abs_t * token_stride,
                                        tmp[m],
                                    );
                                }
                            }
                        }
                        t_start += tc;
                    }
                }
            }
        }
    };
}

impl_int8_kernels!(
    vnni,
    "avx2,avxvnni,fma,f16c",
    _mm256_dpbusd_avx_epi32,
    _mm256_dpbusd_avx_epi32
);
impl_int8_kernels!(avx2_q8, "avx2,fma,f16c", dpbusd_avx2_u7, dpbusd_avx2_u8);
