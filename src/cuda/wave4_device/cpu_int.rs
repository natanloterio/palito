//! Integer row kernels for experts the CPU computes (see [`super::cpu_bell`]).
//!
//! Activations are 16-bit codes with one scale per 256 values, the same codes `q4e_few_pack`
//! gives the GPU, so an expert answers the same on both up to the order of the float additions.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::gguf::iq_tables::IQ3S_GRID;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Largest code: both of its bytes fit a signed byte once the low one is rounded to nearest.
const MAX_CODE: f32 = 32512.0;

/// Borrowed quantized activations of one token.
#[derive(Clone, Copy)]
pub(super) struct IntInput<'a> {
    /// One per value.
    pub codes: &'a [i16],
    /// One per 256 values.
    pub scales: &'a [f32],
    /// Sum of the codes of each 32 values.
    pub sums: &'a [i32],
}

/// Quantized activations of up to `rows` tokens of `width` values.
pub(super) struct IntInputs {
    width: usize,
    codes: Vec<i16>,
    scales: Vec<f32>,
    sums: Vec<i32>,
}

impl IntInputs {
    pub fn new(rows: usize, width: usize) -> Self {
        Self {
            width,
            codes: vec![0; rows * width],
            scales: vec![0.0; rows * width.div_ceil(256)],
            sums: vec![0; rows * width.div_ceil(32)],
        }
    }

    /// Quantizes `x`, whose length is a multiple of 256 and at most the width, as token `row`.
    pub fn set(&mut self, row: usize, x: &[f32]) {
        let (width, units, groups) = (self.width, self.width.div_ceil(256), self.width.div_ceil(32));
        let codes = &mut self.codes[row * width..][..x.len()];
        let scales = &mut self.scales[row * units..][..x.len() / 256];
        let sums = &mut self.sums[row * groups..][..x.len() / 32];
        for (i, x) in x.chunks_exact(256).enumerate() {
            let top = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let finite = x.iter().all(|v| v.is_finite());
            let inverse = if top > 0.0 { MAX_CODE / top } else { 0.0 };
            scales[i] = if finite { top / MAX_CODE } else { f32::NAN };
            for (g, x) in x.chunks_exact(32).enumerate() {
                let mut sum = 0;
                for (code, v) in codes[i * 256 + g * 32..][..32].iter_mut().zip(x) {
                    *code = (v * inverse).round_ties_even() as i16;
                    sum += i32::from(*code);
                }
                sums[i * 8 + g] = sum;
            }
        }
    }

    pub fn get(&self, row: usize) -> IntInput<'_> {
        let (units, groups) = (self.width.div_ceil(256), self.width.div_ceil(32));
        IntInput {
            codes: &self.codes[row * self.width..][..self.width],
            scales: &self.scales[row * units..][..units],
            sums: &self.sums[row * groups..][..groups],
        }
    }
}

/// Whether [`dot_row`] can read `width` weights of this format on this CPU.
pub(super) fn takes(kind: i32, width: usize) -> bool {
    super::cpu_bell::is_avx2() && matches!(kind, 8 | 12 | 21 | 23) && width % 256 == 0
}

/// `out[k] = row . xs[k]` for 1 to 4 tokens. A token gets the same bits whatever the others are.
///
/// # Safety
/// `takes(kind, width)` holds, `row` points to `width` weights of format `kind`, and every input
/// has `width` values.
#[cfg(target_arch = "x86_64")]
pub(super) unsafe fn dot_row(kind: i32, row: *const u8, width: usize, xs: &[IntInput], out: &mut [f32]) {
    macro_rules! with_tokens {
        ($kernel:ident) => {
            match xs.len() {
                1 => out.copy_from_slice(&$kernel::<1>(row, width, xs)),
                2 => out.copy_from_slice(&$kernel::<2>(row, width, xs)),
                3 => out.copy_from_slice(&$kernel::<3>(row, width, xs)),
                4 => out.copy_from_slice(&$kernel::<4>(row, width, xs)),
                n => unreachable!("{n} tokens"),
            }
        };
    }
    match kind {
        8 => with_tokens!(q8_0),
        12 => with_tokens!(q4_k),
        21 => with_tokens!(iq3_s),
        23 => with_tokens!(iq4_xs),
        _ => unreachable!("format {kind}"),
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) unsafe fn dot_row(_: i32, _: *const u8, _: usize, _: &[IntInput], _: &mut [f32]) {
    unreachable!("`takes` is false without AVX2")
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn half(p: *const u8) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from((p as *const u16).read_unaligned()))))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn sum_lanes(v: __m256) -> f32 {
    let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps::<1>(v, v)))
}

/// The dot products, in 8 parts, of 32 signed bytes with 32 codes.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn dot32(low: __m256i, high: __m256i, codes: *const i16) -> __m256i {
    _mm256_add_epi32(
        _mm256_madd_epi16(low, _mm256_loadu_si256(codes as *const __m256i)),
        _mm256_madd_epi16(high, _mm256_loadu_si256(codes.add(16) as *const __m256i)),
    )
}

/// Widens 32 signed bytes to 16 bits.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn widen(bytes: __m256i) -> (__m256i, __m256i) {
    (
        _mm256_cvtepi8_epi16(_mm256_castsi256_si128(bytes)),
        _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(bytes)),
    )
}

/// Rows whose 32 values share a float scale: `$weights(p, g)` gives the scale and the signed
/// bytes of group `g` of the 256 values at `p`.
#[cfg(target_arch = "x86_64")]
macro_rules! scaled_rows {
    ($name:ident, $bytes:expr, $weights:ident) => {
        #[target_feature(enable = "avx2,f16c")]
        unsafe fn $name<const M: usize>(row: *const u8, width: usize, xs: &[IntInput]) -> [f32; M] {
            let mut total = [_mm256_setzero_ps(); M];
            for unit in 0..width / 256 {
                let p = row.add(unit * $bytes);
                let mut part = [_mm256_setzero_ps(); M];
                for g in 0..8 {
                    let (scale, bytes) = $weights(p, g);
                    let (low, high) = widen(bytes);
                    let scale = _mm256_set1_ps(scale);
                    for k in 0..M {
                        let codes = xs.get_unchecked(k).codes.as_ptr().add(unit * 256 + g * 32);
                        let dot = _mm256_cvtepi32_ps(dot32(low, high, codes));
                        part[k] = _mm256_add_ps(part[k], _mm256_mul_ps(scale, dot));
                    }
                }
                for k in 0..M {
                    let scale = _mm256_set1_ps(*xs.get_unchecked(k).scales.get_unchecked(unit));
                    total[k] = _mm256_add_ps(total[k], _mm256_mul_ps(scale, part[k]));
                }
            }
            std::array::from_fn(|k| sum_lanes(total[k]))
        }
    };
}

#[cfg(target_arch = "x86_64")]
scaled_rows!(q8_0, 272, q8_0_group);
#[cfg(target_arch = "x86_64")]
scaled_rows!(iq3_s, 110, iq3_s_group);
#[cfg(target_arch = "x86_64")]
scaled_rows!(iq4_xs, 136, iq4_xs_group);

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn q8_0_group(p: *const u8, g: usize) -> (f32, __m256i) {
    let p = p.add(34 * g);
    (half(p), _mm256_loadu_si256(p.add(2) as *const __m256i))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn iq3_s_group(p: *const u8, g: usize) -> (f32, __m256i) {
    let index = (p.add(2 + 8 * g) as *const u64).read_unaligned();
    let high = usize::from(*p.add(66 + g));
    let grid = |i: usize| {
        *IQ3S_GRID.get_unchecked((index >> (8 * i)) as usize & 255 | ((high << (8 - i)) & 256)) as i32
    };
    let values = _mm256_setr_epi32(grid(0), grid(1), grid(2), grid(3), grid(4), grid(5), grid(6), grid(7));
    let signs = _mm256_shuffle_epi8(
        _mm256_set1_epi32((p.add(74 + 4 * g) as *const i32).read_unaligned()),
        _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, //
            2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
        ),
    );
    let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let negative = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit), bit);
    let scale = (*p.add(106 + g / 2) >> (4 * (g & 1))) & 15;
    (
        half(p) * f32::from(1 + 2 * scale),
        _mm256_sub_epi8(_mm256_xor_si256(values, negative), negative),
    )
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn iq4_xs_group(p: *const u8, g: usize) -> (f32, __m256i) {
    let values = _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
    let nibble = _mm_set1_epi8(15);
    let bits = _mm_loadu_si128(p.add(8 + 16 * g) as *const __m128i);
    let low = _mm_shuffle_epi8(values, _mm_and_si128(bits, nibble));
    let high = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16::<4>(bits), nibble));
    let s_low = i32::from((*p.add(4 + g / 2) >> (4 * (g & 1))) & 15);
    let s_high = i32::from(((p.add(2) as *const u16).read_unaligned() >> (2 * g)) & 3);
    (half(p) * ((s_low | (s_high << 4)) - 32) as f32, _mm256_set_m128i(high, low))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn q4_k<const M: usize>(row: *const u8, width: usize, xs: &[IntInput]) -> [f32; M] {
    let nibble = _mm256_set1_epi8(15);
    let mut total = [_mm256_setzero_ps(); M];
    let mut offsets = [0.0f32; M];
    for unit in 0..width / 256 {
        let p = row.add(unit * 144);
        let (d, dm) = (half(p), half(p.add(2)));
        let mut part = [_mm256_setzero_ps(); M];
        let mut offset = [0.0f32; M];
        for g in 0..8 {
            let bits = _mm256_loadu_si256(p.add(16 + 32 * (g / 2)) as *const __m256i);
            let bits = if g & 1 == 0 { bits } else { _mm256_srli_epi16::<4>(bits) };
            let (low, high) = widen(_mm256_and_si256(bits, nibble));
            let (a, b, c) = (*p.add(4 + (g & 3)), *p.add(8 + (g & 3)), *p.add(12 + (g & 3)));
            let (scale, minimum) = if g < 4 {
                (a & 63, b & 63)
            } else {
                ((c & 15) | ((a >> 6) << 4), (c >> 4) | ((b >> 6) << 4))
            };
            let scale = _mm256_set1_ps(f32::from(scale));
            for k in 0..M {
                let x = xs.get_unchecked(k);
                let codes = x.codes.as_ptr().add(unit * 256 + g * 32);
                let dot = _mm256_cvtepi32_ps(dot32(low, high, codes));
                part[k] = _mm256_add_ps(part[k], _mm256_mul_ps(scale, dot));
                offset[k] += f32::from(minimum) * *x.sums.get_unchecked(unit * 8 + g) as f32;
            }
        }
        for k in 0..M {
            let scale = *xs.get_unchecked(k).scales.get_unchecked(unit);
            total[k] = _mm256_add_ps(total[k], _mm256_mul_ps(_mm256_set1_ps(scale * d), part[k]));
            offsets[k] += scale * dm * offset[k];
        }
    }
    std::array::from_fn(|k| sum_lanes(total[k]) - offsets[k])
}
