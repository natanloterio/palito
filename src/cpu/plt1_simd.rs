//! Standalone CPU SIMD microkernels for `PLT1 HYB Q=5` inference.
//!
//! Provides runtime-dispatched x86_64 AVX2+FMA, aarch64 NEON, and scalar fallback
//! implementations for:
//! - Exact IEEE-754 `f16x2` -> `f32` LUT conversion for the 32-entry `Q=5` codebook
//! - Unnormalized length-256 Walsh-Hadamard transform (`fwht256_inplace`)
//! - Residual-stream R1 rotation enter/exit (`hyb_r1_enter_chunk`, `hyb_r1_exit_chunk`)
//! - MMA-order `16x16` HYB Q=5 tile dot-product (`hyb_q5_tile_dot_mma`)
//! - Full 256-row block matvec (`hyb_q5_chunk_matvec_256`) with optional input/output RHT

use half::f16;

/// Knuth 32-bit multiplicative hash constant (bit-identical to `src/qtip/hyb.rs` and CUDA).
pub const HYB_HASH_MULT: u32 = 0x9E37_79B1;
pub const HYB_TILE: usize = 16;
pub const HYB_CHUNK: usize = 256;
pub const HYB_PAIRS_PER_TILE: usize = (HYB_TILE * HYB_TILE) / 2;

/// Number of `u32` words per circular `16x16` HYB tile for `pair_bits` in `3..=6`.
#[inline]
pub const fn hyb_tile_words(pair_bits: u32) -> usize {
    (HYB_PAIRS_PER_TILE * pair_bits as usize) / 32
}

/// Exact IEEE-754 `f16x2` -> `f32` conversion for the 32-entry `HYB Q=5` codebook.
///
/// Output layout: `[w0_0, w1_0, w0_1, w1_1, ..., w0_31, w1_31]`.
pub fn f16x2_lut_to_f32(lut_f16x2: &[u32; 32]) -> [f32; 64] {
    let mut out = [0.0f32; 64];
    for (i, &packed) in lut_f16x2.iter().enumerate() {
        out[2 * i] = f16::from_bits((packed & 0xFFFF) as u16).to_f32();
        out[2 * i + 1] = f16::from_bits((packed >> 16) as u16).to_f32();
    }
    out
}

/// Pre-expanded 32-entry `HYB Q=5` codebook with byte-plane `vpshufb` tables for
/// zero-gather AVX2+F16C register lookup and `[f32; 64]` fallback storage.
#[derive(Clone)]
pub struct HybQ5Lut {
    pub lut_f32: [f32; 64],
    /// Byte planes for `w0` (`[lo_0_15, lo_16_31, hi_0_15, hi_16_31]`).
    pub w0_planes: [[u8; 16]; 4],
    /// Byte planes for `w1` (`[lo_0_15, lo_16_31, hi_0_15, hi_16_31]`).
    pub w1_planes: [[u8; 16]; 4],
    /// True when all 64 entries are non-NaN and exact IEEE-754 `f16` values.
    pub exact_f16: bool,
}

impl HybQ5Lut {
    /// Builds a `HybQ5Lut` directly from 32 packed `f16x2` codebook words.
    pub fn from_f16x2_words(lut_f16x2: &[u32; 32]) -> Self {
        let mut lut_f32 = [0.0f32; 64];
        let mut w0_planes = [[0u8; 16]; 4];
        let mut w1_planes = [[0u8; 16]; 4];
        let mut exact_f16 = true;
        for (i, &packed) in lut_f16x2.iter().enumerate() {
            let u0 = (packed & 0xFFFF) as u16;
            let u1 = (packed >> 16) as u16;
            if (u0 & 0x7FFF) > 0x7C00 || (u1 & 0x7FFF) > 0x7C00 {
                exact_f16 = false;
            }
            lut_f32[2 * i] = f16::from_bits(u0).to_f32();
            lut_f32[2 * i + 1] = f16::from_bits(u1).to_f32();
            let half = i >> 4;
            let slot = i & 15;
            w0_planes[half][slot] = (u0 & 0xFF) as u8;
            w0_planes[2 + half][slot] = (u0 >> 8) as u8;
            w1_planes[half][slot] = (u1 & 0xFF) as u8;
            w1_planes[2 + half][slot] = (u1 >> 8) as u8;
        }
        Self {
            lut_f32,
            w0_planes,
            w1_planes,
            exact_f16,
        }
    }

    /// Builds a `HybQ5Lut` from `[f32; 64]`, enabling the lossless `f16c` path
    /// whenever all entries roundtrip bit-for-bit through IEEE-754 `f16`.
    #[inline]
    pub fn from_f32(lut_f32: &[f32; 64]) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
                // SAFETY: AVX2 + F16C verified at runtime.
                return unsafe { Self::from_f32_avx2_f16c(lut_f32) };
            }
        }
        Self::from_f32_scalar(lut_f32)
    }

    fn from_f32_scalar(lut_f32: &[f32; 64]) -> Self {
        let mut w0_planes = [[0u8; 16]; 4];
        let mut w1_planes = [[0u8; 16]; 4];
        let mut exact_f16 = true;
        for i in 0..32usize {
            let f0 = lut_f32[2 * i];
            let f1 = lut_f32[2 * i + 1];
            let h0 = f16::from_f32(f0);
            let h1 = f16::from_f32(f1);
            if f0.is_nan()
                || f1.is_nan()
                || h0.to_f32().to_bits() != f0.to_bits()
                || h1.to_f32().to_bits() != f1.to_bits()
            {
                exact_f16 = false;
                break;
            }
            let u0 = h0.to_bits();
            let u1 = h1.to_bits();
            let half = i >> 4;
            let slot = i & 15;
            w0_planes[half][slot] = (u0 & 0xFF) as u8;
            w0_planes[2 + half][slot] = (u0 >> 8) as u8;
            w1_planes[half][slot] = (u1 & 0xFF) as u8;
            w1_planes[2 + half][slot] = (u1 >> 8) as u8;
        }
        Self {
            lut_f32: *lut_f32,
            w0_planes,
            w1_planes,
            exact_f16,
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn from_f32_avx2_f16c(lut_f32: &[f32; 64]) -> Self {
        use std::arch::x86_64::*;
        unsafe {
            let ptr = lut_f32.as_ptr();
            let mut all_eq = _mm256_set1_epi32(-1);
            let exp_mask = _mm256_set1_epi32(0x7F80_0000);
            let mant_mask = _mm256_set1_epi32(0x007F_FFFF);
            let zero = _mm256_setzero_si256();
            let mut h_u16 = [0u16; 64];

            for blk in 0..8usize {
                let vf = _mm256_loadu_ps(ptr.add(blk * 8));
                let vi = _mm256_castps_si256(vf);
                // Exclude NaNs (exp == 0xFF && mant != 0).
                let is_exp_ff = _mm256_cmpeq_epi32(_mm256_and_si256(vi, exp_mask), exp_mask);
                let is_mant_zero = _mm256_cmpeq_epi32(_mm256_and_si256(vi, mant_mask), zero);
                let not_nan = _mm256_or_si256(
                    _mm256_xor_si256(is_exp_ff, _mm256_set1_epi32(-1)),
                    is_mant_zero,
                );
                let vh = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(vf);
                let vround = _mm256_cvtph_ps(vh);
                let eq = _mm256_cmpeq_epi32(vi, _mm256_castps_si256(vround));
                all_eq = _mm256_and_si256(all_eq, _mm256_and_si256(eq, not_nan));
                _mm_storeu_si128(h_u16.as_mut_ptr().add(blk * 8) as *mut __m128i, vh);
            }

            let exact_f16 = _mm256_movemask_epi8(all_eq) == -1;
            let mut w0_planes = [[0u8; 16]; 4];
            let mut w1_planes = [[0u8; 16]; 4];
            if exact_f16 {
                for i in 0..32usize {
                    let u0 = h_u16[2 * i];
                    let u1 = h_u16[2 * i + 1];
                    let half = i >> 4;
                    let slot = i & 15;
                    w0_planes[half][slot] = (u0 & 0xFF) as u8;
                    w0_planes[2 + half][slot] = (u0 >> 8) as u8;
                    w1_planes[half][slot] = (u1 & 0xFF) as u8;
                    w1_planes[2 + half][slot] = (u1 >> 8) as u8;
                }
            }
            Self {
                lut_f32: *lut_f32,
                w0_planes,
                w1_planes,
                exact_f16,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Length-256 Walsh-Hadamard Transform (unnormalized)
// ---------------------------------------------------------------------------

/// Scalar reference implementation of the unnormalized length-256 FWHT.
pub fn fwht256_inplace_scalar(v: &mut [f32; 256]) {
    let mut span = 1usize;
    while span < 256 {
        let step = span * 2;
        let mut base = 0usize;
        while base < 256 {
            for j in 0..span {
                let a = v[base + j];
                let b = v[base + j + span];
                v[base + j] = a + b;
                v[base + j + span] = a - b;
            }
            base += step;
        }
        span = step;
    }
}

/// Unnormalized length-256 Walsh-Hadamard transform with runtime SIMD dispatch.
#[inline]
pub fn fwht256_inplace(v: &mut [f32; 256]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability was verified at runtime above.
            unsafe { fwht256_inplace_avx2(v) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64.
        unsafe { fwht256_inplace_neon(v) };
        return;
    }
    #[allow(unreachable_code)]
    fwht256_inplace_scalar(v);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fwht256_inplace_avx2(v: &mut [f32; 256]) {
    use std::arch::x86_64::*;

    unsafe {
        let sign1 = _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
        let sign2 = _mm256_setr_ps(0.0, 0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0);
        let sign4 = _mm256_setr_ps(0.0, 0.0, 0.0, 0.0, -0.0, -0.0, -0.0, -0.0);

        let ptr = v.as_mut_ptr();

        // Pass 1: 4 blocks of 64 floats (8 YMM vectors each).
        // Performs stages 1, 2, 4 (in-lane), 8, 16, 32 (cross-vector) in registers.
        for blk in 0..4usize {
            let base = ptr.add(blk * 64);
            let mut r = [_mm256_setzero_ps(); 8];
            for i in 0..8usize {
                let mut x = _mm256_loadu_ps(base.add(i * 8));
                // Stage 1 (span = 1)
                let even = _mm256_moveldup_ps(x);
                let odd = _mm256_movehdup_ps(x);
                x = _mm256_add_ps(even, _mm256_xor_ps(odd, sign1));
                // Stage 2 (span = 2)
                let a2 = _mm256_permute_ps(x, 0b01_00_01_00);
                let b2 = _mm256_permute_ps(x, 0b11_10_11_10);
                x = _mm256_add_ps(a2, _mm256_xor_ps(b2, sign2));
                // Stage 4 (span = 4)
                let lo4 = _mm256_permute2f128_ps(x, x, 0x00);
                let hi4 = _mm256_permute2f128_ps(x, x, 0x11);
                r[i] = _mm256_add_ps(lo4, _mm256_xor_ps(hi4, sign4));
            }
            // Stage 8 (span = 8: pairs (0,1), (2,3), (4,5), (6,7))
            for i in (0..8).step_by(2) {
                let a = r[i];
                let b = r[i + 1];
                r[i] = _mm256_add_ps(a, b);
                r[i + 1] = _mm256_sub_ps(a, b);
            }
            // Stage 16 (span = 16: pairs (0,2), (1,3), (4,6), (5,7))
            for &i in &[0usize, 1, 4, 5] {
                let a = r[i];
                let b = r[i + 2];
                r[i] = _mm256_add_ps(a, b);
                r[i + 2] = _mm256_sub_ps(a, b);
            }
            // Stage 32 (span = 32: pairs (0,4), (1,5), (2,6), (3,7))
            for i in 0..4usize {
                let a = r[i];
                let b = r[i + 4];
                r[i] = _mm256_add_ps(a, b);
                r[i + 4] = _mm256_sub_ps(a, b);
            }
            for i in 0..8usize {
                _mm256_storeu_ps(base.add(i * 8), r[i]);
            }
        }

        // Pass 2: Stages 64 and 128 across the 4 blocks of 64 floats.
        for j in 0..8usize {
            let off = j * 8;
            let b0 = _mm256_loadu_ps(ptr.add(off));
            let b1 = _mm256_loadu_ps(ptr.add(64 + off));
            let b2 = _mm256_loadu_ps(ptr.add(128 + off));
            let b3 = _mm256_loadu_ps(ptr.add(192 + off));

            let t0 = _mm256_add_ps(b0, b1);
            let t1 = _mm256_sub_ps(b0, b1);
            let t2 = _mm256_add_ps(b2, b3);
            let t3 = _mm256_sub_ps(b2, b3);

            _mm256_storeu_ps(ptr.add(off), _mm256_add_ps(t0, t2));
            _mm256_storeu_ps(ptr.add(64 + off), _mm256_add_ps(t1, t3));
            _mm256_storeu_ps(ptr.add(128 + off), _mm256_sub_ps(t0, t2));
            _mm256_storeu_ps(ptr.add(192 + off), _mm256_sub_ps(t1, t3));
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn fwht256_inplace_neon(v: &mut [f32; 256]) {
    use std::arch::aarch64::*;

    unsafe {
        let ptr = v.as_mut_ptr();

        // Pass 1: 4 blocks of 64 floats (16 NEON registers each).
        for blk in 0..4usize {
            let base = ptr.add(blk * 64);
            let mut r = [vdupq_n_f32(0.0); 16];
            for i in 0..16usize {
                let x = vld1q_f32(base.add(i * 4));
                // Stage 1 (span = 1)
                let even = vuzp1q_f32(x, x);
                let odd = vuzp2q_f32(x, x);
                let sum1 = vaddq_f32(even, odd);
                let diff1 = vsubq_f32(even, odd);
                let y = vzip1q_f32(sum1, diff1);
                // Stage 2 (span = 2)
                let lo = vcombine_f32(vget_low_f32(y), vget_low_f32(y));
                let hi = vcombine_f32(vget_high_f32(y), vget_high_f32(y));
                let sum2 = vaddq_f32(lo, hi);
                let diff2 = vsubq_f32(lo, hi);
                r[i] = vcombine_f32(vget_low_f32(sum2), vget_low_f32(diff2));
            }
            // Stage 4 (span = 4)
            for i in (0..16).step_by(2) {
                let a = r[i];
                let b = r[i + 1];
                r[i] = vaddq_f32(a, b);
                r[i + 1] = vsubq_f32(a, b);
            }
            // Stage 8 (span = 8)
            for base_i in (0..16).step_by(4) {
                for j in 0..2 {
                    let a = r[base_i + j];
                    let b = r[base_i + j + 2];
                    r[base_i + j] = vaddq_f32(a, b);
                    r[base_i + j + 2] = vsubq_f32(a, b);
                }
            }
            // Stage 16 (span = 16)
            for base_i in (0..16).step_by(8) {
                for j in 0..4 {
                    let a = r[base_i + j];
                    let b = r[base_i + j + 4];
                    r[base_i + j] = vaddq_f32(a, b);
                    r[base_i + j + 4] = vsubq_f32(a, b);
                }
            }
            // Stage 32 (span = 32)
            for j in 0..8 {
                let a = r[j];
                let b = r[j + 8];
                r[j] = vaddq_f32(a, b);
                r[j + 8] = vsubq_f32(a, b);
            }
            for i in 0..16usize {
                vst1q_f32(base.add(i * 4), r[i]);
            }
        }

        // Pass 2: Stages 64 and 128 across the 4 blocks of 64 floats.
        for j in 0..16usize {
            let off = j * 4;
            let b0 = vld1q_f32(ptr.add(off));
            let b1 = vld1q_f32(ptr.add(64 + off));
            let b2 = vld1q_f32(ptr.add(128 + off));
            let b3 = vld1q_f32(ptr.add(192 + off));

            let t0 = vaddq_f32(b0, b1);
            let t1 = vsubq_f32(b0, b1);
            let t2 = vaddq_f32(b2, b3);
            let t3 = vsubq_f32(b2, b3);

            vst1q_f32(ptr.add(off), vaddq_f32(t0, t2));
            vst1q_f32(ptr.add(64 + off), vaddq_f32(t1, t3));
            vst1q_f32(ptr.add(128 + off), vsubq_f32(t0, t2));
            vst1q_f32(ptr.add(192 + off), vsubq_f32(t1, t3));
        }
    }
}

// ---------------------------------------------------------------------------
// Residual-stream R1 enter / exit (matching hyb_r1_enter / hyb_r1_exit)
// ---------------------------------------------------------------------------

/// Residual-stream R1 rotation enter: `x <- (H_256 * S_res / 16) * x`.
#[inline]
pub fn hyb_r1_enter_chunk(x: &mut [f32; 256], r1_signs: &[f32; 256]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime.
            unsafe { hyb_r1_enter_chunk_avx2(x, r1_signs) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64.
        unsafe { hyb_r1_enter_chunk_neon(x, r1_signs) };
        return;
    }
    #[allow(unreachable_code)]
    {
        for i in 0..256 {
            x[i] *= r1_signs[i];
        }
        fwht256_inplace_scalar(x);
        for v in x.iter_mut() {
            *v *= 1.0 / 16.0;
        }
    }
}

/// Residual-stream R1 rotation exit: `x <- S_res * (H_256 / 16) * x`.
#[inline]
pub fn hyb_r1_exit_chunk(x: &mut [f32; 256], r1_signs: &[f32; 256]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime.
            unsafe { hyb_r1_exit_chunk_avx2(x, r1_signs) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on aarch64.
        unsafe { hyb_r1_exit_chunk_neon(x, r1_signs) };
        return;
    }
    #[allow(unreachable_code)]
    {
        fwht256_inplace_scalar(x);
        for i in 0..256 {
            x[i] *= r1_signs[i] * (1.0 / 16.0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hyb_r1_enter_chunk_avx2(x: &mut [f32; 256], r1_signs: &[f32; 256]) {
    use std::arch::x86_64::*;
    unsafe {
        let xp = x.as_mut_ptr();
        let sp = r1_signs.as_ptr();
        for i in (0..256).step_by(8) {
            let vx = _mm256_loadu_ps(xp.add(i));
            let vs = _mm256_loadu_ps(sp.add(i));
            _mm256_storeu_ps(xp.add(i), _mm256_mul_ps(vx, vs));
        }
        fwht256_inplace_avx2(x);
        let inv16 = _mm256_set1_ps(1.0 / 16.0);
        for i in (0..256).step_by(8) {
            let vx = _mm256_loadu_ps(xp.add(i));
            _mm256_storeu_ps(xp.add(i), _mm256_mul_ps(vx, inv16));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hyb_r1_exit_chunk_avx2(x: &mut [f32; 256], r1_signs: &[f32; 256]) {
    use std::arch::x86_64::*;
    unsafe {
        fwht256_inplace_avx2(x);
        let xp = x.as_mut_ptr();
        let sp = r1_signs.as_ptr();
        let inv16 = _mm256_set1_ps(1.0 / 16.0);
        for i in (0..256).step_by(8) {
            let vx = _mm256_loadu_ps(xp.add(i));
            let vs = _mm256_loadu_ps(sp.add(i));
            let scaled = _mm256_mul_ps(_mm256_mul_ps(vx, vs), inv16);
            _mm256_storeu_ps(xp.add(i), scaled);
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn hyb_r1_enter_chunk_neon(x: &mut [f32; 256], r1_signs: &[f32; 256]) {
    use std::arch::aarch64::*;
    unsafe {
        let xp = x.as_mut_ptr();
        let sp = r1_signs.as_ptr();
        for i in (0..256).step_by(4) {
            vst1q_f32(xp.add(i), vmulq_f32(vld1q_f32(xp.add(i)), vld1q_f32(sp.add(i))));
        }
        fwht256_inplace_neon(x);
        let inv16 = vdupq_n_f32(1.0 / 16.0);
        for i in (0..256).step_by(4) {
            vst1q_f32(xp.add(i), vmulq_f32(vld1q_f32(xp.add(i)), inv16));
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn hyb_r1_exit_chunk_neon(x: &mut [f32; 256], r1_signs: &[f32; 256]) {
    use std::arch::aarch64::*;
    unsafe {
        fwht256_inplace_neon(x);
        let xp = x.as_mut_ptr();
        let sp = r1_signs.as_ptr();
        let inv16 = vdupq_n_f32(1.0 / 16.0);
        for i in (0..256).step_by(4) {
            let scaled = vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i)), vld1q_f32(sp.add(i))), inv16);
            vst1q_f32(xp.add(i), scaled);
        }
    }
}

/// Input RHT chunk helper: `dst <- H_256 * (src .* col_signs)`.
#[inline]
pub fn hyb_rht_in_chunk(dst: &mut [f32; 256], src: &[f32; 256], col_signs: &[f32; 256]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime.
            unsafe { hyb_rht_in_chunk_avx2(dst, src, col_signs) };
            return;
        }
    }
    for i in 0..256 {
        dst[i] = src[i] * col_signs[i];
    }
    fwht256_inplace(dst);
}

/// Output RHT chunk helper: `chunk <- (H_256 * chunk) .* (row_signs * scale)`.
#[inline]
pub fn hyb_rht_out_chunk_inplace(chunk: &mut [f32; 256], row_signs: &[f32; 256], scale: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified at runtime.
            unsafe { hyb_rht_out_chunk_inplace_avx2(chunk, row_signs, scale) };
            return;
        }
    }
    fwht256_inplace(chunk);
    for i in 0..256 {
        chunk[i] *= row_signs[i] * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hyb_rht_in_chunk_avx2(dst: &mut [f32; 256], src: &[f32; 256], col_signs: &[f32; 256]) {
    use std::arch::x86_64::*;
    unsafe {
        let dp = dst.as_mut_ptr();
        let xp = src.as_ptr();
        let sp = col_signs.as_ptr();
        for i in (0..256).step_by(8) {
            let vx = _mm256_loadu_ps(xp.add(i));
            let vs = _mm256_loadu_ps(sp.add(i));
            _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(vx, vs));
        }
        fwht256_inplace_avx2(dst);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hyb_rht_out_chunk_inplace_avx2(
    chunk: &mut [f32; 256],
    row_signs: &[f32; 256],
    scale: f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        fwht256_inplace_avx2(chunk);
        let yp = chunk.as_mut_ptr();
        let rp = row_signs.as_ptr();
        let vscale = _mm256_set1_ps(scale);
        for i in (0..256).step_by(8) {
            let va = _mm256_loadu_ps(yp.add(i));
            let vr = _mm256_loadu_ps(rp.add(i));
            _mm256_storeu_ps(yp.add(i), _mm256_mul_ps(_mm256_mul_ps(va, vr), vscale));
        }
    }
}

// ---------------------------------------------------------------------------
// HYB Q=5 MMA-order 16x16 tile dot-product
// ---------------------------------------------------------------------------

/// Scalar reference implementation of `hyb_q5_tile_dot_mma`.
///
/// Decodes a `16x16` HYB Q=5 tile stored in `mma.sync.aligned.m16n8k16` A-fragment
/// order and accumulates `acc[r] += sum_c W[r, c] * x_tile[c]` for `r in 0..16`.
pub fn hyb_q5_tile_dot_mma_scalar(
    words: &[u32],
    lut_f32: &[f32; 64],
    x_tile: &[f32; 16],
    acc: &mut [f32; 16],
    state_bits: u32,
    pair_bits: u32,
) {
    debug_assert!((1..=16).contains(&state_bits));
    debug_assert_eq!(words.len(), hyb_tile_words(pair_bits));
    let total_words = words.len();
    let mask = (1u64 << state_bits) - 1;

    for lane in 0..32usize {
        let group_id = lane >> 2;
        let tid = lane & 3;
        let coords = [
            (group_id, 2 * tid),
            (group_id + 8, 2 * tid),
            (group_id, 2 * tid + 8),
            (group_id + 8, 2 * tid + 8),
        ];
        for (p, &(r, c)) in coords.iter().enumerate() {
            let bit = (lane * 4 + p) * pair_bits as usize;
            let w0 = (bit / 32) % total_words;
            let w1 = (w0 + 1) % total_words;
            let shift = bit & 31;
            let combined = u64::from(words[w0]) | (u64::from(words[w1]) << 32);
            let state = ((combined >> shift) & mask) as u32;
            let h = state.wrapping_mul(HYB_HASH_MULT);
            let idx = ((h >> 5) & 31) as usize;
            let s0 = (h << 16) & 0x8000_0000;
            let s1 = h & 0x8000_0000;
            let w_0 = f32::from_bits(lut_f32[2 * idx].to_bits() ^ s0);
            let w_1 = f32::from_bits(lut_f32[2 * idx + 1].to_bits() ^ s1);
            acc[r] = w_0.mul_add(x_tile[c], acc[r]);
            acc[r] = w_1.mul_add(x_tile[c + 1], acc[r]);
        }
    }
}

/// Decodes a `16x16` HYB Q=5 MMA-swizzled tile and accumulates `W * x_tile` into
/// `acc[0..16]` directly in MMA register order without materializing a `16x16` matrix.
///
/// Supports `(L=12, B=4)` (16 words), `(L=10, B=6)` (24 words), and generic `(L, B)`.
#[inline]
pub fn hyb_q5_tile_dot_mma(
    words: &[u32],
    lut_f32: &[f32; 64],
    x_tile: &[f32; 16],
    acc: &mut [f32; 16],
    state_bits: u32,
    pair_bits: u32,
) {
    debug_assert!((1..=16).contains(&state_bits));
    debug_assert_eq!(words.len(), hyb_tile_words(pair_bits));

    #[cfg(target_arch = "x86_64")]
    {
        if (pair_bits == 4 || pair_bits == 6)
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            if std::is_x86_feature_detected!("f16c") {
                let lut = HybQ5Lut::from_f32(lut_f32);
                if lut.exact_f16 {
                    // SAFETY: AVX2+FMA+F16C verified at runtime; words.len() matches pair_bits.
                    unsafe {
                        if pair_bits == 4 {
                            hyb_q5_tile_dot_mma_b4_avx2_f16c(words, &lut, x_tile, acc, state_bits);
                        } else {
                            hyb_q5_tile_dot_mma_b6_avx2_f16c(words, &lut, x_tile, acc, state_bits);
                        }
                    }
                    return;
                }
            }
            // SAFETY: AVX2+FMA verified at runtime; words.len() matches pair_bits.
            unsafe {
                if pair_bits == 4 {
                    hyb_q5_tile_dot_mma_b4_avx2(words, lut_f32, x_tile, acc, state_bits);
                } else {
                    hyb_q5_tile_dot_mma_b6_avx2(words, lut_f32, x_tile, acc, state_bits);
                }
            }
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if pair_bits == 4 || pair_bits == 6 {
            // SAFETY: NEON is always available on aarch64.
            unsafe {
                if pair_bits == 4 {
                    hyb_q5_tile_dot_mma_b4_neon(words, lut_f32, x_tile, acc, state_bits);
                } else {
                    hyb_q5_tile_dot_mma_b6_neon(words, lut_f32, x_tile, acc, state_bits);
                }
            }
            return;
        }
    }

    hyb_q5_tile_dot_mma_scalar(words, lut_f32, x_tile, acc, state_bits, pair_bits);
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Avx2F16LutRegs {
    w0_lo0: std::arch::x86_64::__m256i,
    w0_lo1: std::arch::x86_64::__m256i,
    w0_hi0: std::arch::x86_64::__m256i,
    w0_hi1: std::arch::x86_64::__m256i,
    w1_lo0: std::arch::x86_64::__m256i,
    w1_lo1: std::arch::x86_64::__m256i,
    w1_hi0: std::arch::x86_64::__m256i,
    w1_hi1: std::arch::x86_64::__m256i,
}

#[cfg(target_arch = "x86_64")]
impl Avx2F16LutRegs {
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn load(lut: &HybQ5Lut) -> Self {
        use std::arch::x86_64::*;
        unsafe {
            let bcast = |plane: &[u8; 16]| -> __m256i {
                _mm256_broadcastsi128_si256(_mm_loadu_si128(plane.as_ptr() as *const __m128i))
            };
            Self {
                w0_lo0: bcast(&lut.w0_planes[0]),
                w0_lo1: bcast(&lut.w0_planes[1]),
                w0_hi0: bcast(&lut.w0_planes[2]),
                w0_hi1: bcast(&lut.w0_planes[3]),
                w1_lo0: bcast(&lut.w1_planes[0]),
                w1_lo1: bcast(&lut.w1_planes[1]),
                w1_hi0: bcast(&lut.w1_planes[2]),
                w1_hi1: bcast(&lut.w1_planes[3]),
            }
        }
    }
}

/// Cyclic left-shift of 8 `u32` lanes by 1 (`[v1, v2, v3, v4, v5, v6, v7, v0]`) with zero mask regs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_rot1_epi32(v: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let swap = _mm256_permute2x128_si256::<0x01>(v, v);
    _mm256_alignr_epi8::<4>(swap, v)
}

/// Loads 16 `u32` words (`B=4` tile) and deinterleaves into `(w_even, w_odd, w_next)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_load_deinterleave_b4(
    words_ptr: *const u32,
) -> (
    std::arch::x86_64::__m256i,
    std::arch::x86_64::__m256i,
    std::arch::x86_64::__m256i,
) {
    use std::arch::x86_64::*;
    unsafe {
        let v0 = _mm256_loadu_ps(words_ptr as *const f32);
        let v1 = _mm256_loadu_ps(words_ptr.add(8) as *const f32);
        let w_even = _mm256_permute4x64_epi64(
            _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(v0, v1)),
            0b11_01_10_00,
        );
        let w_odd = _mm256_permute4x64_epi64(
            _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(v0, v1)),
            0b11_01_10_00,
        );
        let w_next = avx2_rot1_epi32(w_even);
        (w_even, w_odd, w_next)
    }
}

/// Loads 24 `u32` words (`B=6` tile) via 3 vector loads and deinterleaves in-register into
/// `w0[g] = words[3g]`, `w1[g] = words[3g+1]`, `w2[g] = words[3g+2]`, `w3[g] = w0[(g+1)&7]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_load_deinterleave_b6(
    words_ptr: *const u32,
) -> (
    std::arch::x86_64::__m256i,
    std::arch::x86_64::__m256i,
    std::arch::x86_64::__m256i,
    std::arch::x86_64::__m256i,
) {
    use std::arch::x86_64::*;
    unsafe {
        let v0 = _mm256_loadu_si256(words_ptr as *const __m256i);
        let v1 = _mm256_loadu_si256(words_ptr.add(8) as *const __m256i);
        let v2 = _mm256_loadu_si256(words_ptr.add(16) as *const __m256i);

        let p0 = _mm256_permutevar8x32_epi32(v0, _mm256_setr_epi32(0, 3, 6, 2, 5, 1, 4, 7));
        let p1 = _mm256_permutevar8x32_epi32(v1, _mm256_setr_epi32(2, 5, 0, 1, 4, 7, 3, 6));
        let p2 = _mm256_permutevar8x32_epi32(v2, _mm256_setr_epi32(1, 4, 0, 3, 6, 7, 2, 5));

        let w0 = _mm256_blend_epi32::<0b1100_0000>(_mm256_blend_epi32::<0b0011_1000>(p0, p1), p2);

        let u1_t =
            _mm256_blend_epi32::<0b0001_1100>(_mm256_blend_epi32::<0b0000_0011>(p0, p1), p2);
        let w1 = _mm256_alignr_epi8::<4>(u1_t, _mm256_permute2x128_si256::<0x01>(u1_t, u1_t));

        let u2_t =
            _mm256_blend_epi32::<0b0010_0011>(_mm256_blend_epi32::<0b1100_0100>(p0, p1), p2);
        let w2 = _mm256_permutevar8x32_epi32(u2_t, _mm256_setr_epi32(3, 4, 2, 6, 7, 0, 1, 5));

        let w3 = avx2_rot1_epi32(w0);
        (w0, w1, w2, w3)
    }
}

/// Decodes 32 `Q=5` trellis states `(st0, st1, st2, st3)` into four lane-packed `(8xf32, 8xf32)`
/// column vectors `(col_c0, col_c0_p1, col_c1, col_c1_p1)` using zero-gather `vpshufb` + `F16C`.
///
/// Lane-packed row mapping:
/// - `lane0` holds rows `[0, 1, 2, 3, 8, 9, 10, 11]`
/// - `lane1` holds rows `[4, 5, 6, 7, 12, 13, 14, 15]`
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
#[allow(clippy::type_complexity)]
unsafe fn avx2_decode_quad32_cols_f16c(
    st0: std::arch::x86_64::__m256i,
    st1: std::arch::x86_64::__m256i,
    st2: std::arch::x86_64::__m256i,
    st3: std::arch::x86_64::__m256i,
    lut: &Avx2F16LutRegs,
) -> (
    (std::arch::x86_64::__m256, std::arch::x86_64::__m256),
    (std::arch::x86_64::__m256, std::arch::x86_64::__m256),
    (std::arch::x86_64::__m256, std::arch::x86_64::__m256),
    (std::arch::x86_64::__m256, std::arch::x86_64::__m256),
) {
    use std::arch::x86_64::*;
    let hash_mult = _mm256_set1_epi32(HYB_HASH_MULT as i32);
    let m_ffff = _mm256_set1_epi32(0x0000_FFFF);
    let m_8000 = _mm256_set1_epi16(-0x8000i16);
    let m_001f = _mm256_set1_epi16(0x001F);

    let h0 = _mm256_mullo_epi32(st0, hash_mult);
    let h1 = _mm256_mullo_epi32(st1, hash_mult);
    let h2 = _mm256_mullo_epi32(st2, hash_mult);
    let h3 = _mm256_mullo_epi32(st3, hash_mult);

    // Bit 31 of i32 -> bit 15 of i16 via signed saturation (exact sign-bit preservation).
    let sign1_01 = _mm256_and_si256(_mm256_packs_epi32(h0, h1), m_8000);
    let sign1_23 = _mm256_and_si256(_mm256_packs_epi32(h2, h3), m_8000);

    // Unsigned pack of masked low-16 bits preserves bit 15 (sign0) and bits 5..=9 (idx).
    let lo16_01 = _mm256_packus_epi32(_mm256_and_si256(h0, m_ffff), _mm256_and_si256(h1, m_ffff));
    let lo16_23 = _mm256_packus_epi32(_mm256_and_si256(h2, m_ffff), _mm256_and_si256(h3, m_ffff));

    let sign0_01 = _mm256_and_si256(lo16_01, m_8000);
    let sign0_23 = _mm256_and_si256(lo16_23, m_8000);

    let idx5_01 = _mm256_and_si256(_mm256_srli_epi16(lo16_01, 5), m_001f);
    let idx5_23 = _mm256_and_si256(_mm256_srli_epi16(lo16_23, 5), m_001f);

    // Pack all 32 5-bit indices into one 32-byte control vector:
    // idx + 0x70 has bit 7 == 0 (low nibble == idx) iff idx < 16, and bit 7 == 1 iff idx >= 16.
    // XOR with 0x80 flips bit 7 and leaves low nibble == idx - 16 for idx in 16..31.
    let c0 = _mm256_add_epi8(_mm256_packus_epi16(idx5_01, idx5_23), _mm256_set1_epi8(0x70));
    let c1 = _mm256_xor_si256(c0, _mm256_set1_epi8(-128i8));

    let w0_lo = _mm256_or_si256(
        _mm256_shuffle_epi8(lut.w0_lo0, c0),
        _mm256_shuffle_epi8(lut.w0_lo1, c1),
    );
    let w0_hi = _mm256_or_si256(
        _mm256_shuffle_epi8(lut.w0_hi0, c0),
        _mm256_shuffle_epi8(lut.w0_hi1, c1),
    );
    let w0_u16_01 = _mm256_xor_si256(_mm256_unpacklo_epi8(w0_lo, w0_hi), sign0_01);
    let w0_u16_23 = _mm256_xor_si256(_mm256_unpackhi_epi8(w0_lo, w0_hi), sign0_23);

    let w1_lo = _mm256_or_si256(
        _mm256_shuffle_epi8(lut.w1_lo0, c0),
        _mm256_shuffle_epi8(lut.w1_lo1, c1),
    );
    let w1_hi = _mm256_or_si256(
        _mm256_shuffle_epi8(lut.w1_hi0, c0),
        _mm256_shuffle_epi8(lut.w1_hi1, c1),
    );
    let w1_u16_01 = _mm256_xor_si256(_mm256_unpacklo_epi8(w1_lo, w1_hi), sign1_01);
    let w1_u16_23 = _mm256_xor_si256(_mm256_unpackhi_epi8(w1_lo, w1_hi), sign1_23);

    let col_c0 = (
        _mm256_cvtph_ps(_mm256_castsi256_si128(w0_u16_01)),
        _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(w0_u16_01)),
    );
    let col_c0_p1 = (
        _mm256_cvtph_ps(_mm256_castsi256_si128(w1_u16_01)),
        _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(w1_u16_01)),
    );
    let col_c1 = (
        _mm256_cvtph_ps(_mm256_castsi256_si128(w0_u16_23)),
        _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(w0_u16_23)),
    );
    let col_c1_p1 = (
        _mm256_cvtph_ps(_mm256_castsi256_si128(w1_u16_23)),
        _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(w1_u16_23)),
    );
    (col_c0, col_c0_p1, col_c1, col_c1_p1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn avx2_decode_quad32_fma_f16c(
    st0: std::arch::x86_64::__m256i,
    st1: std::arch::x86_64::__m256i,
    st2: std::arch::x86_64::__m256i,
    st3: std::arch::x86_64::__m256i,
    lut: &Avx2F16LutRegs,
    x0: f32,
    x1: f32,
    x2: f32,
    x3: f32,
    mut acc_lane0: std::arch::x86_64::__m256,
    mut acc_lane1: std::arch::x86_64::__m256,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    unsafe {
        let (c0, c0_p1, c1, c1_p1) = avx2_decode_quad32_cols_f16c(st0, st1, st2, st3, lut);
        let vx0 = _mm256_set1_ps(x0);
        acc_lane0 = _mm256_fmadd_ps(c0.0, vx0, acc_lane0);
        acc_lane1 = _mm256_fmadd_ps(c0.1, vx0, acc_lane1);

        let vx1 = _mm256_set1_ps(x1);
        acc_lane0 = _mm256_fmadd_ps(c0_p1.0, vx1, acc_lane0);
        acc_lane1 = _mm256_fmadd_ps(c0_p1.1, vx1, acc_lane1);

        let vx2 = _mm256_set1_ps(x2);
        acc_lane0 = _mm256_fmadd_ps(c1.0, vx2, acc_lane0);
        acc_lane1 = _mm256_fmadd_ps(c1.1, vx2, acc_lane1);

        let vx3 = _mm256_set1_ps(x3);
        acc_lane0 = _mm256_fmadd_ps(c1_p1.0, vx3, acc_lane0);
        acc_lane1 = _mm256_fmadd_ps(c1_p1.1, vx3, acc_lane1);

        (acc_lane0, acc_lane1)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn avx2_tile_b4_step_f16c(
    words_ptr: *const u32,
    lut: &Avx2F16LutRegs,
    x_tile: &[f32; 16],
    mut acc_lane0: std::arch::x86_64::__m256,
    mut acc_lane1: std::arch::x86_64::__m256,
    state_mask: std::arch::x86_64::__m256i,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    unsafe {
        let (w_even, w_odd, w_next) = avx2_load_deinterleave_b4(words_ptr);
        let s16 = _mm256_or_si256(_mm256_srli_epi32(w_even, 16), _mm256_slli_epi32(w_odd, 16));
        let s48 = _mm256_or_si256(_mm256_srli_epi32(w_odd, 16), _mm256_slli_epi32(w_next, 16));

        macro_rules! step_win {
            ($win:expr, $c0:expr, $c1:expr) => {{
                let st0 = _mm256_and_si256($win, state_mask);
                let st1 = _mm256_and_si256(_mm256_srli_epi32($win, 4), state_mask);
                let st2 = _mm256_and_si256(_mm256_srli_epi32($win, 8), state_mask);
                let st3 = _mm256_and_si256(_mm256_srli_epi32($win, 12), state_mask);
                let (l0, l1) = avx2_decode_quad32_fma_f16c(
                    st0,
                    st1,
                    st2,
                    st3,
                    lut,
                    x_tile[$c0],
                    x_tile[$c0 + 1],
                    x_tile[$c1],
                    x_tile[$c1 + 1],
                    acc_lane0,
                    acc_lane1,
                );
                acc_lane0 = l0;
                acc_lane1 = l1;
            }};
        }

        step_win!(w_even, 0, 8);
        step_win!(s16, 2, 10);
        step_win!(w_odd, 4, 12);
        step_win!(s48, 6, 14);
        (acc_lane0, acc_lane1)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn avx2_tile_b6_step_f16c(
    words_ptr: *const u32,
    lut: &Avx2F16LutRegs,
    x_tile: &[f32; 16],
    mut acc_lane0: std::arch::x86_64::__m256,
    mut acc_lane1: std::arch::x86_64::__m256,
    state_mask: std::arch::x86_64::__m256i,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    unsafe {
        let (w0, w1, w2, w3) = avx2_load_deinterleave_b6(words_ptr);

        {
            let st0 = _mm256_and_si256(w0, state_mask);
            let st1 = _mm256_and_si256(_mm256_srli_epi32(w0, 6), state_mask);
            let st2 = _mm256_and_si256(_mm256_srli_epi32(w0, 12), state_mask);
            let st3 = _mm256_and_si256(
                _mm256_or_si256(_mm256_srli_epi32(w0, 18), _mm256_slli_epi32(w1, 14)),
                state_mask,
            );
            let (l0, l1) = avx2_decode_quad32_fma_f16c(
                st0, st1, st2, st3, lut, x_tile[0], x_tile[1], x_tile[8], x_tile[9], acc_lane0,
                acc_lane1,
            );
            acc_lane0 = l0;
            acc_lane1 = l1;
        }

        {
            let b24 = _mm256_or_si256(_mm256_srli_epi32(w0, 24), _mm256_slli_epi32(w1, 8));
            let st0 = _mm256_and_si256(b24, state_mask);
            let st1 = _mm256_and_si256(_mm256_srli_epi32(b24, 6), state_mask);
            let st2 = _mm256_and_si256(_mm256_srli_epi32(w1, 4), state_mask);
            let st3 = _mm256_and_si256(_mm256_srli_epi32(w1, 10), state_mask);
            let (l0, l1) = avx2_decode_quad32_fma_f16c(
                st0,
                st1,
                st2,
                st3,
                lut,
                x_tile[2],
                x_tile[3],
                x_tile[10],
                x_tile[11],
                acc_lane0,
                acc_lane1,
            );
            acc_lane0 = l0;
            acc_lane1 = l1;
        }

        {
            let b48 = _mm256_or_si256(_mm256_srli_epi32(w1, 16), _mm256_slli_epi32(w2, 16));
            let st0 = _mm256_and_si256(b48, state_mask);
            let st1 = _mm256_and_si256(_mm256_srli_epi32(b48, 6), state_mask);
            let st2 = _mm256_and_si256(_mm256_srli_epi32(b48, 12), state_mask);
            let st3 = _mm256_and_si256(_mm256_srli_epi32(w2, 2), state_mask);
            let (l0, l1) = avx2_decode_quad32_fma_f16c(
                st0,
                st1,
                st2,
                st3,
                lut,
                x_tile[4],
                x_tile[5],
                x_tile[12],
                x_tile[13],
                acc_lane0,
                acc_lane1,
            );
            acc_lane0 = l0;
            acc_lane1 = l1;
        }

        {
            let b72 = _mm256_or_si256(_mm256_srli_epi32(w2, 8), _mm256_slli_epi32(w3, 24));
            let st0 = _mm256_and_si256(b72, state_mask);
            let st1 = _mm256_and_si256(_mm256_srli_epi32(b72, 6), state_mask);
            let st2 = _mm256_and_si256(_mm256_srli_epi32(b72, 12), state_mask);
            let st3 = _mm256_and_si256(
                _mm256_or_si256(_mm256_srli_epi32(w2, 26), _mm256_slli_epi32(w3, 6)),
                state_mask,
            );
            let (l0, l1) = avx2_decode_quad32_fma_f16c(
                st0,
                st1,
                st2,
                st3,
                lut,
                x_tile[6],
                x_tile[7],
                x_tile[14],
                x_tile[15],
                acc_lane0,
                acc_lane1,
            );
            acc_lane0 = l0;
            acc_lane1 = l1;
        }

        (acc_lane0, acc_lane1)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn hyb_q5_tile_dot_mma_b4_avx2_f16c(
    words: &[u32],
    lut: &HybQ5Lut,
    x_tile: &[f32; 16],
    acc: &mut [f32; 16],
    state_bits: u32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let lut_regs = Avx2F16LutRegs::load(lut);
        let state_mask = _mm256_set1_epi32(((1u32 << state_bits) - 1) as i32);
        let a_lo = _mm256_loadu_ps(acc.as_ptr());
        let a_hi = _mm256_loadu_ps(acc.as_ptr().add(8));
        let acc_lane0 = _mm256_permute2f128_ps::<0x20>(a_lo, a_hi);
        let acc_lane1 = _mm256_permute2f128_ps::<0x31>(a_lo, a_hi);
        let (acc_lane0, acc_lane1) =
            avx2_tile_b4_step_f16c(words.as_ptr(), &lut_regs, x_tile, acc_lane0, acc_lane1, state_mask);
        _mm256_storeu_ps(acc.as_mut_ptr(), _mm256_permute2f128_ps::<0x20>(acc_lane0, acc_lane1));
        _mm256_storeu_ps(
            acc.as_mut_ptr().add(8),
            _mm256_permute2f128_ps::<0x31>(acc_lane0, acc_lane1),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn hyb_q5_tile_dot_mma_b6_avx2_f16c(
    words: &[u32],
    lut: &HybQ5Lut,
    x_tile: &[f32; 16],
    acc: &mut [f32; 16],
    state_bits: u32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let lut_regs = Avx2F16LutRegs::load(lut);
        let state_mask = _mm256_set1_epi32(((1u32 << state_bits) - 1) as i32);
        let a_lo = _mm256_loadu_ps(acc.as_ptr());
        let a_hi = _mm256_loadu_ps(acc.as_ptr().add(8));
        let acc_lane0 = _mm256_permute2f128_ps::<0x20>(a_lo, a_hi);
        let acc_lane1 = _mm256_permute2f128_ps::<0x31>(a_lo, a_hi);
        let (acc_lane0, acc_lane1) =
            avx2_tile_b6_step_f16c(words.as_ptr(), &lut_regs, x_tile, acc_lane0, acc_lane1, state_mask);
        _mm256_storeu_ps(acc.as_mut_ptr(), _mm256_permute2f128_ps::<0x20>(acc_lane0, acc_lane1));
        _mm256_storeu_ps(
            acc.as_mut_ptr().add(8),
            _mm256_permute2f128_ps::<0x31>(acc_lane0, acc_lane1),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn avx2_decode_and_fma_8(
    states: std::arch::x86_64::__m256i,
    lut_ptr: *const f32,
    x0: f32,
    x1: f32,
    acc: std::arch::x86_64::__m256,
    hash_mult: std::arch::x86_64::__m256i,
    idx_mask: std::arch::x86_64::__m256i,
    sign_bit: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    unsafe {
        let h = _mm256_mullo_epi32(states, hash_mult);
        let idx = _mm256_and_si256(_mm256_srli_epi32(h, 5), idx_mask);
        let w0_mag = _mm256_i32gather_ps::<8>(lut_ptr, idx);
        let w1_mag = _mm256_i32gather_ps::<8>(lut_ptr.add(1), idx);
        let s0 = _mm256_and_si256(_mm256_slli_epi32(h, 16), sign_bit);
        let s1 = _mm256_and_si256(h, sign_bit);
        let w0 = _mm256_xor_ps(w0_mag, _mm256_castsi256_ps(s0));
        let w1 = _mm256_xor_ps(w1_mag, _mm256_castsi256_ps(s1));
        let acc = _mm256_fmadd_ps(w0, _mm256_set1_ps(x0), acc);
        _mm256_fmadd_ps(w1, _mm256_set1_ps(x1), acc)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn avx2_tile_b4_step(
    words_ptr: *const u32,
    lut_ptr: *const f32,
    x_tile: &[f32; 16],
    mut acc_lo: std::arch::x86_64::__m256,
    mut acc_hi: std::arch::x86_64::__m256,
    state_mask: std::arch::x86_64::__m256i,
    hash_mult: std::arch::x86_64::__m256i,
    idx_mask: std::arch::x86_64::__m256i,
    sign_bit: std::arch::x86_64::__m256i,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;

    unsafe {
        let (w_even, w_odd, w_next) = avx2_load_deinterleave_b4(words_ptr);
        let s16 = _mm256_or_si256(_mm256_srli_epi32(w_even, 16), _mm256_slli_epi32(w_odd, 16));
        let s48 = _mm256_or_si256(_mm256_srli_epi32(w_odd, 16), _mm256_slli_epi32(w_next, 16));

        macro_rules! step_win {
            ($win:expr, $c0:expr, $c1:expr) => {{
                let st0 = _mm256_and_si256($win, state_mask);
                let st1 = _mm256_and_si256(_mm256_srli_epi32($win, 4), state_mask);
                let st2 = _mm256_and_si256(_mm256_srli_epi32($win, 8), state_mask);
                let st3 = _mm256_and_si256(_mm256_srli_epi32($win, 12), state_mask);
                acc_lo = avx2_decode_and_fma_8(st0, lut_ptr, x_tile[$c0], x_tile[$c0 + 1], acc_lo, hash_mult, idx_mask, sign_bit);
                acc_hi = avx2_decode_and_fma_8(st1, lut_ptr, x_tile[$c0], x_tile[$c0 + 1], acc_hi, hash_mult, idx_mask, sign_bit);
                acc_lo = avx2_decode_and_fma_8(st2, lut_ptr, x_tile[$c1], x_tile[$c1 + 1], acc_lo, hash_mult, idx_mask, sign_bit);
                acc_hi = avx2_decode_and_fma_8(st3, lut_ptr, x_tile[$c1], x_tile[$c1 + 1], acc_hi, hash_mult, idx_mask, sign_bit);
            }};
        }

        step_win!(w_even, 0, 8);
        step_win!(s16, 2, 10);
        step_win!(w_odd, 4, 12);
        step_win!(s48, 6, 14);

        (acc_lo, acc_hi)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn avx2_tile_b6_step(
    words_ptr: *const u32,
    lut_ptr: *const f32,
    x_tile: &[f32; 16],
    mut acc_lo: std::arch::x86_64::__m256,
    mut acc_hi: std::arch::x86_64::__m256,
    state_mask: std::arch::x86_64::__m256i,
    hash_mult: std::arch::x86_64::__m256i,
    idx_mask: std::arch::x86_64::__m256i,
    sign_bit: std::arch::x86_64::__m256i,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;

    unsafe {
        let (w0, w1, w2, w3) = avx2_load_deinterleave_b6(words_ptr);

        // tid = 0: bit offsets 0, 6, 12, 18 -> cols (0,1) and (8,9)
        {
            let st0 = _mm256_and_si256(w0, state_mask);
            let st1 = _mm256_and_si256(_mm256_srli_epi32(w0, 6), state_mask);
            let st2 = _mm256_and_si256(_mm256_srli_epi32(w0, 12), state_mask);
            let st3 = _mm256_and_si256(
                _mm256_or_si256(_mm256_srli_epi32(w0, 18), _mm256_slli_epi32(w1, 14)),
                state_mask,
            );
            acc_lo = avx2_decode_and_fma_8(st0, lut_ptr, x_tile[0], x_tile[1], acc_lo, hash_mult, idx_mask, sign_bit);
            acc_hi = avx2_decode_and_fma_8(st1, lut_ptr, x_tile[0], x_tile[1], acc_hi, hash_mult, idx_mask, sign_bit);
            acc_lo = avx2_decode_and_fma_8(st2, lut_ptr, x_tile[8], x_tile[9], acc_lo, hash_mult, idx_mask, sign_bit);
            acc_hi = avx2_decode_and_fma_8(st3, lut_ptr, x_tile[8], x_tile[9], acc_hi, hash_mult, idx_mask, sign_bit);
        }

        // tid = 1: bit offsets 24, 30, 36, 42 -> cols (2,3) and (10,11)
        {
            let b24 = _mm256_or_si256(_mm256_srli_epi32(w0, 24), _mm256_slli_epi32(w1, 8));
            let st0 = _mm256_and_si256(b24, state_mask);
            let st1 = _mm256_and_si256(_mm256_srli_epi32(b24, 6), state_mask);
            let st2 = _mm256_and_si256(_mm256_srli_epi32(w1, 4), state_mask);
            let st3 = _mm256_and_si256(_mm256_srli_epi32(w1, 10), state_mask);
            acc_lo = avx2_decode_and_fma_8(st0, lut_ptr, x_tile[2], x_tile[3], acc_lo, hash_mult, idx_mask, sign_bit);
            acc_hi = avx2_decode_and_fma_8(st1, lut_ptr, x_tile[2], x_tile[3], acc_hi, hash_mult, idx_mask, sign_bit);
            acc_lo = avx2_decode_and_fma_8(st2, lut_ptr, x_tile[10], x_tile[11], acc_lo, hash_mult, idx_mask, sign_bit);
            acc_hi = avx2_decode_and_fma_8(st3, lut_ptr, x_tile[10], x_tile[11], acc_hi, hash_mult, idx_mask, sign_bit);
        }

        // tid = 2: bit offsets 48, 54, 60, 66 -> cols (4,5) and (12,13)
        {
            let b48 = _mm256_or_si256(_mm256_srli_epi32(w1, 16), _mm256_slli_epi32(w2, 16));
            let st0 = _mm256_and_si256(b48, state_mask);
            let st1 = _mm256_and_si256(_mm256_srli_epi32(b48, 6), state_mask);
            let st2 = _mm256_and_si256(_mm256_srli_epi32(b48, 12), state_mask);
            let st3 = _mm256_and_si256(_mm256_srli_epi32(w2, 2), state_mask);
            acc_lo = avx2_decode_and_fma_8(st0, lut_ptr, x_tile[4], x_tile[5], acc_lo, hash_mult, idx_mask, sign_bit);
            acc_hi = avx2_decode_and_fma_8(st1, lut_ptr, x_tile[4], x_tile[5], acc_hi, hash_mult, idx_mask, sign_bit);
            acc_lo = avx2_decode_and_fma_8(st2, lut_ptr, x_tile[12], x_tile[13], acc_lo, hash_mult, idx_mask, sign_bit);
            acc_hi = avx2_decode_and_fma_8(st3, lut_ptr, x_tile[12], x_tile[13], acc_hi, hash_mult, idx_mask, sign_bit);
        }

        // tid = 3: bit offsets 72, 78, 84, 90 -> cols (6,7) and (14,15)
        {
            let b72 = _mm256_or_si256(_mm256_srli_epi32(w2, 8), _mm256_slli_epi32(w3, 24));
            let st0 = _mm256_and_si256(b72, state_mask);
            let st1 = _mm256_and_si256(_mm256_srli_epi32(b72, 6), state_mask);
            let st2 = _mm256_and_si256(_mm256_srli_epi32(b72, 12), state_mask);
            let st3 = _mm256_and_si256(
                _mm256_or_si256(_mm256_srli_epi32(w2, 26), _mm256_slli_epi32(w3, 6)),
                state_mask,
            );
            acc_lo = avx2_decode_and_fma_8(st0, lut_ptr, x_tile[6], x_tile[7], acc_lo, hash_mult, idx_mask, sign_bit);
            acc_hi = avx2_decode_and_fma_8(st1, lut_ptr, x_tile[6], x_tile[7], acc_hi, hash_mult, idx_mask, sign_bit);
            acc_lo = avx2_decode_and_fma_8(st2, lut_ptr, x_tile[14], x_tile[15], acc_lo, hash_mult, idx_mask, sign_bit);
            acc_hi = avx2_decode_and_fma_8(st3, lut_ptr, x_tile[14], x_tile[15], acc_hi, hash_mult, idx_mask, sign_bit);
        }

        (acc_lo, acc_hi)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hyb_q5_tile_dot_mma_b4_avx2(
    words: &[u32],
    lut_f32: &[f32; 64],
    x_tile: &[f32; 16],
    acc: &mut [f32; 16],
    state_bits: u32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let state_mask = _mm256_set1_epi32(((1u32 << state_bits) - 1) as i32);
        let hash_mult = _mm256_set1_epi32(HYB_HASH_MULT as i32);
        let idx_mask = _mm256_set1_epi32(31);
        let sign_bit = _mm256_set1_epi32(0x8000_0000u32 as i32);

        let acc_lo = _mm256_loadu_ps(acc.as_ptr());
        let acc_hi = _mm256_loadu_ps(acc.as_ptr().add(8));
        let (acc_lo, acc_hi) = avx2_tile_b4_step(
            words.as_ptr(),
            lut_f32.as_ptr(),
            x_tile,
            acc_lo,
            acc_hi,
            state_mask,
            hash_mult,
            idx_mask,
            sign_bit,
        );
        _mm256_storeu_ps(acc.as_mut_ptr(), acc_lo);
        _mm256_storeu_ps(acc.as_mut_ptr().add(8), acc_hi);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hyb_q5_tile_dot_mma_b6_avx2(
    words: &[u32],
    lut_f32: &[f32; 64],
    x_tile: &[f32; 16],
    acc: &mut [f32; 16],
    state_bits: u32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let state_mask = _mm256_set1_epi32(((1u32 << state_bits) - 1) as i32);
        let hash_mult = _mm256_set1_epi32(HYB_HASH_MULT as i32);
        let idx_mask = _mm256_set1_epi32(31);
        let sign_bit = _mm256_set1_epi32(0x8000_0000u32 as i32);

        let acc_lo = _mm256_loadu_ps(acc.as_ptr());
        let acc_hi = _mm256_loadu_ps(acc.as_ptr().add(8));
        let (acc_lo, acc_hi) = avx2_tile_b6_step(
            words.as_ptr(),
            lut_f32.as_ptr(),
            x_tile,
            acc_lo,
            acc_hi,
            state_mask,
            hash_mult,
            idx_mask,
            sign_bit,
        );
        _mm256_storeu_ps(acc.as_mut_ptr(), acc_lo);
        _mm256_storeu_ps(acc.as_mut_ptr().add(8), acc_hi);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn neon_decode_and_fma_4(
    states: std::arch::aarch64::uint32x4_t,
    lut_f32: &[f32; 64],
    x0: f32,
    x1: f32,
    acc: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        let h = vmulq_u32(states, vdupq_n_u32(HYB_HASH_MULT));
        let mut h_arr = [0u32; 4];
        vst1q_u32(h_arr.as_mut_ptr(), h);

        let mut w0_arr = [0.0f32; 4];
        let mut w1_arr = [0.0f32; 4];
        for i in 0..4 {
            let hi = h_arr[i];
            let idx = ((hi >> 5) & 31) as usize;
            let s0 = (hi << 16) & 0x8000_0000;
            let s1 = hi & 0x8000_0000;
            w0_arr[i] = f32::from_bits(lut_f32[2 * idx].to_bits() ^ s0);
            w1_arr[i] = f32::from_bits(lut_f32[2 * idx + 1].to_bits() ^ s1);
        }
        let w0 = vld1q_f32(w0_arr.as_ptr());
        let w1 = vld1q_f32(w1_arr.as_ptr());
        let acc = vfmaq_n_f32(acc, w0, x0);
        vfmaq_n_f32(acc, w1, x1)
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn hyb_q5_tile_dot_mma_b4_neon(
    words: &[u32],
    lut_f32: &[f32; 64],
    x_tile: &[f32; 16],
    acc: &mut [f32; 16],
    state_bits: u32,
) {
    use std::arch::aarch64::*;
    unsafe {
        let state_mask = vdupq_n_u32((1u32 << state_bits) - 1);

        for half in 0..2usize {
            let g0 = half * 4;
            let w_even_arr = [
                words[2 * g0],
                words[2 * (g0 + 1)],
                words[2 * (g0 + 2)],
                words[2 * (g0 + 3)],
            ];
            let w_odd_arr = [
                words[2 * g0 + 1],
                words[2 * (g0 + 1) + 1],
                words[2 * (g0 + 2) + 1],
                words[2 * (g0 + 3) + 1],
            ];
            let w_next_arr = [
                words[(2 * (g0 + 1)) % 16],
                words[(2 * (g0 + 2)) % 16],
                words[(2 * (g0 + 3)) % 16],
                words[(2 * (g0 + 4)) % 16],
            ];
            let w_even = vld1q_u32(w_even_arr.as_ptr());
            let w_odd = vld1q_u32(w_odd_arr.as_ptr());
            let w_next = vld1q_u32(w_next_arr.as_ptr());
            let s16 = vorrq_u32(vshrq_n_u32::<16>(w_even), vshlq_n_u32::<16>(w_odd));
            let s48 = vorrq_u32(vshrq_n_u32::<16>(w_odd), vshlq_n_u32::<16>(w_next));

            let mut acc_lo = vld1q_f32(acc.as_ptr().add(g0));
            let mut acc_hi = vld1q_f32(acc.as_ptr().add(g0 + 8));

            let windows = [w_even, s16, w_odd, s48];
            for (tid, &win) in windows.iter().enumerate() {
                let c0 = 2 * tid;
                let c1 = c0 + 8;
                let st0 = vandq_u32(win, state_mask);
                let st1 = vandq_u32(vshrq_n_u32::<4>(win), state_mask);
                let st2 = vandq_u32(vshrq_n_u32::<8>(win), state_mask);
                let st3 = vandq_u32(vshrq_n_u32::<12>(win), state_mask);
                acc_lo = neon_decode_and_fma_4(st0, lut_f32, x_tile[c0], x_tile[c0 + 1], acc_lo);
                acc_hi = neon_decode_and_fma_4(st1, lut_f32, x_tile[c0], x_tile[c0 + 1], acc_hi);
                acc_lo = neon_decode_and_fma_4(st2, lut_f32, x_tile[c1], x_tile[c1 + 1], acc_lo);
                acc_hi = neon_decode_and_fma_4(st3, lut_f32, x_tile[c1], x_tile[c1 + 1], acc_hi);
            }

            vst1q_f32(acc.as_mut_ptr().add(g0), acc_lo);
            vst1q_f32(acc.as_mut_ptr().add(g0 + 8), acc_hi);
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn hyb_q5_tile_dot_mma_b6_neon(
    words: &[u32],
    lut_f32: &[f32; 64],
    x_tile: &[f32; 16],
    acc: &mut [f32; 16],
    state_bits: u32,
) {
    use std::arch::aarch64::*;
    unsafe {
        let state_mask = vdupq_n_u32((1u32 << state_bits) - 1);

        for half in 0..2usize {
            let g0 = half * 4;
            let w0_arr = [words[3 * g0], words[3 * (g0 + 1)], words[3 * (g0 + 2)], words[3 * (g0 + 3)]];
            let w1_arr = [words[3 * g0 + 1], words[3 * (g0 + 1) + 1], words[3 * (g0 + 2) + 1], words[3 * (g0 + 3) + 1]];
            let w2_arr = [words[3 * g0 + 2], words[3 * (g0 + 1) + 2], words[3 * (g0 + 2) + 2], words[3 * (g0 + 3) + 2]];
            let w3_arr = [
                words[(3 * (g0 + 1)) % 24],
                words[(3 * (g0 + 2)) % 24],
                words[(3 * (g0 + 3)) % 24],
                words[(3 * (g0 + 4)) % 24],
            ];
            let w0 = vld1q_u32(w0_arr.as_ptr());
            let w1 = vld1q_u32(w1_arr.as_ptr());
            let w2 = vld1q_u32(w2_arr.as_ptr());
            let w3 = vld1q_u32(w3_arr.as_ptr());

            let mut acc_lo = vld1q_f32(acc.as_ptr().add(g0));
            let mut acc_hi = vld1q_f32(acc.as_ptr().add(g0 + 8));

            {
                let st0 = vandq_u32(w0, state_mask);
                let st1 = vandq_u32(vshrq_n_u32::<6>(w0), state_mask);
                let st2 = vandq_u32(vshrq_n_u32::<12>(w0), state_mask);
                let st3 = vandq_u32(vorrq_u32(vshrq_n_u32::<18>(w0), vshlq_n_u32::<14>(w1)), state_mask);
                acc_lo = neon_decode_and_fma_4(st0, lut_f32, x_tile[0], x_tile[1], acc_lo);
                acc_hi = neon_decode_and_fma_4(st1, lut_f32, x_tile[0], x_tile[1], acc_hi);
                acc_lo = neon_decode_and_fma_4(st2, lut_f32, x_tile[8], x_tile[9], acc_lo);
                acc_hi = neon_decode_and_fma_4(st3, lut_f32, x_tile[8], x_tile[9], acc_hi);
            }
            {
                let b24 = vorrq_u32(vshrq_n_u32::<24>(w0), vshlq_n_u32::<8>(w1));
                let st0 = vandq_u32(b24, state_mask);
                let st1 = vandq_u32(vshrq_n_u32::<6>(b24), state_mask);
                let st2 = vandq_u32(vshrq_n_u32::<4>(w1), state_mask);
                let st3 = vandq_u32(vshrq_n_u32::<10>(w1), state_mask);
                acc_lo = neon_decode_and_fma_4(st0, lut_f32, x_tile[2], x_tile[3], acc_lo);
                acc_hi = neon_decode_and_fma_4(st1, lut_f32, x_tile[2], x_tile[3], acc_hi);
                acc_lo = neon_decode_and_fma_4(st2, lut_f32, x_tile[10], x_tile[11], acc_lo);
                acc_hi = neon_decode_and_fma_4(st3, lut_f32, x_tile[10], x_tile[11], acc_hi);
            }
            {
                let b48 = vorrq_u32(vshrq_n_u32::<16>(w1), vshlq_n_u32::<16>(w2));
                let st0 = vandq_u32(b48, state_mask);
                let st1 = vandq_u32(vshrq_n_u32::<6>(b48), state_mask);
                let st2 = vandq_u32(vshrq_n_u32::<12>(b48), state_mask);
                let st3 = vandq_u32(vshrq_n_u32::<2>(w2), state_mask);
                acc_lo = neon_decode_and_fma_4(st0, lut_f32, x_tile[4], x_tile[5], acc_lo);
                acc_hi = neon_decode_and_fma_4(st1, lut_f32, x_tile[4], x_tile[5], acc_hi);
                acc_lo = neon_decode_and_fma_4(st2, lut_f32, x_tile[12], x_tile[13], acc_lo);
                acc_hi = neon_decode_and_fma_4(st3, lut_f32, x_tile[12], x_tile[13], acc_hi);
            }
            {
                let b72 = vorrq_u32(vshrq_n_u32::<8>(w2), vshlq_n_u32::<24>(w3));
                let st0 = vandq_u32(b72, state_mask);
                let st1 = vandq_u32(vshrq_n_u32::<6>(b72), state_mask);
                let st2 = vandq_u32(vshrq_n_u32::<12>(b72), state_mask);
                let st3 = vandq_u32(vorrq_u32(vshrq_n_u32::<26>(w2), vshlq_n_u32::<6>(w3)), state_mask);
                acc_lo = neon_decode_and_fma_4(st0, lut_f32, x_tile[6], x_tile[7], acc_lo);
                acc_hi = neon_decode_and_fma_4(st1, lut_f32, x_tile[6], x_tile[7], acc_hi);
                acc_lo = neon_decode_and_fma_4(st2, lut_f32, x_tile[14], x_tile[15], acc_lo);
                acc_hi = neon_decode_and_fma_4(st3, lut_f32, x_tile[14], x_tile[15], acc_hi);
            }

            vst1q_f32(acc.as_mut_ptr().add(g0), acc_lo);
            vst1q_f32(acc.as_mut_ptr().add(g0 + 8), acc_hi);
        }
    }
}

// ---------------------------------------------------------------------------
// Full 256-row block matvec
// ---------------------------------------------------------------------------

/// Scalar reference implementation of `hyb_q5_chunk_matvec_256`.
#[allow(clippy::too_many_arguments)]
pub fn hyb_q5_chunk_matvec_256_scalar(
    block_tiles: &[u32],
    lut_f32: &[f32; 64],
    x: &[f32],
    col_signs: Option<&[f32]>,
    row_signs: Option<&[f32; 256]>,
    y_out: &mut [f32; 256],
    cols: usize,
    state_bits: u32,
    pair_bits: u32,
    scale: f32,
) {
    debug_assert_eq!(cols % HYB_TILE, 0);
    debug_assert!(col_signs.is_none() || cols % HYB_CHUNK == 0);
    let wpt = hyb_tile_words(pair_bits);
    let col_tiles = cols / HYB_TILE;
    debug_assert!(block_tiles.len() >= 16 * col_tiles * wpt);
    debug_assert!(x.len() >= cols);

    let mut y_acc = [0.0f32; 256];

    if let Some(cs) = col_signs {
        let chunks = cols / HYB_CHUNK;
        let mut x_chunk = [0.0f32; HYB_CHUNK];
        for ch in 0..chunks {
            let c0 = ch * HYB_CHUNK;
            for i in 0..HYB_CHUNK {
                x_chunk[i] = x[c0 + i] * cs[c0 + i];
            }
            fwht256_inplace_scalar(&mut x_chunk);
            for group in 0..16usize {
                let acc: &mut [f32; 16] = (&mut y_acc[group * 16..(group + 1) * 16])
                    .try_into()
                    .unwrap();
                let group_base = group * col_tiles * wpt;
                for tk in 0..16usize {
                    let k = ch * 16 + tk;
                    let tile = &block_tiles[group_base + k * wpt..group_base + (k + 1) * wpt];
                    let x_tile: &[f32; 16] = (&x_chunk[tk * 16..(tk + 1) * 16]).try_into().unwrap();
                    hyb_q5_tile_dot_mma_scalar(tile, lut_f32, x_tile, acc, state_bits, pair_bits);
                }
            }
        }
    } else {
        for group in 0..16usize {
            let acc: &mut [f32; 16] = (&mut y_acc[group * 16..(group + 1) * 16])
                .try_into()
                .unwrap();
            let group_base = group * col_tiles * wpt;
            for k in 0..col_tiles {
                let tile = &block_tiles[group_base + k * wpt..group_base + (k + 1) * wpt];
                let x_tile: &[f32; 16] = (&x[k * 16..(k + 1) * 16]).try_into().unwrap();
                hyb_q5_tile_dot_mma_scalar(tile, lut_f32, x_tile, acc, state_bits, pair_bits);
            }
        }
    }

    if let Some(rs) = row_signs {
        fwht256_inplace_scalar(&mut y_acc);
        for i in 0..256 {
            y_out[i] = y_acc[i] * rs[i] * scale;
        }
    } else {
        for i in 0..256 {
            y_out[i] = y_acc[i] * scale;
        }
    }
}

/// Fused 16-row group dot-product across `col_tiles` tiles, keeping accumulators and
/// byte-plane LUT registers in YMM registers across the entire K-loop.
#[inline]
pub fn hyb_q5_row_group_dot_with_lut(
    group_tiles: &[u32],
    lut: &HybQ5Lut,
    x_in: &[f32],
    out_group: &mut [f32; 16],
    col_tiles: usize,
    state_bits: u32,
    pair_bits: u32,
    scale: f32,
) {
    let wpt = hyb_tile_words(pair_bits);
    debug_assert!(group_tiles.len() >= col_tiles * wpt);
    debug_assert!(x_in.len() >= col_tiles * HYB_TILE);

    #[cfg(target_arch = "x86_64")]
    {
        if (pair_bits == 4 || pair_bits == 6)
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            if lut.exact_f16 && std::is_x86_feature_detected!("f16c") {
                // SAFETY: AVX2+FMA+F16C verified at runtime; slice lengths asserted above.
                unsafe {
                    hyb_q5_row_group_dot_avx2_f16c(
                        group_tiles,
                        lut,
                        x_in,
                        out_group,
                        col_tiles,
                        state_bits,
                        pair_bits,
                        scale,
                    );
                }
                return;
            }
            // SAFETY: AVX2+FMA verified at runtime; slice lengths asserted above.
            unsafe {
                hyb_q5_row_group_dot_avx2(
                    group_tiles,
                    &lut.lut_f32,
                    x_in,
                    out_group,
                    col_tiles,
                    state_bits,
                    pair_bits,
                    scale,
                );
            }
            return;
        }
    }

    let mut acc = [0.0f32; 16];
    for k in 0..col_tiles {
        let tile = &group_tiles[k * wpt..(k + 1) * wpt];
        let xv: &[f32; 16] = (&x_in[k * 16..(k + 1) * 16]).try_into().unwrap();
        hyb_q5_tile_dot_mma(tile, &lut.lut_f32, xv, &mut acc, state_bits, pair_bits);
    }
    for (dst, &v) in out_group.iter_mut().zip(&acc) {
        *dst = v * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn hyb_q5_row_group_dot_avx2_f16c(
    group_tiles: &[u32],
    lut: &HybQ5Lut,
    x_in: &[f32],
    out_group: &mut [f32; 16],
    col_tiles: usize,
    state_bits: u32,
    pair_bits: u32,
    scale: f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let lut_regs = Avx2F16LutRegs::load(lut);
        let state_mask = _mm256_set1_epi32(((1u32 << state_bits) - 1) as i32);
        let tiles_ptr = group_tiles.as_ptr();
        let xp = x_in.as_ptr();
        let mut acc_lane0 = _mm256_setzero_ps();
        let mut acc_lane1 = _mm256_setzero_ps();

        if pair_bits == 4 {
            for k in 0..col_tiles {
                let x_tile = &*(xp.add(k * 16) as *const [f32; 16]);
                let (l0, l1) = avx2_tile_b4_step_f16c(
                    tiles_ptr.add(k * 16),
                    &lut_regs,
                    x_tile,
                    acc_lane0,
                    acc_lane1,
                    state_mask,
                );
                acc_lane0 = l0;
                acc_lane1 = l1;
            }
        } else {
            for k in 0..col_tiles {
                let x_tile = &*(xp.add(k * 16) as *const [f32; 16]);
                let (l0, l1) = avx2_tile_b6_step_f16c(
                    tiles_ptr.add(k * 24),
                    &lut_regs,
                    x_tile,
                    acc_lane0,
                    acc_lane1,
                    state_mask,
                );
                acc_lane0 = l0;
                acc_lane1 = l1;
            }
        }

        let acc_lo = _mm256_permute2f128_ps::<0x20>(acc_lane0, acc_lane1);
        let acc_hi = _mm256_permute2f128_ps::<0x31>(acc_lane0, acc_lane1);
        let vscale = _mm256_set1_ps(scale);
        _mm256_storeu_ps(out_group.as_mut_ptr(), _mm256_mul_ps(acc_lo, vscale));
        _mm256_storeu_ps(out_group.as_mut_ptr().add(8), _mm256_mul_ps(acc_hi, vscale));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn hyb_q5_row_group_dot_avx2(
    group_tiles: &[u32],
    lut_f32: &[f32; 64],
    x_in: &[f32],
    out_group: &mut [f32; 16],
    col_tiles: usize,
    state_bits: u32,
    pair_bits: u32,
    scale: f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let state_mask = _mm256_set1_epi32(((1u32 << state_bits) - 1) as i32);
        let hash_mult = _mm256_set1_epi32(HYB_HASH_MULT as i32);
        let idx_mask = _mm256_set1_epi32(31);
        let sign_bit = _mm256_set1_epi32(0x8000_0000u32 as i32);
        let lut_ptr = lut_f32.as_ptr();
        let tiles_ptr = group_tiles.as_ptr();
        let xp = x_in.as_ptr();
        let mut acc_lo = _mm256_setzero_ps();
        let mut acc_hi = _mm256_setzero_ps();

        if pair_bits == 4 {
            for k in 0..col_tiles {
                let x_tile = &*(xp.add(k * 16) as *const [f32; 16]);
                let (lo, hi) = avx2_tile_b4_step(
                    tiles_ptr.add(k * 16),
                    lut_ptr,
                    x_tile,
                    acc_lo,
                    acc_hi,
                    state_mask,
                    hash_mult,
                    idx_mask,
                    sign_bit,
                );
                acc_lo = lo;
                acc_hi = hi;
            }
        } else {
            for k in 0..col_tiles {
                let x_tile = &*(xp.add(k * 16) as *const [f32; 16]);
                let (lo, hi) = avx2_tile_b6_step(
                    tiles_ptr.add(k * 24),
                    lut_ptr,
                    x_tile,
                    acc_lo,
                    acc_hi,
                    state_mask,
                    hash_mult,
                    idx_mask,
                    sign_bit,
                );
                acc_lo = lo;
                acc_hi = hi;
            }
        }

        let vscale = _mm256_set1_ps(scale);
        _mm256_storeu_ps(out_group.as_mut_ptr(), _mm256_mul_ps(acc_lo, vscale));
        _mm256_storeu_ps(out_group.as_mut_ptr().add(8), _mm256_mul_ps(acc_hi, vscale));
    }
}

/// Multi-token (`n_tok >= 1`) 16-row group GEMM microkernel across `col_tiles`:
/// decodes each `16x16` weight tile ONCE using `vpshufb + F16C` and accumulates across
/// all `n_tok` tokens via 4-token register-blocked AVX2 FMAs.
#[allow(clippy::too_many_arguments)]
pub fn hyb_q5_row_group_ntok_with_lut(
    group_tiles: &[u32],
    lut: &HybQ5Lut,
    x_in: &[f32],
    t0: usize,
    n_tok: usize,
    cols: usize,
    col_tiles: usize,
    state_bits: u32,
    pair_bits: u32,
    acc_out: &mut [[f32; 16]],
) {
    let wpt = hyb_tile_words(pair_bits);
    debug_assert!(acc_out.len() >= n_tok);
    debug_assert!(group_tiles.len() >= col_tiles * wpt);
    debug_assert!(x_in.len() >= (t0 + n_tok) * cols);

    #[cfg(target_arch = "x86_64")]
    {
        if (pair_bits == 4 || pair_bits == 6)
            && lut.exact_f16
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            // SAFETY: AVX2+FMA+F16C verified at runtime; slice bounds checked above.
            unsafe {
                hyb_q5_row_group_ntok_avx2_f16c(
                    group_tiles,
                    lut,
                    x_in,
                    t0,
                    n_tok,
                    cols,
                    col_tiles,
                    state_bits,
                    pair_bits,
                    acc_out,
                );
            }
            return;
        }
    }

    for a in &mut acc_out[..n_tok] {
        *a = [0.0f32; 16];
    }
    for k in 0..col_tiles {
        let tile = &group_tiles[k * wpt..(k + 1) * wpt];
        let col_off = k * 16;
        for (t, acc_t) in acc_out[..n_tok].iter_mut().enumerate() {
            let base = (t0 + t) * cols + col_off;
            let xv: &[f32; 16] = (&x_in[base..base + 16]).try_into().unwrap();
            hyb_q5_tile_dot_mma(tile, &lut.lut_f32, xv, acc_t, state_bits, pair_bits);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(align(32))]
struct AlignedCols16([[f32; 16]; 16]);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn avx2_decode_tile_cols_f16c(
    words_ptr: *const u32,
    lut: &Avx2F16LutRegs,
    state_mask: std::arch::x86_64::__m256i,
    pair_bits: u32,
    dst: &mut AlignedCols16,
) {
    use std::arch::x86_64::*;
    unsafe {
        macro_rules! store_quad {
            ($st0:expr, $st1:expr, $st2:expr, $st3:expr, $c0:expr, $c1:expr) => {{
                let (col0, col0_p1, col1, col1_p1) =
                    avx2_decode_quad32_cols_f16c($st0, $st1, $st2, $st3, lut);
                _mm256_store_ps(dst.0[$c0].as_mut_ptr(), col0.0);
                _mm256_store_ps(dst.0[$c0].as_mut_ptr().add(8), col0.1);
                _mm256_store_ps(dst.0[$c0 + 1].as_mut_ptr(), col0_p1.0);
                _mm256_store_ps(dst.0[$c0 + 1].as_mut_ptr().add(8), col0_p1.1);
                _mm256_store_ps(dst.0[$c1].as_mut_ptr(), col1.0);
                _mm256_store_ps(dst.0[$c1].as_mut_ptr().add(8), col1.1);
                _mm256_store_ps(dst.0[$c1 + 1].as_mut_ptr(), col1_p1.0);
                _mm256_store_ps(dst.0[$c1 + 1].as_mut_ptr().add(8), col1_p1.1);
            }};
        }

        if pair_bits == 4 {
            let (w_even, w_odd, w_next) = avx2_load_deinterleave_b4(words_ptr);
            let s16 = _mm256_or_si256(_mm256_srli_epi32(w_even, 16), _mm256_slli_epi32(w_odd, 16));
            let s48 = _mm256_or_si256(_mm256_srli_epi32(w_odd, 16), _mm256_slli_epi32(w_next, 16));
            macro_rules! win4 {
                ($win:expr, $c0:expr, $c1:expr) => {{
                    let st0 = _mm256_and_si256($win, state_mask);
                    let st1 = _mm256_and_si256(_mm256_srli_epi32($win, 4), state_mask);
                    let st2 = _mm256_and_si256(_mm256_srli_epi32($win, 8), state_mask);
                    let st3 = _mm256_and_si256(_mm256_srli_epi32($win, 12), state_mask);
                    store_quad!(st0, st1, st2, st3, $c0, $c1);
                }};
            }
            win4!(w_even, 0, 8);
            win4!(s16, 2, 10);
            win4!(w_odd, 4, 12);
            win4!(s48, 6, 14);
        } else {
            let (w0, w1, w2, w3) = avx2_load_deinterleave_b6(words_ptr);
            {
                let st0 = _mm256_and_si256(w0, state_mask);
                let st1 = _mm256_and_si256(_mm256_srli_epi32(w0, 6), state_mask);
                let st2 = _mm256_and_si256(_mm256_srli_epi32(w0, 12), state_mask);
                let st3 = _mm256_and_si256(
                    _mm256_or_si256(_mm256_srli_epi32(w0, 18), _mm256_slli_epi32(w1, 14)),
                    state_mask,
                );
                store_quad!(st0, st1, st2, st3, 0, 8);
            }
            {
                let b24 = _mm256_or_si256(_mm256_srli_epi32(w0, 24), _mm256_slli_epi32(w1, 8));
                let st0 = _mm256_and_si256(b24, state_mask);
                let st1 = _mm256_and_si256(_mm256_srli_epi32(b24, 6), state_mask);
                let st2 = _mm256_and_si256(_mm256_srli_epi32(w1, 4), state_mask);
                let st3 = _mm256_and_si256(_mm256_srli_epi32(w1, 10), state_mask);
                store_quad!(st0, st1, st2, st3, 2, 10);
            }
            {
                let b48 = _mm256_or_si256(_mm256_srli_epi32(w1, 16), _mm256_slli_epi32(w2, 16));
                let st0 = _mm256_and_si256(b48, state_mask);
                let st1 = _mm256_and_si256(_mm256_srli_epi32(b48, 6), state_mask);
                let st2 = _mm256_and_si256(_mm256_srli_epi32(b48, 12), state_mask);
                let st3 = _mm256_and_si256(_mm256_srli_epi32(w2, 2), state_mask);
                store_quad!(st0, st1, st2, st3, 4, 12);
            }
            {
                let b72 = _mm256_or_si256(_mm256_srli_epi32(w2, 8), _mm256_slli_epi32(w3, 24));
                let st0 = _mm256_and_si256(b72, state_mask);
                let st1 = _mm256_and_si256(_mm256_srli_epi32(b72, 6), state_mask);
                let st2 = _mm256_and_si256(_mm256_srli_epi32(b72, 12), state_mask);
                let st3 = _mm256_and_si256(
                    _mm256_or_si256(_mm256_srli_epi32(w2, 26), _mm256_slli_epi32(w3, 6)),
                    state_mask,
                );
                store_quad!(st0, st1, st2, st3, 6, 14);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn hyb_q5_row_group_ntok_avx2_f16c(
    group_tiles: &[u32],
    lut: &HybQ5Lut,
    x_in: &[f32],
    t0: usize,
    n_tok: usize,
    cols: usize,
    col_tiles: usize,
    state_bits: u32,
    pair_bits: u32,
    acc_out: &mut [[f32; 16]],
) {
    use std::arch::x86_64::*;
    unsafe {
        let lut_regs = Avx2F16LutRegs::load(lut);
        let state_mask = _mm256_set1_epi32(((1u32 << state_bits) - 1) as i32);
        let wpt = hyb_tile_words(pair_bits);
        let tiles_ptr = group_tiles.as_ptr();
        let xp_base = x_in.as_ptr().add(t0 * cols);

        for a in &mut acc_out[..n_tok] {
            let z = _mm256_setzero_ps();
            _mm256_storeu_ps(a.as_mut_ptr(), z);
            _mm256_storeu_ps(a.as_mut_ptr().add(8), z);
        }

        let mut w_cols = AlignedCols16([[0.0f32; 16]; 16]);

        for k in 0..col_tiles {
            avx2_decode_tile_cols_f16c(
                tiles_ptr.add(k * wpt),
                &lut_regs,
                state_mask,
                pair_bits,
                &mut w_cols,
            );

            let col_off = k * 16;
            let mut t = 0usize;
            while t + 4 <= n_tok {
                let ap0 = acc_out[t].as_mut_ptr();
                let ap1 = acc_out[t + 1].as_mut_ptr();
                let ap2 = acc_out[t + 2].as_mut_ptr();
                let ap3 = acc_out[t + 3].as_mut_ptr();

                let mut a0_0 = _mm256_loadu_ps(ap0);
                let mut a0_1 = _mm256_loadu_ps(ap0.add(8));
                let mut a1_0 = _mm256_loadu_ps(ap1);
                let mut a1_1 = _mm256_loadu_ps(ap1.add(8));
                let mut a2_0 = _mm256_loadu_ps(ap2);
                let mut a2_1 = _mm256_loadu_ps(ap2.add(8));
                let mut a3_0 = _mm256_loadu_ps(ap3);
                let mut a3_1 = _mm256_loadu_ps(ap3.add(8));

                let xp0 = xp_base.add(t * cols + col_off);
                let xp1 = xp_base.add((t + 1) * cols + col_off);
                let xp2 = xp_base.add((t + 2) * cols + col_off);
                let xp3 = xp_base.add((t + 3) * cols + col_off);

                // Match exact MMA tid order: (0,1,8,9), (2,3,10,11), (4,5,12,13), (6,7,14,15)
                for &c in &[0usize, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15] {
                    let w0 = _mm256_load_ps(w_cols.0[c].as_ptr());
                    let w1 = _mm256_load_ps(w_cols.0[c].as_ptr().add(8));

                    let vx0 = _mm256_broadcast_ss(&*xp0.add(c));
                    a0_0 = _mm256_fmadd_ps(w0, vx0, a0_0);
                    a0_1 = _mm256_fmadd_ps(w1, vx0, a0_1);

                    let vx1 = _mm256_broadcast_ss(&*xp1.add(c));
                    a1_0 = _mm256_fmadd_ps(w0, vx1, a1_0);
                    a1_1 = _mm256_fmadd_ps(w1, vx1, a1_1);

                    let vx2 = _mm256_broadcast_ss(&*xp2.add(c));
                    a2_0 = _mm256_fmadd_ps(w0, vx2, a2_0);
                    a2_1 = _mm256_fmadd_ps(w1, vx2, a2_1);

                    let vx3 = _mm256_broadcast_ss(&*xp3.add(c));
                    a3_0 = _mm256_fmadd_ps(w0, vx3, a3_0);
                    a3_1 = _mm256_fmadd_ps(w1, vx3, a3_1);
                }

                _mm256_storeu_ps(ap0, a0_0);
                _mm256_storeu_ps(ap0.add(8), a0_1);
                _mm256_storeu_ps(ap1, a1_0);
                _mm256_storeu_ps(ap1.add(8), a1_1);
                _mm256_storeu_ps(ap2, a2_0);
                _mm256_storeu_ps(ap2.add(8), a2_1);
                _mm256_storeu_ps(ap3, a3_0);
                _mm256_storeu_ps(ap3.add(8), a3_1);

                t += 4;
            }

            while t < n_tok {
                let ap = acc_out[t].as_mut_ptr();
                let mut a_0 = _mm256_loadu_ps(ap);
                let mut a_1 = _mm256_loadu_ps(ap.add(8));
                let xp = xp_base.add(t * cols + col_off);
                for &c in &[0usize, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15] {
                    let w0 = _mm256_load_ps(w_cols.0[c].as_ptr());
                    let w1 = _mm256_load_ps(w_cols.0[c].as_ptr().add(8));
                    let vx = _mm256_broadcast_ss(&*xp.add(c));
                    a_0 = _mm256_fmadd_ps(w0, vx, a_0);
                    a_1 = _mm256_fmadd_ps(w1, vx, a_1);
                }
                _mm256_storeu_ps(ap, a_0);
                _mm256_storeu_ps(ap.add(8), a_1);
                t += 1;
            }
        }

        // Unpack lane-packed row order [0..3, 8..11 | 4..7, 12..15] -> [0..7 | 8..15] once per token.
        for a in &mut acc_out[..n_tok] {
            let l0 = _mm256_loadu_ps(a.as_ptr());
            let l1 = _mm256_loadu_ps(a.as_ptr().add(8));
            _mm256_storeu_ps(a.as_mut_ptr(), _mm256_permute2f128_ps::<0x20>(l0, l1));
            _mm256_storeu_ps(a.as_mut_ptr().add(8), _mm256_permute2f128_ps::<0x31>(l0, l1));
        }
    }
}

/// Processes a full 256-row HYB Q=5 block across `cols` for a single vector `x`,
/// with optional input RHT (`col_signs`), optional output RHT (`row_signs`), and `scale`.
///
/// Zero heap allocations; cleanly reusable by `Plt1CpuRuntime` inside `rayon` row-block loops.
#[allow(clippy::too_many_arguments)]
pub fn hyb_q5_chunk_matvec_256(
    block_tiles: &[u32],
    lut_f32: &[f32; 64],
    x: &[f32],
    col_signs: Option<&[f32]>,
    row_signs: Option<&[f32; 256]>,
    y_out: &mut [f32; 256],
    cols: usize,
    state_bits: u32,
    pair_bits: u32,
    scale: f32,
) {
    debug_assert_eq!(cols % HYB_TILE, 0);
    debug_assert!(col_signs.is_none() || cols % HYB_CHUNK == 0);
    let wpt = hyb_tile_words(pair_bits);
    let col_tiles = cols / HYB_TILE;
    debug_assert!(block_tiles.len() >= 16 * col_tiles * wpt);
    debug_assert!(x.len() >= cols);

    #[cfg(target_arch = "x86_64")]
    {
        if (pair_bits == 4 || pair_bits == 6)
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            if std::is_x86_feature_detected!("f16c") {
                let lut = HybQ5Lut::from_f32(lut_f32);
                if lut.exact_f16 {
                    // SAFETY: AVX2+FMA+F16C verified at runtime; slice lengths checked above.
                    unsafe {
                        hyb_q5_chunk_matvec_256_avx2_f16c(
                            block_tiles,
                            &lut,
                            x,
                            col_signs,
                            row_signs,
                            y_out,
                            cols,
                            state_bits,
                            pair_bits,
                            scale,
                        );
                    }
                    return;
                }
            }
            // SAFETY: AVX2+FMA verified at runtime; slice lengths checked above.
            unsafe {
                hyb_q5_chunk_matvec_256_avx2(
                    block_tiles,
                    lut_f32,
                    x,
                    col_signs,
                    row_signs,
                    y_out,
                    cols,
                    state_bits,
                    pair_bits,
                    scale,
                );
            }
            return;
        }
    }

    // Fallback path (aarch64 NEON via fwht256_inplace + hyb_q5_tile_dot_mma, or scalar).
    let mut y_acc = [0.0f32; 256];

    if let Some(cs) = col_signs {
        let chunks = cols / HYB_CHUNK;
        let mut x_chunk = [0.0f32; HYB_CHUNK];
        for ch in 0..chunks {
            let c0 = ch * HYB_CHUNK;
            for i in 0..HYB_CHUNK {
                x_chunk[i] = x[c0 + i] * cs[c0 + i];
            }
            fwht256_inplace(&mut x_chunk);
            for group in 0..16usize {
                let acc: &mut [f32; 16] = (&mut y_acc[group * 16..(group + 1) * 16])
                    .try_into()
                    .unwrap();
                let group_base = group * col_tiles * wpt;
                for tk in 0..16usize {
                    let k = ch * 16 + tk;
                    let tile = &block_tiles[group_base + k * wpt..group_base + (k + 1) * wpt];
                    let x_tile: &[f32; 16] = (&x_chunk[tk * 16..(tk + 1) * 16]).try_into().unwrap();
                    hyb_q5_tile_dot_mma(tile, lut_f32, x_tile, acc, state_bits, pair_bits);
                }
            }
        }
    } else {
        for group in 0..16usize {
            let acc: &mut [f32; 16] = (&mut y_acc[group * 16..(group + 1) * 16])
                .try_into()
                .unwrap();
            let group_base = group * col_tiles * wpt;
            for k in 0..col_tiles {
                let tile = &block_tiles[group_base + k * wpt..group_base + (k + 1) * wpt];
                let x_tile: &[f32; 16] = (&x[k * 16..(k + 1) * 16]).try_into().unwrap();
                hyb_q5_tile_dot_mma(tile, lut_f32, x_tile, acc, state_bits, pair_bits);
            }
        }
    }

    if let Some(rs) = row_signs {
        fwht256_inplace(&mut y_acc);
        for i in 0..256 {
            y_out[i] = y_acc[i] * rs[i] * scale;
        }
    } else {
        for i in 0..256 {
            y_out[i] = y_acc[i] * scale;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn hyb_q5_chunk_matvec_256_avx2_f16c(
    block_tiles: &[u32],
    lut: &HybQ5Lut,
    x: &[f32],
    col_signs: Option<&[f32]>,
    row_signs: Option<&[f32; 256]>,
    y_out: &mut [f32; 256],
    cols: usize,
    state_bits: u32,
    pair_bits: u32,
    scale: f32,
) {
    use std::arch::x86_64::*;

    unsafe {
        let wpt = hyb_tile_words(pair_bits);
        let col_tiles = cols / HYB_TILE;
        let lut_regs = Avx2F16LutRegs::load(lut);
        let state_mask = _mm256_set1_epi32(((1u32 << state_bits) - 1) as i32);
        let tiles_ptr = block_tiles.as_ptr();

        let mut y_acc = [0.0f32; 256];

        if let Some(cs) = col_signs {
            let chunks = cols / HYB_CHUNK;
            let mut x_chunk = [0.0f32; HYB_CHUNK];
            for ch in 0..chunks {
                let c0 = ch * HYB_CHUNK;
                let xp = x.as_ptr().add(c0);
                let cp = cs.as_ptr().add(c0);
                let dp = x_chunk.as_mut_ptr();
                for i in (0..HYB_CHUNK).step_by(8) {
                    let vx = _mm256_loadu_ps(xp.add(i));
                    let vc = _mm256_loadu_ps(cp.add(i));
                    _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(vx, vc));
                }
                fwht256_inplace_avx2(&mut x_chunk);

                for group in 0..16usize {
                    let acc_ptr = y_acc.as_mut_ptr().add(group * 16);
                    let mut acc_lane0 = _mm256_loadu_ps(acc_ptr);
                    let mut acc_lane1 = _mm256_loadu_ps(acc_ptr.add(8));
                    let group_base = group * col_tiles * wpt + ch * 16 * wpt;
                    if pair_bits == 4 {
                        for tk in 0..16usize {
                            let x_tile = &*(x_chunk.as_ptr().add(tk * 16) as *const [f32; 16]);
                            let (l0, l1) = avx2_tile_b4_step_f16c(
                                tiles_ptr.add(group_base + tk * 16),
                                &lut_regs,
                                x_tile,
                                acc_lane0,
                                acc_lane1,
                                state_mask,
                            );
                            acc_lane0 = l0;
                            acc_lane1 = l1;
                        }
                    } else {
                        for tk in 0..16usize {
                            let x_tile = &*(x_chunk.as_ptr().add(tk * 16) as *const [f32; 16]);
                            let (l0, l1) = avx2_tile_b6_step_f16c(
                                tiles_ptr.add(group_base + tk * 24),
                                &lut_regs,
                                x_tile,
                                acc_lane0,
                                acc_lane1,
                                state_mask,
                            );
                            acc_lane0 = l0;
                            acc_lane1 = l1;
                        }
                    }
                    _mm256_storeu_ps(acc_ptr, acc_lane0);
                    _mm256_storeu_ps(acc_ptr.add(8), acc_lane1);
                }
            }
            for group in 0..16usize {
                let acc_ptr = y_acc.as_mut_ptr().add(group * 16);
                let l0 = _mm256_loadu_ps(acc_ptr);
                let l1 = _mm256_loadu_ps(acc_ptr.add(8));
                _mm256_storeu_ps(acc_ptr, _mm256_permute2f128_ps::<0x20>(l0, l1));
                _mm256_storeu_ps(acc_ptr.add(8), _mm256_permute2f128_ps::<0x31>(l0, l1));
            }
        } else {
            for group in 0..16usize {
                let mut acc_lane0 = _mm256_setzero_ps();
                let mut acc_lane1 = _mm256_setzero_ps();
                let group_base = group * col_tiles * wpt;
                if pair_bits == 4 {
                    for k in 0..col_tiles {
                        let x_tile = &*(x.as_ptr().add(k * 16) as *const [f32; 16]);
                        let (l0, l1) = avx2_tile_b4_step_f16c(
                            tiles_ptr.add(group_base + k * 16),
                            &lut_regs,
                            x_tile,
                            acc_lane0,
                            acc_lane1,
                            state_mask,
                        );
                        acc_lane0 = l0;
                        acc_lane1 = l1;
                    }
                } else {
                    for k in 0..col_tiles {
                        let x_tile = &*(x.as_ptr().add(k * 16) as *const [f32; 16]);
                        let (l0, l1) = avx2_tile_b6_step_f16c(
                            tiles_ptr.add(group_base + k * 24),
                            &lut_regs,
                            x_tile,
                            acc_lane0,
                            acc_lane1,
                            state_mask,
                        );
                        acc_lane0 = l0;
                        acc_lane1 = l1;
                    }
                }
                let acc_ptr = y_acc.as_mut_ptr().add(group * 16);
                _mm256_storeu_ps(acc_ptr, _mm256_permute2f128_ps::<0x20>(acc_lane0, acc_lane1));
                _mm256_storeu_ps(
                    acc_ptr.add(8),
                    _mm256_permute2f128_ps::<0x31>(acc_lane0, acc_lane1),
                );
            }
        }

        let vscale = _mm256_set1_ps(scale);
        let yp = y_out.as_mut_ptr();
        let ap = y_acc.as_ptr();
        if let Some(rs) = row_signs {
            fwht256_inplace_avx2(&mut y_acc);
            let rp = rs.as_ptr();
            for i in (0..256).step_by(8) {
                let va = _mm256_loadu_ps(ap.add(i));
                let vr = _mm256_loadu_ps(rp.add(i));
                _mm256_storeu_ps(yp.add(i), _mm256_mul_ps(_mm256_mul_ps(va, vr), vscale));
            }
        } else {
            for i in (0..256).step_by(8) {
                let va = _mm256_loadu_ps(ap.add(i));
                _mm256_storeu_ps(yp.add(i), _mm256_mul_ps(va, vscale));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn hyb_q5_chunk_matvec_256_avx2(
    block_tiles: &[u32],
    lut_f32: &[f32; 64],
    x: &[f32],
    col_signs: Option<&[f32]>,
    row_signs: Option<&[f32; 256]>,
    y_out: &mut [f32; 256],
    cols: usize,
    state_bits: u32,
    pair_bits: u32,
    scale: f32,
) {
    use std::arch::x86_64::*;

    unsafe {
        let wpt = hyb_tile_words(pair_bits);
        let col_tiles = cols / HYB_TILE;
        let state_mask = _mm256_set1_epi32(((1u32 << state_bits) - 1) as i32);
        let hash_mult = _mm256_set1_epi32(HYB_HASH_MULT as i32);
        let idx_mask = _mm256_set1_epi32(31);
        let sign_bit = _mm256_set1_epi32(0x8000_0000u32 as i32);
        let lut_ptr = lut_f32.as_ptr();
        let tiles_ptr = block_tiles.as_ptr();

        let mut y_acc = [0.0f32; 256];

        if let Some(cs) = col_signs {
            let chunks = cols / HYB_CHUNK;
            let mut x_chunk = [0.0f32; HYB_CHUNK];
            for ch in 0..chunks {
                let c0 = ch * HYB_CHUNK;
                let xp = x.as_ptr().add(c0);
                let cp = cs.as_ptr().add(c0);
                let dp = x_chunk.as_mut_ptr();
                for i in (0..HYB_CHUNK).step_by(8) {
                    let vx = _mm256_loadu_ps(xp.add(i));
                    let vc = _mm256_loadu_ps(cp.add(i));
                    _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(vx, vc));
                }
                fwht256_inplace_avx2(&mut x_chunk);

                for group in 0..16usize {
                    let acc_ptr = y_acc.as_mut_ptr().add(group * 16);
                    let mut acc_lo = _mm256_loadu_ps(acc_ptr);
                    let mut acc_hi = _mm256_loadu_ps(acc_ptr.add(8));
                    let group_base = group * col_tiles * wpt + ch * 16 * wpt;
                    if pair_bits == 4 {
                        for tk in 0..16usize {
                            let x_tile = &*(x_chunk.as_ptr().add(tk * 16) as *const [f32; 16]);
                            let (lo, hi) = avx2_tile_b4_step(
                                tiles_ptr.add(group_base + tk * 16),
                                lut_ptr,
                                x_tile,
                                acc_lo,
                                acc_hi,
                                state_mask,
                                hash_mult,
                                idx_mask,
                                sign_bit,
                            );
                            acc_lo = lo;
                            acc_hi = hi;
                        }
                    } else {
                        for tk in 0..16usize {
                            let x_tile = &*(x_chunk.as_ptr().add(tk * 16) as *const [f32; 16]);
                            let (lo, hi) = avx2_tile_b6_step(
                                tiles_ptr.add(group_base + tk * 24),
                                lut_ptr,
                                x_tile,
                                acc_lo,
                                acc_hi,
                                state_mask,
                                hash_mult,
                                idx_mask,
                                sign_bit,
                            );
                            acc_lo = lo;
                            acc_hi = hi;
                        }
                    }
                    _mm256_storeu_ps(acc_ptr, acc_lo);
                    _mm256_storeu_ps(acc_ptr.add(8), acc_hi);
                }
            }
        } else {
            // SKIP_IN_RHT fast path: keep acc_lo / acc_hi in YMM registers across all col_tiles.
            for group in 0..16usize {
                let mut acc_lo = _mm256_setzero_ps();
                let mut acc_hi = _mm256_setzero_ps();
                let group_base = group * col_tiles * wpt;
                if pair_bits == 4 {
                    for k in 0..col_tiles {
                        let x_tile = &*(x.as_ptr().add(k * 16) as *const [f32; 16]);
                        let (lo, hi) = avx2_tile_b4_step(
                            tiles_ptr.add(group_base + k * 16),
                            lut_ptr,
                            x_tile,
                            acc_lo,
                            acc_hi,
                            state_mask,
                            hash_mult,
                            idx_mask,
                            sign_bit,
                        );
                        acc_lo = lo;
                        acc_hi = hi;
                    }
                } else {
                    for k in 0..col_tiles {
                        let x_tile = &*(x.as_ptr().add(k * 16) as *const [f32; 16]);
                        let (lo, hi) = avx2_tile_b6_step(
                            tiles_ptr.add(group_base + k * 24),
                            lut_ptr,
                            x_tile,
                            acc_lo,
                            acc_hi,
                            state_mask,
                            hash_mult,
                            idx_mask,
                            sign_bit,
                        );
                        acc_lo = lo;
                        acc_hi = hi;
                    }
                }
                let acc_ptr = y_acc.as_mut_ptr().add(group * 16);
                _mm256_storeu_ps(acc_ptr, acc_lo);
                _mm256_storeu_ps(acc_ptr.add(8), acc_hi);
            }
        }

        let vscale = _mm256_set1_ps(scale);
        let yp = y_out.as_mut_ptr();
        let ap = y_acc.as_ptr();
        if let Some(rs) = row_signs {
            fwht256_inplace_avx2(&mut y_acc);
            let rp = rs.as_ptr();
            for i in (0..256).step_by(8) {
                let va = _mm256_loadu_ps(ap.add(i));
                let vr = _mm256_loadu_ps(rp.add(i));
                _mm256_storeu_ps(yp.add(i), _mm256_mul_ps(_mm256_mul_ps(va, vr), vscale));
            }
        } else {
            for i in (0..256).step_by(8) {
                let va = _mm256_loadu_ps(ap.add(i));
                _mm256_storeu_ps(yp.add(i), _mm256_mul_ps(va, vscale));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u64) -> u32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    fn rand_f32(state: &mut u64) -> f32 {
        let u = (lcg_next(state) as f64) / (u32::MAX as f64);
        (u * 2.0 - 1.0) as f32
    }

    fn make_test_lut(seed: u64) -> [u32; 32] {
        let mut s = seed;
        let mut lut = [0u32; 32];
        for slot in &mut lut {
            let a = (rand_f32(&mut s).abs() * 2.0 + 0.05).min(3.5);
            let b = (rand_f32(&mut s).abs() * 2.0 + 0.05).min(3.5);
            let h0 = f16::from_f32(a).to_bits() & 0x7FFF;
            let h1 = f16::from_f32(b).to_bits() & 0x7FFF;
            *slot = u32::from(h0) | (u32::from(h1) << 16);
        }
        lut
    }

    #[test]
    fn fwht256_simd_matches_scalar_and_is_involution() {
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        let mut orig = [0.0f32; 256];
        for v in &mut orig {
            *v = rand_f32(&mut s);
        }

        let mut a = orig;
        let mut b = orig;
        fwht256_inplace_scalar(&mut a);
        fwht256_inplace(&mut b);

        let max_diff = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "fwht256 SIMD vs scalar max_diff={max_diff}");

        // Involution: FWHT(FWHT(x)) == 256 * x
        fwht256_inplace(&mut b);
        let max_inv_err = orig
            .iter()
            .zip(&b)
            .map(|(x, y)| (y - 256.0 * x).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_inv_err < 1e-4,
            "fwht256 involution error max_inv_err={max_inv_err}"
        );
    }

    #[test]
    fn hyb_r1_enter_exit_roundtrip() {
        let mut s = 0xCAFE_BABE_DEAD_BEEFu64;
        let mut x = [0.0f32; 256];
        let mut signs = [1.0f32; 256];
        for i in 0..256 {
            x[i] = rand_f32(&mut s);
            signs[i] = if (lcg_next(&mut s) & 1) == 0 { 1.0 } else { -1.0 };
        }
        let orig = x;

        hyb_r1_enter_chunk(&mut x, &signs);
        hyb_r1_exit_chunk(&mut x, &signs);

        let max_err = orig
            .iter()
            .zip(&x)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "R1 enter/exit roundtrip max_err={max_err}");
    }

    #[test]
    fn exhaustive_f16_sign_xor_before_cvtph_is_bit_identical() {
        for raw in 0u32..=65535u32 {
            let u = raw as u16;
            if (u & 0x7FFF) > 0x7C00 {
                continue; // skip NaN
            }
            let f_base = f16::from_bits(u).to_f32();
            assert_eq!(
                f16::from_f32(f_base).to_bits(),
                u,
                "f16 -> f32 -> f16 roundtrip failed for 0x{u:04X}"
            );
            for sign16 in [0x0000u16, 0x8000u16] {
                let via_f16 = f16::from_bits(u ^ sign16).to_f32().to_bits();
                let via_f32 = f_base.to_bits() ^ (u32::from(sign16) << 16);
                assert_eq!(
                    via_f16, via_f32,
                    "sign XOR mismatch for u=0x{u:04X}, sign=0x{sign16:04X}"
                );
            }
        }
    }

    #[test]
    fn non_f16_lut_falls_back_cleanly_and_matches_scalar() {
        let mut s = 0x7777_6666_5555_4444u64;
        let mut lut_f32 = [0.0f32; 64];
        for v in &mut lut_f32 {
            *v = rand_f32(&mut s) * 1.234_567_9; // non-exact f16 mantissas
        }
        let lut = HybQ5Lut::from_f32(&lut_f32);
        assert!(!lut.exact_f16);

        for &(state_bits, pair_bits) in &[(12u32, 4u32), (10u32, 6u32)] {
            let wpt = hyb_tile_words(pair_bits);
            let words: Vec<u32> = (0..wpt).map(|_| lcg_next(&mut s)).collect();
            let mut x_tile = [0.0f32; 16];
            for v in &mut x_tile {
                *v = rand_f32(&mut s);
            }
            let mut acc_scalar = [0.25f32; 16];
            let mut acc_simd = [0.25f32; 16];
            hyb_q5_tile_dot_mma_scalar(
                &words,
                &lut_f32,
                &x_tile,
                &mut acc_scalar,
                state_bits,
                pair_bits,
            );
            hyb_q5_tile_dot_mma(
                &words,
                &lut_f32,
                &x_tile,
                &mut acc_simd,
                state_bits,
                pair_bits,
            );
            assert_eq!(acc_scalar, acc_simd);
        }
    }

    #[test]
    fn hyb_q5_row_group_ntok_matches_scalar_bit_for_bit() {
        let lut_f16x2 = make_test_lut(0x2468_ACE0);
        let lut = HybQ5Lut::from_f16x2_words(&lut_f16x2);
        assert!(lut.exact_f16);
        let mut s = 0x1357_9BDF_0246_8ACEu64;
        let cols = 128usize;
        let col_tiles = cols / HYB_TILE;

        for &(state_bits, pair_bits) in &[(12u32, 4u32), (10u32, 6u32)] {
            let wpt = hyb_tile_words(pair_bits);
            let group_tiles: Vec<u32> = (0..col_tiles * wpt).map(|_| lcg_next(&mut s)).collect();
            for n_tok in [1usize, 3, 4, 7, 16, 33] {
                let x_in: Vec<f32> = (0..(n_tok + 2) * cols).map(|_| rand_f32(&mut s)).collect();
                let t0 = 2usize;
                let mut actual = vec![[0.0f32; 16]; n_tok];
                hyb_q5_row_group_ntok_with_lut(
                    &group_tiles,
                    &lut,
                    &x_in,
                    t0,
                    n_tok,
                    cols,
                    col_tiles,
                    state_bits,
                    pair_bits,
                    &mut actual,
                );
                for (t, act_t) in actual.iter().enumerate() {
                    let mut expected = [0.0f32; 16];
                    for k in 0..col_tiles {
                        let tile = &group_tiles[k * wpt..(k + 1) * wpt];
                        let base = (t0 + t) * cols + k * 16;
                        let xv: &[f32; 16] = (&x_in[base..base + 16]).try_into().unwrap();
                        hyb_q5_tile_dot_mma_scalar(
                            tile,
                            &lut.lut_f32,
                            xv,
                            &mut expected,
                            state_bits,
                            pair_bits,
                        );
                    }
                    assert_eq!(*act_t, expected, "ntok={n_tok} t={t} B={pair_bits}");
                }
            }
        }
    }

    #[test]
    fn hyb_q5_tile_dot_mma_simd_matches_scalar() {
        let lut_f16x2 = make_test_lut(0x1111_2222);
        let lut_f32 = f16x2_lut_to_f32(&lut_f16x2);
        let mut s = 0x9999_8888_7777_6666u64;

        for &(state_bits, pair_bits) in &[(12u32, 4u32), (10u32, 6u32), (16u32, 4u32), (16u32, 6u32), (12u32, 3u32), (12u32, 5u32)] {
            let wpt = hyb_tile_words(pair_bits);
            let words: Vec<u32> = (0..wpt).map(|_| lcg_next(&mut s)).collect();
            let mut x_tile = [0.0f32; 16];
            for v in &mut x_tile {
                *v = rand_f32(&mut s);
            }

            let mut acc_scalar = [0.0f32; 16];
            let mut acc_simd = [0.0f32; 16];
            hyb_q5_tile_dot_mma_scalar(&words, &lut_f32, &x_tile, &mut acc_scalar, state_bits, pair_bits);
            hyb_q5_tile_dot_mma(&words, &lut_f32, &x_tile, &mut acc_simd, state_bits, pair_bits);

            let norm: f32 = acc_scalar.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            let max_diff = acc_scalar
                .iter()
                .zip(&acc_simd)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let rel_err = max_diff / norm;
            assert!(
                rel_err < 1e-5,
                "tile dot (L={state_bits}, B={pair_bits}) rel_err={rel_err} (max_diff={max_diff})"
            );
        }
    }

    #[test]
    fn hyb_q5_chunk_matvec_256_simd_matches_scalar() {
        let lut_f16x2 = make_test_lut(0xABCD_EF01);
        let lut_f32 = f16x2_lut_to_f32(&lut_f16x2);
        let mut s = 0x5555_4444_3333_2222u64;
        let cols = 512usize;
        let col_tiles = cols / HYB_TILE;

        let x: Vec<f32> = (0..cols).map(|_| rand_f32(&mut s)).collect();
        let col_signs: Vec<f32> = (0..cols)
            .map(|_| if (lcg_next(&mut s) & 1) == 0 { 1.0 } else { -1.0 })
            .collect();
        let mut row_signs = [1.0f32; 256];
        for r in &mut row_signs {
            *r = if (lcg_next(&mut s) & 1) == 0 { 1.0 } else { -1.0 };
        }

        for &(state_bits, pair_bits) in &[(12u32, 4u32), (10u32, 6u32)] {
            let wpt = hyb_tile_words(pair_bits);
            let tiles: Vec<u32> = (0..16 * col_tiles * wpt).map(|_| lcg_next(&mut s)).collect();
            for &(use_in, use_out) in &[(false, false), (true, false), (false, true), (true, true)] {
                let cs = use_in.then_some(col_signs.as_slice());
                let rs = use_out.then_some(&row_signs);
                let mut y_scalar = [0.0f32; 256];
                let mut y_simd = [0.0f32; 256];
                let scale = 0.03125f32;

                hyb_q5_chunk_matvec_256_scalar(
                    &tiles, &lut_f32, &x, cs, rs, &mut y_scalar, cols, state_bits, pair_bits, scale,
                );
                hyb_q5_chunk_matvec_256(
                    &tiles, &lut_f32, &x, cs, rs, &mut y_simd, cols, state_bits, pair_bits, scale,
                );

                let norm: f32 = y_scalar.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                let max_diff = y_scalar
                    .iter()
                    .zip(&y_simd)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let rel_err = max_diff / norm;
                assert!(
                    rel_err < 1e-5,
                    "chunk_matvec (L={state_bits}, B={pair_bits}, in={use_in}, out={use_out}) rel_err={rel_err}"
                );
            }
        }
    }

    #[cfg(feature = "qtip-research")]
    #[test]
    fn hyb_q5_tile_dot_mma_matches_qtip_reference_decoder() {
        use crate::qtip::hyb::{HybCodebook, decode_hyb_tile_mma_l};

        let codebook = HybCodebook::gaussian_for_q(5);
        let lut_f16x2: [u32; 32] = codebook.lut_f16x2.as_slice().try_into().unwrap();
        let lut_f32 = f16x2_lut_to_f32(&lut_f16x2);

        let mut s = 0xDEAD_BEEF_1337_0001u64;
        for &(state_bits, pair_bits) in &[(12u32, 4u32), (10u32, 6u32)] {
            let wpt = hyb_tile_words(pair_bits);
            let words: Vec<u32> = (0..wpt).map(|_| lcg_next(&mut s)).collect();
            let mut x_tile = [0.0f32; 16];
            for v in &mut x_tile {
                *v = rand_f32(&mut s);
            }

            let decoded = decode_hyb_tile_mma_l(&words, state_bits, pair_bits, &codebook, 1.0);
            let mut expected = [0.0f32; 16];
            for r in 0..16 {
                let mut sum = 0.0f32;
                for c in 0..16 {
                    sum += decoded[r * 16 + c] * x_tile[c];
                }
                expected[r] = sum;
            }

            let mut actual = [0.0f32; 16];
            hyb_q5_tile_dot_mma(&words, &lut_f32, &x_tile, &mut actual, state_bits, pair_bits);

            let norm: f32 = expected.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            let max_diff = expected
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let rel_err = max_diff / norm;
            assert!(
                rel_err < 1e-5,
                "qtip reference mismatch (L={state_bits}, B={pair_bits}): rel_err={rel_err} (max_diff={max_diff})"
            );
        }
    }
}
