//! Tier 2B: `8P`-pinned `AVX-VNNI` (`vpdpbusd`) / `AVX2` in-place DDR5 cold MoE expert pool.
//!
//! Stores cold SwiGLU MoE experts (`gate`, `up`: `[inter_dim, d_model]`, `down`: `[d_model, inter_dim]`)
//! in 64B cache-line-aligned symmetric `INT4` (`+8` unsigned offset nibbles in `0..=15` packed 2 per byte
//! + IEEE `f16` per-32-element block scales) arranged in conflict-free `8-row × 32-col` (`128B`) tiles
//! for zero-`hadd` in-lane `u8 × i8 -> i32` dot products:
//! - `AVX-VNNI` (`_mm256_dpbusd_avx_epi32` / `{vex} vpdpbusd`) on Intel Alder/Raptor Lake (`i9-14900K`)
//! - `AVX2 + FMA` (`_mm256_maddubs_epi16` + `_mm256_madd_epi16`) fallback
//! - Portable scalar fallback (100% bit-identical to `AVX-VNNI` and `AVX2`)
//!
//! Cold-expert bursts are dispatched through `HybridCpuDispatcher::global()` strictly onto the
//! `8P` physical P-cores (`< 8 MiB` threshold), eliminating E-core wakeup/barrier stalls.

use crate::{
    Error, Result,
    cpu::tmac::{HybridCpuDispatcher, TOUCHED_BYTES_THRESHOLD},
};
use half::f16;
use rayon::prelude::*;
use std::time::Instant;

/// Symmetric `INT4` + `INT8` group quantization block width (`32` elements).
pub const VNNI_BLK_SIZE: usize = 32;

/// Number of matrix rows processed simultaneously across the 8 `i32` / `f32` lanes of a `YMM` register.
pub const VNNI_ROW_GROUP: usize = 8;

/// Packed weight nibble bytes per `(8-row group, 32-col block)` (`8 * 32 / 2 = 128` bytes = `2` 64B cache lines).
pub const TILE_PACKED_BYTES: usize = (VNNI_ROW_GROUP * VNNI_BLK_SIZE) / 2;

/// Unsigned zero-point offset mapping signed `INT4` `[-8..=7]` into `u8` `[0..=15]`.
pub const VNNI_ZERO_OFFSET: i32 = 8;

/// 64-byte hardware cache line unit guaranteeing 64B heap alignment in safe Rust.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheLine64(pub [u8; 64]);

static EMPTY_CACHE_LINE: CacheLine64 = CacheLine64([0u8; 64]);

/// 64B cache-line-aligned `u8` buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aligned64Bytes {
    lines: Vec<CacheLine64>,
    len: usize,
}

impl Aligned64Bytes {
    pub fn zeroed(len: usize) -> Self {
        let n_lines = len.div_ceil(64);
        Self {
            lines: vec![CacheLine64([0u8; 64]); n_lines],
            len,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        if self.lines.is_empty() {
            EMPTY_CACHE_LINE.0.as_ptr()
        } else {
            self.lines.as_ptr() as *const u8
        }
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        if self.lines.is_empty() {
            std::ptr::NonNull::<CacheLine64>::dangling().as_ptr() as *mut u8
        } else {
            self.lines.as_mut_ptr() as *mut u8
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.lines` holds `len.div_ceil(64) * 64 >= len` initialized `u8`s.
            unsafe { std::slice::from_raw_parts(self.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `self.lines` uniquely owns `>= len` initialized `u8`s.
            unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr(), self.len) }
        }
    }
}

/// 64B cache-line-aligned `u16` buffer (for IEEE `f16` block scales).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aligned64U16 {
    lines: Vec<CacheLine64>,
    len: usize,
}

impl Aligned64U16 {
    pub fn zeroed(len: usize) -> Self {
        let byte_len = len.checked_mul(2).expect("Aligned64U16 byte size overflow");
        let n_lines = byte_len.div_ceil(64);
        Self {
            lines: vec![CacheLine64([0u8; 64]); n_lines],
            len,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u16 {
        if self.lines.is_empty() {
            EMPTY_CACHE_LINE.0.as_ptr() as *const u16
        } else {
            self.lines.as_ptr() as *const u16
        }
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u16 {
        if self.lines.is_empty() {
            std::ptr::NonNull::<CacheLine64>::dangling().as_ptr() as *mut u16
        } else {
            self.lines.as_mut_ptr() as *mut u16
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u16] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `CacheLine64` is 64B-aligned (`>= align_of::<u16>()`) and holds `>= 2 * len` bytes.
            unsafe { std::slice::from_raw_parts(self.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u16] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `CacheLine64` is 64B-aligned and uniquely owns `>= 2 * len` initialized bytes.
            unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr(), self.len) }
        }
    }
}

/// 64B cache-line-aligned `i8` buffer (for per-token quantized activations).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Aligned64I8 {
    lines: Vec<CacheLine64>,
    len: usize,
}

impl Aligned64I8 {
    pub fn zeroed(len: usize) -> Self {
        let n_lines = len.div_ceil(64);
        Self {
            lines: vec![CacheLine64([0u8; 64]); n_lines],
            len,
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const i8 {
        if self.lines.is_empty() {
            EMPTY_CACHE_LINE.0.as_ptr() as *const i8
        } else {
            self.lines.as_ptr() as *const i8
        }
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut i8 {
        if self.lines.is_empty() {
            std::ptr::NonNull::<CacheLine64>::dangling().as_ptr() as *mut i8
        } else {
            self.lines.as_mut_ptr() as *mut i8
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[i8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.lines` holds `>= len` initialized bytes.
            unsafe { std::slice::from_raw_parts(self.as_ptr(), self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [i8] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: `self.lines` uniquely owns `>= len` initialized bytes.
            unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr(), self.len) }
        }
    }

    /// Reinterprets the 64B-aligned `i8` buffer as packed 4-byte `i32` words for `vpbroadcastd`.
    #[inline]
    pub fn as_i32_words(&self) -> &[i32] {
        debug_assert_eq!(self.len % 4, 0);
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `CacheLine64` is 64B-aligned (`>= align_of::<i32>()`) and `self.len` is a multiple of 4.
            unsafe { std::slice::from_raw_parts(self.as_ptr() as *const i32, self.len / 4) }
        }
    }
}

/// ISA execution path selector for `VnniPackedMatrix` and `VnniColdExpertPool`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VnniIsaKernel {
    /// Automatically dispatches `AvxVnni` -> `Avx2` -> `Scalar` using runtime feature detection.
    Auto,
    /// x86_64 `AVX-VNNI` (`{vex} vpdpbusd` via `_mm256_dpbusd_avx_epi32`).
    AvxVnni,
    /// x86_64 `AVX2 + FMA` (`_mm256_maddubs_epi16` + `_mm256_madd_epi16`).
    Avx2,
    /// Portable bit-exact scalar fallback.
    Scalar,
}

/// Returns `true` when the host x86_64 CPU supports `AVX-VNNI` + `AVX2` + `FMA` + `F16C`.
#[inline]
pub fn has_avx_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avxvnni")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` when the host x86_64 CPU supports `AVX2` + `FMA` + `F16C`.
#[inline]
pub fn has_avx2_fma_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Resolves `VnniIsaKernel::Auto` (or validates an explicit ISA request) against host CPU features.
#[inline]
pub fn resolve_vnni_isa(requested: VnniIsaKernel) -> VnniIsaKernel {
    match requested {
        VnniIsaKernel::Auto => {
            if has_avx_vnni() {
                VnniIsaKernel::AvxVnni
            } else if has_avx2_fma_f16c() {
                VnniIsaKernel::Avx2
            } else {
                VnniIsaKernel::Scalar
            }
        }
        VnniIsaKernel::AvxVnni => {
            if has_avx_vnni() {
                VnniIsaKernel::AvxVnni
            } else if has_avx2_fma_f16c() {
                VnniIsaKernel::Avx2
            } else {
                VnniIsaKernel::Scalar
            }
        }
        VnniIsaKernel::Avx2 => {
            if has_avx2_fma_f16c() {
                VnniIsaKernel::Avx2
            } else {
                VnniIsaKernel::Scalar
            }
        }
        VnniIsaKernel::Scalar => VnniIsaKernel::Scalar,
    }
}

/// Per-token symmetric `INT8` (`[-127..127]`) block-32 quantized activation vector.
#[derive(Clone, Debug)]
pub struct QuantizedActI8 {
    pub cols: usize,
    pub padded_cols: usize,
    pub n_blocks: usize,
    pub q_i8: Aligned64I8,
    pub scales: Vec<f32>,
    /// Pre-multiplied `8 * sum_{k=0..31} q_i8[32*b + k]` compensating `+8` weight offset.
    pub sums_x8: Vec<i32>,
}

impl QuantizedActI8 {
    pub fn with_capacity(cols: usize) -> Self {
        let padded_cols = cols.div_ceil(VNNI_BLK_SIZE) * VNNI_BLK_SIZE;
        let n_blocks = padded_cols / VNNI_BLK_SIZE;
        Self {
            cols,
            padded_cols,
            n_blocks,
            q_i8: Aligned64I8::zeroed(padded_cols),
            scales: vec![0.0f32; n_blocks],
            sums_x8: vec![0i32; n_blocks],
        }
    }

    #[inline]
    pub fn quantize(x: &[f32]) -> Self {
        Self::quantize_with_isa(x, VnniIsaKernel::Auto)
    }

    #[inline]
    pub fn quantize_with_isa(x: &[f32], isa: VnniIsaKernel) -> Self {
        let mut out = Self::with_capacity(x.len());
        out.quantize_into(x, isa);
        out
    }

    #[inline]
    pub fn quantize_into(&mut self, x: &[f32], isa: VnniIsaKernel) {
        let cols = x.len();
        let padded_cols = cols.div_ceil(VNNI_BLK_SIZE) * VNNI_BLK_SIZE;
        let n_blocks = padded_cols / VNNI_BLK_SIZE;
        if self.padded_cols != padded_cols {
            *self = Self::with_capacity(cols);
        } else {
            self.cols = cols;
        }
        if n_blocks == 0 {
            return;
        }

        let resolved = resolve_vnni_isa(isa);
        #[cfg(target_arch = "x86_64")]
        if matches!(resolved, VnniIsaKernel::AvxVnni | VnniIsaKernel::Avx2) {
            let full_blocks = cols / VNNI_BLK_SIZE;
            if full_blocks > 0 {
                // SAFETY: `resolve_vnni_isa` verified `avx2` support on x86_64.
                unsafe {
                    quantize_blocks_avx2(
                        x.as_ptr(),
                        full_blocks,
                        self.q_i8.as_mut_ptr(),
                        self.scales.as_mut_ptr(),
                        self.sums_x8.as_mut_ptr(),
                    );
                }
            }
            if full_blocks < n_blocks {
                quantize_tail_block_scalar(
                    &x[full_blocks * VNNI_BLK_SIZE..],
                    &mut self.q_i8.as_mut_slice()[full_blocks * VNNI_BLK_SIZE..padded_cols],
                    &mut self.scales[full_blocks],
                    &mut self.sums_x8[full_blocks],
                );
            }
            return;
        }

        quantize_all_blocks_scalar(
            x,
            self.q_i8.as_mut_slice(),
            &mut self.scales,
            &mut self.sums_x8,
        );
    }
}

#[inline]
fn quantize_tail_block_scalar(
    src: &[f32],
    dst_q: &mut [i8],
    dst_scale: &mut f32,
    dst_sum_x8: &mut i32,
) {
    debug_assert_eq!(dst_q.len(), VNNI_BLK_SIZE);
    let mut amax = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        dst_q.fill(0);
        *dst_scale = 0.0;
        *dst_sum_x8 = 0;
        return;
    }
    let scale = amax * (1.0 / 127.0);
    let inv_scale = 127.0 / amax;
    let mut sum = 0i32;
    for (i, out_q) in dst_q.iter_mut().enumerate() {
        if i < src.len() {
            let q = (src[i] * inv_scale)
                .round_ties_even()
                .clamp(-127.0, 127.0) as i8;
            *out_q = q;
            sum += i32::from(q);
        } else {
            *out_q = 0;
        }
    }
    *dst_scale = scale;
    *dst_sum_x8 = sum * VNNI_ZERO_OFFSET;
}

fn quantize_all_blocks_scalar(
    x: &[f32],
    dst_q: &mut [i8],
    dst_scales: &mut [f32],
    dst_sums_x8: &mut [i32],
) {
    let n_blocks = dst_scales.len();
    for b in 0..n_blocks {
        let start = b * VNNI_BLK_SIZE;
        let end = (start + VNNI_BLK_SIZE).min(x.len());
        quantize_tail_block_scalar(
            &x[start..end],
            &mut dst_q[start..start + VNNI_BLK_SIZE],
            &mut dst_scales[b],
            &mut dst_sums_x8[b],
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_blocks_avx2(
    x_ptr: *const f32,
    full_blocks: usize,
    q_ptr: *mut i8,
    scales_ptr: *mut f32,
    sums_x8_ptr: *mut i32,
) {
    use std::arch::x86_64::*;

    let sign_mask = _mm256_set1_ps(-0.0f32);
    let min_v = _mm256_set1_ps(-127.0f32);
    let max_v = _mm256_set1_ps(127.0f32);
    let xor_80 = _mm256_set1_epi8(-128i8);
    let zero256 = _mm256_setzero_si256();

    for b in 0..full_blocks {
        let xp = unsafe { x_ptr.add(b * 32) };
        let v0 = unsafe { _mm256_loadu_ps(xp) };
        let v1 = unsafe { _mm256_loadu_ps(xp.add(8)) };
        let v2 = unsafe { _mm256_loadu_ps(xp.add(16)) };
        let v3 = unsafe { _mm256_loadu_ps(xp.add(24)) };

        let a01 = _mm256_max_ps(
            _mm256_andnot_ps(sign_mask, v0),
            _mm256_andnot_ps(sign_mask, v1),
        );
        let a23 = _mm256_max_ps(
            _mm256_andnot_ps(sign_mask, v2),
            _mm256_andnot_ps(sign_mask, v3),
        );
        let am256 = _mm256_max_ps(a01, a23);
        let am128 = _mm_max_ps(
            _mm256_castps256_ps128(am256),
            _mm256_extractf128_ps(am256, 1),
        );
        let shuf64 = _mm_max_ps(am128, _mm_movehl_ps(am128, am128));
        let shuf32 = _mm_max_ss(shuf64, _mm_shuffle_ps(shuf64, shuf64, 1));
        let amax = _mm_cvtss_f32(shuf32);

        if amax == 0.0 {
            unsafe {
                _mm256_store_si256(q_ptr.add(b * 32) as *mut __m256i, zero256);
                *scales_ptr.add(b) = 0.0;
                *sums_x8_ptr.add(b) = 0;
            }
            continue;
        }

        let scale = amax * (1.0 / 127.0);
        let inv_v = _mm256_set1_ps(127.0 / amax);

        let r0 = _mm256_min_ps(
            max_v,
            _mm256_max_ps(
                min_v,
                _mm256_round_ps(
                    _mm256_mul_ps(v0, inv_v),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
                ),
            ),
        );
        let r1 = _mm256_min_ps(
            max_v,
            _mm256_max_ps(
                min_v,
                _mm256_round_ps(
                    _mm256_mul_ps(v1, inv_v),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
                ),
            ),
        );
        let r2 = _mm256_min_ps(
            max_v,
            _mm256_max_ps(
                min_v,
                _mm256_round_ps(
                    _mm256_mul_ps(v2, inv_v),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
                ),
            ),
        );
        let r3 = _mm256_min_ps(
            max_v,
            _mm256_max_ps(
                min_v,
                _mm256_round_ps(
                    _mm256_mul_ps(v3, inv_v),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
                ),
            ),
        );

        let i0 = _mm256_cvtps_epi32(r0);
        let i1 = _mm256_cvtps_epi32(r1);
        let i2 = _mm256_cvtps_epi32(r2);
        let i3 = _mm256_cvtps_epi32(r3);

        let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        let q_vec = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);

        let u_vec = _mm256_xor_si256(q_vec, xor_80);
        let sad = _mm256_sad_epu8(u_vec, zero256);
        let sad128 = _mm_add_epi64(
            _mm256_castsi256_si128(sad),
            _mm256_extracti128_si256(sad, 1),
        );
        let sum_u = _mm_cvtsi128_si64(_mm_add_epi64(sad128, _mm_srli_si128(sad128, 8))) as i32;
        let sum_signed = sum_u - 4096;

        unsafe {
            _mm256_store_si256(q_ptr.add(b * 32) as *mut __m256i, q_vec);
            *scales_ptr.add(b) = scale;
            *sums_x8_ptr.add(b) = sum_signed * VNNI_ZERO_OFFSET;
        }
    }
}

/// 64B cache-line-aligned symmetric `INT4` (`+8` unsigned offset nibbles + `f16` block-32 scales)
/// matrix packed into conflict-free `8-row × 32-col` (`128B`) tiles for `vpdpbusd` / `AVX2`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VnniPackedMatrix {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub padded_cols: usize,
    pub n_row_groups: usize,
    pub n_blocks: usize,
    /// `[n_row_groups, n_blocks, 128]` unsigned nibble-packed bytes (`64B`-aligned).
    pub packed_u4: Aligned64Bytes,
    /// `[n_row_groups, n_blocks, 8]` IEEE `f16` bits (`64B`-aligned).
    pub scales_f16: Aligned64U16,
}

impl VnniPackedMatrix {
    /// Quantizes row-major `[rows, cols]` `f32` weights into 64B-aligned `VnniPackedMatrix`.
    pub fn quantize(weights: &[f32], rows: usize, cols: usize) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(Error::Invalid(
                "VnniPackedMatrix::quantize requires non-zero rows and cols".into(),
            ));
        }
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| Error::Invalid("VnniPackedMatrix shape overflow".into()))?;
        if weights.len() != expected {
            return Err(Error::Invalid(format!(
                "VnniPackedMatrix::quantize expected {expected} weights for {rows}x{cols}, got {}",
                weights.len()
            )));
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(Error::Invalid(
                "non-finite weight encountered in VnniPackedMatrix::quantize".into(),
            ));
        }

        let padded_rows = rows.div_ceil(VNNI_ROW_GROUP) * VNNI_ROW_GROUP;
        let padded_cols = cols.div_ceil(VNNI_BLK_SIZE) * VNNI_BLK_SIZE;
        let n_row_groups = padded_rows / VNNI_ROW_GROUP;
        let n_blocks = padded_cols / VNNI_BLK_SIZE;

        let mut packed_u4 = Aligned64Bytes::zeroed(n_row_groups * n_blocks * TILE_PACKED_BYTES);
        let mut scales_f16 = Aligned64U16::zeroed(n_row_groups * n_blocks * VNNI_ROW_GROUP);

        let rg_packed_stride = n_blocks * TILE_PACKED_BYTES;
        let rg_scale_stride = n_blocks * VNNI_ROW_GROUP;

        packed_u4
            .as_mut_slice()
            .par_chunks_exact_mut(rg_packed_stride)
            .zip(scales_f16.as_mut_slice().par_chunks_exact_mut(rg_scale_stride))
            .enumerate()
            .for_each(|(rg, (rg_packed, rg_scales))| {
                let r_base = rg * VNNI_ROW_GROUP;
                let mut row_u = [[VNNI_ZERO_OFFSET as u8; VNNI_BLK_SIZE]; VNNI_ROW_GROUP];
                let mut src_blk = [0.0f32; VNNI_BLK_SIZE];

                for b in 0..n_blocks {
                    let c_base = b * VNNI_BLK_SIZE;
                    let valid_cols = cols.saturating_sub(c_base).min(VNNI_BLK_SIZE);
                    let scale_dst = &mut rg_scales[b * VNNI_ROW_GROUP..(b + 1) * VNNI_ROW_GROUP];

                    for m in 0..VNNI_ROW_GROUP {
                        let r = r_base + m;
                        if r < rows && valid_cols > 0 {
                            src_blk.fill(0.0);
                            src_blk[..valid_cols].copy_from_slice(
                                &weights[r * cols + c_base..r * cols + c_base + valid_cols],
                            );
                            let (s_bits, u_vals) = quantize_weight_block32(&src_blk, valid_cols);
                            scale_dst[m] = s_bits;
                            row_u[m] = u_vals;
                        } else {
                            scale_dst[m] = 0;
                            row_u[m] = [VNNI_ZERO_OFFSET as u8; VNNI_BLK_SIZE];
                        }
                    }

                    let tile_dst =
                        &mut rg_packed[b * TILE_PACKED_BYTES..(b + 1) * TILE_PACKED_BYTES];
                    for p in 0..4 {
                        for m in 0..VNNI_ROW_GROUP {
                            for c in 0..4 {
                                let u_lo = row_u[m][8 * p + c] & 0x0F;
                                let u_hi = row_u[m][8 * p + 4 + c] & 0x0F;
                                tile_dst[p * 32 + m * 4 + c] = u_lo | (u_hi << 4);
                            }
                        }
                    }
                }
            });

        Ok(Self {
            rows,
            cols,
            padded_rows,
            padded_cols,
            n_row_groups,
            n_blocks,
            packed_u4,
            scales_f16,
        })
    }

    /// Physical DDR5 footprint in bytes (packed INT4 nibbles + IEEE `f16` block scales).
    #[inline]
    pub fn byte_footprint(&self) -> usize {
        self.packed_u4.len() + self.scales_f16.len() * 2
    }

    /// Evaluates one 8-row group `rg` (`rows rg*8 .. rg*8+8`) against `q_act`.
    #[inline]
    pub fn eval_row_group(
        &self,
        rg: usize,
        q_act: &QuantizedActI8,
        isa: VnniIsaKernel,
    ) -> [f32; VNNI_ROW_GROUP] {
        debug_assert!(rg < self.n_row_groups);
        debug_assert_eq!(q_act.n_blocks, self.n_blocks);

        let rg_packed_off = rg * self.n_blocks * TILE_PACKED_BYTES;
        let rg_scale_off = rg * self.n_blocks * VNNI_ROW_GROUP;

        let resolved = resolve_vnni_isa(isa);
        #[cfg(target_arch = "x86_64")]
        match resolved {
            VnniIsaKernel::AvxVnni => {
                // SAFETY: `resolve_vnni_isa` verified `avxvnni`, `avx2`, `fma`, and `f16c`.
                return unsafe {
                    eval_row_group_avx_vnni(
                        self.packed_u4.as_ptr().add(rg_packed_off),
                        self.scales_f16.as_ptr().add(rg_scale_off),
                        q_act.q_i8.as_i32_words().as_ptr(),
                        q_act.scales.as_ptr(),
                        q_act.sums_x8.as_ptr(),
                        self.n_blocks,
                    )
                };
            }
            VnniIsaKernel::Avx2 => {
                // SAFETY: `resolve_vnni_isa` verified `avx2`, `fma`, and `f16c`.
                return unsafe {
                    eval_row_group_avx2(
                        self.packed_u4.as_ptr().add(rg_packed_off),
                        self.scales_f16.as_ptr().add(rg_scale_off),
                        q_act.q_i8.as_i32_words().as_ptr(),
                        q_act.scales.as_ptr(),
                        q_act.sums_x8.as_ptr(),
                        self.n_blocks,
                    )
                };
            }
            VnniIsaKernel::Scalar | VnniIsaKernel::Auto => {}
        }

        eval_row_group_scalar(
            &self.packed_u4.as_slice()[rg_packed_off..rg_packed_off + self.n_blocks * TILE_PACKED_BYTES],
            &self.scales_f16.as_slice()[rg_scale_off..rg_scale_off + self.n_blocks * VNNI_ROW_GROUP],
            q_act.q_i8.as_slice(),
            &q_act.scales,
            &q_act.sums_x8,
            self.n_blocks,
        )
    }

    /// Single-matrix GEMV (`y = W * x`) using runtime-dispatched `AVX-VNNI` / `AVX2` / `Scalar`.
    pub fn gemv(&self, x: &[f32], y: &mut [f32], isa: VnniIsaKernel) -> Result<()> {
        if x.len() != self.cols || y.len() != self.rows {
            return Err(Error::Invalid(format!(
                "VnniPackedMatrix::gemv shape mismatch: matrix {}x{}, x={}, y={}",
                self.rows,
                self.cols,
                x.len(),
                y.len()
            )));
        }
        let q_act = QuantizedActI8::quantize_with_isa(x, isa);
        for rg in 0..self.n_row_groups {
            let vals = self.eval_row_group(rg, &q_act, isa);
            let r0 = rg * VNNI_ROW_GROUP;
            let valid = (self.rows - r0).min(VNNI_ROW_GROUP);
            y[r0..r0 + valid].copy_from_slice(&vals[..valid]);
        }
        Ok(())
    }
}

/// MSE-optimal symmetric `INT4` (`[-8..=7]`, stored `+8` as `0..=15`) quantizer for 32 weights
/// with an exact non-negative IEEE `f16` block scale.
#[inline]
fn quantize_weight_block32(src: &[f32; VNNI_BLK_SIZE], valid_cols: usize) -> (u16, [u8; VNNI_BLK_SIZE]) {
    let mut bmax = 0.0f32;
    for &v in &src[..valid_cols] {
        let a = v.abs();
        if a > bmax {
            bmax = a;
        }
    }
    if bmax == 0.0 {
        return (0u16, [VNNI_ZERO_OFFSET as u8; VNNI_BLK_SIZE]);
    }

    // 16-step clipping search in [0.55..=1.05] + 2 Lloyd-Max least-squares scale updates (`<w,q>/<q,q>`)
    // evaluated at exact runtime IEEE `f16` precision.
    let base = bmax * (1.0 / 7.5);
    let mut best_f16 = f16::from_f32(base);
    if !best_f16.is_finite() || best_f16.to_f32() <= 0.0 {
        best_f16 = f16::from_bits(0x0001);
    }
    let mut best_err = f32::INFINITY;

    for step in 0..=16 {
        let ratio = 0.55 + (step as f32) * (0.50 / 16.0);
        let mut s = base * ratio;
        for _ in 0..2 {
            if s <= 0.0 {
                break;
            }
            let inv_s = 1.0 / s;
            let mut wq = 0.0f32;
            let mut qq = 0.0f32;
            for &v in &src[..valid_cols] {
                let q = (v * inv_s).round_ties_even().clamp(-8.0, 7.0);
                wq = v.mul_add(q, wq);
                qq = q.mul_add(q, qq);
            }
            if qq > 0.0 {
                s = wq / qq;
            }
        }
        let cand_f16 = f16::from_f32(s);
        if !cand_f16.is_finite() {
            continue;
        }
        let sf = cand_f16.to_f32();
        if sf <= 0.0 {
            continue;
        }
        let inv_sf = 1.0 / sf;
        let mut err = 0.0f32;
        for &v in &src[..valid_cols] {
            let q = (v * inv_sf).round_ties_even().clamp(-8.0, 7.0);
            let d = v - q * sf;
            err = d.mul_add(d, err);
        }
        if err < best_err {
            best_err = err;
            best_f16 = cand_f16;
        }
    }

    let s = best_f16.to_f32();
    let inv_s = if s > 0.0 { 1.0 / s } else { 0.0 };
    let mut out_u = [VNNI_ZERO_OFFSET as u8; VNNI_BLK_SIZE];
    for i in 0..valid_cols {
        let q = (src[i] * inv_s).round_ties_even().clamp(-8.0, 7.0) as i32;
        out_u[i] = (q + VNNI_ZERO_OFFSET) as u8;
    }
    (best_f16.to_bits(), out_u)
}

#[inline]
fn eval_row_group_scalar(
    rg_packed: &[u8],
    rg_scales_f16: &[u16],
    q_i8: &[i8],
    x_scales: &[f32],
    x_sums_x8: &[i32],
    n_blocks: usize,
) -> [f32; VNNI_ROW_GROUP] {
    let mut acc = [0.0f32; VNNI_ROW_GROUP];
    for b in 0..n_blocks {
        let tile = &rg_packed[b * TILE_PACKED_BYTES..(b + 1) * TILE_PACKED_BYTES];
        let w_scales = &rg_scales_f16[b * VNNI_ROW_GROUP..(b + 1) * VNNI_ROW_GROUP];
        let q_blk = &q_i8[b * VNNI_BLK_SIZE..(b + 1) * VNNI_BLK_SIZE];
        let sx = x_scales[b];
        let sum_x8 = x_sums_x8[b];

        let mut dots = [0i32; VNNI_ROW_GROUP];
        for p in 0..4 {
            for m in 0..VNNI_ROW_GROUP {
                let mut s_lo = 0i32;
                let mut s_hi = 0i32;
                for c in 0..4 {
                    let byte = tile[p * 32 + m * 4 + c];
                    let u_lo = i32::from(byte & 0x0F);
                    let u_hi = i32::from(byte >> 4);
                    s_lo += u_lo * i32::from(q_blk[8 * p + c]);
                    s_hi += u_hi * i32::from(q_blk[8 * p + 4 + c]);
                }
                dots[m] += s_lo + s_hi;
            }
        }

        for m in 0..VNNI_ROW_GROUP {
            let signed_dot = (dots[m] - sum_x8) as f32;
            let sw = f16::from_bits(w_scales[m]).to_f32();
            let eff_scale = sw * sx;
            acc[m] = signed_dot.mul_add(eff_scale, acc[m]);
        }
    }
    acc
}

/// x86_64 `AVX-VNNI` (`_mm256_dpbusd_avx_epi32` -> `{vex} vpdpbusd`) 8-row microkernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn eval_row_group_avx_vnni(
    packed_ptr: *const u8,
    scales_f16_ptr: *const u16,
    q_words_ptr: *const i32,
    x_scales_ptr: *const f32,
    x_sums_x8_ptr: *const i32,
    n_blocks: usize,
) -> [f32; VNNI_ROW_GROUP] {
    use std::arch::x86_64::*;

    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut acc_f32 = _mm256_setzero_ps();

    for b in 0..n_blocks {
        let tp = unsafe { packed_ptr.add(b * TILE_PACKED_BYTES) };
        let qp = unsafe { q_words_ptr.add(b * 8) };
        let mut acc_i32 = _mm256_setzero_si256();

        for p in 0..4 {
            let w_raw = unsafe { _mm256_load_si256(tp.add(p * 32) as *const __m256i) };
            let u_lo = _mm256_and_si256(w_raw, mask_0f);
            let u_hi = _mm256_and_si256(_mm256_srli_epi16(w_raw, 4), mask_0f);
            let q_lo = unsafe { _mm256_set1_epi32(*qp.add(2 * p)) };
            let q_hi = unsafe { _mm256_set1_epi32(*qp.add(2 * p + 1)) };
            acc_i32 = _mm256_dpbusd_avx_epi32(acc_i32, u_lo, q_lo);
            acc_i32 = _mm256_dpbusd_avx_epi32(acc_i32, u_hi, q_hi);
        }

        let sum_x8 = unsafe { _mm256_set1_epi32(*x_sums_x8_ptr.add(b)) };
        let signed_dots = _mm256_sub_epi32(acc_i32, sum_x8);
        let dots_f32 = _mm256_cvtepi32_ps(signed_dots);
        let sw_f16 = unsafe { _mm_load_si128(scales_f16_ptr.add(b * VNNI_ROW_GROUP) as *const __m128i) };
        let sw_f32 = _mm256_cvtph_ps(sw_f16);
        let v_sx = unsafe { _mm256_set1_ps(*x_scales_ptr.add(b)) };
        let eff_scale = _mm256_mul_ps(sw_f32, v_sx);
        acc_f32 = _mm256_fmadd_ps(dots_f32, eff_scale, acc_f32);
    }

    let mut out = [0.0f32; VNNI_ROW_GROUP];
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), acc_f32) };
    out
}

/// Fused dual-projection (`gate` + `up`) `AVX-VNNI` 8-row microkernel reusing `q_act` in registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni,fma,f16c")]
unsafe fn eval_dual_row_group_avx_vnni(
    gate_packed_ptr: *const u8,
    gate_scales_f16_ptr: *const u16,
    up_packed_ptr: *const u8,
    up_scales_f16_ptr: *const u16,
    q_words_ptr: *const i32,
    x_scales_ptr: *const f32,
    x_sums_x8_ptr: *const i32,
    n_blocks: usize,
) -> ([f32; VNNI_ROW_GROUP], [f32; VNNI_ROW_GROUP]) {
    use std::arch::x86_64::*;

    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut acc_g = _mm256_setzero_ps();
    let mut acc_u = _mm256_setzero_ps();

    for b in 0..n_blocks {
        let gp = unsafe { gate_packed_ptr.add(b * TILE_PACKED_BYTES) };
        let up = unsafe { up_packed_ptr.add(b * TILE_PACKED_BYTES) };
        let qp = unsafe { q_words_ptr.add(b * 8) };
        let mut gi32 = _mm256_setzero_si256();
        let mut ui32 = _mm256_setzero_si256();

        for p in 0..4 {
            let q_lo = unsafe { _mm256_set1_epi32(*qp.add(2 * p)) };
            let q_hi = unsafe { _mm256_set1_epi32(*qp.add(2 * p + 1)) };

            let wg = unsafe { _mm256_load_si256(gp.add(p * 32) as *const __m256i) };
            gi32 = _mm256_dpbusd_avx_epi32(gi32, _mm256_and_si256(wg, mask_0f), q_lo);
            gi32 = _mm256_dpbusd_avx_epi32(
                gi32,
                _mm256_and_si256(_mm256_srli_epi16(wg, 4), mask_0f),
                q_hi,
            );

            let wu = unsafe { _mm256_load_si256(up.add(p * 32) as *const __m256i) };
            ui32 = _mm256_dpbusd_avx_epi32(ui32, _mm256_and_si256(wu, mask_0f), q_lo);
            ui32 = _mm256_dpbusd_avx_epi32(
                ui32,
                _mm256_and_si256(_mm256_srli_epi16(wu, 4), mask_0f),
                q_hi,
            );
        }

        let sum_x8 = unsafe { _mm256_set1_epi32(*x_sums_x8_ptr.add(b)) };
        let v_sx = unsafe { _mm256_set1_ps(*x_scales_ptr.add(b)) };

        let gd_f32 = _mm256_cvtepi32_ps(_mm256_sub_epi32(gi32, sum_x8));
        let g_sw = _mm256_cvtph_ps(unsafe {
            _mm_load_si128(gate_scales_f16_ptr.add(b * VNNI_ROW_GROUP) as *const __m128i)
        });
        acc_g = _mm256_fmadd_ps(gd_f32, _mm256_mul_ps(g_sw, v_sx), acc_g);

        let ud_f32 = _mm256_cvtepi32_ps(_mm256_sub_epi32(ui32, sum_x8));
        let u_sw = _mm256_cvtph_ps(unsafe {
            _mm_load_si128(up_scales_f16_ptr.add(b * VNNI_ROW_GROUP) as *const __m128i)
        });
        acc_u = _mm256_fmadd_ps(ud_f32, _mm256_mul_ps(u_sw, v_sx), acc_u);
    }

    let mut out_g = [0.0f32; VNNI_ROW_GROUP];
    let mut out_u = [0.0f32; VNNI_ROW_GROUP];
    unsafe {
        _mm256_storeu_ps(out_g.as_mut_ptr(), acc_g);
        _mm256_storeu_ps(out_u.as_mut_ptr(), acc_u);
    }
    (out_g, out_u)
}

/// x86_64 `AVX2 + FMA` (`_mm256_maddubs_epi16` + `_mm256_madd_epi16`) 8-row fallback microkernel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn eval_row_group_avx2(
    packed_ptr: *const u8,
    scales_f16_ptr: *const u16,
    q_words_ptr: *const i32,
    x_scales_ptr: *const f32,
    x_sums_x8_ptr: *const i32,
    n_blocks: usize,
) -> [f32; VNNI_ROW_GROUP] {
    use std::arch::x86_64::*;

    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc_f32 = _mm256_setzero_ps();

    for b in 0..n_blocks {
        let tp = unsafe { packed_ptr.add(b * TILE_PACKED_BYTES) };
        let qp = unsafe { q_words_ptr.add(b * 8) };
        let mut acc_i32 = _mm256_setzero_si256();

        for p in 0..4 {
            let w_raw = unsafe { _mm256_load_si256(tp.add(p * 32) as *const __m256i) };
            let u_lo = _mm256_and_si256(w_raw, mask_0f);
            let u_hi = _mm256_and_si256(_mm256_srli_epi16(w_raw, 4), mask_0f);
            let q_lo = unsafe { _mm256_set1_epi32(*qp.add(2 * p)) };
            let q_hi = unsafe { _mm256_set1_epi32(*qp.add(2 * p + 1)) };

            let prod_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(u_lo, q_lo), ones_16);
            let prod_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(u_hi, q_hi), ones_16);
            acc_i32 = _mm256_add_epi32(acc_i32, _mm256_add_epi32(prod_lo, prod_hi));
        }

        let sum_x8 = unsafe { _mm256_set1_epi32(*x_sums_x8_ptr.add(b)) };
        let signed_dots = _mm256_sub_epi32(acc_i32, sum_x8);
        let dots_f32 = _mm256_cvtepi32_ps(signed_dots);
        let sw_f16 = unsafe { _mm_load_si128(scales_f16_ptr.add(b * VNNI_ROW_GROUP) as *const __m128i) };
        let sw_f32 = _mm256_cvtph_ps(sw_f16);
        let v_sx = unsafe { _mm256_set1_ps(*x_scales_ptr.add(b)) };
        let eff_scale = _mm256_mul_ps(sw_f32, v_sx);
        acc_f32 = _mm256_fmadd_ps(dots_f32, eff_scale, acc_f32);
    }

    let mut out = [0.0f32; VNNI_ROW_GROUP];
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), acc_f32) };
    out
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Cold SwiGLU MoE expert (`gate`, `up`: `[inter_dim, d_model]`, `down`: `[d_model, inter_dim]`)
/// stored in 64B cache-line-aligned DDR5 `INT4` (`+8` unsigned nibbles + `f16` block-32 scales).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VnniExpertWeights {
    pub d_model: usize,
    pub inter_dim: usize,
    pub gate: VnniPackedMatrix,
    pub up: VnniPackedMatrix,
    pub down: VnniPackedMatrix,
}

impl VnniExpertWeights {
    /// Quantizes `[inter_dim, d_model]` (`gate`, `up`) and `[d_model, inter_dim]` (`down`) FP32 slices.
    pub fn quantize(
        gate_f32: &[f32],
        up_f32: &[f32],
        down_f32: &[f32],
        d_model: usize,
        inter_dim: usize,
    ) -> Result<Self> {
        let gate = VnniPackedMatrix::quantize(gate_f32, inter_dim, d_model)?;
        let up = VnniPackedMatrix::quantize(up_f32, inter_dim, d_model)?;
        let down = VnniPackedMatrix::quantize(down_f32, d_model, inter_dim)?;
        Ok(Self {
            d_model,
            inter_dim,
            gate,
            up,
            down,
        })
    }

    /// Physical DDR5 byte footprint of this expert (`gate + up + down`).
    #[inline]
    pub fn byte_footprint(&self) -> usize {
        self.gate.byte_footprint() + self.up.byte_footprint() + self.down.byte_footprint()
    }

    #[inline]
    fn eval_gate_up_row_group(
        &self,
        rg: usize,
        q_x: &QuantizedActI8,
        isa: VnniIsaKernel,
    ) -> ([f32; VNNI_ROW_GROUP], [f32; VNNI_ROW_GROUP]) {
        #[cfg(target_arch = "x86_64")]
        if resolve_vnni_isa(isa) == VnniIsaKernel::AvxVnni {
            let off = rg * self.gate.n_blocks * TILE_PACKED_BYTES;
            let sc_off = rg * self.gate.n_blocks * VNNI_ROW_GROUP;
            // SAFETY: `resolve_vnni_isa` verified `avxvnni`, `avx2`, `fma`, and `f16c`.
            return unsafe {
                eval_dual_row_group_avx_vnni(
                    self.gate.packed_u4.as_ptr().add(off),
                    self.gate.scales_f16.as_ptr().add(sc_off),
                    self.up.packed_u4.as_ptr().add(off),
                    self.up.scales_f16.as_ptr().add(sc_off),
                    q_x.q_i8.as_i32_words().as_ptr(),
                    q_x.scales.as_ptr(),
                    q_x.sums_x8.as_ptr(),
                    self.gate.n_blocks,
                )
            };
        }

        (
            self.gate.eval_row_group(rg, q_x, isa),
            self.up.eval_row_group(rg, q_x, isa),
        )
    }

    /// Single-threaded evaluation accumulating `router_weight * (W_down @ (SiLU(W_gate @ x) * (W_up @ x)))`.
    pub fn forward_single_prequantized(
        &self,
        q_x: &QuantizedActI8,
        router_weight: f32,
        y_acc: &mut [f32],
        isa: VnniIsaKernel,
    ) -> Result<()> {
        if q_x.cols != self.d_model || y_acc.len() != self.d_model {
            return Err(Error::Invalid(
                "VnniExpertWeights::forward_single_prequantized dimension mismatch".into(),
            ));
        }
        let mut inter = vec![0.0f32; self.inter_dim];
        for rg in 0..self.gate.n_row_groups {
            let (gv, uv) = self.eval_gate_up_row_group(rg, q_x, isa);
            let r0 = rg * VNNI_ROW_GROUP;
            let valid = (self.inter_dim - r0).min(VNNI_ROW_GROUP);
            for m in 0..valid {
                inter[r0 + m] = silu(gv[m]) * uv[m];
            }
        }
        let q_inter = QuantizedActI8::quantize_with_isa(&inter, isa);
        for rg in 0..self.down.n_row_groups {
            let dv = self.down.eval_row_group(rg, &q_inter, isa);
            let r0 = rg * VNNI_ROW_GROUP;
            let valid = (self.d_model - r0).min(VNNI_ROW_GROUP);
            for m in 0..valid {
                y_acc[r0 + m] = dv[m].mul_add(router_weight, y_acc[r0 + m]);
            }
        }
        Ok(())
    }
}

/// Execution telemetry returned by `VnniColdExpertPool`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VnniExecStats {
    pub active_experts: usize,
    pub touched_bytes: usize,
    pub quant_ns: u64,
    pub used_e_cores: bool,
    pub isa: VnniIsaKernel,
}

/// Single `(token_idx, expert_id, weight)` routing assignment for batched cold-expert execution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatchedExpertAssign {
    pub token_idx: usize,
    pub expert_id: usize,
    pub weight: f32,
}

/// DDR5 cold-expert pool evaluated in-place on `8P` P-cores via `HybridCpuDispatcher::global()`.
pub struct VnniColdExpertPool {
    d_model: usize,
    inter_dim: usize,
    experts: Vec<VnniExpertWeights>,
}

impl VnniColdExpertPool {
    /// Creates a `VnniColdExpertPool` from pre-quantized `VnniExpertWeights`.
    pub fn new(experts: Vec<VnniExpertWeights>, d_model: usize, inter_dim: usize) -> Result<Self> {
        if d_model == 0 || inter_dim == 0 {
            return Err(Error::Invalid(
                "VnniColdExpertPool requires non-zero d_model and inter_dim".into(),
            ));
        }
        for (idx, exp) in experts.iter().enumerate() {
            if exp.d_model != d_model || exp.inter_dim != inter_dim {
                return Err(Error::Invalid(format!(
                    "VnniColdExpertPool expert {idx} shape ({}, {}) != ({d_model}, {inter_dim})",
                    exp.d_model, exp.inter_dim
                )));
            }
        }
        Ok(Self {
            d_model,
            inter_dim,
            experts,
        })
    }

    /// Quantizes a contiguous stack of `n_experts` FP32 SwiGLU experts into a DDR5 `VnniColdExpertPool`.
    pub fn quantize_stack(
        gate_stack: &[f32],
        up_stack: &[f32],
        down_stack: &[f32],
        n_experts: usize,
        d_model: usize,
        inter_dim: usize,
    ) -> Result<Self> {
        if d_model == 0 || inter_dim == 0 {
            return Err(Error::Invalid(
                "VnniColdExpertPool::quantize_stack requires non-zero dimensions".into(),
            ));
        }
        let gu_stride = inter_dim
            .checked_mul(d_model)
            .ok_or_else(|| Error::Invalid("VnniColdExpertPool shape overflow".into()))?;
        let expected = n_experts
            .checked_mul(gu_stride)
            .ok_or_else(|| Error::Invalid("VnniColdExpertPool total shape overflow".into()))?;
        if gate_stack.len() != expected || up_stack.len() != expected || down_stack.len() != expected
        {
            return Err(Error::Invalid(format!(
                "VnniColdExpertPool::quantize_stack expected {expected} floats per stack, got ({}, {}, {})",
                gate_stack.len(),
                up_stack.len(),
                down_stack.len()
            )));
        }

        let mut experts = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let off = e * gu_stride;
            experts.push(VnniExpertWeights::quantize(
                &gate_stack[off..off + gu_stride],
                &up_stack[off..off + gu_stride],
                &down_stack[off..off + gu_stride],
                d_model,
                inter_dim,
            )?);
        }
        Self::new(experts, d_model, inter_dim)
    }

    #[inline]
    pub fn num_experts(&self) -> usize {
        self.experts.len()
    }

    #[inline]
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    #[inline]
    pub fn inter_dim(&self) -> usize {
        self.inter_dim
    }

    #[inline]
    pub fn experts(&self) -> &[VnniExpertWeights] {
        &self.experts
    }

    #[inline]
    pub fn byte_footprint(&self) -> usize {
        self.experts.iter().map(VnniExpertWeights::byte_footprint).sum()
    }

    /// Evaluates routed cold experts (`(cold_expert_idx, router_weight)`) using runtime-dispatched
    /// `AVX-VNNI` / `AVX2` on `HybridCpuDispatcher::global()` (`8P`-pinned) and accumulates into `y_acc`.
    pub fn forward_routed(
        &self,
        x: &[f32],
        routed: &[(usize, f32)],
        y_acc: &mut [f32],
    ) -> Result<VnniExecStats> {
        self.forward_routed_with_isa(x, routed, y_acc, VnniIsaKernel::Auto, HybridCpuDispatcher::global())
    }

    /// Evaluates routed cold experts with explicit `VnniIsaKernel` and `HybridCpuDispatcher`.
    ///
    /// Computes `y_acc += sum_{(e, w)} w * (W_down[e] @ (SiLU(W_gate[e] @ x) * (W_up[e] @ x)))`
    /// with deterministic per-row summation order across `AvxVnni`, `Avx2`, and `Scalar`.
    pub fn forward_routed_with_isa(
        &self,
        x: &[f32],
        routed: &[(usize, f32)],
        y_acc: &mut [f32],
        isa: VnniIsaKernel,
        dispatcher: &HybridCpuDispatcher,
    ) -> Result<VnniExecStats> {
        if x.len() != self.d_model || y_acc.len() != self.d_model {
            return Err(Error::Invalid(format!(
                "VnniColdExpertPool::forward_routed x ({}) / y_acc ({}) != d_model ({})",
                x.len(),
                y_acc.len(),
                self.d_model
            )));
        }
        let resolved_isa = resolve_vnni_isa(isa);
        if routed.is_empty() {
            return Ok(VnniExecStats {
                active_experts: 0,
                touched_bytes: 0,
                quant_ns: 0,
                used_e_cores: false,
                isa: resolved_isa,
            });
        }

        let mut touched_bytes = 0usize;
        for &(expert_idx, _) in routed {
            if expert_idx >= self.experts.len() {
                return Err(Error::Invalid(format!(
                    "cold expert index {expert_idx} out of bounds for pool of {} experts",
                    self.experts.len()
                )));
            }
            touched_bytes += self.experts[expert_idx].byte_footprint();
        }

        // Quantize input `x` once per token into 64B-aligned `i8` (`< 1 µs` on i9-14900K).
        let t_quant = Instant::now();
        let q_x = QuantizedActI8::quantize_with_isa(x, resolved_isa);
        let quant_ns = t_quant.elapsed().as_nanos() as u64;

        // Pin synchronous cold-expert bursts strictly onto `8P` physical P-cores (`< 8 MiB` gate)
        // to avoid E-core wakeup & barrier tail latency during concurrent GPU+CPU split decode.
        let p_only_bytes = touched_bytes.min(TOUCHED_BYTES_THRESHOLD - 1);

        let n_active = routed.len();
        let inter_dim = self.inter_dim;
        let d_model = self.d_model;
        let n_inter_rgs = inter_dim.div_ceil(VNNI_ROW_GROUP);
        let n_down_rgs = d_model.div_ceil(VNNI_ROW_GROUP);

        // Stage 1: Fused `Gate + Up + SwiGLU` across all routed cold experts on `8P`.
        let mut inter_all = vec![0.0f32; n_active * inter_dim];
        let inter_base_addr = inter_all.as_mut_ptr() as usize;
        let total_inter_rgs = n_active * n_inter_rgs;
        let rgs_per_s1_tile = (total_inter_rgs / 32).clamp(1, 4);
        let num_s1_tiles = total_inter_rgs.div_ceil(rgs_per_s1_tile);

        let used_e1 = dispatcher.dispatch_tiles(p_only_bytes, num_s1_tiles, |tile_idx| {
            let start_global_rg = tile_idx * rgs_per_s1_tile;
            let end_global_rg = (start_global_rg + rgs_per_s1_tile).min(total_inter_rgs);
            for global_rg in start_global_rg..end_global_rg {
                let slot = global_rg / n_inter_rgs;
                let rg = global_rg % n_inter_rgs;
                let (exp_idx, _) = routed[slot];
                let exp = &self.experts[exp_idx];
                let (gv, uv) = exp.eval_gate_up_row_group(rg, &q_x, resolved_isa);
                let r0 = rg * VNNI_ROW_GROUP;
                let valid = (inter_dim - r0).min(VNNI_ROW_GROUP);
                // SAFETY: Each `(slot, rg)` pair is claimed by exactly one worker and writes
                // exclusively to `inter_all[slot * inter_dim + r0 .. + valid]`.
                unsafe {
                    let dst = (inter_base_addr as *mut f32).add(slot * inter_dim + r0);
                    for m in 0..valid {
                        *dst.add(m) = silu(gv[m]) * uv[m];
                    }
                }
            }
        });

        // Quantize each active cold expert's SwiGLU intermediate vector into `i8`.
        let mut q_inters = Vec::with_capacity(n_active);
        for slot in 0..n_active {
            q_inters.push(QuantizedActI8::quantize_with_isa(
                &inter_all[slot * inter_dim..(slot + 1) * inter_dim],
                resolved_isa,
            ));
        }

        // Stage 2: `W_down` + router-weighted accumulation into disjoint `y_acc` row-groups on `8P`.
        let y_base_addr = y_acc.as_mut_ptr() as usize;
        let rgs_per_s2_tile = (n_down_rgs / 32).clamp(1, 4);
        let num_s2_tiles = n_down_rgs.div_ceil(rgs_per_s2_tile);

        let used_e2 = dispatcher.dispatch_tiles(p_only_bytes, num_s2_tiles, |tile_idx| {
            let rg_start = tile_idx * rgs_per_s2_tile;
            let rg_end = (rg_start + rgs_per_s2_tile).min(n_down_rgs);
            for rg in rg_start..rg_end {
                let r0 = rg * VNNI_ROW_GROUP;
                let valid = (d_model - r0).min(VNNI_ROW_GROUP);
                let mut row_acc = [0.0f32; VNNI_ROW_GROUP];
                // SAFETY: `rg` is uniquely owned by `tile_idx` -> disjoint slice `y_acc[r0..r0+valid]`.
                unsafe {
                    let y_ptr = (y_base_addr as *mut f32).add(r0);
                    for (m, slot_acc) in row_acc.iter_mut().enumerate().take(valid) {
                        *slot_acc = *y_ptr.add(m);
                    }
                    for (slot, &(exp_idx, router_w)) in routed.iter().enumerate() {
                        let dv = self.experts[exp_idx].down.eval_row_group(
                            rg,
                            &q_inters[slot],
                            resolved_isa,
                        );
                        for (m, slot_acc) in row_acc.iter_mut().enumerate().take(valid) {
                            *slot_acc = dv[m].mul_add(router_w, *slot_acc);
                        }
                    }
                    for (m, &val) in row_acc.iter().enumerate().take(valid) {
                        *y_ptr.add(m) = val;
                    }
                }
            }
        });

        Ok(VnniExecStats {
            active_experts: n_active,
            touched_bytes,
            quant_ns,
            used_e_cores: used_e1 || used_e2,
            isa: resolved_isa,
        })
    }

    /// Evaluates batched routed cold experts across `m = x_batch.len() / d_model` tokens using
    /// runtime-dispatched `AVX-VNNI` / `AVX2` on `HybridCpuDispatcher::global()` and accumulates
    /// into `out_batch` (`[m, d_model]`).
    ///
    /// Groups `(token_idx, weight)` by `expert_id` so each active cold expert's `W_gate / W_up /
    /// W_down` is streamed from DDR5 once for all tokens assigned to it. Unlocks all 24 P+E cores
    /// when `m > 1 && touched_bytes >= 8 MiB`.
    pub fn forward_routed_batched(
        &self,
        x_batch: &[f32],
        assignments: &[BatchedExpertAssign],
        out_batch: &mut [f32],
    ) -> Result<VnniExecStats> {
        self.forward_routed_batched_with_isa(
            x_batch,
            assignments,
            out_batch,
            VnniIsaKernel::Auto,
            HybridCpuDispatcher::global(),
        )
    }

    /// Evaluates batched routed cold experts with explicit `VnniIsaKernel` and `HybridCpuDispatcher`.
    pub fn forward_routed_batched_with_isa(
        &self,
        x_batch: &[f32],
        assignments: &[BatchedExpertAssign],
        out_batch: &mut [f32],
        isa: VnniIsaKernel,
        dispatcher: &HybridCpuDispatcher,
    ) -> Result<VnniExecStats> {
        let d_model = self.d_model;
        let inter_dim = self.inter_dim;
        if !x_batch.len().is_multiple_of(d_model) || out_batch.len() != x_batch.len() {
            return Err(Error::Invalid(format!(
                "VnniColdExpertPool::forward_routed_batched x_batch ({}) / out_batch ({}) not a multiple of d_model ({d_model})",
                x_batch.len(),
                out_batch.len()
            )));
        }
        let m = x_batch.len() / d_model;
        let resolved_isa = resolve_vnni_isa(isa);
        if m == 0 || assignments.is_empty() {
            return Ok(VnniExecStats {
                active_experts: 0,
                touched_bytes: 0,
                quant_ns: 0,
                used_e_cores: false,
                isa: resolved_isa,
            });
        }

        let mut token_used = vec![false; m];
        for a in assignments {
            if a.token_idx >= m {
                return Err(Error::Invalid(format!(
                    "batched cold expert token_idx {} out of bounds for batch size {m}",
                    a.token_idx
                )));
            }
            if a.expert_id >= self.experts.len() {
                return Err(Error::Invalid(format!(
                    "cold expert index {} out of bounds for pool of {} experts",
                    a.expert_id,
                    self.experts.len()
                )));
            }
            token_used[a.token_idx] = true;
        }

        // Group `(token_idx, weight)` by `expert_id` deterministically (preserving original order
        // within each expert) so each active expert's DDR5 weights are streamed once for all tokens.
        let mut sorted: Vec<(usize, usize, usize, f32)> = assignments
            .iter()
            .enumerate()
            .map(|(orig_idx, a)| (a.expert_id, orig_idx, a.token_idx, a.weight))
            .collect();
        sorted.sort_unstable_by_key(|&(eid, orig_idx, _, _)| (eid, orig_idx));

        // `(expert_id, group_start, group_len)`
        let mut groups: Vec<(usize, usize, usize)> = Vec::new();
        let mut touched_bytes = 0usize;
        let mut idx = 0usize;
        while idx < sorted.len() {
            let eid = sorted[idx].0;
            let start = idx;
            while idx < sorted.len() && sorted[idx].0 == eid {
                idx += 1;
            }
            groups.push((eid, start, idx - start));
            touched_bytes += self.experts[eid].byte_footprint();
        }

        // Quantize each referenced token's activation once into 64B-aligned `i8`.
        let t_quant = Instant::now();
        let mut q_x_batch: Vec<Option<QuantizedActI8>> = (0..m).map(|_| None).collect();
        for (tok, used) in token_used.iter().enumerate() {
            if *used {
                q_x_batch[tok] = Some(QuantizedActI8::quantize_with_isa(
                    &x_batch[tok * d_model..(tok + 1) * d_model],
                    resolved_isa,
                ));
            }
        }
        let quant_ns = t_quant.elapsed().as_nanos() as u64;

        // Unlock all 24 P+E threads when batched (`m > 1`) and cold weight footprint >= 8 MiB;
        // otherwise remain strictly pinned to `8P` P-cores to avoid E-core wakeup tail latency.
        let dispatch_bytes = if m > 1 && touched_bytes >= TOUCHED_BYTES_THRESHOLD {
            touched_bytes
        } else {
            touched_bytes.min(TOUCHED_BYTES_THRESHOLD - 1)
        };

        let n_groups = groups.len();
        let total_assigns = sorted.len();
        let n_inter_rgs = inter_dim.div_ceil(VNNI_ROW_GROUP);
        let n_down_rgs = d_model.div_ceil(VNNI_ROW_GROUP);

        // Stage 1: Weight-stationary `Gate + Up + SwiGLU` per `(active_expert, row_group)`.
        let mut inter_all = vec![0.0f32; total_assigns * inter_dim];
        let inter_base_addr = inter_all.as_mut_ptr() as usize;
        let total_inter_rgs = n_groups * n_inter_rgs;
        let rgs_per_s1_tile = (total_inter_rgs / 64).clamp(1, 4);
        let num_s1_tiles = total_inter_rgs.div_ceil(rgs_per_s1_tile);

        let used_e1 = dispatcher.dispatch_tiles(dispatch_bytes, num_s1_tiles, |tile_idx| {
            let start_global_rg = tile_idx * rgs_per_s1_tile;
            let end_global_rg = (start_global_rg + rgs_per_s1_tile).min(total_inter_rgs);
            for global_rg in start_global_rg..end_global_rg {
                let g_idx = global_rg / n_inter_rgs;
                let rg = global_rg % n_inter_rgs;
                let (exp_idx, g_start, g_len) = groups[g_idx];
                let exp = &self.experts[exp_idx];
                let r0 = rg * VNNI_ROW_GROUP;
                let valid = (inter_dim - r0).min(VNNI_ROW_GROUP);
                for slot in g_start..g_start + g_len {
                    let tok = sorted[slot].2;
                    let q_x = q_x_batch[tok].as_ref().expect("referenced token quantized");
                    let (gv, uv) = exp.eval_gate_up_row_group(rg, q_x, resolved_isa);
                    // SAFETY: Each `(g_idx, rg)` is claimed by exactly one worker and every `slot`
                    // belongs to one `g_idx`, so `inter_all[slot * inter_dim + r0 .. + valid]` is
                    // strictly disjoint across workers.
                    unsafe {
                        let dst = (inter_base_addr as *mut f32).add(slot * inter_dim + r0);
                        for j in 0..valid {
                            *dst.add(j) = silu(gv[j]) * uv[j];
                        }
                    }
                }
            }
        });

        // Quantize each assignment's SwiGLU intermediate vector into `i8`.
        let mut q_inters = Vec::with_capacity(total_assigns);
        for slot in 0..total_assigns {
            q_inters.push(QuantizedActI8::quantize_with_isa(
                &inter_all[slot * inter_dim..(slot + 1) * inter_dim],
                resolved_isa,
            ));
        }

        // Stage 2: Weight-stationary `W_down` + router-weighted accumulation into disjoint row-groups
        // of `out_batch[tok * d_model .. (tok + 1) * d_model]`.
        let out_base_addr = out_batch.as_mut_ptr() as usize;
        let rgs_per_s2_tile = (n_down_rgs / 64).clamp(1, 4);
        let num_s2_tiles = n_down_rgs.div_ceil(rgs_per_s2_tile);

        let used_e2 = dispatcher.dispatch_tiles(dispatch_bytes, num_s2_tiles, |tile_idx| {
            let rg_start = tile_idx * rgs_per_s2_tile;
            let rg_end = (rg_start + rgs_per_s2_tile).min(n_down_rgs);
            for rg in rg_start..rg_end {
                let r0 = rg * VNNI_ROW_GROUP;
                let valid = (d_model - r0).min(VNNI_ROW_GROUP);
                for &(exp_idx, g_start, g_len) in &groups {
                    let down = &self.experts[exp_idx].down;
                    for slot in g_start..g_start + g_len {
                        let (_, _, tok, router_w) = sorted[slot];
                        let dv = down.eval_row_group(rg, &q_inters[slot], resolved_isa);
                        // SAFETY: `rg` is uniquely owned by `tile_idx`, so rows `r0..r0+valid`
                        // across every token `tok` in `out_batch` are strictly disjoint across workers.
                        unsafe {
                            let y_ptr = (out_base_addr as *mut f32).add(tok * d_model + r0);
                            for (j, &val) in dv.iter().enumerate().take(valid) {
                                *y_ptr.add(j) = val.mul_add(router_w, *y_ptr.add(j));
                            }
                        }
                    }
                }
            }
        });

        Ok(VnniExecStats {
            active_experts: n_groups,
            touched_bytes,
            quant_ns,
            used_e_cores: used_e1 || used_e2,
            isa: resolved_isa,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn rand_normal(state: &mut u64) -> f32 {
        let u1 = (((splitmix64(state) >> 40) as f32 + 0.5) / ((1u32 << 24) as f32)).max(1e-7);
        let u2 = ((splitmix64(state) >> 40) as f32 + 0.5) / ((1u32 << 24) as f32);
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&va, &vb) in a.iter().zip(b) {
            let fa = f64::from(va);
            let fb = f64::from(vb);
            dot += fa * fb;
            na += fa * fa;
            nb += fb * fb;
        }
        dot / (na * nb).sqrt().max(1e-30)
    }

    #[test]
    fn avx_vnni_and_avx2_swiglu_experts_match_scalar_and_f32_reference() {
        #[cfg(target_arch = "x86_64")]
        {
            assert!(
                has_avx_vnni(),
                "expected AVX-VNNI (`avxvnni` + `avx2` + `fma` + `f16c`) to be detected on i9-14900K"
            );
            assert_eq!(resolve_vnni_isa(VnniIsaKernel::Auto), VnniIsaKernel::AvxVnni);
        }

        let d_model = 512usize;
        let inter_dim = 384usize;
        let n_cold_experts = 4usize;
        let mut rng = 0x2026_1204_1490_0008u64;

        // Construct realistic full-rank MoE experts (`basis_mid * basis_in^T + Gaussian bulk` for
        // gate/up, `basis_out * basis_mid^T + Gaussian bulk` for down) matching trained SwiGLU spectra.
        let rank = 16usize;
        let basis_in: Vec<f32> = (0..rank * d_model)
            .map(|_| rand_normal(&mut rng) * (1.0 / (d_model as f32).sqrt()))
            .collect();
        let basis_mid: Vec<f32> = (0..rank * inter_dim)
            .map(|_| rand_normal(&mut rng).abs() * (1.0 / (inter_dim as f32).sqrt()))
            .collect();

        let gu_stride = inter_dim * d_model;
        let mut gate_stack = vec![0.0f32; n_cold_experts * gu_stride];
        let mut up_stack = vec![0.0f32; n_cold_experts * gu_stride];
        let mut down_stack = vec![0.0f32; n_cold_experts * gu_stride];

        for e in 0..n_cold_experts {
            let mix_g: Vec<f32> = (0..rank).map(|_| 0.8 + 0.4 * rand_normal(&mut rng).abs()).collect();
            let mix_u: Vec<f32> = (0..rank).map(|_| 0.8 + 0.4 * rand_normal(&mut rng).abs()).collect();
            let basis_out: Vec<f32> = (0..d_model * rank)
                .map(|_| rand_normal(&mut rng) * 0.12)
                .collect();

            for k in 0..inter_dim {
                for c in 0..d_model {
                    let mut sg = rand_normal(&mut rng) * 0.015;
                    let mut su = rand_normal(&mut rng) * 0.015;
                    for r in 0..rank {
                        let bm = basis_mid[r * inter_dim + k];
                        let bi = basis_in[r * d_model + c];
                        sg += mix_g[r] * bm * bi;
                        su += mix_u[r] * bm * bi;
                    }
                    gate_stack[e * gu_stride + k * d_model + c] = sg;
                    up_stack[e * gu_stride + k * d_model + c] = su;
                }
            }
            for row in 0..d_model {
                for k in 0..inter_dim {
                    let mut sd = rand_normal(&mut rng) * 0.015;
                    for r in 0..rank {
                        sd += basis_out[row * rank + r] * basis_mid[r * inter_dim + k];
                    }
                    down_stack[e * gu_stride + row * inter_dim + k] = sd;
                }
            }
        }

        let pool = VnniColdExpertPool::quantize_stack(
            &gate_stack,
            &up_stack,
            &down_stack,
            n_cold_experts,
            d_model,
            inter_dim,
        )
        .expect("quantize VNNI cold expert pool");

        // Verify 64B cache-line alignment of every cold expert matrix and scale buffer.
        for exp in pool.experts() {
            assert_eq!(exp.gate.packed_u4.as_ptr() as usize % 64, 0);
            assert_eq!(exp.up.packed_u4.as_ptr() as usize % 64, 0);
            assert_eq!(exp.down.packed_u4.as_ptr() as usize % 64, 0);
            assert_eq!(exp.gate.scales_f16.as_ptr() as usize % 64, 0);
        }

        // Measure activation quantization at full `d_model = 2048` scale. The `< 1 µs` budget
        // (i9-14900K target) is a performance check, not a correctness one, and wall-clock time
        // is unreliable on a loaded machine, so it is only asserted when
        // `PALITO_ASSERT_TIMING=1` is set.
        let x_2048: Vec<f32> = (0..2048).map(|_| rand_normal(&mut rng)).collect();
        let mut q_bench = QuantizedActI8::with_capacity(2048);
        q_bench.quantize_into(&x_2048, VnniIsaKernel::Auto); // warmup
        let mut min_quant_ns = u128::MAX;
        for _ in 0..32 {
            let t0 = Instant::now();
            q_bench.quantize_into(std::hint::black_box(&x_2048), VnniIsaKernel::Auto);
            std::hint::black_box(&q_bench);
            min_quant_ns = min_quant_ns.min(t0.elapsed().as_nanos());
        }
        println!("i9-14900K d_model=2048 INT8 block-32 activation quantize: {min_quant_ns} ns");
        let quant_budget_ns = if cfg!(debug_assertions) { 50_000 } else { 1_000 };
        if std::env::var_os("PALITO_ASSERT_TIMING").is_some_and(|v| v == "1") {
            assert!(
                min_quant_ns < quant_budget_ns,
                "expected < {quant_budget_ns} ns activation quantization, got {min_quant_ns} ns"
            );
        } else if min_quant_ns >= quant_budget_ns {
            println!(
                "note: activation quantization took {min_quant_ns} ns (budget {quant_budget_ns} ns); \
                 set PALITO_ASSERT_TIMING=1 to enforce"
            );
        }

        let coeffs: Vec<f32> = (0..rank).map(|_| 1.5 + rand_normal(&mut rng).abs()).collect();
        let mut x = vec![0.0f32; d_model];
        for c in 0..d_model {
            let mut v = rand_normal(&mut rng) * 0.35;
            for r in 0..rank {
                v += coeffs[r] * basis_in[r * d_model + c];
            }
            x[c] = v;
        }
        let routed = [(0usize, 0.42f32), (2usize, 0.35f32), (3usize, 0.23f32)];

        // Exact FP32 SwiGLU reference across all routed experts:
        let mut y_f32_ref = vec![0.0f32; d_model];
        for &(e, rw) in &routed {
            let wg = &gate_stack[e * gu_stride..(e + 1) * gu_stride];
            let wu = &up_stack[e * gu_stride..(e + 1) * gu_stride];
            let wd = &down_stack[e * gu_stride..(e + 1) * gu_stride];
            let mut inter = vec![0.0f32; inter_dim];
            for k in 0..inter_dim {
                let g: f32 = (0..d_model).map(|c| wg[k * d_model + c] * x[c]).sum();
                let u: f32 = (0..d_model).map(|c| wu[k * d_model + c] * x[c]).sum();
                inter[k] = silu(g) * u;
            }
            for r in 0..d_model {
                let d: f32 = (0..inter_dim).map(|k| wd[r * inter_dim + k] * inter[k]).sum();
                y_f32_ref[r] += rw * d;
            }
        }

        let mut y_scalar = vec![0.25f32; d_model];
        let mut y_avx2 = vec![0.25f32; d_model];
        let mut y_vnni = vec![0.25f32; d_model];
        for r in 0..d_model {
            y_f32_ref[r] += 0.25f32;
        }

        let stats_scalar = pool
            .forward_routed_with_isa(
                &x,
                &routed,
                &mut y_scalar,
                VnniIsaKernel::Scalar,
                HybridCpuDispatcher::global(),
            )
            .unwrap();
        let stats_avx2 = pool
            .forward_routed_with_isa(
                &x,
                &routed,
                &mut y_avx2,
                VnniIsaKernel::Avx2,
                HybridCpuDispatcher::global(),
            )
            .unwrap();
        let stats_vnni = pool
            .forward_routed_with_isa(
                &x,
                &routed,
                &mut y_vnni,
                VnniIsaKernel::AvxVnni,
                HybridCpuDispatcher::global(),
            )
            .unwrap();

        assert!(!stats_scalar.used_e_cores, "expected strict 8P P-core execution");
        assert!(!stats_avx2.used_e_cores, "expected strict 8P P-core execution");
        assert!(!stats_vnni.used_e_cores, "expected strict 8P P-core execution");

        // Bit-identical (`0` bit-diff) verification between Scalar, AVX2, and AVX-VNNI!
        let mut bit_mismatches_vnni = 0usize;
        let mut bit_mismatches_avx2 = 0usize;
        for i in 0..d_model {
            if y_vnni[i].to_bits() != y_scalar[i].to_bits() {
                bit_mismatches_vnni += 1;
            }
            if y_avx2[i].to_bits() != y_scalar[i].to_bits() {
                bit_mismatches_avx2 += 1;
            }
        }
        let cos_vs_f32 = cosine_similarity(&y_f32_ref, &y_vnni);
        println!(
            "VnniColdExpertPool (3 routed experts): isa={:?}, bit_diff_vnni_vs_scalar={bit_mismatches_vnni}, bit_diff_avx2_vs_scalar={bit_mismatches_avx2}, cos_vs_f32={cos_vs_f32:.6}, touched_bytes={}",
            stats_vnni.isa, stats_vnni.touched_bytes
        );

        assert_eq!(
            bit_mismatches_vnni, 0,
            "AVX-VNNI must match scalar INT4 bit-identically (0 bit-diff)"
        );
        assert_eq!(
            bit_mismatches_avx2, 0,
            "AVX2 must match scalar INT4 bit-identically (0 bit-diff)"
        );
        assert!(
            cos_vs_f32 > 0.996,
            "expected cosine > 0.996 vs FP32 SwiGLU, got {cos_vs_f32}"
        );
    }

    #[test]
    fn forward_routed_batched_matches_serial_and_handles_zero_and_duplicate_experts() {
        let d_model = 128usize;
        let inter_dim = 96usize;
        let n_cold_experts = 16usize;
        let m = 5usize;
        let mut rng = 0x2026_1215_BA7C_0002u64;

        let gu_stride = inter_dim * d_model;
        let gate_stack: Vec<f32> = (0..n_cold_experts * gu_stride)
            .map(|_| rand_normal(&mut rng) * 0.08)
            .collect();
        let up_stack: Vec<f32> = (0..n_cold_experts * gu_stride)
            .map(|_| rand_normal(&mut rng) * 0.08)
            .collect();
        let down_stack: Vec<f32> = (0..n_cold_experts * gu_stride)
            .map(|_| rand_normal(&mut rng) * 0.08)
            .collect();

        let pool = VnniColdExpertPool::quantize_stack(
            &gate_stack,
            &up_stack,
            &down_stack,
            n_cold_experts,
            d_model,
            inter_dim,
        )
        .expect("quantize VNNI cold expert pool");

        let x_batch: Vec<f32> = (0..m * d_model).map(|_| rand_normal(&mut rng)).collect();

        // 1. Empty assignments (0 cold experts) -> out_batch remains all zeros, no panic.
        let mut out_empty = vec![0.0f32; m * d_model];
        let empty_stats = pool
            .forward_routed_batched(&x_batch, &[], &mut out_empty)
            .expect("empty batched call");
        assert_eq!(empty_stats.active_experts, 0);
        assert_eq!(empty_stats.touched_bytes, 0);
        assert!(out_empty.iter().all(|&v| v == 0.0));

        // 2. M = 5 tokens where tokens 0, 2, 4 share cold expert e = 7 and tokens 1, 3 hit e = 12,
        //    plus extra overlapping assignments to verify multi-expert accumulation per token.
        let assignments = vec![
            BatchedExpertAssign { token_idx: 0, expert_id: 7, weight: 0.45 },
            BatchedExpertAssign { token_idx: 1, expert_id: 12, weight: 0.60 },
            BatchedExpertAssign { token_idx: 2, expert_id: 7, weight: 0.35 },
            BatchedExpertAssign { token_idx: 3, expert_id: 12, weight: 0.50 },
            BatchedExpertAssign { token_idx: 4, expert_id: 7, weight: 0.80 },
            BatchedExpertAssign { token_idx: 0, expert_id: 12, weight: 0.55 },
            BatchedExpertAssign { token_idx: 2, expert_id: 3, weight: 0.25 },
        ];

        let mut out_batched = vec![0.0f32; m * d_model];
        let stats = pool
            .forward_routed_batched(&x_batch, &assignments, &mut out_batched)
            .expect("forward_routed_batched");
        assert_eq!(stats.active_experts, 3);

        // Reference: M serial calls to forward_routed.
        let mut out_serial = vec![0.0f32; m * d_model];
        for tok in 0..m {
            let routed: Vec<(usize, f32)> = assignments
                .iter()
                .filter(|a| a.token_idx == tok)
                .map(|a| (a.expert_id, a.weight))
                .collect();
            pool.forward_routed(
                &x_batch[tok * d_model..(tok + 1) * d_model],
                &routed,
                &mut out_serial[tok * d_model..(tok + 1) * d_model],
            )
            .expect("serial forward_routed");
        }

        let mut max_abs_diff = 0.0f32;
        for (&vb, &vs) in out_batched.iter().zip(out_serial.iter()) {
            max_abs_diff = max_abs_diff.max((vb - vs).abs());
        }
        assert!(
            max_abs_diff < 1e-4,
            "batched vs serial max abs diff {max_abs_diff} >= 1e-4"
        );
    }

    #[test]
    fn forward_routed_batched_unlocks_e_cores_above_8mib_for_m_gt_1() {
        // Construct 5 zeroed experts of shape (d_model=1024, inter_dim=1024):
        // each expert is ~1.73 MiB, so 5 unique active experts touch ~8.64 MiB >= 8 MiB.
        let d_model = 1024usize;
        let inter_dim = 1024usize;
        let make_zero_mat = |rows: usize, cols: usize| -> VnniPackedMatrix {
            let n_row_groups = rows / VNNI_ROW_GROUP;
            let n_blocks = cols / VNNI_BLK_SIZE;
            VnniPackedMatrix {
                rows,
                cols,
                padded_rows: rows,
                padded_cols: cols,
                n_row_groups,
                n_blocks,
                packed_u4: Aligned64Bytes::zeroed(n_row_groups * n_blocks * TILE_PACKED_BYTES),
                scales_f16: Aligned64U16::zeroed(n_row_groups * n_blocks * VNNI_ROW_GROUP),
            }
        };
        let experts: Vec<VnniExpertWeights> = (0..5)
            .map(|_| VnniExpertWeights {
                d_model,
                inter_dim,
                gate: make_zero_mat(inter_dim, d_model),
                up: make_zero_mat(inter_dim, d_model),
                down: make_zero_mat(d_model, inter_dim),
            })
            .collect();
        let pool = VnniColdExpertPool::new(experts, d_model, inter_dim).unwrap();
        let dispatcher = HybridCpuDispatcher::global();
        let has_e_cores = !dispatcher.topology().e_cores.is_empty();

        // M = 1 with >= 8 MiB touched stays strictly on 8P P-cores.
        let x1 = vec![0.1f32; d_model];
        let mut out1 = vec![0.0f32; d_model];
        let assigns_m1: Vec<BatchedExpertAssign> = (0..5)
            .map(|e| BatchedExpertAssign {
                token_idx: 0,
                expert_id: e,
                weight: 0.2,
            })
            .collect();
        let st1 = pool
            .forward_routed_batched_with_isa(
                &x1,
                &assigns_m1,
                &mut out1,
                VnniIsaKernel::Auto,
                dispatcher,
            )
            .unwrap();
        assert!(st1.touched_bytes >= TOUCHED_BYTES_THRESHOLD);
        assert!(!st1.used_e_cores, "M=1 must remain pinned to 8P P-cores");

        // M = 2 with >= 8 MiB touched unlocks all 24 P+E threads when host has E-cores.
        let x2 = vec![0.1f32; 2 * d_model];
        let mut out2 = vec![0.0f32; 2 * d_model];
        let mut assigns_m2 = assigns_m1;
        assigns_m2.push(BatchedExpertAssign {
            token_idx: 1,
            expert_id: 0,
            weight: 0.5,
        });
        let st2 = pool
            .forward_routed_batched_with_isa(
                &x2,
                &assigns_m2,
                &mut out2,
                VnniIsaKernel::Auto,
                dispatcher,
            )
            .unwrap();
        assert!(st2.touched_bytes >= TOUCHED_BYTES_THRESHOLD);
        assert_eq!(
            st2.used_e_cores, has_e_cores,
            "M>1 with touched_bytes >= 8 MiB must unlock E-cores when present"
        );
    }
}

