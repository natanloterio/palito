use crate::gguf::{Storage, Tensor, decode, layout};
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
mod int8_x86;

pub(crate) fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub(crate) fn avx_vnni_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("avxvnni")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn uses_int8_q8k(tensor: &Tensor) -> bool {
    tensor.int8_kernels
        && tensor.accelerated
        && tensor.dims[0].is_multiple_of(256)
        && matches!(&tensor.storage, Storage::Packed { kind, .. } if int8_x86::is_q8k_kind(*kind))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn uses_int8_q8_32(tensor: &Tensor) -> bool {
    tensor.int8_kernels
        && tensor.accelerated
        && tensor.dims[0].is_multiple_of(32)
        && matches!(&tensor.storage, Storage::Packed { kind, .. } if int8_x86::is_q8_32_kind(*kind))
}

#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);
// SAFETY: Callers partition row indices into strictly disjoint ranges across Rayon tasks.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

impl SendMutPtr {
    #[inline(always)]
    unsafe fn write(self, idx: usize, val: f32) {
        unsafe { *self.0.add(idx) = val };
    }

    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice_mut<'a>(self, idx: usize, len: usize) -> &'a mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(idx), len) }
    }
}

enum SumScratch {
    None,
    Stack { buf: [f32; 1024], len: usize },
    Heap(Vec<f32>),
}

impl SumScratch {
    #[inline(always)]
    fn as_slice(&self) -> &[f32] {
        match self {
            Self::None => &[],
            Self::Stack { buf, len } => &buf[..*len],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

#[inline(always)]
fn needs_sum_x32(tensor: &Tensor, count: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    if uses_int8_q8k(tensor) || uses_int8_q8_32(tensor) {
        return false;
    }
    count < 8
        && matches!(
            &tensor.storage,
            Storage::Packed { kind, .. } if tensor.accelerated && matches!(*kind, 3 | 7 | 12 | 13)
        )
}

#[inline(always)]
fn needs_sum_x16(tensor: &Tensor, count: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    if uses_int8_q8k(tensor) || uses_int8_q8_32(tensor) {
        return false;
    }
    count < 8 && matches!(&tensor.storage, Storage::Packed { kind: 10, .. } if tensor.accelerated)
}

fn build_sum_x32(input: &[f32], count: usize, width: usize) -> SumScratch {
    if count == 0 || width < 32 {
        return SumScratch::None;
    }
    let groups = width / 32;
    let total = count * groups;
    let mut scratch = if total <= 1024 {
        SumScratch::Stack {
            buf: [0.0; 1024],
            len: total,
        }
    } else {
        SumScratch::Heap(vec![0.0; total])
    };
    let dst = match &mut scratch {
        SumScratch::None => unreachable!(),
        SumScratch::Stack { buf, len } => &mut buf[..*len],
        SumScratch::Heap(vec) => vec.as_mut_slice(),
    };
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        // SAFETY: Runtime check above verified AVX2 + FMA + F16C.
        unsafe { compute_sum_x32_avx2(input, count, width, dst) };
        return scratch;
    }
    for (t, tok) in input.chunks_exact(width).take(count).enumerate() {
        let out = &mut dst[t * groups..(t + 1) * groups];
        for (g, chunk) in out.iter_mut().zip(tok.chunks_exact(32)) {
            *g = chunk.iter().sum();
        }
    }
    scratch
}

fn build_sum_x16(input: &[f32], count: usize, width: usize) -> SumScratch {
    if count == 0 || width < 16 {
        return SumScratch::None;
    }
    let groups = width / 16;
    let total = count * groups;
    let mut scratch = if total <= 1024 {
        SumScratch::Stack {
            buf: [0.0; 1024],
            len: total,
        }
    } else {
        SumScratch::Heap(vec![0.0; total])
    };
    let dst = match &mut scratch {
        SumScratch::None => unreachable!(),
        SumScratch::Stack { buf, len } => &mut buf[..*len],
        SumScratch::Heap(vec) => vec.as_mut_slice(),
    };
    #[cfg(target_arch = "x86_64")]
    if avx2_available() {
        // SAFETY: Runtime check above verified AVX2 + FMA + F16C.
        unsafe { compute_sum_x16_avx2(input, count, width, dst) };
        return scratch;
    }
    for (t, tok) in input.chunks_exact(width).take(count).enumerate() {
        let out = &mut dst[t * groups..(t + 1) * groups];
        for (g, chunk) in out.iter_mut().zip(tok.chunks_exact(16)) {
            *g = chunk.iter().sum();
        }
    }
    scratch
}

#[inline]
pub(crate) fn par_for_tiles<F: Fn(usize) + Sync + Send>(num_tiles: usize, f: F) {
    if num_tiles == 0 {
        return;
    }
    if num_tiles == 1 || rayon::current_num_threads() <= 1 {
        for idx in 0..num_tiles {
            f(idx);
        }
        return;
    }
    (0..num_tiles).into_par_iter().for_each(f);
}

pub(crate) struct MoeQuantScratch {
    #[cfg(target_arch = "x86_64")]
    q8k_tok: Vec<int8_x86::BlockQ8K>,
    #[cfg(target_arch = "x86_64")]
    q8k_assign: Vec<int8_x86::BlockQ8K>,
    #[cfg(target_arch = "x86_64")]
    q8_32_tok: Vec<int8_x86::BlockQ8_32>,
    #[cfg(target_arch = "x86_64")]
    q8_32_assign: Vec<int8_x86::BlockQ8_32>,
}

impl MoeQuantScratch {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn byte_size(
        need_q8k_in: bool,
        need_q8k_inter: bool,
        need_q8_32_in: bool,
        need_q8_32_inter: bool,
        moe_batch: usize,
        max_assign: usize,
        width: usize,
        hidden: usize,
    ) -> u64 {
        #[cfg(target_arch = "x86_64")]
        {
            let n_q8k_tok = if need_q8k_in {
                moe_batch * (width / 256)
            } else {
                0
            };
            let n_q8k_assign = max_assign
                * usize::max(
                    if need_q8k_in { width / 256 } else { 0 },
                    if need_q8k_inter { hidden / 256 } else { 0 },
                );
            let n_q8_32_tok = if need_q8_32_in {
                moe_batch * (width / 32)
            } else {
                0
            };
            let n_q8_32_assign = max_assign
                * usize::max(
                    if need_q8_32_in { width / 32 } else { 0 },
                    if need_q8_32_inter { hidden / 32 } else { 0 },
                );
            (n_q8k_tok + n_q8k_assign) as u64
                * std::mem::size_of::<int8_x86::BlockQ8K>() as u64
                + (n_q8_32_tok + n_q8_32_assign) as u64
                    * std::mem::size_of::<int8_x86::BlockQ8_32>() as u64
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (
                need_q8k_in,
                need_q8k_inter,
                need_q8_32_in,
                need_q8_32_inter,
                moe_batch,
                max_assign,
                width,
                hidden,
            );
            0
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        need_q8k_in: bool,
        need_q8k_inter: bool,
        need_q8_32_in: bool,
        need_q8_32_inter: bool,
        moe_batch: usize,
        max_assign: usize,
        width: usize,
        hidden: usize,
    ) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let n_q8k_tok = if need_q8k_in {
                moe_batch * (width / 256)
            } else {
                0
            };
            let n_q8k_assign = max_assign
                * usize::max(
                    if need_q8k_in { width / 256 } else { 0 },
                    if need_q8k_inter { hidden / 256 } else { 0 },
                );
            let n_q8_32_tok = if need_q8_32_in {
                moe_batch * (width / 32)
            } else {
                0
            };
            let n_q8_32_assign = max_assign
                * usize::max(
                    if need_q8_32_in { width / 32 } else { 0 },
                    if need_q8_32_inter { hidden / 32 } else { 0 },
                );
            Self {
                q8k_tok: vec![int8_x86::BlockQ8K::zeroed(); n_q8k_tok],
                q8k_assign: vec![int8_x86::BlockQ8K::zeroed(); n_q8k_assign],
                q8_32_tok: vec![int8_x86::BlockQ8_32::zeroed(); n_q8_32_tok],
                q8_32_assign: vec![int8_x86::BlockQ8_32::zeroed(); n_q8_32_assign],
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (
                need_q8k_in,
                need_q8k_inter,
                need_q8_32_in,
                need_q8_32_inter,
                moe_batch,
                max_assign,
                width,
                hidden,
            );
            Self {}
        }
    }

    pub(crate) fn allocated_bytes(&self) -> u64 {
        #[cfg(target_arch = "x86_64")]
        {
            (self.q8k_tok.capacity() + self.q8k_assign.capacity()) as u64
                * std::mem::size_of::<int8_x86::BlockQ8K>() as u64
                + (self.q8_32_tok.capacity() + self.q8_32_assign.capacity()) as u64
                    * std::mem::size_of::<int8_x86::BlockQ8_32>() as u64
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0
        }
    }
}

#[inline(always)]
fn row_tile_size(rows: usize, count: usize) -> usize {
    if count >= 8 {
        if rows >= 768 {
            48
        } else if rows >= 192 {
            12
        } else {
            3
        }
    } else if rows >= 384 {
        16
    } else if rows >= 64 {
        8
    } else {
        1
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn row_tile_size_int8(rows: usize, count: usize) -> usize {
    if count >= 4 {
        if rows >= 4096 {
            32
        } else if rows >= 512 {
            16
        } else {
            8
        }
    } else if rows >= 4096 {
        32
    } else if rows >= 384 {
        16
    } else if rows >= 64 {
        8
    } else {
        2
    }
}

/// Dequantizes a contiguous row of `IQ4_NL` blocks (32 elements / 18 bytes per block) into `dst`.
pub(crate) fn dequant_iq4_nl_row(src: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(dst.len() % 32, 0);
    debug_assert_eq!(src.len(), (dst.len() / 32) * 18);
    for (block, out) in src.chunks_exact(18).zip(dst.chunks_exact_mut(32)) {
        decode(20, block, out);
    }
}

/// Dequantizes a contiguous row of `IQ2_XXS` blocks (256 elements / 66 bytes per block) into `dst`.
#[cfg(test)]
pub(crate) fn dequant_iq2_xxs_row(src: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(dst.len() % 256, 0);
    debug_assert_eq!(src.len(), (dst.len() / 256) * 66);
    for (block, out) in src.chunks_exact(66).zip(dst.chunks_exact_mut(256)) {
        decode(16, block, out);
    }
}

/// Dequantizes a contiguous row of `IQ1_S` blocks (256 elements / 50 bytes per block) into `dst`.
#[cfg(test)]
pub(crate) fn dequant_iq1_s_row(src: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(dst.len() % 256, 0);
    debug_assert_eq!(src.len(), (dst.len() / 256) * 50);
    for (block, out) in src.chunks_exact(50).zip(dst.chunks_exact_mut(256)) {
        decode(19, block, out);
    }
}

#[inline(always)]
fn packed_row_scalar(kind: u32, bytes: &[u8], input: &[f32], width: usize, sums: &mut [f32]) {
    let (block, size, _) = layout(kind).expect("validated tensor type");
    let mut weights = [0.0; 256];
    for (index, packed) in bytes.chunks_exact(size).enumerate() {
        decode(kind, packed, &mut weights[..block]);
        let offset = index * block;
        for (sum, token) in sums.iter_mut().zip(input.chunks_exact(width)) {
            for (&w, &x) in weights[..block].iter().zip(&token[offset..offset + block]) {
                *sum += w * x;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod simd_x86 {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn hsum256_ps(v: __m256) -> f32 {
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

    #[inline(always)]
    unsafe fn load_bf16(ptr: *const u8) -> f32 {
        let bits = unsafe { std::ptr::read_unaligned(ptr.cast::<u16>()) };
        f32::from_bits(u32::from(bits) << 16)
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn compute_sum_x32_avx2(
        input: &[f32],
        count: usize,
        width: usize,
        dst: &mut [f32],
    ) {
        let groups = width / 32;
        unsafe {
            for t in 0..count {
                let xp = input.as_ptr().add(t * width);
                let op = dst.as_mut_ptr().add(t * groups);
                for g in 0..groups {
                    let p = xp.add(g * 32);
                    let s01 = _mm256_add_ps(_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)));
                    let s23 =
                        _mm256_add_ps(_mm256_loadu_ps(p.add(16)), _mm256_loadu_ps(p.add(24)));
                    *op.add(g) = hsum256_ps(_mm256_add_ps(s01, s23));
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn compute_sum_x16_avx2(
        input: &[f32],
        count: usize,
        width: usize,
        dst: &mut [f32],
    ) {
        let groups = width / 16;
        unsafe {
            for t in 0..count {
                let xp = input.as_ptr().add(t * width);
                let op = dst.as_mut_ptr().add(t * groups);
                for g in 0..groups {
                    let p = xp.add(g * 16);
                    let s01 = _mm256_add_ps(_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)));
                    *op.add(g) = hsum256_ps(s01);
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn unpack_nibbles_32(ptr: *const u8) -> __m256i {
        unsafe {
            let raw = _mm_loadu_si128(ptr.cast());
            let mask = _mm_set1_epi8(0x0F);
            let lo = _mm_and_si128(raw, mask);
            let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask);
            _mm256_setr_m128i(lo, hi)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn accum_32_i8<const T: usize>(
        q256: __m256i,
        scale_v: __m256,
        x_ptrs: &[*const f32; T],
        off: usize,
        acc: &mut [__m256; T],
    ) {
        unsafe {
            let lo = _mm256_castsi256_si128(q256);
            let hi = _mm256_extracti128_si256::<1>(q256);
            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128::<8>(lo)));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128::<8>(hi)));
            for t in 0..T {
                let xp = x_ptrs[t].add(off);
                let s02 = _mm256_fmadd_ps(
                    q2,
                    _mm256_loadu_ps(xp.add(16)),
                    _mm256_mul_ps(q0, _mm256_loadu_ps(xp)),
                );
                let s13 = _mm256_fmadd_ps(
                    q3,
                    _mm256_loadu_ps(xp.add(24)),
                    _mm256_mul_ps(q1, _mm256_loadu_ps(xp.add(8))),
                );
                acc[t] = _mm256_fmadd_ps(scale_v, _mm256_add_ps(s02, s13), acc[t]);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn accum_16x2_i8<const T: usize>(
        q256: __m256i,
        scale_lo: __m256,
        scale_hi: __m256,
        x_ptrs: &[*const f32; T],
        off: usize,
        acc_lo: &mut [__m256; T],
        acc_hi: &mut [__m256; T],
    ) {
        unsafe {
            let lo = _mm256_castsi256_si128(q256);
            let hi = _mm256_extracti128_si256::<1>(q256);
            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128::<8>(lo)));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128::<8>(hi)));
            for t in 0..T {
                let xp = x_ptrs[t].add(off);
                let s01 = _mm256_fmadd_ps(
                    q1,
                    _mm256_loadu_ps(xp.add(8)),
                    _mm256_mul_ps(q0, _mm256_loadu_ps(xp)),
                );
                let s23 = _mm256_fmadd_ps(
                    q3,
                    _mm256_loadu_ps(xp.add(24)),
                    _mm256_mul_ps(q2, _mm256_loadu_ps(xp.add(16))),
                );
                acc_lo[t] = _mm256_fmadd_ps(scale_lo, s01, acc_lo[t]);
                acc_hi[t] = _mm256_fmadd_ps(scale_hi, s23, acc_hi[t]);
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn dot_row_f32_avx2<const T: usize>(
        weights: &[f32],
        x_ptrs: [*const f32; T],
        width: usize,
    ) -> [f32; T] {
        unsafe {
            let mut acc_a = [_mm256_setzero_ps(); T];
            let mut acc_b = [_mm256_setzero_ps(); T];
            let wp = weights.as_ptr();
            let mut col = 0usize;
            while col + 16 <= width {
                let w0 = _mm256_loadu_ps(wp.add(col));
                let w1 = _mm256_loadu_ps(wp.add(col + 8));
                for t in 0..T {
                    let xp = x_ptrs[t].add(col);
                    acc_a[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), acc_a[t]);
                    acc_b[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(8)), acc_b[t]);
                }
                col += 16;
            }
            if col + 8 <= width {
                let w0 = _mm256_loadu_ps(wp.add(col));
                for t in 0..T {
                    acc_a[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[t].add(col)), acc_a[t]);
                }
                col += 8;
            }
            let mut out = [0.0f32; T];
            for t in 0..T {
                let mut sum = hsum256_ps(_mm256_add_ps(acc_a[t], acc_b[t]));
                for c in col..width {
                    sum += *wp.add(c) * *x_ptrs[t].add(c);
                }
                out[t] = sum;
            }
            out
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_row_f16_avx2<const T: usize>(
        bytes: &[u8],
        x_ptrs: [*const f32; T],
        width: usize,
    ) -> [f32; T] {
        unsafe {
            let mut acc_a = [_mm256_setzero_ps(); T];
            let mut acc_b = [_mm256_setzero_ps(); T];
            let bp = bytes.as_ptr();
            let mut col = 0usize;
            while col + 16 <= width {
                let w0 = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(col * 2).cast()));
                let w1 = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(col * 2 + 16).cast()));
                for t in 0..T {
                    let xp = x_ptrs[t].add(col);
                    acc_a[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), acc_a[t]);
                    acc_b[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(8)), acc_b[t]);
                }
                col += 16;
            }
            if col + 8 <= width {
                let w0 = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(col * 2).cast()));
                for t in 0..T {
                    acc_a[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[t].add(col)), acc_a[t]);
                }
                col += 8;
            }
            let mut out = [0.0f32; T];
            for t in 0..T {
                let mut sum = hsum256_ps(_mm256_add_ps(acc_a[t], acc_b[t]));
                for c in col..width {
                    sum += load_f16(bp.add(c * 2)) * *x_ptrs[t].add(c);
                }
                out[t] = sum;
            }
            out
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_row_bf16_avx2<const T: usize>(
        bytes: &[u8],
        x_ptrs: [*const f32; T],
        width: usize,
    ) -> [f32; T] {
        unsafe {
            let mut acc_a = [_mm256_setzero_ps(); T];
            let mut acc_b = [_mm256_setzero_ps(); T];
            let bp = bytes.as_ptr();
            let mut col = 0usize;
            while col + 16 <= width {
                let b0 = _mm_loadu_si128(bp.add(col * 2).cast());
                let b1 = _mm_loadu_si128(bp.add(col * 2 + 16).cast());
                let w0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b0)));
                let w1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b1)));
                for t in 0..T {
                    let xp = x_ptrs[t].add(col);
                    acc_a[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp), acc_a[t]);
                    acc_b[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(8)), acc_b[t]);
                }
                col += 16;
            }
            if col + 8 <= width {
                let b0 = _mm_loadu_si128(bp.add(col * 2).cast());
                let w0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b0)));
                for t in 0..T {
                    acc_a[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptrs[t].add(col)), acc_a[t]);
                }
                col += 8;
            }
            let mut out = [0.0f32; T];
            for t in 0..T {
                let mut sum = hsum256_ps(_mm256_add_ps(acc_a[t], acc_b[t]));
                for c in col..width {
                    sum += load_bf16(bp.add(c * 2)) * *x_ptrs[t].add(c);
                }
                out[t] = sum;
            }
            out
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_row_q4_0_avx2<const T: usize>(
        bytes: &[u8],
        x_ptrs: [*const f32; T],
        width: usize,
    ) -> [f32; T] {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); T];
            let bias8 = _mm256_set1_epi8(8);
            let blocks = width / 32;
            let bp = bytes.as_ptr();
            for b in 0..blocks {
                let p = bp.add(b * 18);
                let d = _mm256_set1_ps(load_f16(p));
                let q = _mm256_sub_epi8(unpack_nibbles_32(p.add(2)), bias8);
                accum_32_i8::<T>(q, d, &x_ptrs, b * 32, &mut acc);
            }
            let mut out = [0.0f32; T];
            for t in 0..T {
                out[t] = hsum256_ps(acc[t]);
            }
            out
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_row_q4_1_avx2<const T: usize>(
        bytes: &[u8],
        x_ptrs: [*const f32; T],
        sx_ptrs: [*const f32; T],
        width: usize,
    ) -> [f32; T] {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); T];
            let mut min_sum = [0.0f32; T];
            let blocks = width / 32;
            let bp = bytes.as_ptr();
            for b in 0..blocks {
                let p = bp.add(b * 20);
                let (d, m) = load_f16_pair(p);
                let q = unpack_nibbles_32(p.add(4));
                accum_32_i8::<T>(q, _mm256_set1_ps(d), &x_ptrs, b * 32, &mut acc);
                for t in 0..T {
                    min_sum[t] = m.mul_add(*sx_ptrs[t].add(b), min_sum[t]);
                }
            }
            let mut out = [0.0f32; T];
            for t in 0..T {
                out[t] = hsum256_ps(acc[t]) + min_sum[t];
            }
            out
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_row_q5_0_avx2<const T: usize>(
        bytes: &[u8],
        x_ptrs: [*const f32; T],
        width: usize,
    ) -> [f32; T] {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); T];
            let shuf = _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
            );
            let bit_mask = _mm256_setr_epi8(
                1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
                1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
            );
            let zero = _mm256_setzero_si256();
            let neg16 = _mm256_set1_epi8(-16);
            let blocks = width / 32;
            let bp = bytes.as_ptr();
            for b in 0..blocks {
                let p = bp.add(b * 22);
                let d = _mm256_set1_ps(load_f16(p));
                let qh = std::ptr::read_unaligned(p.add(2).cast::<i32>());
                let qh_bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(qh), shuf);
                let is_zero = _mm256_cmpeq_epi8(_mm256_and_si256(qh_bytes, bit_mask), zero);
                let q = _mm256_or_si256(unpack_nibbles_32(p.add(6)), _mm256_and_si256(is_zero, neg16));
                accum_32_i8::<T>(q, d, &x_ptrs, b * 32, &mut acc);
            }
            let mut out = [0.0f32; T];
            for t in 0..T {
                out[t] = hsum256_ps(acc[t]);
            }
            out
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_row_q5_1_avx2<const T: usize>(
        bytes: &[u8],
        x_ptrs: [*const f32; T],
        sx_ptrs: [*const f32; T],
        width: usize,
    ) -> [f32; T] {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); T];
            let mut min_sum = [0.0f32; T];
            let shuf = _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
            );
            let bit_mask = _mm256_setr_epi8(
                1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
                1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
            );
            let zero = _mm256_setzero_si256();
            let bit4 = _mm256_set1_epi8(0x10);
            let blocks = width / 32;
            let bp = bytes.as_ptr();
            for b in 0..blocks {
                let p = bp.add(b * 24);
                let (d, m) = load_f16_pair(p);
                let qh = std::ptr::read_unaligned(p.add(4).cast::<i32>());
                let qh_bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(qh), shuf);
                let is_zero = _mm256_cmpeq_epi8(_mm256_and_si256(qh_bytes, bit_mask), zero);
                let q = _mm256_or_si256(
                    unpack_nibbles_32(p.add(8)),
                    _mm256_andnot_si256(is_zero, bit4),
                );
                accum_32_i8::<T>(q, _mm256_set1_ps(d), &x_ptrs, b * 32, &mut acc);
                for t in 0..T {
                    min_sum[t] = m.mul_add(*sx_ptrs[t].add(b), min_sum[t]);
                }
            }
            let mut out = [0.0f32; T];
            for t in 0..T {
                out[t] = hsum256_ps(acc[t]) + min_sum[t];
            }
            out
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_row_q8_0_avx2<const T: usize>(
        bytes: &[u8],
        x_ptrs: [*const f32; T],
        width: usize,
    ) -> [f32; T] {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); T];
            let blocks = width / 32;
            let bp = bytes.as_ptr();
            for b in 0..blocks {
                let p = bp.add(b * 34);
                let d = _mm256_set1_ps(load_f16(p));
                let q = _mm256_loadu_si256(p.add(2).cast());
                accum_32_i8::<T>(q, d, &x_ptrs, b * 32, &mut acc);
            }
            let mut out = [0.0f32; T];
            for t in 0..T {
                out[t] = hsum256_ps(acc[t]);
            }
            out
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn unpack_q2_0_64(ptr: *const u8) -> (__m256i, __m256i) {
        unsafe {
            let raw = _mm_loadu_si128(ptr.cast());
            let mask = _mm_set1_epi8(0x03);
            let v0 = _mm_and_si128(raw, mask);
            let v1 = _mm_and_si128(_mm_srli_epi16::<2>(raw), mask);
            let v2 = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask);
            let v3 = _mm_and_si128(_mm_srli_epi16::<6>(raw), mask);

            let p01_lo = _mm_unpacklo_epi8(v0, v1);
            let p23_lo = _mm_unpacklo_epi8(v2, v3);
            let q_0_15 = _mm_unpacklo_epi16(p01_lo, p23_lo);
            let q_16_31 = _mm_unpackhi_epi16(p01_lo, p23_lo);

            let p01_hi = _mm_unpackhi_epi8(v0, v1);
            let p23_hi = _mm_unpackhi_epi8(v2, v3);
            let q_32_47 = _mm_unpacklo_epi16(p01_hi, p23_hi);
            let q_48_63 = _mm_unpackhi_epi16(p01_hi, p23_hi);

            let bias1 = _mm256_set1_epi8(1);
            (
                _mm256_sub_epi8(_mm256_setr_m128i(q_0_15, q_16_31), bias1),
                _mm256_sub_epi8(_mm256_setr_m128i(q_32_47, q_48_63), bias1),
            )
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_row_q2_0_avx2<const T: usize>(
        bytes: &[u8],
        x_ptrs: [*const f32; T],
        width: usize,
    ) -> [f32; T] {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); T];
            let blocks = width / 64;
            let bp = bytes.as_ptr();
            for b in 0..blocks {
                let p = bp.add(b * 18);
                let d = _mm256_set1_ps(load_f16(p));
                let (q_lo, q_hi) = unpack_q2_0_64(p.add(2));
                accum_32_i8::<T>(q_lo, d, &x_ptrs, b * 64, &mut acc);
                accum_32_i8::<T>(q_hi, d, &x_ptrs, b * 64 + 32, &mut acc);
            }
            let mut out = [0.0f32; T];
            for t in 0..T {
                out[t] = hsum256_ps(acc[t]);
            }
            out
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_row_iq4_nl_avx2<const T: usize>(
        bytes: &[u8],
        x_ptrs: [*const f32; T],
        width: usize,
    ) -> [f32; T] {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); T];
            let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
                -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
            ));
            let blocks = width / 32;
            let bp = bytes.as_ptr();
            for b in 0..blocks {
                let p = bp.add(b * 18);
                let d = _mm256_set1_ps(load_f16(p));
                let q = _mm256_shuffle_epi8(lut, unpack_nibbles_32(p.add(2)));
                accum_32_i8::<T>(q, d, &x_ptrs, b * 32, &mut acc);
            }
            let mut out = [0.0f32; T];
            for t in 0..T {
                out[t] = hsum256_ps(acc[t]);
            }
            out
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_row_q2_k_avx2<const T: usize>(
        bytes: &[u8],
        x_ptrs: [*const f32; T],
        sx_ptrs: [*const f32; T],
        width: usize,
    ) -> [f32; T] {
        unsafe {
            let mut acc_lo = [_mm256_setzero_ps(); T];
            let mut acc_hi = [_mm256_setzero_ps(); T];
            let mask_03 = _mm256_set1_epi8(0x03);
            let mask_0f = _mm_set1_epi8(0x0F);
            let blocks = width / 256;
            let bp = bytes.as_ptr();
            for b in 0..blocks {
                let p = bp.add(b * 84);
                let (d, dmin) = load_f16_pair(p.add(80));
                let sc_raw = _mm_loadu_si128(p.cast());
                let m_nibbles = _mm_and_si128(_mm_srli_epi16::<4>(sc_raw), mask_0f);
                let dmin_v = _mm256_set1_ps(dmin);
                let dm_lo = _mm256_mul_ps(
                    dmin_v,
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(m_nibbles)),
                );
                let dm_hi = _mm256_mul_ps(
                    dmin_v,
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_bsrli_si128::<8>(m_nibbles))),
                );
                for t in 0..T {
                    let sxp = sx_ptrs[t].add(b * 16);
                    acc_lo[t] = _mm256_fnmadd_ps(dm_lo, _mm256_loadu_ps(sxp), acc_lo[t]);
                    acc_hi[t] = _mm256_fnmadd_ps(dm_hi, _mm256_loadu_ps(sxp.add(8)), acc_hi[t]);
                }
                for half_block in 0..2usize {
                    let q32 = _mm256_loadu_si256(p.add(16 + half_block * 32).cast());
                    let sc_base = half_block * 8;
                    let base = b * 256 + half_block * 128;

                    let q0 = _mm256_and_si256(q32, mask_03);
                    accum_16x2_i8::<T>(
                        q0,
                        _mm256_set1_ps(d * f32::from(*p.add(sc_base) & 15)),
                        _mm256_set1_ps(d * f32::from(*p.add(sc_base + 1) & 15)),
                        &x_ptrs,
                        base,
                        &mut acc_lo,
                        &mut acc_hi,
                    );

                    let q1 = _mm256_and_si256(_mm256_srli_epi16::<2>(q32), mask_03);
                    accum_16x2_i8::<T>(
                        q1,
                        _mm256_set1_ps(d * f32::from(*p.add(sc_base + 2) & 15)),
                        _mm256_set1_ps(d * f32::from(*p.add(sc_base + 3) & 15)),
                        &x_ptrs,
                        base + 32,
                        &mut acc_lo,
                        &mut acc_hi,
                    );

                    let q2 = _mm256_and_si256(_mm256_srli_epi16::<4>(q32), mask_03);
                    accum_16x2_i8::<T>(
                        q2,
                        _mm256_set1_ps(d * f32::from(*p.add(sc_base + 4) & 15)),
                        _mm256_set1_ps(d * f32::from(*p.add(sc_base + 5) & 15)),
                        &x_ptrs,
                        base + 64,
                        &mut acc_lo,
                        &mut acc_hi,
                    );

                    let q3 = _mm256_and_si256(_mm256_srli_epi16::<6>(q32), mask_03);
                    accum_16x2_i8::<T>(
                        q3,
                        _mm256_set1_ps(d * f32::from(*p.add(sc_base + 6) & 15)),
                        _mm256_set1_ps(d * f32::from(*p.add(sc_base + 7) & 15)),
                        &x_ptrs,
                        base + 96,
                        &mut acc_lo,
                        &mut acc_hi,
                    );
                }
            }
            let mut out = [0.0f32; T];
            for t in 0..T {
                out[t] = hsum256_ps(_mm256_add_ps(acc_lo[t], acc_hi[t]));
            }
            out
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_row_q3_k_avx2<const T: usize>(
        bytes: &[u8],
        x_ptrs: [*const f32; T],
        width: usize,
    ) -> [f32; T] {
        unsafe {
            let mut acc_lo = [_mm256_setzero_ps(); T];
            let mut acc_hi = [_mm256_setzero_ps(); T];
            let mask_03 = _mm256_set1_epi8(0x03);
            let mask_04 = _mm256_set1_epi8(0x04);
            let zero = _mm256_setzero_si256();
            let blocks = width / 256;
            let bp = bytes.as_ptr();
            for b in 0..blocks {
                let p = bp.add(b * 110);
                let d = load_f16(p.add(108));
                let a0 = std::ptr::read_unaligned(p.add(96).cast::<u32>());
                let a1 = std::ptr::read_unaligned(p.add(100).cast::<u32>());
                let hm = std::ptr::read_unaligned(p.add(104).cast::<u32>());
                let sc0 = ((a0 & 0x0F0F_0F0F) | ((hm & 0x0303_0303) << 4)).to_le_bytes();
                let sc1 = ((a1 & 0x0F0F_0F0F) | (((hm >> 2) & 0x0303_0303) << 4)).to_le_bytes();
                let sc2 = (((a0 >> 4) & 0x0F0F_0F0F) | (((hm >> 4) & 0x0303_0303) << 4)).to_le_bytes();
                let sc3 = (((a1 >> 4) & 0x0F0F_0F0F) | (((hm >> 6) & 0x0303_0303) << 4)).to_le_bytes();
                let sc = [
                    sc0[0], sc0[1], sc0[2], sc0[3], sc1[0], sc1[1], sc1[2], sc1[3],
                    sc2[0], sc2[1], sc2[2], sc2[3], sc3[0], sc3[1], sc3[2], sc3[3],
                ];
                let hm256 = _mm256_loadu_si256(p.cast());
                for half_block in 0..2usize {
                    let q32 = _mm256_loadu_si256(p.add(32 + half_block * 32).cast());
                    let sb = half_block * 8;
                    let bit_base = half_block * 4;
                    let base = b * 256 + half_block * 128;

                    let low0 = _mm256_and_si256(q32, mask_03);
                    let sub0 = _mm256_and_si256(
                        _mm256_cmpeq_epi8(
                            _mm256_and_si256(hm256, _mm256_set1_epi8((1u8 << bit_base) as i8)),
                            zero,
                        ),
                        mask_04,
                    );
                    accum_16x2_i8::<T>(
                        _mm256_sub_epi8(low0, sub0),
                        _mm256_set1_ps(d * (i32::from(sc[sb]) - 32) as f32),
                        _mm256_set1_ps(d * (i32::from(sc[sb + 1]) - 32) as f32),
                        &x_ptrs,
                        base,
                        &mut acc_lo,
                        &mut acc_hi,
                    );

                    let low1 = _mm256_and_si256(_mm256_srli_epi16::<2>(q32), mask_03);
                    let sub1 = _mm256_and_si256(
                        _mm256_cmpeq_epi8(
                            _mm256_and_si256(
                                hm256,
                                _mm256_set1_epi8((1u8 << (bit_base + 1)) as i8),
                            ),
                            zero,
                        ),
                        mask_04,
                    );
                    accum_16x2_i8::<T>(
                        _mm256_sub_epi8(low1, sub1),
                        _mm256_set1_ps(d * (i32::from(sc[sb + 2]) - 32) as f32),
                        _mm256_set1_ps(d * (i32::from(sc[sb + 3]) - 32) as f32),
                        &x_ptrs,
                        base + 32,
                        &mut acc_lo,
                        &mut acc_hi,
                    );

                    let low2 = _mm256_and_si256(_mm256_srli_epi16::<4>(q32), mask_03);
                    let sub2 = _mm256_and_si256(
                        _mm256_cmpeq_epi8(
                            _mm256_and_si256(
                                hm256,
                                _mm256_set1_epi8((1u8 << (bit_base + 2)) as i8),
                            ),
                            zero,
                        ),
                        mask_04,
                    );
                    accum_16x2_i8::<T>(
                        _mm256_sub_epi8(low2, sub2),
                        _mm256_set1_ps(d * (i32::from(sc[sb + 4]) - 32) as f32),
                        _mm256_set1_ps(d * (i32::from(sc[sb + 5]) - 32) as f32),
                        &x_ptrs,
                        base + 64,
                        &mut acc_lo,
                        &mut acc_hi,
                    );

                    let low3 = _mm256_and_si256(_mm256_srli_epi16::<6>(q32), mask_03);
                    let sub3 = _mm256_and_si256(
                        _mm256_cmpeq_epi8(
                            _mm256_and_si256(
                                hm256,
                                _mm256_set1_epi8((1u8 << (bit_base + 3)) as i8),
                            ),
                            zero,
                        ),
                        mask_04,
                    );
                    accum_16x2_i8::<T>(
                        _mm256_sub_epi8(low3, sub3),
                        _mm256_set1_ps(d * (i32::from(sc[sb + 6]) - 32) as f32),
                        _mm256_set1_ps(d * (i32::from(sc[sb + 7]) - 32) as f32),
                        &x_ptrs,
                        base + 96,
                        &mut acc_lo,
                        &mut acc_hi,
                    );
                }
            }
            let mut out = [0.0f32; T];
            for t in 0..T {
                out[t] = hsum256_ps(_mm256_add_ps(acc_lo[t], acc_hi[t]));
            }
            out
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
    unsafe fn dot_row_q4_k_avx2<const T: usize>(
        bytes: &[u8],
        x_ptrs: [*const f32; T],
        sx_ptrs: [*const f32; T],
        width: usize,
    ) -> [f32; T] {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); T];
            let mask_0f = _mm256_set1_epi8(0x0F);
            let blocks = width / 256;
            let bp = bytes.as_ptr();
            for b in 0..blocks {
                let p = bp.add(b * 144);
                let (d, dmin) = load_f16_pair(p);
                let (s, m_u64) = unpack_q4k_q5k_scales(p);
                let m_f32 =
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(m_u64 as i64)));
                let dmin_m = _mm256_mul_ps(_mm256_set1_ps(dmin), m_f32);
                for t in 0..T {
                    acc[t] = _mm256_fnmadd_ps(dmin_m, _mm256_loadu_ps(sx_ptrs[t].add(b * 8)), acc[t]);
                }
                for pair in 0..4usize {
                    let q32 = _mm256_loadu_si256(p.add(16 + pair * 32).cast());
                    let q_even = _mm256_and_si256(q32, mask_0f);
                    let q_odd = _mm256_and_si256(_mm256_srli_epi16::<4>(q32), mask_0f);
                    let base = b * 256 + pair * 64;
                    accum_32_i8::<T>(
                        q_even,
                        _mm256_set1_ps(d * f32::from(s[2 * pair])),
                        &x_ptrs,
                        base,
                        &mut acc,
                    );
                    accum_32_i8::<T>(
                        q_odd,
                        _mm256_set1_ps(d * f32::from(s[2 * pair + 1])),
                        &x_ptrs,
                        base + 32,
                        &mut acc,
                    );
                }
            }
            let mut out = [0.0f32; T];
            for t in 0..T {
                out[t] = hsum256_ps(acc[t]);
            }
            out
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_row_q5_k_avx2<const T: usize>(
        bytes: &[u8],
        x_ptrs: [*const f32; T],
        sx_ptrs: [*const f32; T],
        width: usize,
    ) -> [f32; T] {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); T];
            let mask_0f = _mm256_set1_epi8(0x0F);
            let mask_10 = _mm256_set1_epi8(0x10);
            let blocks = width / 256;
            let bp = bytes.as_ptr();
            for b in 0..blocks {
                let p = bp.add(b * 176);
                let (d, dmin) = load_f16_pair(p);
                let (s, m_u64) = unpack_q4k_q5k_scales(p);
                let m_f32 =
                    _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(m_u64 as i64)));
                let dmin_m = _mm256_mul_ps(_mm256_set1_ps(dmin), m_f32);
                for t in 0..T {
                    acc[t] = _mm256_fnmadd_ps(dmin_m, _mm256_loadu_ps(sx_ptrs[t].add(b * 8)), acc[t]);
                }
                let qh = _mm256_loadu_si256(p.add(16).cast());
                let base = b * 256;

                let ql0 = _mm256_loadu_si256(p.add(48).cast());
                let q0 = _mm256_or_si256(
                    _mm256_and_si256(ql0, mask_0f),
                    _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_10),
                );
                let q1 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_0f),
                    _mm256_and_si256(_mm256_slli_epi16::<3>(qh), mask_10),
                );
                accum_32_i8::<T>(q0, _mm256_set1_ps(d * f32::from(s[0])), &x_ptrs, base, &mut acc);
                accum_32_i8::<T>(
                    q1,
                    _mm256_set1_ps(d * f32::from(s[1])),
                    &x_ptrs,
                    base + 32,
                    &mut acc,
                );

                let ql1 = _mm256_loadu_si256(p.add(80).cast());
                let q2 = _mm256_or_si256(
                    _mm256_and_si256(ql1, mask_0f),
                    _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_10),
                );
                let q3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_0f),
                    _mm256_and_si256(_mm256_slli_epi16::<1>(qh), mask_10),
                );
                accum_32_i8::<T>(
                    q2,
                    _mm256_set1_ps(d * f32::from(s[2])),
                    &x_ptrs,
                    base + 64,
                    &mut acc,
                );
                accum_32_i8::<T>(
                    q3,
                    _mm256_set1_ps(d * f32::from(s[3])),
                    &x_ptrs,
                    base + 96,
                    &mut acc,
                );

                let ql2 = _mm256_loadu_si256(p.add(112).cast());
                let q4 = _mm256_or_si256(
                    _mm256_and_si256(ql2, mask_0f),
                    _mm256_and_si256(qh, mask_10),
                );
                let q5 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql2), mask_0f),
                    _mm256_and_si256(_mm256_srli_epi16::<1>(qh), mask_10),
                );
                accum_32_i8::<T>(
                    q4,
                    _mm256_set1_ps(d * f32::from(s[4])),
                    &x_ptrs,
                    base + 128,
                    &mut acc,
                );
                accum_32_i8::<T>(
                    q5,
                    _mm256_set1_ps(d * f32::from(s[5])),
                    &x_ptrs,
                    base + 160,
                    &mut acc,
                );

                let ql3 = _mm256_loadu_si256(p.add(144).cast());
                let q6 = _mm256_or_si256(
                    _mm256_and_si256(ql3, mask_0f),
                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_10),
                );
                let q7 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql3), mask_0f),
                    _mm256_and_si256(_mm256_srli_epi16::<3>(qh), mask_10),
                );
                accum_32_i8::<T>(
                    q6,
                    _mm256_set1_ps(d * f32::from(s[6])),
                    &x_ptrs,
                    base + 192,
                    &mut acc,
                );
                accum_32_i8::<T>(
                    q7,
                    _mm256_set1_ps(d * f32::from(s[7])),
                    &x_ptrs,
                    base + 224,
                    &mut acc,
                );
            }
            let mut out = [0.0f32; T];
            for t in 0..T {
                out[t] = hsum256_ps(acc[t]);
            }
            out
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_row_q6_k_avx2<const T: usize>(
        bytes: &[u8],
        x_ptrs: [*const f32; T],
        width: usize,
    ) -> [f32; T] {
        unsafe {
            let mut acc_lo = [_mm256_setzero_ps(); T];
            let mut acc_hi = [_mm256_setzero_ps(); T];
            let mask_0f = _mm256_set1_epi8(0x0F);
            let mask_30 = _mm256_set1_epi8(0x30);
            let bias32 = _mm256_set1_epi8(32);
            let blocks = width / 256;
            let bp = bytes.as_ptr();
            for b in 0..blocks {
                let p = bp.add(b * 210);
                let d = load_f16(p.add(208));
                let sc_ptr = p.add(192).cast::<i8>();
                for half_block in 0..2usize {
                    let ql0 = _mm256_loadu_si256(p.add(half_block * 64).cast());
                    let ql1 = _mm256_loadu_si256(p.add(half_block * 64 + 32).cast());
                    let qh = _mm256_loadu_si256(p.add(128 + half_block * 32).cast());
                    let sc = sc_ptr.add(half_block * 8);
                    let base = b * 256 + half_block * 128;

                    let q0 = _mm256_sub_epi8(
                        _mm256_or_si256(
                            _mm256_and_si256(ql0, mask_0f),
                            _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_30),
                        ),
                        bias32,
                    );
                    accum_16x2_i8::<T>(
                        q0,
                        _mm256_set1_ps(d * f32::from(*sc)),
                        _mm256_set1_ps(d * f32::from(*sc.add(1))),
                        &x_ptrs,
                        base,
                        &mut acc_lo,
                        &mut acc_hi,
                    );

                    let q1 = _mm256_sub_epi8(
                        _mm256_or_si256(
                            _mm256_and_si256(ql1, mask_0f),
                            _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_30),
                        ),
                        bias32,
                    );
                    accum_16x2_i8::<T>(
                        q1,
                        _mm256_set1_ps(d * f32::from(*sc.add(2))),
                        _mm256_set1_ps(d * f32::from(*sc.add(3))),
                        &x_ptrs,
                        base + 32,
                        &mut acc_lo,
                        &mut acc_hi,
                    );

                    let q2 = _mm256_sub_epi8(
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_0f),
                            _mm256_and_si256(qh, mask_30),
                        ),
                        bias32,
                    );
                    accum_16x2_i8::<T>(
                        q2,
                        _mm256_set1_ps(d * f32::from(*sc.add(4))),
                        _mm256_set1_ps(d * f32::from(*sc.add(5))),
                        &x_ptrs,
                        base + 64,
                        &mut acc_lo,
                        &mut acc_hi,
                    );

                    let q3 = _mm256_sub_epi8(
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_0f),
                            _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_30),
                        ),
                        bias32,
                    );
                    accum_16x2_i8::<T>(
                        q3,
                        _mm256_set1_ps(d * f32::from(*sc.add(6))),
                        _mm256_set1_ps(d * f32::from(*sc.add(7))),
                        &x_ptrs,
                        base + 96,
                        &mut acc_lo,
                        &mut acc_hi,
                    );
                }
            }
            let mut out = [0.0f32; T];
            for t in 0..T {
                out[t] = hsum256_ps(_mm256_add_ps(acc_lo[t], acc_hi[t]));
            }
            out
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn dot_row_packed_avx2<const T: usize>(
        kind: u32,
        bytes: &[u8],
        x_ptrs: [*const f32; T],
        sx_ptrs: [*const f32; T],
        width: usize,
    ) -> Option<[f32; T]> {
        unsafe {
            Some(match kind {
                1 => dot_row_f16_avx2::<T>(bytes, x_ptrs, width),
                2 => dot_row_q4_0_avx2::<T>(bytes, x_ptrs, width),
                3 => dot_row_q4_1_avx2::<T>(bytes, x_ptrs, sx_ptrs, width),
                6 => dot_row_q5_0_avx2::<T>(bytes, x_ptrs, width),
                7 => dot_row_q5_1_avx2::<T>(bytes, x_ptrs, sx_ptrs, width),
                8 => dot_row_q8_0_avx2::<T>(bytes, x_ptrs, width),
                10 => dot_row_q2_k_avx2::<T>(bytes, x_ptrs, sx_ptrs, width),
                11 => dot_row_q3_k_avx2::<T>(bytes, x_ptrs, width),
                12 => dot_row_q4_k_avx2::<T>(bytes, x_ptrs, sx_ptrs, width),
                13 => dot_row_q5_k_avx2::<T>(bytes, x_ptrs, sx_ptrs, width),
                14 => dot_row_q6_k_avx2::<T>(bytes, x_ptrs, width),
                20 => dot_row_iq4_nl_avx2::<T>(bytes, x_ptrs, width),
                30 => dot_row_bf16_avx2::<T>(bytes, x_ptrs, width),
                42 => dot_row_q2_0_avx2::<T>(bytes, x_ptrs, width),
                _ => return None,
            })
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn store_32_scaled_i8(q256: __m256i, scale_v: __m256, dst: *mut f32) {
        unsafe {
            let lo = _mm256_castsi256_si128(q256);
            let hi = _mm256_extracti128_si256::<1>(q256);
            let q0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), scale_v);
            let q1 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128::<8>(lo))),
                scale_v,
            );
            let q2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), scale_v);
            let q3 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128::<8>(hi))),
                scale_v,
            );
            _mm256_storeu_ps(dst, q0);
            _mm256_storeu_ps(dst.add(8), q1);
            _mm256_storeu_ps(dst.add(16), q2);
            _mm256_storeu_ps(dst.add(24), q3);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn store_32_affine_i8(q256: __m256i, scale_v: __m256, offset_v: __m256, dst: *mut f32) {
        unsafe {
            let lo = _mm256_castsi256_si128(q256);
            let hi = _mm256_extracti128_si256::<1>(q256);
            let q0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), scale_v, offset_v);
            let q1 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128::<8>(lo))),
                scale_v,
                offset_v,
            );
            let q2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), scale_v, offset_v);
            let q3 = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128::<8>(hi))),
                scale_v,
                offset_v,
            );
            _mm256_storeu_ps(dst, q0);
            _mm256_storeu_ps(dst.add(8), q1);
            _mm256_storeu_ps(dst.add(16), q2);
            _mm256_storeu_ps(dst.add(24), q3);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn store_16x2_scaled_i8(
        q256: __m256i,
        scale_lo: __m256,
        scale_hi: __m256,
        dst: *mut f32,
    ) {
        unsafe {
            let lo = _mm256_castsi256_si128(q256);
            let hi = _mm256_extracti128_si256::<1>(q256);
            let q0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), scale_lo);
            let q1 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128::<8>(lo))),
                scale_lo,
            );
            let q2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), scale_hi);
            let q3 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_bsrli_si128::<8>(hi))),
                scale_hi,
            );
            _mm256_storeu_ps(dst, q0);
            _mm256_storeu_ps(dst.add(8), q1);
            _mm256_storeu_ps(dst.add(16), q2);
            _mm256_storeu_ps(dst.add(24), q3);
        }
    }

    /// Decodes `kc` (`<= 256`, multiple of `block`) packed weights starting at `col0` into `dst`.
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn decode_kc_avx2(
        kind: u32,
        row_bytes: &[u8],
        block: usize,
        size: usize,
        col0: usize,
        kc: usize,
        dst: &mut [f32; 256],
    ) {
        unsafe {
            let bp = row_bytes.as_ptr().add((col0 / block) * size);
            let dp = dst.as_mut_ptr();
            match kind {
                1 => {
                    let mut i = 0usize;
                    while i + 8 <= kc {
                        let w = _mm256_cvtph_ps(_mm_loadu_si128(bp.add(i * 2).cast()));
                        _mm256_storeu_ps(dp.add(i), w);
                        i += 8;
                    }
                    for c in i..kc {
                        *dp.add(c) = load_f16(bp.add(c * 2));
                    }
                }
                30 => {
                    let mut i = 0usize;
                    while i + 8 <= kc {
                        let b = _mm_loadu_si128(bp.add(i * 2).cast());
                        let w = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b)));
                        _mm256_storeu_ps(dp.add(i), w);
                        i += 8;
                    }
                    for c in i..kc {
                        *dp.add(c) = load_bf16(bp.add(c * 2));
                    }
                }
                2 => {
                    let bias8 = _mm256_set1_epi8(8);
                    for b in 0..kc / 32 {
                        let p = bp.add(b * 18);
                        let d = _mm256_set1_ps(load_f16(p));
                        let q = _mm256_sub_epi8(unpack_nibbles_32(p.add(2)), bias8);
                        store_32_scaled_i8(q, d, dp.add(b * 32));
                    }
                }
                3 => {
                    for b in 0..kc / 32 {
                        let p = bp.add(b * 20);
                        let (d, m) = load_f16_pair(p);
                        let q = unpack_nibbles_32(p.add(4));
                        store_32_affine_i8(q, _mm256_set1_ps(d), _mm256_set1_ps(m), dp.add(b * 32));
                    }
                }
                6 => {
                    let shuf = _mm256_setr_epi8(
                        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
                    );
                    let bit_mask = _mm256_setr_epi8(
                        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
                        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
                    );
                    let zero = _mm256_setzero_si256();
                    let neg16 = _mm256_set1_epi8(-16);
                    for b in 0..kc / 32 {
                        let p = bp.add(b * 22);
                        let d = _mm256_set1_ps(load_f16(p));
                        let qh = std::ptr::read_unaligned(p.add(2).cast::<i32>());
                        let qh_bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(qh), shuf);
                        let is_zero = _mm256_cmpeq_epi8(_mm256_and_si256(qh_bytes, bit_mask), zero);
                        let q = _mm256_or_si256(
                            unpack_nibbles_32(p.add(6)),
                            _mm256_and_si256(is_zero, neg16),
                        );
                        store_32_scaled_i8(q, d, dp.add(b * 32));
                    }
                }
                7 => {
                    let shuf = _mm256_setr_epi8(
                        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
                    );
                    let bit_mask = _mm256_setr_epi8(
                        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
                        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
                    );
                    let zero = _mm256_setzero_si256();
                    let bit4 = _mm256_set1_epi8(0x10);
                    for b in 0..kc / 32 {
                        let p = bp.add(b * 24);
                        let (d, m) = load_f16_pair(p);
                        let qh = std::ptr::read_unaligned(p.add(4).cast::<i32>());
                        let qh_bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(qh), shuf);
                        let is_zero = _mm256_cmpeq_epi8(_mm256_and_si256(qh_bytes, bit_mask), zero);
                        let q = _mm256_or_si256(
                            unpack_nibbles_32(p.add(8)),
                            _mm256_andnot_si256(is_zero, bit4),
                        );
                        store_32_affine_i8(q, _mm256_set1_ps(d), _mm256_set1_ps(m), dp.add(b * 32));
                    }
                }
                8 => {
                    for b in 0..kc / 32 {
                        let p = bp.add(b * 34);
                        let d = _mm256_set1_ps(load_f16(p));
                        let q = _mm256_loadu_si256(p.add(2).cast());
                        store_32_scaled_i8(q, d, dp.add(b * 32));
                    }
                }
                20 => {
                    let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
                        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
                    ));
                    for b in 0..kc / 32 {
                        let p = bp.add(b * 18);
                        let d = _mm256_set1_ps(load_f16(p));
                        let q = _mm256_shuffle_epi8(lut, unpack_nibbles_32(p.add(2)));
                        store_32_scaled_i8(q, d, dp.add(b * 32));
                    }
                }
                42 => {
                    for b in 0..kc / 64 {
                        let p = bp.add(b * 18);
                        let d = _mm256_set1_ps(load_f16(p));
                        let (q_lo, q_hi) = unpack_q2_0_64(p.add(2));
                        store_32_scaled_i8(q_lo, d, dp.add(b * 64));
                        store_32_scaled_i8(q_hi, d, dp.add(b * 64 + 32));
                    }
                }
                12 => {
                    let mask_0f = _mm256_set1_epi8(0x0F);
                    let (d, dmin) = load_f16_pair(bp);
                    let (s, m_u64) = unpack_q4k_q5k_scales(bp);
                    let m_bytes = m_u64.to_le_bytes();
                    for pair in 0..4usize {
                        let q32 = _mm256_loadu_si256(bp.add(16 + pair * 32).cast());
                        let q_even = _mm256_and_si256(q32, mask_0f);
                        let q_odd = _mm256_and_si256(_mm256_srli_epi16::<4>(q32), mask_0f);
                        store_32_affine_i8(
                            q_even,
                            _mm256_set1_ps(d * f32::from(s[2 * pair])),
                            _mm256_set1_ps(-dmin * f32::from(m_bytes[2 * pair])),
                            dp.add(pair * 64),
                        );
                        store_32_affine_i8(
                            q_odd,
                            _mm256_set1_ps(d * f32::from(s[2 * pair + 1])),
                            _mm256_set1_ps(-dmin * f32::from(m_bytes[2 * pair + 1])),
                            dp.add(pair * 64 + 32),
                        );
                    }
                }
                13 => {
                    let mask_0f = _mm256_set1_epi8(0x0F);
                    let mask_10 = _mm256_set1_epi8(0x10);
                    let (d, dmin) = load_f16_pair(bp);
                    let (s, m_u64) = unpack_q4k_q5k_scales(bp);
                    let m = m_u64.to_le_bytes();
                    let qh = _mm256_loadu_si256(bp.add(16).cast());

                    let ql0 = _mm256_loadu_si256(bp.add(48).cast());
                    store_32_affine_i8(
                        _mm256_or_si256(
                            _mm256_and_si256(ql0, mask_0f),
                            _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_10),
                        ),
                        _mm256_set1_ps(d * f32::from(s[0])),
                        _mm256_set1_ps(-dmin * f32::from(m[0])),
                        dp,
                    );
                    store_32_affine_i8(
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_0f),
                            _mm256_and_si256(_mm256_slli_epi16::<3>(qh), mask_10),
                        ),
                        _mm256_set1_ps(d * f32::from(s[1])),
                        _mm256_set1_ps(-dmin * f32::from(m[1])),
                        dp.add(32),
                    );

                    let ql1 = _mm256_loadu_si256(bp.add(80).cast());
                    store_32_affine_i8(
                        _mm256_or_si256(
                            _mm256_and_si256(ql1, mask_0f),
                            _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_10),
                        ),
                        _mm256_set1_ps(d * f32::from(s[2])),
                        _mm256_set1_ps(-dmin * f32::from(m[2])),
                        dp.add(64),
                    );
                    store_32_affine_i8(
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_0f),
                            _mm256_and_si256(_mm256_slli_epi16::<1>(qh), mask_10),
                        ),
                        _mm256_set1_ps(d * f32::from(s[3])),
                        _mm256_set1_ps(-dmin * f32::from(m[3])),
                        dp.add(96),
                    );

                    let ql2 = _mm256_loadu_si256(bp.add(112).cast());
                    store_32_affine_i8(
                        _mm256_or_si256(
                            _mm256_and_si256(ql2, mask_0f),
                            _mm256_and_si256(qh, mask_10),
                        ),
                        _mm256_set1_ps(d * f32::from(s[4])),
                        _mm256_set1_ps(-dmin * f32::from(m[4])),
                        dp.add(128),
                    );
                    store_32_affine_i8(
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql2), mask_0f),
                            _mm256_and_si256(_mm256_srli_epi16::<1>(qh), mask_10),
                        ),
                        _mm256_set1_ps(d * f32::from(s[5])),
                        _mm256_set1_ps(-dmin * f32::from(m[5])),
                        dp.add(160),
                    );

                    let ql3 = _mm256_loadu_si256(bp.add(144).cast());
                    store_32_affine_i8(
                        _mm256_or_si256(
                            _mm256_and_si256(ql3, mask_0f),
                            _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_10),
                        ),
                        _mm256_set1_ps(d * f32::from(s[6])),
                        _mm256_set1_ps(-dmin * f32::from(m[6])),
                        dp.add(192),
                    );
                    store_32_affine_i8(
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql3), mask_0f),
                            _mm256_and_si256(_mm256_srli_epi16::<3>(qh), mask_10),
                        ),
                        _mm256_set1_ps(d * f32::from(s[7])),
                        _mm256_set1_ps(-dmin * f32::from(m[7])),
                        dp.add(224),
                    );
                }
                14 => {
                    let mask_0f = _mm256_set1_epi8(0x0F);
                    let mask_30 = _mm256_set1_epi8(0x30);
                    let bias32 = _mm256_set1_epi8(32);
                    let d = load_f16(bp.add(208));
                    let sc_ptr = bp.add(192).cast::<i8>();
                    for half_block in 0..2usize {
                        let ql0 = _mm256_loadu_si256(bp.add(half_block * 64).cast());
                        let ql1 = _mm256_loadu_si256(bp.add(half_block * 64 + 32).cast());
                        let qh = _mm256_loadu_si256(bp.add(128 + half_block * 32).cast());
                        let sc = sc_ptr.add(half_block * 8);
                        let out_h = dp.add(half_block * 128);

                        store_16x2_scaled_i8(
                            _mm256_sub_epi8(
                                _mm256_or_si256(
                                    _mm256_and_si256(ql0, mask_0f),
                                    _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_30),
                                ),
                                bias32,
                            ),
                            _mm256_set1_ps(d * f32::from(*sc)),
                            _mm256_set1_ps(d * f32::from(*sc.add(1))),
                            out_h,
                        );
                        store_16x2_scaled_i8(
                            _mm256_sub_epi8(
                                _mm256_or_si256(
                                    _mm256_and_si256(ql1, mask_0f),
                                    _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_30),
                                ),
                                bias32,
                            ),
                            _mm256_set1_ps(d * f32::from(*sc.add(2))),
                            _mm256_set1_ps(d * f32::from(*sc.add(3))),
                            out_h.add(32),
                        );
                        store_16x2_scaled_i8(
                            _mm256_sub_epi8(
                                _mm256_or_si256(
                                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_0f),
                                    _mm256_and_si256(qh, mask_30),
                                ),
                                bias32,
                            ),
                            _mm256_set1_ps(d * f32::from(*sc.add(4))),
                            _mm256_set1_ps(d * f32::from(*sc.add(5))),
                            out_h.add(64),
                        );
                        store_16x2_scaled_i8(
                            _mm256_sub_epi8(
                                _mm256_or_si256(
                                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_0f),
                                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_30),
                                ),
                                bias32,
                            ),
                            _mm256_set1_ps(d * f32::from(*sc.add(6))),
                            _mm256_set1_ps(d * f32::from(*sc.add(7))),
                            out_h.add(96),
                        );
                    }
                }
                _ => {
                    let start_byte = (col0 / block) * size;
                    let end_byte = ((col0 + kc) / block) * size;
                    for (inp, out) in row_bytes[start_byte..end_byte]
                        .chunks_exact(size)
                        .zip(dst[..kc].chunks_exact_mut(block))
                    {
                        crate::gguf::decode(kind, inp, out);
                    }
                }
            }
        }
    }

    /// L1-tiled `M x 4-token` (`M in 1..=3`) pure-FP32 FMA GEMM micro-panel for `count >= 8`.
    /// Decodes each `256`-weight K-slice ONCE across up to 64 tokens, keeping 12 accumulators
    /// + 3 weight vectors + 1 activation vector in the 16 architectural YMM registers.
    #[target_feature(enable = "avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn eval_panel_gemm_avx2<const M: usize>(
        storage: & crate::gguf::Storage,
        abs_rows: [usize; M],
        width: usize,
        input: &[f32],
        count: usize,
        out_ptr: super::SendMutPtr,
        out_bases: [usize; M],
        token_stride: usize,
    ) {
        const TC_MAX: usize = 64;
        unsafe {
            let mut w_bufs = [[0.0f32; 256]; M];
            let mut t_start = 0usize;
            while t_start < count {
                let tc = (count - t_start).min(TC_MAX);
                let mut acc = [[_mm256_setzero_ps(); M]; TC_MAX];
                let mut scalar_tail = [[0.0f32; M]; TC_MAX];
                let mut col0 = 0usize;
                while col0 < width {
                    let kc = (width - col0).min(256);
                    let mut w_ptrs = [std::ptr::null::<f32>(); M];
                    match storage {
                        crate::gguf::Storage::F32(values) => {
                            for m in 0..M {
                                w_ptrs[m] = values.as_ptr().add(abs_rows[m] * width + col0);
                            }
                        }
                        crate::gguf::Storage::Packed { kind, bytes } => {
                            let (block, size, _) =
                                crate::gguf::layout(*kind).expect("validated tensor type");
                            let row_bytes = width / block * size;
                            for m in 0..M {
                                let rb = &bytes[abs_rows[m] * row_bytes..(abs_rows[m] + 1) * row_bytes];
                                decode_kc_avx2(*kind, rb, block, size, col0, kc, &mut w_bufs[m]);
                                w_ptrs[m] = w_bufs[m].as_ptr();
                            }
                        }
                        crate::gguf::Storage::DeferredPacked { .. } => unreachable!(),
                    }

                    let kc_vec = kc & !7;
                    let mut t0 = 0usize;
                    while t0 + 4 <= tc {
                        let x0p = input.as_ptr().add((t_start + t0) * width + col0);
                        let x1p = input.as_ptr().add((t_start + t0 + 1) * width + col0);
                        let x2p = input.as_ptr().add((t_start + t0 + 2) * width + col0);
                        let x3p = input.as_ptr().add((t_start + t0 + 3) * width + col0);
                        if M == 3 {
                            let mut c00 = acc[t0][0];
                            let mut c10 = acc[t0][1];
                            let mut c20 = acc[t0][2];
                            let mut c01 = acc[t0 + 1][0];
                            let mut c11 = acc[t0 + 1][1];
                            let mut c21 = acc[t0 + 1][2];
                            let mut c02 = acc[t0 + 2][0];
                            let mut c12 = acc[t0 + 2][1];
                            let mut c22 = acc[t0 + 2][2];
                            let mut c03 = acc[t0 + 3][0];
                            let mut c13 = acc[t0 + 3][1];
                            let mut c23 = acc[t0 + 3][2];
                            let wp0 = w_ptrs[0];
                            let wp1 = w_ptrs[1];
                            let wp2 = w_ptrs[2];
                            let mut k = 0usize;
                            while k < kc_vec {
                                let w0 = _mm256_loadu_ps(wp0.add(k));
                                let w1 = _mm256_loadu_ps(wp1.add(k));
                                let w2 = _mm256_loadu_ps(wp2.add(k));
                                let xv0 = _mm256_loadu_ps(x0p.add(k));
                                c00 = _mm256_fmadd_ps(w0, xv0, c00);
                                c10 = _mm256_fmadd_ps(w1, xv0, c10);
                                c20 = _mm256_fmadd_ps(w2, xv0, c20);
                                let xv1 = _mm256_loadu_ps(x1p.add(k));
                                c01 = _mm256_fmadd_ps(w0, xv1, c01);
                                c11 = _mm256_fmadd_ps(w1, xv1, c11);
                                c21 = _mm256_fmadd_ps(w2, xv1, c21);
                                let xv2 = _mm256_loadu_ps(x2p.add(k));
                                c02 = _mm256_fmadd_ps(w0, xv2, c02);
                                c12 = _mm256_fmadd_ps(w1, xv2, c12);
                                c22 = _mm256_fmadd_ps(w2, xv2, c22);
                                let xv3 = _mm256_loadu_ps(x3p.add(k));
                                c03 = _mm256_fmadd_ps(w0, xv3, c03);
                                c13 = _mm256_fmadd_ps(w1, xv3, c13);
                                c23 = _mm256_fmadd_ps(w2, xv3, c23);
                                k += 8;
                            }
                            acc[t0][0] = c00;
                            acc[t0][1] = c10;
                            acc[t0][2] = c20;
                            acc[t0 + 1][0] = c01;
                            acc[t0 + 1][1] = c11;
                            acc[t0 + 1][2] = c21;
                            acc[t0 + 2][0] = c02;
                            acc[t0 + 2][1] = c12;
                            acc[t0 + 2][2] = c22;
                            acc[t0 + 3][0] = c03;
                            acc[t0 + 3][1] = c13;
                            acc[t0 + 3][2] = c23;
                        } else {
                            let mut k = 0usize;
                            while k < kc_vec {
                                let xv0 = _mm256_loadu_ps(x0p.add(k));
                                let xv1 = _mm256_loadu_ps(x1p.add(k));
                                let xv2 = _mm256_loadu_ps(x2p.add(k));
                                let xv3 = _mm256_loadu_ps(x3p.add(k));
                                for m in 0..M {
                                    let wm = _mm256_loadu_ps(w_ptrs[m].add(k));
                                    acc[t0][m] = _mm256_fmadd_ps(wm, xv0, acc[t0][m]);
                                    acc[t0 + 1][m] = _mm256_fmadd_ps(wm, xv1, acc[t0 + 1][m]);
                                    acc[t0 + 2][m] = _mm256_fmadd_ps(wm, xv2, acc[t0 + 2][m]);
                                    acc[t0 + 3][m] = _mm256_fmadd_ps(wm, xv3, acc[t0 + 3][m]);
                                }
                                k += 8;
                            }
                        }
                        if kc_vec < kc {
                            for dt in 0..4 {
                                let xp = input.as_ptr().add((t_start + t0 + dt) * width + col0);
                                for k in kc_vec..kc {
                                    let xv = *xp.add(k);
                                    for m in 0..M {
                                        scalar_tail[t0 + dt][m] =
                                            (*w_ptrs[m].add(k)).mul_add(xv, scalar_tail[t0 + dt][m]);
                                    }
                                }
                            }
                        }
                        t0 += 4;
                    }
                    while t0 < tc {
                        let xp = input.as_ptr().add((t_start + t0) * width + col0);
                        let mut k = 0usize;
                        while k < kc_vec {
                            let xv = _mm256_loadu_ps(xp.add(k));
                            for m in 0..M {
                                let wm = _mm256_loadu_ps(w_ptrs[m].add(k));
                                acc[t0][m] = _mm256_fmadd_ps(wm, xv, acc[t0][m]);
                            }
                            k += 8;
                        }
                        for k in kc_vec..kc {
                            let xv = *xp.add(k);
                            for m in 0..M {
                                scalar_tail[t0][m] =
                                    (*w_ptrs[m].add(k)).mul_add(xv, scalar_tail[t0][m]);
                            }
                        }
                        t0 += 1;
                    }
                    col0 += 256;
                }
                for t in 0..tc {
                    let abs_t = t_start + t;
                    for m in 0..M {
                        let sum = hsum256_ps(acc[t][m]) + scalar_tail[t][m];
                        out_ptr.write(out_bases[m] + abs_t * token_stride, sum);
                    }
                }
                t_start += tc;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
use simd_x86::{
    compute_sum_x16_avx2, compute_sum_x32_avx2, dot_row_f32_avx2, dot_row_packed_avx2,
    eval_panel_gemm_avx2,
};

/// Decodes one packed row; a block with a non-finite scale becomes NaN so callers can reject it.
fn decode_row_or_nan(kind: u32, raw: &[u8], output: &mut [f32]) {
    let (block, size, _) = layout(kind).expect("validated tensor type");
    for (input, out) in raw.chunks_exact(size).zip(output.chunks_exact_mut(block)) {
        if crate::gguf::finite_packed(kind, input) {
            decode(kind, input, out);
        } else {
            out.fill(f32::NAN);
        }
    }
}

impl Tensor {
    pub fn allocated_bytes(&self) -> u64 {
        match &self.storage {
            Storage::F32(values) => values.capacity() as u64 * 4,
            Storage::Packed { bytes, .. } => bytes.capacity() as u64,
            Storage::DeferredPacked { length, .. } => *length as u64,
        }
    }

    pub fn floats(&self) -> &[f32] {
        match &self.storage {
            Storage::F32(values) => values,
            _ => unreachable!("one-dimensional tensors are expanded during validation"),
        }
    }

    pub fn row(&self, index: usize, output: &mut [f32]) {
        let width = self.dims[0];
        assert_eq!(output.len(), width);
        match &self.storage {
            Storage::F32(values) => {
                output.copy_from_slice(&values[index * width..(index + 1) * width])
            }
            Storage::Packed { kind, bytes } => {
                let (block, size, _) = layout(*kind).expect("validated tensor type");
                let row_bytes = width / block * size;
                for (input, output) in bytes[index * row_bytes..(index + 1) * row_bytes]
                    .chunks_exact(size)
                    .zip(output.chunks_exact_mut(block))
                {
                    decode(*kind, input, output);
                }
            }
            Storage::DeferredPacked {
                file,
                kind,
                offset,
                length,
                ..
            } => {
                let (block, size, _) = layout(*kind).expect("validated tensor type");
                let row_bytes = width / block * size;
                let byte_off = index
                    .checked_mul(row_bytes)
                    .expect("row offset overflow");
                assert!(byte_off + row_bytes <= *length, "deferred row out of bounds");
                let mut stack_buf = [0u8; 512];
                let mut heap_buf = Vec::new();
                let raw = if row_bytes <= stack_buf.len() {
                    &mut stack_buf[..row_bytes]
                } else {
                    heap_buf.resize(row_bytes, 0u8);
                    heap_buf.as_mut_slice()
                };
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt;
                    let guard = file.lock().expect("deferred GGUF file lock");
                    guard
                        .read_exact_at(raw, *offset + byte_off as u64)
                        .expect("failed to pread deferred GGUF row");
                }
                #[cfg(not(unix))]
                {
                    use std::io::{Read, Seek, SeekFrom};
                    let mut guard = file.lock().expect("deferred GGUF file lock");
                    guard
                        .seek(SeekFrom::Start(*offset + byte_off as u64))
                        .expect("failed to seek deferred GGUF row");
                    guard
                        .read_exact(raw)
                        .expect("failed to read deferred GGUF row");
                }
                decode_row_or_nan(*kind, raw, output);
            }
        }
    }

    /// `row` for each of `indices`, into consecutive `dims[0]`-long parts of `output`.
    ///
    /// Rows that stay in the model file are read in parallel: they are small random reads,
    /// and an SSD serves many of them in about the time of one.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub fn rows(&self, indices: &[usize], output: &mut [f32]) {
        let width = self.dims[0];
        assert_eq!(output.len(), indices.len() * width);
        #[cfg(unix)]
        if let Storage::DeferredPacked { file, kind, offset, length, .. } = &self.storage {
            use rayon::prelude::*;
            use std::os::unix::fs::FileExt;
            let (block, size, _) = layout(*kind).expect("validated tensor type");
            let row_bytes = width / block * size;
            // Held once for the batch; positioned reads do not share a file offset.
            let guard = file.lock().expect("deferred GGUF file lock");
            let file: &std::fs::File = &guard;
            let position = |index: usize| {
                let at = index.checked_mul(row_bytes).expect("row offset overflow");
                assert!(at + row_bytes <= *length, "deferred row out of bounds");
                *offset + at as u64
            };
            // A few rows: the SSD gets all of them at once from this thread, which then finds them
            // in memory. Waking other threads would take longer than the reads.
            #[cfg(target_os = "linux")]
            if indices.len() <= 64 {
                use std::os::fd::AsRawFd;
                unsafe extern "C" {
                    fn posix_fadvise64(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
                }
                const POSIX_FADV_WILLNEED: i32 = 3;
                for &index in indices {
                    let (fd, at) = (file.as_raw_fd(), position(index) as i64);
                    // SAFETY: only announces a read. If it fails, the read below just waits longer.
                    unsafe { posix_fadvise64(fd, at, row_bytes as i64, POSIX_FADV_WILLNEED) };
                }
                let mut raw = vec![0u8; row_bytes];
                for (out, &index) in output.chunks_exact_mut(width).zip(indices) {
                    file.read_exact_at(&mut raw, position(index))
                        .expect("failed to pread deferred GGUF row");
                    decode_row_or_nan(*kind, &raw, out);
                }
                return;
            }
            output
                .par_chunks_exact_mut(width)
                .zip(indices.par_iter())
                .for_each_init(
                    || vec![0u8; row_bytes],
                    |raw, (out, &index)| {
                        file.read_exact_at(raw, position(index))
                            .expect("failed to pread deferred GGUF row");
                        decode_row_or_nan(*kind, raw, out);
                    },
                );
            return;
        }
        for (out, &index) in output.chunks_exact_mut(width).zip(indices) {
            self.row(index, out);
        }
    }

    /// Evaluates a single row across `count` tokens using 4-token register blocking,
    /// storing into `out_ptr.add(row_base + t * token_stride)`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn eval_single_row(
        &self,
        abs_row: usize,
        input: &[f32],
        count: usize,
        sum_x32: &[f32],
        sum_x16: &[f32],
        out_ptr: SendMutPtr,
        row_base: usize,
        token_stride: usize,
    ) {
        let width = self.dims[0];
        match &self.storage {
            Storage::F32(values) => {
                let weights = &values[abs_row * width..(abs_row + 1) * width];
                #[cfg(target_arch = "x86_64")]
                if self.accelerated {
                    let mut t0 = 0usize;
                    while t0 + 4 <= count {
                        let xp = [
                            unsafe { input.as_ptr().add(t0 * width) },
                            unsafe { input.as_ptr().add((t0 + 1) * width) },
                            unsafe { input.as_ptr().add((t0 + 2) * width) },
                            unsafe { input.as_ptr().add((t0 + 3) * width) },
                        ];
                        let vals = unsafe { dot_row_f32_avx2::<4>(weights, xp, width) };
                        for k in 0..4 {
                            unsafe { out_ptr.write(row_base + (t0 + k) * token_stride, vals[k]) };
                        }
                        t0 += 4;
                    }
                    match count - t0 {
                        3 => {
                            let xp = [
                                unsafe { input.as_ptr().add(t0 * width) },
                                unsafe { input.as_ptr().add((t0 + 1) * width) },
                                unsafe { input.as_ptr().add((t0 + 2) * width) },
                            ];
                            let vals = unsafe { dot_row_f32_avx2::<3>(weights, xp, width) };
                            for k in 0..3 {
                                unsafe {
                                    out_ptr.write(row_base + (t0 + k) * token_stride, vals[k])
                                };
                            }
                        }
                        2 => {
                            let xp = [
                                unsafe { input.as_ptr().add(t0 * width) },
                                unsafe { input.as_ptr().add((t0 + 1) * width) },
                            ];
                            let vals = unsafe { dot_row_f32_avx2::<2>(weights, xp, width) };
                            for k in 0..2 {
                                unsafe {
                                    out_ptr.write(row_base + (t0 + k) * token_stride, vals[k])
                                };
                            }
                        }
                        1 => {
                            let xp = [unsafe { input.as_ptr().add(t0 * width) }];
                            let vals = unsafe { dot_row_f32_avx2::<1>(weights, xp, width) };
                            unsafe { out_ptr.write(row_base + t0 * token_stride, vals[0]) };
                        }
                        _ => {}
                    }
                    return;
                }
                for (t, token) in input.chunks_exact(width).take(count).enumerate() {
                    let sum: f32 = weights.iter().zip(token).map(|(w, x)| w * x).sum();
                    unsafe { out_ptr.write(row_base + t * token_stride, sum) };
                }
            }
            Storage::Packed { kind, bytes } => {
                let (block, size, _) = layout(*kind).expect("validated tensor type");
                let row_bytes = width / block * size;
                let row_slice = &bytes[abs_row * row_bytes..(abs_row + 1) * row_bytes];
                #[cfg(target_arch = "x86_64")]
                if self.accelerated {
                    let (sx_slice, sx_stride) = if *kind == 10 {
                        (sum_x16, width / 16)
                    } else if matches!(*kind, 3 | 7 | 12 | 13) {
                        (sum_x32, width / 32)
                    } else {
                        (&[][..], 0)
                    };
                    let sx_base = sx_slice.as_ptr();
                    let mut t0 = 0usize;
                    let mut handled = true;
                    while t0 + 4 <= count {
                        let xp = [
                            unsafe { input.as_ptr().add(t0 * width) },
                            unsafe { input.as_ptr().add((t0 + 1) * width) },
                            unsafe { input.as_ptr().add((t0 + 2) * width) },
                            unsafe { input.as_ptr().add((t0 + 3) * width) },
                        ];
                        let sp = [
                            unsafe { sx_base.add(t0 * sx_stride) },
                            unsafe { sx_base.add((t0 + 1) * sx_stride) },
                            unsafe { sx_base.add((t0 + 2) * sx_stride) },
                            unsafe { sx_base.add((t0 + 3) * sx_stride) },
                        ];
                        if let Some(vals) =
                            unsafe { dot_row_packed_avx2::<4>(*kind, row_slice, xp, sp, width) }
                        {
                            for k in 0..4 {
                                unsafe {
                                    out_ptr.write(row_base + (t0 + k) * token_stride, vals[k])
                                };
                            }
                        } else {
                            handled = false;
                            break;
                        }
                        t0 += 4;
                    }
                    if handled {
                        match count - t0 {
                            3 => {
                                let xp = [
                                    unsafe { input.as_ptr().add(t0 * width) },
                                    unsafe { input.as_ptr().add((t0 + 1) * width) },
                                    unsafe { input.as_ptr().add((t0 + 2) * width) },
                                ];
                                let sp = [
                                    unsafe { sx_base.add(t0 * sx_stride) },
                                    unsafe { sx_base.add((t0 + 1) * sx_stride) },
                                    unsafe { sx_base.add((t0 + 2) * sx_stride) },
                                ];
                                if let Some(vals) = unsafe {
                                    dot_row_packed_avx2::<3>(*kind, row_slice, xp, sp, width)
                                } {
                                    for k in 0..3 {
                                        unsafe {
                                            out_ptr.write(
                                                row_base + (t0 + k) * token_stride,
                                                vals[k],
                                            )
                                        };
                                    }
                                } else {
                                    handled = false;
                                }
                            }
                            2 => {
                                let xp = [
                                    unsafe { input.as_ptr().add(t0 * width) },
                                    unsafe { input.as_ptr().add((t0 + 1) * width) },
                                ];
                                let sp = [
                                    unsafe { sx_base.add(t0 * sx_stride) },
                                    unsafe { sx_base.add((t0 + 1) * sx_stride) },
                                ];
                                if let Some(vals) = unsafe {
                                    dot_row_packed_avx2::<2>(*kind, row_slice, xp, sp, width)
                                } {
                                    for k in 0..2 {
                                        unsafe {
                                            out_ptr.write(
                                                row_base + (t0 + k) * token_stride,
                                                vals[k],
                                            )
                                        };
                                    }
                                } else {
                                    handled = false;
                                }
                            }
                            1 => {
                                let xp = [unsafe { input.as_ptr().add(t0 * width) }];
                                let sp = [unsafe { sx_base.add(t0 * sx_stride) }];
                                if let Some(vals) = unsafe {
                                    dot_row_packed_avx2::<1>(*kind, row_slice, xp, sp, width)
                                } {
                                    unsafe { out_ptr.write(row_base + t0 * token_stride, vals[0]) };
                                } else {
                                    handled = false;
                                }
                            }
                            _ => {}
                        }
                    }
                    if handled {
                        return;
                    }
                }
                let mut local = vec![0.0f32; count];
                packed_row_scalar(*kind, row_slice, input, width, &mut local);
                for (t, &val) in local.iter().enumerate() {
                    unsafe { out_ptr.write(row_base + t * token_stride, val) };
                }
            }
            Storage::DeferredPacked { .. } => {
                unreachable!("deferred GGUF storage is only used for streaming CUDA upload")
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn eval_row_range(
        &self,
        first_row: usize,
        r_start: usize,
        r_end: usize,
        input: &[f32],
        count: usize,
        sum_x32: &[f32],
        sum_x16: &[f32],
        out_ptr: SendMutPtr,
        dst_offset: usize,
        row_stride: usize,
        token_stride: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        if count >= 8
            && self.accelerated
            && (!matches!(self.storage, Storage::F32(_)) || self.dims[1] > 64)
        {
            let width = self.dims[0];
            let mut r = r_start;
            while r + 3 <= r_end {
                unsafe {
                    eval_panel_gemm_avx2::<3>(
                        &self.storage,
                        [first_row + r, first_row + r + 1, first_row + r + 2],
                        width,
                        input,
                        count,
                        out_ptr,
                        [
                            dst_offset + r * row_stride,
                            dst_offset + (r + 1) * row_stride,
                            dst_offset + (r + 2) * row_stride,
                        ],
                        token_stride,
                    );
                }
                r += 3;
            }
            match r_end - r {
                2 => unsafe {
                    eval_panel_gemm_avx2::<2>(
                        &self.storage,
                        [first_row + r, first_row + r + 1],
                        width,
                        input,
                        count,
                        out_ptr,
                        [
                            dst_offset + r * row_stride,
                            dst_offset + (r + 1) * row_stride,
                        ],
                        token_stride,
                    );
                },
                1 => unsafe {
                    eval_panel_gemm_avx2::<1>(
                        &self.storage,
                        [first_row + r],
                        width,
                        input,
                        count,
                        out_ptr,
                        [dst_offset + r * row_stride],
                        token_stride,
                    );
                },
                _ => {}
            }
            return;
        }
        for r in r_start..r_end {
            self.eval_single_row(
                first_row + r,
                input,
                count,
                sum_x32,
                sum_x16,
                out_ptr,
                dst_offset + r * row_stride,
                token_stride,
            );
        }
    }

    /// Weight rows are partitioned between workers in cache-line-aligned row tiles.
    /// Multi-token batches reuse decoded packed blocks across register-blocked tiles
    /// and write directly into row-major `[count, rows]` output without transpose.
    pub fn multiply(&self, input: &[f32], count: usize, output: &mut [f32], scratch: &mut [f32]) {
        let width = self.dims[0];
        let rows = self.dims[1];
        assert_eq!(input.len(), count * width);
        assert_eq!(output.len(), count * rows);
        if count > 1 {
            assert!(scratch.len() >= count * rows);
        }
        self.multiply_direct(input, count, output);
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    fn eval_row_range_q8k(
        &self,
        first_row: usize,
        r_start: usize,
        r_end: usize,
        x_q8: &[int8_x86::BlockQ8K],
        count: usize,
        out_ptr: SendMutPtr,
        dst_offset: usize,
        row_stride: usize,
        token_stride: usize,
    ) {
        let Storage::Packed { kind, bytes } = &self.storage else {
            unreachable!();
        };
        let kind = *kind;
        let width = self.dims[0];
        let use_vnni = avx_vnni_available();
        let panel_min = if self.dims.len() == 3 { 32 } else { 8 };
        if count >= panel_min && r_end - r_start >= 8 {
            let mut r = r_start;
            while r < r_end {
                let valid = (r_end - r).min(8);
                let dst_base = dst_offset + r * row_stride;
                unsafe {
                    if use_vnni {
                        int8_x86::vnni::eval_panel_int8_q8k(
                            kind,
                            bytes,
                            first_row,
                            r,
                            valid,
                            width,
                            x_q8,
                            count,
                            out_ptr,
                            dst_base,
                            row_stride,
                            token_stride,
                        );
                    } else {
                        int8_x86::avx2_q8::eval_panel_int8_q8k(
                            kind,
                            bytes,
                            first_row,
                            r,
                            valid,
                            width,
                            x_q8,
                            count,
                            out_ptr,
                            dst_base,
                            row_stride,
                            token_stride,
                        );
                    }
                }
                r += valid;
            }
            return;
        }
        let (_, size, _) = layout(kind).expect("validated tensor type");
        let row_bytes = (width / 256) * size;
        let blocks = width / 256;
        if count == 1 {
            let mut r = r_start;
            while r + 2 <= r_end {
                let o0 = (first_row + r) * row_bytes;
                let o1 = o0 + row_bytes;
                let (v0, v1) = unsafe {
                    if use_vnni {
                        int8_x86::vnni::dot_2rows_q8k(
                            kind,
                            &bytes[o0..o0 + row_bytes],
                            &bytes[o1..o1 + row_bytes],
                            x_q8,
                            width,
                        )
                    } else {
                        int8_x86::avx2_q8::dot_2rows_q8k(
                            kind,
                            &bytes[o0..o0 + row_bytes],
                            &bytes[o1..o1 + row_bytes],
                            x_q8,
                            width,
                        )
                    }
                };
                unsafe {
                    out_ptr.write(dst_offset + r * row_stride, v0);
                    out_ptr.write(dst_offset + (r + 1) * row_stride, v1);
                }
                r += 2;
            }
            if r < r_end {
                let o0 = (first_row + r) * row_bytes;
                let x_ptrs = [x_q8.as_ptr()];
                let v = unsafe {
                    if use_vnni {
                        int8_x86::vnni::dot_row_q8k::<1>(kind, &bytes[o0..o0 + row_bytes], x_ptrs, width)[0]
                    } else {
                        int8_x86::avx2_q8::dot_row_q8k::<1>(kind, &bytes[o0..o0 + row_bytes], x_ptrs, width)[0]
                    }
                };
                unsafe { out_ptr.write(dst_offset + r * row_stride, v) };
            }
            return;
        }
        macro_rules! run_q8k_rem {
            ($n:literal, $row_slice:expr, $r:expr, $t:expr) => {{
                let ptrs: [*const int8_x86::BlockQ8K; $n] =
                    std::array::from_fn(|k| unsafe { x_q8.as_ptr().add(($t + k) * blocks) });
                let vals = unsafe {
                    if use_vnni {
                        int8_x86::vnni::dot_row_q8k::<$n>(kind, $row_slice, ptrs, width)
                    } else {
                        int8_x86::avx2_q8::dot_row_q8k::<$n>(kind, $row_slice, ptrs, width)
                    }
                };
                for (k, v) in vals.into_iter().enumerate() {
                    unsafe {
                        out_ptr.write(dst_offset + $r * row_stride + ($t + k) * token_stride, v);
                    }
                }
            }};
        }
        for r in r_start..r_end {
            let o0 = (first_row + r) * row_bytes;
            let row_slice = &bytes[o0..o0 + row_bytes];
            let mut t = 0usize;
            while t + 8 <= count {
                run_q8k_rem!(8, row_slice, r, t);
                t += 8;
            }
            match count - t {
                7 => run_q8k_rem!(7, row_slice, r, t),
                6 => run_q8k_rem!(6, row_slice, r, t),
                5 => run_q8k_rem!(5, row_slice, r, t),
                4 => run_q8k_rem!(4, row_slice, r, t),
                3 => run_q8k_rem!(3, row_slice, r, t),
                2 => run_q8k_rem!(2, row_slice, r, t),
                1 => run_q8k_rem!(1, row_slice, r, t),
                _ => {}
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::too_many_arguments)]
    fn eval_row_range_q8_32(
        &self,
        first_row: usize,
        r_start: usize,
        r_end: usize,
        x_q8: &[int8_x86::BlockQ8_32],
        count: usize,
        out_ptr: SendMutPtr,
        dst_offset: usize,
        row_stride: usize,
        token_stride: usize,
    ) {
        let Storage::Packed { kind, bytes } = &self.storage else {
            unreachable!();
        };
        let kind = *kind;
        let width = self.dims[0];
        let use_vnni = avx_vnni_available();
        let panel_min = if self.dims.len() == 3 { 32 } else { 8 };
        if count >= panel_min && r_end - r_start >= 8 {
            let mut r = r_start;
            while r < r_end {
                let valid = (r_end - r).min(8);
                let dst_base = dst_offset + r * row_stride;
                unsafe {
                    if use_vnni {
                        int8_x86::vnni::eval_panel_int8_q8_32(
                            kind,
                            bytes,
                            first_row,
                            r,
                            valid,
                            width,
                            x_q8,
                            count,
                            out_ptr,
                            dst_base,
                            row_stride,
                            token_stride,
                        );
                    } else {
                        int8_x86::avx2_q8::eval_panel_int8_q8_32(
                            kind,
                            bytes,
                            first_row,
                            r,
                            valid,
                            width,
                            x_q8,
                            count,
                            out_ptr,
                            dst_base,
                            row_stride,
                            token_stride,
                        );
                    }
                }
                r += valid;
            }
            return;
        }
        let (_, size, _) = layout(kind).expect("validated tensor type");
        let row_bytes = (width / 32) * size;
        let blocks = width / 32;
        if count == 1 {
            let mut r = r_start;
            while r + 2 <= r_end {
                let o0 = (first_row + r) * row_bytes;
                let o1 = o0 + row_bytes;
                let (v0, v1) = unsafe {
                    if use_vnni {
                        int8_x86::vnni::dot_2rows_q8_32(
                            kind,
                            &bytes[o0..o0 + row_bytes],
                            &bytes[o1..o1 + row_bytes],
                            x_q8,
                            width,
                        )
                    } else {
                        int8_x86::avx2_q8::dot_2rows_q8_32(
                            kind,
                            &bytes[o0..o0 + row_bytes],
                            &bytes[o1..o1 + row_bytes],
                            x_q8,
                            width,
                        )
                    }
                };
                unsafe {
                    out_ptr.write(dst_offset + r * row_stride, v0);
                    out_ptr.write(dst_offset + (r + 1) * row_stride, v1);
                }
                r += 2;
            }
            if r < r_end {
                let o0 = (first_row + r) * row_bytes;
                let x_ptrs = [x_q8.as_ptr()];
                let v = unsafe {
                    if use_vnni {
                        int8_x86::vnni::dot_row_q8_32::<1>(kind, &bytes[o0..o0 + row_bytes], x_ptrs, width)[0]
                    } else {
                        int8_x86::avx2_q8::dot_row_q8_32::<1>(kind, &bytes[o0..o0 + row_bytes], x_ptrs, width)[0]
                    }
                };
                unsafe { out_ptr.write(dst_offset + r * row_stride, v) };
            }
            return;
        }
        macro_rules! run_q8_32_rem {
            ($n:literal, $row_slice:expr, $r:expr, $t:expr) => {{
                let ptrs: [*const int8_x86::BlockQ8_32; $n] =
                    std::array::from_fn(|k| unsafe { x_q8.as_ptr().add(($t + k) * blocks) });
                let vals = unsafe {
                    if use_vnni {
                        int8_x86::vnni::dot_row_q8_32::<$n>(kind, $row_slice, ptrs, width)
                    } else {
                        int8_x86::avx2_q8::dot_row_q8_32::<$n>(kind, $row_slice, ptrs, width)
                    }
                };
                for (k, v) in vals.into_iter().enumerate() {
                    unsafe {
                        out_ptr.write(dst_offset + $r * row_stride + ($t + k) * token_stride, v);
                    }
                }
            }};
        }
        for r in r_start..r_end {
            let o0 = (first_row + r) * row_bytes;
            let row_slice = &bytes[o0..o0 + row_bytes];
            let mut t = 0usize;
            while t + 8 <= count {
                run_q8_32_rem!(8, row_slice, r, t);
                t += 8;
            }
            match count - t {
                7 => run_q8_32_rem!(7, row_slice, r, t),
                6 => run_q8_32_rem!(6, row_slice, r, t),
                5 => run_q8_32_rem!(5, row_slice, r, t),
                4 => run_q8_32_rem!(4, row_slice, r, t),
                3 => run_q8_32_rem!(3, row_slice, r, t),
                2 => run_q8_32_rem!(2, row_slice, r, t),
                1 => run_q8_32_rem!(1, row_slice, r, t),
                _ => {}
            }
        }
    }

    #[inline(always)]
    pub(crate) fn uses_q8k(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            uses_int8_q8k(self)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    #[inline(always)]
    pub(crate) fn uses_q8_32(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            uses_int8_q8_32(self)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    pub(crate) fn multiply_direct(&self, input: &[f32], count: usize, output: &mut [f32]) {
        let width = self.dims[0];
        let rows = self.dims[1];
        debug_assert!(self.block_elements > 0);
        assert_eq!(input.len(), count * width);
        assert_eq!(output.len(), count * rows);
        if count == 0 || rows == 0 {
            return;
        }
        let small_serial = count.saturating_mul(rows).saturating_mul(width) <= 131_072;
        #[cfg(target_arch = "x86_64")]
        if uses_int8_q8k(self) {
            let q8 = int8_x86::build_q8k(input, count, width);
            let q8_s = q8.as_slice();
            let out_ptr = SendMutPtr(output.as_mut_ptr());
            if small_serial {
                self.eval_row_range_q8k(0, 0, rows, q8_s, count, out_ptr, 0, 1, rows);
                return;
            }
            let tile = row_tile_size_int8(rows, count);
            let num_tiles = rows.div_ceil(tile);
            par_for_tiles(num_tiles, |tile_idx| {
                let r_start = tile_idx * tile;
                let r_end = (r_start + tile).min(rows);
                self.eval_row_range_q8k(0, r_start, r_end, q8_s, count, out_ptr, 0, 1, rows);
            });
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if uses_int8_q8_32(self) {
            let q8 = int8_x86::build_q8_32(input, count, width);
            let q8_s = q8.as_slice();
            let out_ptr = SendMutPtr(output.as_mut_ptr());
            if small_serial {
                self.eval_row_range_q8_32(0, 0, rows, q8_s, count, out_ptr, 0, 1, rows);
                return;
            }
            let tile = row_tile_size_int8(rows, count);
            let num_tiles = rows.div_ceil(tile);
            par_for_tiles(num_tiles, |tile_idx| {
                let r_start = tile_idx * tile;
                let r_end = (r_start + tile).min(rows);
                self.eval_row_range_q8_32(0, r_start, r_end, q8_s, count, out_ptr, 0, 1, rows);
            });
            return;
        }
        let sx32 = if needs_sum_x32(self, count) {
            build_sum_x32(input, count, width)
        } else {
            SumScratch::None
        };
        let sx16 = if needs_sum_x16(self, count) {
            build_sum_x16(input, count, width)
        } else {
            SumScratch::None
        };
        let sx32_s = sx32.as_slice();
        let sx16_s = sx16.as_slice();
        let out_ptr = SendMutPtr(output.as_mut_ptr());
        if small_serial {
            self.eval_row_range(0, 0, rows, input, count, sx32_s, sx16_s, out_ptr, 0, 1, rows);
            return;
        }
        let tile = row_tile_size(rows, count);
        let num_tiles = rows.div_ceil(tile);
        par_for_tiles(num_tiles, |tile_idx| {
            let r_start = tile_idx * tile;
            let r_end = (r_start + tile).min(rows);
            self.eval_row_range(
                0, r_start, r_end, input, count, sx32_s, sx16_s, out_ptr, 0, 1, rows,
            );
        });
    }

    /// Fused 2-matrix projection (`gate + up`) sharing `input` and a single Rayon barrier.
    pub(crate) fn multiply_pair(
        a: &Self,
        b: &Self,
        input: &[f32],
        count: usize,
        out_a: &mut [f32],
        out_b: &mut [f32],
    ) {
        let width = a.dims[0];
        let rows_a = a.dims[1];
        let rows_b = b.dims[1];
        assert_eq!(b.dims[0], width);
        assert_eq!(input.len(), count * width);
        assert_eq!(out_a.len(), count * rows_a);
        assert_eq!(out_b.len(), count * rows_b);
        if count == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        let any_int8 =
            uses_int8_q8k(a) || uses_int8_q8k(b) || uses_int8_q8_32(a) || uses_int8_q8_32(b);
        #[cfg(target_arch = "x86_64")]
        let q8k = if uses_int8_q8k(a) || uses_int8_q8k(b) {
            int8_x86::build_q8k(input, count, width)
        } else {
            int8_x86::Q8KScratch::None
        };
        #[cfg(target_arch = "x86_64")]
        let q8_32 = if uses_int8_q8_32(a) || uses_int8_q8_32(b) {
            int8_x86::build_q8_32(input, count, width)
        } else {
            int8_x86::Q8_32Scratch::None
        };
        #[cfg(target_arch = "x86_64")]
        let (q8k_s, q8_32_s) = (q8k.as_slice(), q8_32.as_slice());
        let sx32 = if needs_sum_x32(a, count) || needs_sum_x32(b, count) {
            build_sum_x32(input, count, width)
        } else {
            SumScratch::None
        };
        let sx16 = if needs_sum_x16(a, count) || needs_sum_x16(b, count) {
            build_sum_x16(input, count, width)
        } else {
            SumScratch::None
        };
        let sx32_s = sx32.as_slice();
        let sx16_s = sx16.as_slice();
        #[cfg(target_arch = "x86_64")]
        let tile = if any_int8 {
            row_tile_size_int8(rows_a.min(rows_b), count)
        } else {
            row_tile_size(rows_a.min(rows_b), count)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let tile = row_tile_size(rows_a.min(rows_b), count);
        let tiles_a = rows_a.div_ceil(tile);
        let tiles_b = rows_b.div_ceil(tile);
        let ptr_a = SendMutPtr(out_a.as_mut_ptr());
        let ptr_b = SendMutPtr(out_b.as_mut_ptr());
        par_for_tiles(tiles_a + tiles_b, |idx| {
            if idx < tiles_a {
                let r_start = idx * tile;
                let r_end = (r_start + tile).min(rows_a);
                #[cfg(target_arch = "x86_64")]
                if uses_int8_q8k(a) {
                    a.eval_row_range_q8k(0, r_start, r_end, q8k_s, count, ptr_a, 0, 1, rows_a);
                    return;
                } else if uses_int8_q8_32(a) {
                    a.eval_row_range_q8_32(0, r_start, r_end, q8_32_s, count, ptr_a, 0, 1, rows_a);
                    return;
                }
                a.eval_row_range(
                    0, r_start, r_end, input, count, sx32_s, sx16_s, ptr_a, 0, 1, rows_a,
                );
            } else {
                let idx_b = idx - tiles_a;
                let r_start = idx_b * tile;
                let r_end = (r_start + tile).min(rows_b);
                #[cfg(target_arch = "x86_64")]
                if uses_int8_q8k(b) {
                    b.eval_row_range_q8k(0, r_start, r_end, q8k_s, count, ptr_b, 0, 1, rows_b);
                    return;
                } else if uses_int8_q8_32(b) {
                    b.eval_row_range_q8_32(0, r_start, r_end, q8_32_s, count, ptr_b, 0, 1, rows_b);
                    return;
                }
                b.eval_row_range(
                    0, r_start, r_end, input, count, sx32_s, sx16_s, ptr_b, 0, 1, rows_b,
                );
            }
        });
    }

    /// Fused 3-matrix projection (`Q + K + V`) sharing `input` and a single Rayon barrier.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn multiply_qkv(
        q: &Self,
        k: &Self,
        v: &Self,
        input: &[f32],
        count: usize,
        out_q: &mut [f32],
        out_k: &mut [f32],
        out_v: &mut [f32],
    ) {
        let width = q.dims[0];
        let rows_q = q.dims[1];
        let rows_k = k.dims[1];
        let rows_v = v.dims[1];
        assert_eq!(k.dims[0], width);
        assert_eq!(v.dims[0], width);
        assert_eq!(input.len(), count * width);
        assert_eq!(out_q.len(), count * rows_q);
        assert_eq!(out_k.len(), count * rows_k);
        assert_eq!(out_v.len(), count * rows_v);
        if count == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        let any_int8 = uses_int8_q8k(q)
            || uses_int8_q8k(k)
            || uses_int8_q8k(v)
            || uses_int8_q8_32(q)
            || uses_int8_q8_32(k)
            || uses_int8_q8_32(v);
        #[cfg(target_arch = "x86_64")]
        let q8k = if uses_int8_q8k(q) || uses_int8_q8k(k) || uses_int8_q8k(v) {
            int8_x86::build_q8k(input, count, width)
        } else {
            int8_x86::Q8KScratch::None
        };
        #[cfg(target_arch = "x86_64")]
        let q8_32 = if uses_int8_q8_32(q) || uses_int8_q8_32(k) || uses_int8_q8_32(v) {
            int8_x86::build_q8_32(input, count, width)
        } else {
            int8_x86::Q8_32Scratch::None
        };
        #[cfg(target_arch = "x86_64")]
        let (q8k_s, q8_32_s) = (q8k.as_slice(), q8_32.as_slice());
        let sx32 = if needs_sum_x32(q, count) || needs_sum_x32(k, count) || needs_sum_x32(v, count)
        {
            build_sum_x32(input, count, width)
        } else {
            SumScratch::None
        };
        let sx16 = if needs_sum_x16(q, count) || needs_sum_x16(k, count) || needs_sum_x16(v, count)
        {
            build_sum_x16(input, count, width)
        } else {
            SumScratch::None
        };
        let sx32_s = sx32.as_slice();
        let sx16_s = sx16.as_slice();
        let min_rows = rows_q.min(rows_k).min(rows_v);
        #[cfg(target_arch = "x86_64")]
        let tile = if any_int8 {
            row_tile_size_int8(min_rows, count)
        } else {
            row_tile_size(min_rows, count)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let tile = row_tile_size(min_rows, count);
        let tiles_q = rows_q.div_ceil(tile);
        let tiles_k = rows_k.div_ceil(tile);
        let tiles_v = rows_v.div_ceil(tile);
        let ptr_q = SendMutPtr(out_q.as_mut_ptr());
        let ptr_k = SendMutPtr(out_k.as_mut_ptr());
        let ptr_v = SendMutPtr(out_v.as_mut_ptr());
        par_for_tiles(tiles_q + tiles_k + tiles_v, |idx| {
            if idx < tiles_q {
                let r_start = idx * tile;
                let r_end = (r_start + tile).min(rows_q);
                #[cfg(target_arch = "x86_64")]
                if uses_int8_q8k(q) {
                    q.eval_row_range_q8k(0, r_start, r_end, q8k_s, count, ptr_q, 0, 1, rows_q);
                    return;
                } else if uses_int8_q8_32(q) {
                    q.eval_row_range_q8_32(
                        0, r_start, r_end, q8_32_s, count, ptr_q, 0, 1, rows_q,
                    );
                    return;
                }
                q.eval_row_range(
                    0, r_start, r_end, input, count, sx32_s, sx16_s, ptr_q, 0, 1, rows_q,
                );
            } else if idx < tiles_q + tiles_k {
                let idx_k = idx - tiles_q;
                let r_start = idx_k * tile;
                let r_end = (r_start + tile).min(rows_k);
                #[cfg(target_arch = "x86_64")]
                if uses_int8_q8k(k) {
                    k.eval_row_range_q8k(0, r_start, r_end, q8k_s, count, ptr_k, 0, 1, rows_k);
                    return;
                } else if uses_int8_q8_32(k) {
                    k.eval_row_range_q8_32(
                        0, r_start, r_end, q8_32_s, count, ptr_k, 0, 1, rows_k,
                    );
                    return;
                }
                k.eval_row_range(
                    0, r_start, r_end, input, count, sx32_s, sx16_s, ptr_k, 0, 1, rows_k,
                );
            } else {
                let idx_v = idx - tiles_q - tiles_k;
                let r_start = idx_v * tile;
                let r_end = (r_start + tile).min(rows_v);
                #[cfg(target_arch = "x86_64")]
                if uses_int8_q8k(v) {
                    v.eval_row_range_q8k(0, r_start, r_end, q8k_s, count, ptr_v, 0, 1, rows_v);
                    return;
                } else if uses_int8_q8_32(v) {
                    v.eval_row_range_q8_32(
                        0, r_start, r_end, q8_32_s, count, ptr_v, 0, 1, rows_v,
                    );
                    return;
                }
                v.eval_row_range(
                    0, r_start, r_end, input, count, sx32_s, sx16_s, ptr_v, 0, 1, rows_v,
                );
            }
        });
    }

    /// Evaluates `gate` and `up` across all `selected` MoE experts for one token in a single Rayon barrier.
    pub(crate) fn multiply_experts_gate_up(
        gate: &Self,
        up: &Self,
        selected: &[(usize, f32)],
        input: &[f32],
        out_gate: &mut [f32],
        out_up: &mut [f32],
    ) {
        let k = selected.len();
        if k == 0 {
            return;
        }
        let width = gate.dims[0];
        let hidden = gate.dims[1];
        assert_eq!(gate.dims.len(), 3);
        assert_eq!(up.dims.len(), 3);
        assert_eq!(up.dims[0], width);
        assert_eq!(up.dims[1], hidden);
        assert_eq!(input.len(), width);
        assert!(out_gate.len() >= k * hidden);
        assert!(out_up.len() >= k * hidden);
        #[cfg(target_arch = "x86_64")]
        let q8k = if uses_int8_q8k(gate) || uses_int8_q8k(up) {
            int8_x86::build_q8k(input, 1, width)
        } else {
            int8_x86::Q8KScratch::None
        };
        #[cfg(target_arch = "x86_64")]
        let q8_32 = if uses_int8_q8_32(gate) || uses_int8_q8_32(up) {
            int8_x86::build_q8_32(input, 1, width)
        } else {
            int8_x86::Q8_32Scratch::None
        };
        #[cfg(target_arch = "x86_64")]
        let (q8k_s, q8_32_s) = (q8k.as_slice(), q8_32.as_slice());
        let sx32 = if needs_sum_x32(gate, 1) || needs_sum_x32(up, 1) {
            build_sum_x32(input, 1, width)
        } else {
            SumScratch::None
        };
        let sx16 = if needs_sum_x16(gate, 1) || needs_sum_x16(up, 1) {
            build_sum_x16(input, 1, width)
        } else {
            SumScratch::None
        };
        let sx32_s = sx32.as_slice();
        let sx16_s = sx16.as_slice();
        let tile = row_tile_size(hidden, 1);
        let tiles_per_mat = hidden.div_ceil(tile);
        let ptr_g = SendMutPtr(out_gate.as_mut_ptr());
        let ptr_u = SendMutPtr(out_up.as_mut_ptr());
        par_for_tiles(2 * k * tiles_per_mat, |idx| {
            let slot_mat = idx / tiles_per_mat;
            let tile_idx = idx % tiles_per_mat;
            let r_start = tile_idx * tile;
            let r_end = (r_start + tile).min(hidden);
            let slot = slot_mat / 2;
            let is_up = slot_mat % 2 == 1;
            let expert = selected[slot].0;
            assert!(expert < gate.dims[2] && expert < up.dims[2]);
            let first_row = expert * hidden;
            let dst_base = slot * hidden;
            if is_up {
                #[cfg(target_arch = "x86_64")]
                if uses_int8_q8k(up) {
                    up.eval_row_range_q8k(
                        first_row, r_start, r_end, q8k_s, 1, ptr_u, dst_base, 1, hidden,
                    );
                    return;
                } else if uses_int8_q8_32(up) {
                    up.eval_row_range_q8_32(
                        first_row, r_start, r_end, q8_32_s, 1, ptr_u, dst_base, 1, hidden,
                    );
                    return;
                }
                up.eval_row_range(
                    first_row, r_start, r_end, input, 1, sx32_s, sx16_s, ptr_u, dst_base, 1, hidden,
                );
            } else {
                #[cfg(target_arch = "x86_64")]
                if uses_int8_q8k(gate) {
                    gate.eval_row_range_q8k(
                        first_row, r_start, r_end, q8k_s, 1, ptr_g, dst_base, 1, hidden,
                    );
                    return;
                } else if uses_int8_q8_32(gate) {
                    gate.eval_row_range_q8_32(
                        first_row, r_start, r_end, q8_32_s, 1, ptr_g, dst_base, 1, hidden,
                    );
                    return;
                }
                gate.eval_row_range(
                    first_row, r_start, r_end, input, 1, sx32_s, sx16_s, ptr_g, dst_base, 1, hidden,
                );
            }
        });
    }

    /// Evaluates `down` across all `selected` MoE experts for one token in a single Rayon barrier.
    pub(crate) fn multiply_experts_down(
        down: &Self,
        selected: &[(usize, f32)],
        expert_inputs: &[f32],
        out_experts: &mut [f32],
    ) {
        let k = selected.len();
        if k == 0 {
            return;
        }
        let hidden = down.dims[0];
        let width = down.dims[1];
        assert_eq!(down.dims.len(), 3);
        assert!(expert_inputs.len() >= k * hidden);
        assert!(out_experts.len() >= k * width);
        #[cfg(target_arch = "x86_64")]
        if uses_int8_q8k(down) {
            let q8 = int8_x86::build_q8k(&expert_inputs[..k * hidden], k, hidden);
            let q8_s = q8.as_slice();
            let blocks = hidden / 256;
            let tile = row_tile_size(width, 1);
            let tiles_per_exp = width.div_ceil(tile);
            let ptr_out = SendMutPtr(out_experts.as_mut_ptr());
            par_for_tiles(k * tiles_per_exp, |idx| {
                let slot = idx / tiles_per_exp;
                let tile_idx = idx % tiles_per_exp;
                let r_start = tile_idx * tile;
                let r_end = (r_start + tile).min(width);
                let expert = selected[slot].0;
                assert!(expert < down.dims[2]);
                let first_row = expert * width;
                let q8_slot = &q8_s[slot * blocks..(slot + 1) * blocks];
                let dst_base = slot * width;
                down.eval_row_range_q8k(
                    first_row, r_start, r_end, q8_slot, 1, ptr_out, dst_base, 1, width,
                );
            });
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if uses_int8_q8_32(down) {
            let q8 = int8_x86::build_q8_32(&expert_inputs[..k * hidden], k, hidden);
            let q8_s = q8.as_slice();
            let blocks = hidden / 32;
            let tile = row_tile_size(width, 1);
            let tiles_per_exp = width.div_ceil(tile);
            let ptr_out = SendMutPtr(out_experts.as_mut_ptr());
            par_for_tiles(k * tiles_per_exp, |idx| {
                let slot = idx / tiles_per_exp;
                let tile_idx = idx % tiles_per_exp;
                let r_start = tile_idx * tile;
                let r_end = (r_start + tile).min(width);
                let expert = selected[slot].0;
                assert!(expert < down.dims[2]);
                let first_row = expert * width;
                let q8_slot = &q8_s[slot * blocks..(slot + 1) * blocks];
                let dst_base = slot * width;
                down.eval_row_range_q8_32(
                    first_row, r_start, r_end, q8_slot, 1, ptr_out, dst_base, 1, width,
                );
            });
            return;
        }
        let sx32 = if needs_sum_x32(down, 1) {
            build_sum_x32(&expert_inputs[..k * hidden], k, hidden)
        } else {
            SumScratch::None
        };
        let sx16 = if needs_sum_x16(down, 1) {
            build_sum_x16(&expert_inputs[..k * hidden], k, hidden)
        } else {
            SumScratch::None
        };
        let sx32_s = sx32.as_slice();
        let sx16_s = sx16.as_slice();
        let sx32_g = hidden / 32;
        let sx16_g = hidden / 16;
        let tile = row_tile_size(width, 1);
        let tiles_per_exp = width.div_ceil(tile);
        let ptr_out = SendMutPtr(out_experts.as_mut_ptr());
        par_for_tiles(k * tiles_per_exp, |idx| {
            let slot = idx / tiles_per_exp;
            let tile_idx = idx % tiles_per_exp;
            let r_start = tile_idx * tile;
            let r_end = (r_start + tile).min(width);
            let expert = selected[slot].0;
            assert!(expert < down.dims[2]);
            let first_row = expert * width;
            let x_slot = &expert_inputs[slot * hidden..(slot + 1) * hidden];
            let s32_slot = if sx32_s.is_empty() {
                &[][..]
            } else {
                &sx32_s[slot * sx32_g..(slot + 1) * sx32_g]
            };
            let s16_slot = if sx16_s.is_empty() {
                &[][..]
            } else {
                &sx16_s[slot * sx16_g..(slot + 1) * sx16_g]
            };
            let dst_base = slot * width;
            down.eval_row_range(
                first_row, r_start, r_end, x_slot, 1, s32_slot, s16_slot, ptr_out, dst_base, 1,
                width,
            );
        });
    }

    /// Evaluates grouped multi-token MoE (`gate + up + SwiGLU/GeGLU -> down`) across all active
    /// experts in two dynamic work-stealing stages so each active expert's weights are read ONCE.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn multiply_experts_grouped(
        gate: &Self,
        up: &Self,
        down: &Self,
        input: &[f32],
        count: usize,
        active_experts: &[usize],
        expert_offsets: &[usize],
        assign_tokens: &[u32],
        is_gemma: bool,
        moe_inter: &mut [f32],
        moe_down: &mut [f32],
        q_scratch: &mut MoeQuantScratch,
    ) {
        let total_assign = *expert_offsets.last().unwrap_or(&0);
        if count == 0 || total_assign == 0 || active_experts.is_empty() {
            return;
        }
        let width = gate.dims[0];
        let hidden = gate.dims[1];
        assert_eq!(gate.dims.len(), 3);
        assert_eq!(up.dims.len(), 3);
        assert_eq!(down.dims.len(), 3);
        assert_eq!(up.dims[0], width);
        assert_eq!(up.dims[1], hidden);
        assert_eq!(down.dims[0], hidden);
        assert_eq!(down.dims[1], width);
        assert_eq!(input.len(), count * width);
        assert!(moe_inter.len() >= total_assign * hidden);
        assert!(moe_down.len() >= total_assign * width);

        // --- Stage 1: Fused Grouped `Gate + Up + SwiGLU/GeGLU` ---
        #[cfg(target_arch = "x86_64")]
        let gate_q8k = uses_int8_q8k(gate);
        #[cfg(target_arch = "x86_64")]
        let up_q8k = uses_int8_q8k(up);
        #[cfg(target_arch = "x86_64")]
        let gate_q8_32 = uses_int8_q8_32(gate);
        #[cfg(target_arch = "x86_64")]
        let up_q8_32 = uses_int8_q8_32(up);

        #[cfg(target_arch = "x86_64")]
        let blocks_in_k = if gate_q8k || up_q8k { width / 256 } else { 0 };
        #[cfg(target_arch = "x86_64")]
        if blocks_in_k > 0 {
            int8_x86::quantize_q8k_into(
                input,
                count,
                width,
                &mut q_scratch.q8k_tok[..count * blocks_in_k],
            );
            let src = &q_scratch.q8k_tok[..count * blocks_in_k];
            let dst = &mut q_scratch.q8k_assign[..total_assign * blocks_in_k];
            if total_assign >= 128 && rayon::current_num_threads() > 1 {
                dst.par_chunks_exact_mut(blocks_in_k)
                    .zip(assign_tokens[..total_assign].par_iter())
                    .for_each(|(out_b, &tok)| {
                        let t = tok as usize;
                        out_b.copy_from_slice(&src[t * blocks_in_k..(t + 1) * blocks_in_k]);
                    });
            } else {
                for (a, &tok) in assign_tokens[..total_assign].iter().enumerate() {
                    let t = tok as usize;
                    dst[a * blocks_in_k..(a + 1) * blocks_in_k]
                        .copy_from_slice(&src[t * blocks_in_k..(t + 1) * blocks_in_k]);
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        let blocks_in_32 = if gate_q8_32 || up_q8_32 {
            width / 32
        } else {
            0
        };
        #[cfg(target_arch = "x86_64")]
        if blocks_in_32 > 0 {
            int8_x86::quantize_q8_32_into(
                input,
                count,
                width,
                &mut q_scratch.q8_32_tok[..count * blocks_in_32],
            );
            let src = &q_scratch.q8_32_tok[..count * blocks_in_32];
            let dst = &mut q_scratch.q8_32_assign[..total_assign * blocks_in_32];
            if total_assign >= 128 && rayon::current_num_threads() > 1 {
                dst.par_chunks_exact_mut(blocks_in_32)
                    .zip(assign_tokens[..total_assign].par_iter())
                    .for_each(|(out_b, &tok)| {
                        let t = tok as usize;
                        out_b.copy_from_slice(&src[t * blocks_in_32..(t + 1) * blocks_in_32]);
                    });
            } else {
                for (a, &tok) in assign_tokens[..total_assign].iter().enumerate() {
                    let t = tok as usize;
                    dst[a * blocks_in_32..(a + 1) * blocks_in_32]
                        .copy_from_slice(&src[t * blocks_in_32..(t + 1) * blocks_in_32]);
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        let need_f32_in = !(gate_q8k || gate_q8_32) || !(up_q8k || up_q8_32);
        #[cfg(not(target_arch = "x86_64"))]
        let need_f32_in = true;

        // `moe_down` (`[total_assign, width]`) is idle during Stage 1, so use it as zero-alloc
        // gathered FP32 input whenever non-INT8 fallback paths are active.
        if need_f32_in {
            for (a, &tok) in assign_tokens[..total_assign].iter().enumerate() {
                let t = tok as usize;
                moe_down[a * width..(a + 1) * width]
                    .copy_from_slice(&input[t * width..(t + 1) * width]);
            }
        }
        let x_gathered_in: &[f32] = if need_f32_in {
            &moe_down[..total_assign * width]
        } else {
            &[]
        };
        let sx32_in = if need_f32_in && (needs_sum_x32(gate, 1) || needs_sum_x32(up, 1)) {
            build_sum_x32(x_gathered_in, total_assign, width)
        } else {
            SumScratch::None
        };
        let sx16_in = if need_f32_in && (needs_sum_x16(gate, 1) || needs_sum_x16(up, 1)) {
            build_sum_x16(x_gathered_in, total_assign, width)
        } else {
            SumScratch::None
        };
        let sx32_in_s = sx32_in.as_slice();
        let sx16_in_s = sx16_in.as_slice();
        let sx32_in_g = width / 32;
        let sx16_in_g = width / 16;

        const GU_TILE_ROWS: usize = 32;
        const GU_TC_CHUNK: usize = 64;
        let gu_tile = if hidden >= GU_TILE_ROWS {
            GU_TILE_ROWS
        } else {
            hidden.max(1)
        };
        let gu_tiles_per_exp = hidden.div_ceil(gu_tile);
        let inter_ptr = SendMutPtr(moe_inter.as_mut_ptr());
        #[cfg(target_arch = "x86_64")]
        let q8k_in_s = if blocks_in_k > 0 {
            &q_scratch.q8k_assign[..total_assign * blocks_in_k]
        } else {
            &[]
        };
        #[cfg(target_arch = "x86_64")]
        let q8_32_in_s = if blocks_in_32 > 0 {
            &q_scratch.q8_32_assign[..total_assign * blocks_in_32]
        } else {
            &[]
        };

        par_for_tiles(active_experts.len() * gu_tiles_per_exp, |global_idx| {
            let ae_idx = global_idx / gu_tiles_per_exp;
            let tile_idx = global_idx % gu_tiles_per_exp;
            let expert = active_experts[ae_idx];
            assert!(expert < gate.dims[2] && expert < up.dims[2]);
            let r_start = tile_idx * gu_tile;
            let r_end = (r_start + gu_tile).min(hidden);
            let r_len = r_end - r_start;
            let a_off = expert_offsets[expert];
            let m_e = expert_offsets[expert + 1] - a_off;
            let first_row = expert * hidden + r_start;

            let mut g_buf = std::mem::MaybeUninit::<[f32; GU_TC_CHUNK * GU_TILE_ROWS]>::uninit();
            let mut u_buf = std::mem::MaybeUninit::<[f32; GU_TC_CHUNK * GU_TILE_ROWS]>::uninit();
            let ptr_g = SendMutPtr(g_buf.as_mut_ptr().cast::<f32>());
            let ptr_u = SendMutPtr(u_buf.as_mut_ptr().cast::<f32>());

            let mut t_off = 0usize;
            while t_off < m_e {
                let tc = (m_e - t_off).min(GU_TC_CHUNK);
                let a_cur = a_off + t_off;

                #[cfg(target_arch = "x86_64")]
                let mut gate_done = false;
                #[cfg(target_arch = "x86_64")]
                if gate_q8k {
                    gate.eval_row_range_q8k(
                        first_row,
                        0,
                        r_len,
                        &q8k_in_s[a_cur * blocks_in_k..(a_cur + tc) * blocks_in_k],
                        tc,
                        ptr_g,
                        0,
                        1,
                        r_len,
                    );
                    gate_done = true;
                } else if gate_q8_32 {
                    gate.eval_row_range_q8_32(
                        first_row,
                        0,
                        r_len,
                        &q8_32_in_s[a_cur * blocks_in_32..(a_cur + tc) * blocks_in_32],
                        tc,
                        ptr_g,
                        0,
                        1,
                        r_len,
                    );
                    gate_done = true;
                }
                #[cfg(not(target_arch = "x86_64"))]
                let gate_done = false;
                if !gate_done {
                    let x_sub = &x_gathered_in[a_cur * width..(a_cur + tc) * width];
                    let s32_sub = if sx32_in_s.is_empty() {
                        &[][..]
                    } else {
                        &sx32_in_s[a_cur * sx32_in_g..(a_cur + tc) * sx32_in_g]
                    };
                    let s16_sub = if sx16_in_s.is_empty() {
                        &[][..]
                    } else {
                        &sx16_in_s[a_cur * sx16_in_g..(a_cur + tc) * sx16_in_g]
                    };
                    gate.eval_row_range(
                        first_row, 0, r_len, x_sub, tc, s32_sub, s16_sub, ptr_g, 0, 1, r_len,
                    );
                }

                #[cfg(target_arch = "x86_64")]
                let mut up_done = false;
                #[cfg(target_arch = "x86_64")]
                if up_q8k {
                    up.eval_row_range_q8k(
                        first_row,
                        0,
                        r_len,
                        &q8k_in_s[a_cur * blocks_in_k..(a_cur + tc) * blocks_in_k],
                        tc,
                        ptr_u,
                        0,
                        1,
                        r_len,
                    );
                    up_done = true;
                } else if up_q8_32 {
                    up.eval_row_range_q8_32(
                        first_row,
                        0,
                        r_len,
                        &q8_32_in_s[a_cur * blocks_in_32..(a_cur + tc) * blocks_in_32],
                        tc,
                        ptr_u,
                        0,
                        1,
                        r_len,
                    );
                    up_done = true;
                }
                #[cfg(not(target_arch = "x86_64"))]
                let up_done = false;
                if !up_done {
                    let x_sub = &x_gathered_in[a_cur * width..(a_cur + tc) * width];
                    let s32_sub = if sx32_in_s.is_empty() {
                        &[][..]
                    } else {
                        &sx32_in_s[a_cur * sx32_in_g..(a_cur + tc) * sx32_in_g]
                    };
                    let s16_sub = if sx16_in_s.is_empty() {
                        &[][..]
                    } else {
                        &sx16_in_s[a_cur * sx16_in_g..(a_cur + tc) * sx16_in_g]
                    };
                    up.eval_row_range(
                        first_row, 0, r_len, x_sub, tc, s32_sub, s16_sub, ptr_u, 0, 1, r_len,
                    );
                }

                // SAFETY: `gate` and `up` evaluated `0..tc * r_len` completely above.
                let g_init =
                    unsafe { std::slice::from_raw_parts(ptr_g.0.cast_const(), tc * r_len) };
                let u_init =
                    unsafe { std::slice::from_raw_parts(ptr_u.0.cast_const(), tc * r_len) };
                for dt in 0..tc {
                    let gs = &g_init[dt * r_len..(dt + 1) * r_len];
                    let us = &u_init[dt * r_len..(dt + 1) * r_len];
                    let dst_base = (a_cur + dt) * hidden + r_start;
                    // SAFETY: `(a_cur + dt, r_start..r_end)` is strictly disjoint across all tiles.
                    let dst = unsafe { inter_ptr.slice_mut(dst_base, r_len) };
                    if is_gemma {
                        for ((d, &g), &u) in dst.iter_mut().zip(gs).zip(us) {
                            let gelu =
                                0.5 * g * (1.0 + (0.797_884_6 * g * (1.0 + 0.044715 * g * g)).tanh());
                            *d = gelu * u;
                        }
                    } else {
                        for ((d, &g), &u) in dst.iter_mut().zip(gs).zip(us) {
                            *d = g / (1.0 + (-g).exp()) * u;
                        }
                    }
                }

                t_off += tc;
            }
        });

        // --- Stage 2: Grouped `Down` Projection ---
        let down_tile = if width >= 32 { 32 } else { width.max(1) };
        let down_tiles_per_exp = width.div_ceil(down_tile);
        let down_ptr = SendMutPtr(moe_down.as_mut_ptr());

        #[cfg(target_arch = "x86_64")]
        if uses_int8_q8k(down) {
            let blocks = hidden / 256;
            int8_x86::quantize_q8k_into(
                &moe_inter[..total_assign * hidden],
                total_assign,
                hidden,
                &mut q_scratch.q8k_assign[..total_assign * blocks],
            );
            let q8_s = &q_scratch.q8k_assign[..total_assign * blocks];
            par_for_tiles(active_experts.len() * down_tiles_per_exp, |global_idx| {
                let ae_idx = global_idx / down_tiles_per_exp;
                let tile_idx = global_idx % down_tiles_per_exp;
                let expert = active_experts[ae_idx];
                assert!(expert < down.dims[2]);
                let r_start = tile_idx * down_tile;
                let r_end = (r_start + down_tile).min(width);
                let r_len = r_end - r_start;
                let a_off = expert_offsets[expert];
                let m_e = expert_offsets[expert + 1] - a_off;
                let first_row = expert * width + r_start;
                let dst_offset = a_off * width + r_start;
                down.eval_row_range_q8k(
                    first_row,
                    0,
                    r_len,
                    &q8_s[a_off * blocks..(a_off + m_e) * blocks],
                    m_e,
                    down_ptr,
                    dst_offset,
                    1,
                    width,
                );
            });
            return;
        }

        #[cfg(target_arch = "x86_64")]
        if uses_int8_q8_32(down) {
            let blocks = hidden / 32;
            int8_x86::quantize_q8_32_into(
                &moe_inter[..total_assign * hidden],
                total_assign,
                hidden,
                &mut q_scratch.q8_32_assign[..total_assign * blocks],
            );
            let q8_s = &q_scratch.q8_32_assign[..total_assign * blocks];
            par_for_tiles(active_experts.len() * down_tiles_per_exp, |global_idx| {
                let ae_idx = global_idx / down_tiles_per_exp;
                let tile_idx = global_idx % down_tiles_per_exp;
                let expert = active_experts[ae_idx];
                assert!(expert < down.dims[2]);
                let r_start = tile_idx * down_tile;
                let r_end = (r_start + down_tile).min(width);
                let r_len = r_end - r_start;
                let a_off = expert_offsets[expert];
                let m_e = expert_offsets[expert + 1] - a_off;
                let first_row = expert * width + r_start;
                let dst_offset = a_off * width + r_start;
                down.eval_row_range_q8_32(
                    first_row,
                    0,
                    r_len,
                    &q8_s[a_off * blocks..(a_off + m_e) * blocks],
                    m_e,
                    down_ptr,
                    dst_offset,
                    1,
                    width,
                );
            });
            return;
        }

        let sx32_d = if needs_sum_x32(down, 1) {
            build_sum_x32(&moe_inter[..total_assign * hidden], total_assign, hidden)
        } else {
            SumScratch::None
        };
        let sx16_d = if needs_sum_x16(down, 1) {
            build_sum_x16(&moe_inter[..total_assign * hidden], total_assign, hidden)
        } else {
            SumScratch::None
        };
        let sx32_d_s = sx32_d.as_slice();
        let sx16_d_s = sx16_d.as_slice();
        let sx32_d_g = hidden / 32;
        let sx16_d_g = hidden / 16;

        par_for_tiles(active_experts.len() * down_tiles_per_exp, |global_idx| {
            let ae_idx = global_idx / down_tiles_per_exp;
            let tile_idx = global_idx % down_tiles_per_exp;
            let expert = active_experts[ae_idx];
            assert!(expert < down.dims[2]);
            let r_start = tile_idx * down_tile;
            let r_end = (r_start + down_tile).min(width);
            let r_len = r_end - r_start;
            let a_off = expert_offsets[expert];
            let m_e = expert_offsets[expert + 1] - a_off;
            let first_row = expert * width + r_start;
            let dst_offset = a_off * width + r_start;
            let x_sub = &moe_inter[a_off * hidden..(a_off + m_e) * hidden];
            let s32_sub = if sx32_d_s.is_empty() {
                &[][..]
            } else {
                &sx32_d_s[a_off * sx32_d_g..(a_off + m_e) * sx32_d_g]
            };
            let s16_sub = if sx16_d_s.is_empty() {
                &[][..]
            } else {
                &sx16_d_s[a_off * sx16_d_g..(a_off + m_e) * sx16_d_g]
            };
            down.eval_row_range(
                first_row, 0, r_len, x_sub, m_e, s32_sub, s16_sub, down_ptr, dst_offset, 1, width,
            );
        });
    }

    pub fn multiply_columns(&self, input: &[f32], count: usize, columns: &mut [f32]) {
        self.multiply_columns_at(input, count, columns, 0);
    }

    pub fn multiply_expert(&self, expert: usize, input: &[f32], output: &mut [f32]) {
        assert_eq!(self.dims.len(), 3);
        assert!(expert < self.dims[2]);
        self.multiply_columns_at(input, 1, output, expert * self.dims[1]);
    }

    fn multiply_columns_at(
        &self,
        input: &[f32],
        count: usize,
        columns: &mut [f32],
        first_row: usize,
    ) {
        let width = self.dims[0];
        let rows = self.dims[1];
        debug_assert!(self.block_elements > 0);
        assert_eq!(input.len(), count * width);
        assert_eq!(columns.len(), count * rows);
        if count == 0 || rows == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if uses_int8_q8k(self) {
            let q8 = int8_x86::build_q8k(input, count, width);
            let q8_s = q8.as_slice();
            let tile = row_tile_size_int8(rows, count);
            let num_tiles = rows.div_ceil(tile);
            let out_ptr = SendMutPtr(columns.as_mut_ptr());
            par_for_tiles(num_tiles, |tile_idx| {
                let r_start = tile_idx * tile;
                let r_end = (r_start + tile).min(rows);
                self.eval_row_range_q8k(first_row, r_start, r_end, q8_s, count, out_ptr, 0, count, 1);
            });
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if uses_int8_q8_32(self) {
            let q8 = int8_x86::build_q8_32(input, count, width);
            let q8_s = q8.as_slice();
            let tile = row_tile_size_int8(rows, count);
            let num_tiles = rows.div_ceil(tile);
            let out_ptr = SendMutPtr(columns.as_mut_ptr());
            par_for_tiles(num_tiles, |tile_idx| {
                let r_start = tile_idx * tile;
                let r_end = (r_start + tile).min(rows);
                self.eval_row_range_q8_32(
                    first_row, r_start, r_end, q8_s, count, out_ptr, 0, count, 1,
                );
            });
            return;
        }
        let sx32 = if needs_sum_x32(self, count) {
            build_sum_x32(input, count, width)
        } else {
            SumScratch::None
        };
        let sx16 = if needs_sum_x16(self, count) {
            build_sum_x16(input, count, width)
        } else {
            SumScratch::None
        };
        let sx32_s = sx32.as_slice();
        let sx16_s = sx16.as_slice();
        let tile = row_tile_size(rows, count);
        let num_tiles = rows.div_ceil(tile);
        let out_ptr = SendMutPtr(columns.as_mut_ptr());
        par_for_tiles(num_tiles, |tile_idx| {
            let r_start = tile_idx * tile;
            let r_end = (r_start + tile).min(rows);
            self.eval_row_range(
                first_row, r_start, r_end, input, count, sx32_s, sx16_s, out_ptr, 0, count, 1,
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    #[cfg(unix)]
    #[test]
    fn rows_of_a_deferred_tensor_match_one_row_at_a_time() {
        let (n_rows, width, header) = (300usize, 64usize, 77usize);
        let row_bytes = width / 32 * 34;
        let mut raw = vec![0u8; header + n_rows * row_bytes];
        for (b, block) in raw[header..].chunks_mut(34).enumerate() {
            block[..2].copy_from_slice(&(if b == 9 { 0x7e00u16 } else { 0x3800 }).to_le_bytes());
            for (j, v) in block[2..].iter_mut().enumerate() {
                *v = (b * 31 + j * 7) as u8;
            }
        }
        let path = std::env::temp_dir().join(format!("palito-rows-{}.bin", std::process::id()));
        std::fs::write(&path, &raw).unwrap();
        let tensor = Tensor {
            dims: vec![width, n_rows],
            storage: Storage::DeferredPacked {
                file: std::sync::Arc::new(std::sync::Mutex::new(std::fs::File::open(&path).unwrap())),
                path: std::sync::Arc::new(path.clone()),
                kind: 8,
                offset: header as u64,
                length: n_rows * row_bytes,
                name: "rows".into(),
            },
            accelerated: false,
            block_elements: 0,
            int8_kernels: false,
        };
        // Repeated and unordered rows, with row 4 (a NaN scale in block 9) among them.
        let indices: Vec<usize> = (0..1000).map(|i| i * 97 % n_rows).chain([4, 4]).collect();
        let mut one = vec![0.0f32; indices.len() * width];
        for (out, &i) in one.chunks_exact_mut(width).zip(&indices) {
            tensor.row(i, out);
        }
        let mut many = vec![0.0f32; one.len()];
        tensor.rows(&indices, &mut many);
        // A few rows take a path of their own.
        let few = indices.len() - 40;
        let mut last = vec![0.0f32; 40 * width];
        tensor.rows(&indices[few..], &mut last);
        std::fs::remove_file(&path).unwrap();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&one), bits(&many));
        assert_eq!(bits(&one[few * width..]), bits(&last));
        assert!(many[many.len() - width..].iter().any(|v| v.is_nan()));
        assert!(one[..width].iter().any(|v| *v != 0.0));
    }

    #[test]
    fn packed_matmul_matches_expansion_across_formats_batches_and_rows() {
        for kind in [1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 19, 20, 23, 30, 39, 42] {
            let (block, size, _) = layout(kind).unwrap();
            let blocks_per_row = if block == 1 { 67 } else { 2 };
            let width = block * blocks_per_row;
            for rows in [3, 19] {
                let mut bytes = vec![0u8; size * blocks_per_row * rows];
                for (index, packed) in bytes.chunks_exact_mut(size).enumerate() {
                    for (i, byte) in packed.iter_mut().enumerate() {
                        *byte = ((i * 13 + index * 7 + 19) % 251) as u8;
                    }
                    let d_val = if index % 3 == 0 { -0.125f32 } else { 0.125f32 };
                    let m_val = if index % 2 == 0 { 0.0625f32 } else { -0.03125f32 };
                    match kind {
                        1 => {
                            let v = ((index as i32 % 17) - 8) as f32 * 0.125;
                            packed.copy_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
                        }
                        30 => {
                            let v = ((index as i32 % 19) - 9) as f32 * 0.125;
                            let bf = (v.to_bits() >> 16) as u16;
                            packed.copy_from_slice(&bf.to_le_bytes());
                        }
                        10 => {
                            packed[80..82]
                                .copy_from_slice(&f16::from_f32(d_val).to_bits().to_le_bytes());
                            packed[82..84].copy_from_slice(
                                &f16::from_f32(m_val.abs()).to_bits().to_le_bytes(),
                            );
                        }
                        11 => {
                            packed[108..110]
                                .copy_from_slice(&f16::from_f32(d_val).to_bits().to_le_bytes());
                        }
                        14 => {
                            packed[208..210]
                                .copy_from_slice(&f16::from_f32(d_val).to_bits().to_le_bytes());
                        }
                        3 | 7 | 12 | 13 => {
                            packed[0..2]
                                .copy_from_slice(&f16::from_f32(d_val).to_bits().to_le_bytes());
                            packed[2..4]
                                .copy_from_slice(&f16::from_f32(m_val).to_bits().to_le_bytes());
                        }
                        _ => {
                            packed[0..2]
                                .copy_from_slice(&f16::from_f32(d_val).to_bits().to_le_bytes());
                        }
                    }
                }
                let mut packed = Tensor {
                    dims: vec![width, rows],
                    storage: Storage::Packed { kind, bytes },
                    accelerated: avx2_available(),
                    int8_kernels: false,
                    block_elements: block,
                };
                let mut values = vec![0.0; width * rows];
                for (row, output) in values.chunks_mut(width).enumerate() {
                    packed.row(row, output);
                }
                let mut expanded = Tensor {
                    dims: vec![width, rows],
                    storage: Storage::F32(values),
                    accelerated: false,
                    int8_kernels: false,
                    block_elements: block,
                };
                assert!(packed.allocated_bytes() < expanded.allocated_bytes());
                for count in [1, 2, 4, 5, 9] {
                    let input: Vec<_> = (0..width * count)
                        .map(|i| ((i * 11 + 3) % 29) as f32 / 32.0 - 0.40625)
                        .collect();
                    let mut ref_out = vec![0.0; count * rows];
                    let mut scratch = vec![0.0; count * rows];
                    expanded.accelerated = false;
                    expanded.multiply(&input, count, &mut ref_out, &mut scratch);

                    // Scalar packed path matches scalar F32 expansion bit-for-bit.
                    packed.accelerated = false;
                    let mut scalar_packed = vec![0.0; count * rows];
                    packed.multiply(&input, count, &mut scalar_packed, &mut scratch);
                    assert_eq!(
                        scalar_packed, ref_out,
                        "scalar mismatch kind={kind}, rows={rows}, count={count}"
                    );

                    if avx2_available() {
                        packed.accelerated = true;
                        let mut simd_packed = vec![0.0; count * rows];
                        packed.multiply(&input, count, &mut simd_packed, &mut scratch);
                        let max_err = simd_packed
                            .iter()
                            .zip(&ref_out)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_err <= 1e-4,
                            "SIMD error {max_err} > 1e-4 for kind={kind}, rows={rows}, count={count}"
                        );

                        // AVX-VNNI / AVX2 int8 quantized-activation path matches F32 reference with cosine >= 0.999.
                        packed.int8_kernels = true;
                        let mut int8_out = vec![0.0; count * rows];
                        packed.multiply(&input, count, &mut int8_out, &mut scratch);
                        if count > 1 {
                            let mut int8_seq = vec![0.0; count * rows];
                            let mut s_scr = vec![0.0; rows];
                            for t in 0..count {
                                packed.multiply(
                                    &input[t * width..(t + 1) * width],
                                    1,
                                    &mut int8_seq[t * rows..(t + 1) * rows],
                                    &mut s_scr,
                                );
                            }
                            let int8_drift = int8_out
                                .iter()
                                .zip(&int8_seq)
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0f32, f32::max);
                            assert!(
                                int8_drift <= 5e-4,
                                "INT8 batch vs single-token drift {int8_drift} > 5e-4 for kind={kind}, rows={rows}, count={count}"
                            );
                        }
                        packed.int8_kernels = false;
                        let mut dot = 0.0f64;
                        let mut na = 0.0f64;
                        let mut nb = 0.0f64;
                        for (&a, &b) in int8_out.iter().zip(&ref_out) {
                            dot += (a as f64) * (b as f64);
                            na += (a as f64) * (a as f64);
                            nb += (b as f64) * (b as f64);
                        }
                        let cos = if na > 0.0 && nb > 0.0 { dot / (na.sqrt() * nb.sqrt()) } else { 1.0 };
                        assert!(
                            cos >= 0.999,
                            "int8_x86 cosine {cos} < 0.999 for kind={kind}, rows={rows}, count={count}"
                        );

                        // Multi-token register blocking (< 8) matches single-token evaluation bit-for-bit,
                        // and L1-tiled 3x4 GEMM (>= 8) stays within 1e-4 of single-token evaluation.
                        if count > 1 {
                            let mut seq_out = vec![0.0; count * rows];
                            let mut single_scratch = vec![0.0; rows];
                            for t in 0..count {
                                packed.multiply(
                                    &input[t * width..(t + 1) * width],
                                    1,
                                    &mut seq_out[t * rows..(t + 1) * rows],
                                    &mut single_scratch,
                                );
                            }
                            if count < 8 {
                                assert_eq!(
                                    simd_packed, seq_out,
                                    "batch vs single-token bitwise drift for kind={kind}, rows={rows}, count={count}"
                                );
                            } else {
                                let drift = simd_packed
                                    .iter()
                                    .zip(&seq_out)
                                    .map(|(a, b)| (a - b).abs())
                                    .fold(0.0f32, f32::max);
                                assert!(
                                    drift <= 1e-4,
                                    "GEMM vs single-token drift {drift} > 1e-4 for kind={kind}, rows={rows}, count={count}"
                                );
                            }
                        }

                        // Verify multiply_columns matches transposed multiply bit-for-bit.
                        let mut cols_out = vec![0.0; count * rows];
                        packed.multiply_columns(&input, count, &mut cols_out);
                        for t in 0..count {
                            for r in 0..rows {
                                assert_eq!(
                                    cols_out[r * count + t],
                                    simd_packed[t * rows + r],
                                    "multiply_columns mismatch kind={kind}, rows={rows}, count={count}"
                                );
                            }
                        }

                        // Also verify accelerated F32 path.
                        expanded.accelerated = true;
                        let mut simd_f32 = vec![0.0; count * rows];
                        expanded.multiply(&input, count, &mut simd_f32, &mut scratch);
                        let f32_err = simd_f32
                            .iter()
                            .zip(&ref_out)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            f32_err <= 1e-4,
                            "SIMD F32 error {f32_err} > 1e-4 for kind={kind}, rows={rows}, count={count}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn grouped_moe_matches_token_by_token_across_int8_and_f32() {
        for kind in [12u32, 2u32] {
            let (block, size, _) = layout(kind).unwrap();
            let width = 256usize;
            let hidden = 256usize;
            let experts = 6usize;
            let used = 2usize;
            let count = 9usize;

            let make_packed_3d = |d0: usize, d1: usize, seed: usize| -> Tensor {
                let blocks_per_row = d0 / block;
                let mut bytes = vec![0u8; size * blocks_per_row * d1 * experts];
                for (index, packed) in bytes.chunks_exact_mut(size).enumerate() {
                    for (i, b) in packed.iter_mut().enumerate() {
                        *b = ((i * 17 + index * 11 + seed) % 251) as u8;
                    }
                    let d_val = if index % 3 == 0 { -0.0625f32 } else { 0.0625f32 };
                    packed[0..2].copy_from_slice(&f16::from_f32(d_val).to_bits().to_le_bytes());
                    if kind == 12 {
                        packed[2..4]
                            .copy_from_slice(&f16::from_f32(0.03125f32).to_bits().to_le_bytes());
                    }
                }
                Tensor {
                    dims: vec![d0, d1, experts],
                    storage: Storage::Packed { kind, bytes },
                    accelerated: avx2_available(),
                    int8_kernels: false,
                    block_elements: block,
                }
            };

            let mut gate = make_packed_3d(width, hidden, 7);
            let mut up = make_packed_3d(width, hidden, 19);
            let mut down = make_packed_3d(hidden, width, 31);

            let input: Vec<f32> = (0..count * width)
                .map(|i| ((i * 13 + 5) % 37) as f32 / 32.0 - 0.5)
                .collect();

            let selections: Vec<[(usize, f32); 2]> = (0..count)
                .map(|t| {
                    let e0 = (t * 2) % experts;
                    let e1 = (t * 2 + 3) % experts;
                    [(e0, 0.65f32), (e1, 0.35f32)]
                })
                .collect();

            for use_int8 in [false, true] {
                if use_int8 && !avx2_available() {
                    continue;
                }
                gate.int8_kernels = use_int8;
                up.int8_kernels = use_int8;
                down.int8_kernels = use_int8;

                // Token-by-token reference
                let mut ref_out = vec![0.0f32; count * width];
                let mut g_tmp = vec![0.0f32; used * hidden];
                let mut u_tmp = vec![0.0f32; used * hidden];
                let mut d_tmp = vec![0.0f32; used * width];
                for t in 0..count {
                    let sel = &selections[t];
                    Tensor::multiply_experts_gate_up(
                        &gate,
                        &up,
                        sel,
                        &input[t * width..(t + 1) * width],
                        &mut g_tmp,
                        &mut u_tmp,
                    );
                    for (g, &u) in g_tmp.iter_mut().zip(&u_tmp) {
                        *g = *g / (1.0 + (-*g).exp()) * u;
                    }
                    Tensor::multiply_experts_down(&down, sel, &g_tmp, &mut d_tmp);
                    let out_tok = &mut ref_out[t * width..(t + 1) * width];
                    for (slot, &(_, prob)) in sel.iter().enumerate() {
                        for (dst, &v) in out_tok
                            .iter_mut()
                            .zip(&d_tmp[slot * width..(slot + 1) * width])
                        {
                            *dst += prob * v;
                        }
                    }
                }

                // Grouped path
                let mut counts = vec![0usize; experts];
                for sel in &selections {
                    for &(e, _) in sel {
                        counts[e] += 1;
                    }
                }
                let mut expert_offsets = vec![0usize; experts + 1];
                let mut active_experts = Vec::new();
                for e in 0..experts {
                    expert_offsets[e + 1] = expert_offsets[e] + counts[e];
                    if counts[e] > 0 {
                        active_experts.push(e);
                    }
                }
                let total_assign = expert_offsets[experts];
                let mut cursors = expert_offsets[..experts].to_vec();
                let mut assign_tokens = vec![0u32; total_assign];
                let mut slot_assign = vec![0usize; count * used];
                for (t, sel) in selections.iter().enumerate() {
                    for (s, &(e, _)) in sel.iter().enumerate() {
                        let idx = cursors[e];
                        cursors[e] += 1;
                        assign_tokens[idx] = t as u32;
                        slot_assign[t * used + s] = idx;
                    }
                }
                let mut moe_inter = vec![0.0f32; total_assign * hidden];
                let mut moe_down = vec![0.0f32; total_assign * width];
                let mut q_scratch = MoeQuantScratch::new(
                    gate.uses_q8k() || up.uses_q8k(),
                    down.uses_q8k(),
                    gate.uses_q8_32() || up.uses_q8_32(),
                    down.uses_q8_32(),
                    count,
                    total_assign,
                    width,
                    hidden,
                );
                assert_eq!(
                    q_scratch.allocated_bytes(),
                    MoeQuantScratch::byte_size(
                        gate.uses_q8k() || up.uses_q8k(),
                        down.uses_q8k(),
                        gate.uses_q8_32() || up.uses_q8_32(),
                        down.uses_q8_32(),
                        count,
                        total_assign,
                        width,
                        hidden,
                    )
                );
                Tensor::multiply_experts_grouped(
                    &gate,
                    &up,
                    &down,
                    &input,
                    count,
                    &active_experts,
                    &expert_offsets,
                    &assign_tokens,
                    false,
                    &mut moe_inter,
                    &mut moe_down,
                    &mut q_scratch,
                );
                let mut grp_out = vec![0.0f32; count * width];
                for (t, sel) in selections.iter().enumerate() {
                    let out_tok = &mut grp_out[t * width..(t + 1) * width];
                    for (s, &(_, prob)) in sel.iter().enumerate() {
                        let a_idx = slot_assign[t * used + s];
                        for (dst, &v) in out_tok
                            .iter_mut()
                            .zip(&moe_down[a_idx * width..(a_idx + 1) * width])
                        {
                            *dst += prob * v;
                        }
                    }
                }

                let max_diff = grp_out
                    .iter()
                    .zip(&ref_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                if !use_int8 {
                    assert_eq!(grp_out, ref_out, "non-int8 grouped MoE bitwise drift for kind={kind}");
                } else {
                    assert!(
                        max_diff <= 1e-4,
                        "int8 grouped MoE max_diff={max_diff} > 1e-4 for kind={kind}"
                    );
                }
            }
        }
    }

    #[test]
    fn iq4_nl_reference_block_decode() {
        use crate::gguf::GgufType;

        assert_eq!(GgufType::Iq4Nl.kind(), 20);
        assert_eq!(GgufType::from_kind(20), Some(GgufType::Iq4Nl));
        assert_eq!(GgufType::Iq4Nl.layout(), (32, 18, "IQ4_NL"));
        assert_eq!(layout(20).unwrap(), (32, 18, "IQ4_NL"));

        // Pin all 16 kvalues_iq4nl entries across low and high nibbles with d = 0.5.
        const KVALUES_IQ4NL: [i8; 16] = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];
        let mut block = [0u8; 18];
        block[..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        for j in 0..16usize {
            let lo = j as u8;
            let hi = (15 - j) as u8;
            block[2 + j] = lo | (hi << 4);
        }
        let mut out = [0.0f32; 32];
        dequant_iq4_nl_row(&block, &mut out);
        for j in 0..16usize {
            assert_eq!(out[j], 0.5 * f32::from(KVALUES_IQ4NL[j]), "lo j={j}");
            assert_eq!(
                out[16 + j],
                0.5 * f32::from(KVALUES_IQ4NL[15 - j]),
                "hi j={j}"
            );
        }
    }

    #[test]
    fn iq2_xxs_reference_block_decode() {
        use crate::gguf::GgufType;

        assert_eq!(GgufType::Iq2Xxs.kind(), 16);
        assert_eq!(GgufType::from_kind(16), Some(GgufType::Iq2Xxs));
        assert_eq!(GgufType::Iq2Xxs.layout(), (256, 66, "IQ2_XXS"));
        assert_eq!(layout(16).unwrap(), (256, 66, "IQ2_XXS"));

        let mut block = [0u8; 66];
        block[..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());

        // Sub-block 0: aux8 = [1, 255, 2, 0], scale = 3 (db = 0.5 * 3.5 * 0.25 = 0.4375),
        // sign indices: l=0 -> 1 (ksigns=129), l=1 -> 3 (ksigns=3), l=2 -> 0 (ksigns=0), l=3 -> 127 (ksigns=255).
        block[2..6].copy_from_slice(&[1, 255, 2, 0]);
        let aux32_1: u32 = (3u32 << 28) | (127u32 << 21) | (0u32 << 14) | (3u32 << 7) | 1u32;
        block[6..10].copy_from_slice(&aux32_1.to_le_bytes());

        // Sub-block 7: aux8 = [1, 0, 0, 0], scale = 15 (db = 0.5 * 15.5 * 0.25 = 1.9375), sign_idx = 0.
        let sb7 = 2 + 7 * 8;
        block[sb7..sb7 + 4].copy_from_slice(&[1, 0, 0, 0]);
        let aux32_1_sb7: u32 = 15u32 << 28;
        block[sb7 + 4..sb7 + 8].copy_from_slice(&aux32_1_sb7.to_le_bytes());

        let mut out = [0.0f32; 256];
        dequant_iq2_xxs_row(&block, &mut out);

        // l=0: iq2xxs_grid[1] = [43, 8, 8, 8, 8, 8, 8, 8], signs = 0b1000_0001
        assert_eq!(out[0], -18.8125);
        for j in 1..7 {
            assert_eq!(out[j], 3.5, "sb0 l=0 j={j}");
        }
        assert_eq!(out[7], -3.5);

        // l=1: iq2xxs_grid[255] = [8, 25, 8, 8, 25, 43, 43, 43], signs = 0b0000_0011
        let expected_l1 = [-3.5, -10.9375, 3.5, 3.5, 10.9375, 18.8125, 18.8125, 18.8125];
        assert_eq!(&out[8..16], &expected_l1);

        // l=2: iq2xxs_grid[2] = [25, 25, 8, 8, 8, 8, 8, 8], signs = 0
        let expected_l2 = [10.9375, 10.9375, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5];
        assert_eq!(&out[16..24], &expected_l2);

        // l=3: iq2xxs_grid[0] = [8; 8], signs = 0xff
        assert_eq!(&out[24..32], &[-3.5; 8]);

        // Sub-block 7, l=0: db = 1.9375, grid[1] = [43, 8, ...]
        assert_eq!(out[7 * 32], 1.9375 * 43.0);
        assert_eq!(out[7 * 32 + 1], 1.9375 * 8.0);
    }

    #[test]
    fn iq1_s_reference_block_decode() {
        use crate::gguf::GgufType;

        assert_eq!(GgufType::Iq1S.kind(), 19);
        assert_eq!(GgufType::from_kind(19), Some(GgufType::Iq1S));
        assert_eq!(GgufType::Iq1S.layout(), (256, 50, "IQ1_S"));
        assert_eq!(layout(19).unwrap(), (256, 50, "IQ1_S"));

        let mut block = [0u8; 50];
        block[..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());

        // Sub-block 0: ls = 2*2 + 1 = 5 -> dl = 2.5, delta = +0.125 (bit 15 = 0)
        // l=0: idx=0 (all -1), l=1: idx=1 ([+1, -1..]), l=2: idx=2 ([0, 0, -1..]), l=3: idx=2047 (all +1)
        block[2..6].copy_from_slice(&[0, 1, 2, 255]);
        let qh0: u16 = (2u16 << 12) | (7u16 << 9);
        block[34..36].copy_from_slice(&qh0.to_le_bytes());

        // Sub-block 7: ls = 2*7 + 1 = 15 -> dl = 7.5, delta = -0.125 (bit 15 = 1)
        // l=0: idx=2 ([0, 0, -1..]), l=3: idx=2047 (all +1)
        block[2 + 7 * 4] = 2;
        block[2 + 7 * 4 + 3] = 255;
        let qh7: u16 = 0x8000u16 | (7u16 << 12) | (7u16 << 9);
        block[34 + 7 * 2..34 + 8 * 2].copy_from_slice(&qh7.to_le_bytes());

        let mut out = [0.0f32; 256];
        dequant_iq1_s_row(&block, &mut out);

        // sb0 l=0: dl=2.5, delta=+0.125, grid=[-1; 8] -> -2.1875
        assert_eq!(&out[0..8], &[-2.1875; 8]);
        // sb0 l=1: grid=[+1, -1, -1, ...]
        assert_eq!(out[8], 2.8125);
        assert_eq!(&out[9..16], &[-2.1875; 7]);
        // sb0 l=2: grid=[0, 0, -1, ...]
        assert_eq!(&out[16..18], &[0.3125, 0.3125]);
        assert_eq!(&out[18..24], &[-2.1875; 6]);
        // sb0 l=3: grid=[+1; 8]
        assert_eq!(&out[24..32], &[2.8125; 8]);

        // sb7 l=0: dl=7.5, delta=-0.125, grid=[0, 0, -1, ...]
        assert_eq!(&out[7 * 32..7 * 32 + 2], &[-0.9375, -0.9375]);
        assert_eq!(&out[7 * 32 + 2..7 * 32 + 8], &[-8.4375; 6]);
        // sb7 l=3: grid=[+1; 8]
        assert_eq!(&out[7 * 32 + 24..7 * 32 + 32], &[6.5625; 8]);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn iq4_nl_iq2_xxs_iq1_s_cuda_dequant_and_matvec_match_cpu() {
        use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
        use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

        let ctx = CudaContext::new(0).expect("CUDA device 0");
        let stream = ctx.default_stream();
        let (major, minor) = ctx.compute_capability().expect("compute capability");
        let source = format!(
            "#define CUDA_PACKED_DECODE 1\n{}",
            include_str!("cuda/kernels.cu")
        );
        let ptx = compile_ptx_with_opts(
            &source,
            CompileOptions {
                fmad: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )
        .expect("NVRTC compile kernels.cu");
        let module = ctx.load_module(ptx).expect("load CUDA module");
        let emb_fn = module.load_function("embedding").expect("embedding kernel");
        let mv_fn = module.load_function("matvec").expect("matvec kernel");

        for kind in [20u32, 16u32, 19u32] {
            let (block, size, name) = layout(kind).unwrap();
            let blocks_per_row = if block == 32 { 8 } else { 2 };
            let width = block * blocks_per_row;
            let rows = 5usize;

            let mut bytes = vec![0u8; size * blocks_per_row * rows];
            for (idx, packed) in bytes.chunks_exact_mut(size).enumerate() {
                for (i, b) in packed.iter_mut().enumerate() {
                    *b = ((i * 17 + idx * 11 + 23) % 251) as u8;
                }
                let d_val = if idx % 3 == 0 { -0.25f32 } else { 0.125f32 };
                packed[0..2].copy_from_slice(&f16::from_f32(d_val).to_bits().to_le_bytes());
            }

            let d_w = stream.clone_htod(&bytes).unwrap();
            let mut d_row = stream.alloc_zeros::<f32>(width).unwrap();
            let kind_i32 = kind as i32;
            let width_i32 = width as i32;
            let rows_i32 = rows as i32;

            // Verify GPU dequantization via `embedding` matches CPU `dequant_*_row` for every row.
            let mut cpu_row = vec![0.0f32; width];
            for r in 0..rows {
                let row_bytes = &bytes[r * blocks_per_row * size..(r + 1) * blocks_per_row * size];
                match kind {
                    20 => dequant_iq4_nl_row(row_bytes, &mut cpu_row),
                    16 => dequant_iq2_xxs_row(row_bytes, &mut cpu_row),
                    19 => dequant_iq1_s_row(row_bytes, &mut cpu_row),
                    _ => unreachable!(),
                }
                let token_i32 = r as i32;
                unsafe {
                    stream
                        .launch_builder(&emb_fn)
                        .arg(&d_w)
                        .arg(&kind_i32)
                        .arg(&mut d_row)
                        .arg(&width_i32)
                        .arg(&token_i32)
                        .launch(LaunchConfig {
                            grid_dim: ((width as u32).div_ceil(256), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                        .unwrap();
                }
                let gpu_row = stream.clone_dtoh(&d_row).unwrap();
                let max_err = cpu_row
                    .iter()
                    .zip(&gpu_row)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err <= 1e-6,
                    "{name} row {r} CUDA dequant max_err={max_err}"
                );
            }

            // Verify GPU `matvec` matches CPU `Tensor::multiply`.
            let x: Vec<f32> = (0..width)
                .map(|i| ((i * 13 + 5) % 31) as f32 / 32.0 - 0.5)
                .collect();
            let d_x = stream.clone_htod(&x).unwrap();
            let mut d_y = stream.alloc_zeros::<f32>(rows).unwrap();
            let d_ids = stream.clone_htod(&[0i32]).unwrap();
            let moe_i32 = 0i32;
            let batched_i32 = 0i32;
            unsafe {
                stream
                    .launch_builder(&mv_fn)
                    .arg(&d_w)
                    .arg(&kind_i32)
                    .arg(&d_x)
                    .arg(&mut d_y)
                    .arg(&width_i32)
                    .arg(&rows_i32)
                    .arg(&d_ids)
                    .arg(&moe_i32)
                    .arg(&batched_i32)
                    .launch(LaunchConfig {
                        grid_dim: (rows as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .unwrap();
            }
            let gpu_y = stream.clone_dtoh(&d_y).unwrap();
            let tensor = Tensor {
                dims: vec![width, rows],
                storage: Storage::Packed { kind, bytes },
                accelerated: avx2_available(),
                int8_kernels: false,
                block_elements: block,
            };
            let mut cpu_y = vec![0.0f32; rows];
            tensor.multiply(&x, 1, &mut cpu_y, &mut []);
            let max_mv_err = cpu_y
                .iter()
                .zip(&gpu_y)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_mv_err <= 1e-4,
                "{name} CUDA matvec max_err={max_mv_err} cpu={cpu_y:?} gpu={gpu_y:?}"
            );
        }
    }
}
