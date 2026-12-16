//! Host encoders/decoders for Blackwell `NvFp4Blk16`, `RouterFp16`, `LmHeadTwoStage`,
//! offline `RMSNorm + R_1 + FWHT-256` folding, and `Block-TEAL` (`K_BLK = 16`) calibration.

use crate::{Error, Result};
use half::f16;
use rayon::prelude::*;

/// Contiguous K-dimension scale block size for Blackwell `NVFP4` (`OMMA.SF.16864` `4X` & `Block-TEAL`).
pub const NVFP4_BLK_SIZE: usize = 16;

/// Fast Walsh-Hadamard block size used for residual-stream `R_1` rotation.
pub const FWHT_BLK_SIZE: usize = 256;

/// Unsigned `E2M1` 3-bit magnitude table (`bits 0..3`; `bit 3` is sign).
pub const E2M1_MAG_TABLE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Signed 16-entry `E2M1` lookup table indexed by a 4-bit nibble (`0..16`).
pub const E2M1_SIGNED_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

const NVFP4_MAGIC: [u8; 4] = *b"NFP4";
const NVFP4_MOE_MAGIC: [u8; 4] = *b"NFPM";
const LM_TWO_STAGE_MAGIC: [u8; 4] = *b"LM2S";
const NVFP4_FORMAT_VERSION: u32 = 1;

/// Encodes a single `f32` into a 4-bit signed `E2M1` nibble (`bit 3` = sign, `bits 0..3` = mag)
/// using IEEE round-to-nearest-even (`RNE`), matching Blackwell `cvt.rn.satfinite.e2m1x2.f32`.
#[inline]
pub fn encode_e2m1(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7;
    }
    let sign = if x.is_sign_negative() { 0x8u8 } else { 0x0u8 };
    let ax = x.abs();
    // Exact RNE midpoints between [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    // Even indices {0, 2, 4, 6} win exact ties (<= / >=).
    let mag = if ax <= 0.25 {
        0
    } else if ax < 0.75 {
        1
    } else if ax <= 1.25 {
        2
    } else if ax < 1.75 {
        3
    } else if ax <= 2.5 {
        4
    } else if ax < 3.5 {
        5
    } else if ax <= 5.0 {
        6
    } else {
        7
    };
    if mag == 0 { 0 } else { sign | mag }
}

/// Decodes a 4-bit `E2M1` nibble (`0..16`) to `f32`.
#[inline]
pub fn decode_e2m1(nibble: u8) -> f32 {
    E2M1_SIGNED_TABLE[(nibble & 0xF) as usize]
}

/// Encodes a non-negative `f32` block scale into unsigned `UE4M3` (`E4M3FN` positive subset
/// `0x00..=0x7E`, max finite `448.0`) using IEEE round-to-nearest-even (`RNE`).
#[inline]
pub fn encode_ue4m3(s: f32) -> u8 {
    if !(s > 0.0) {
        return 0;
    }
    if s >= 448.0 {
        return 0x7E;
    }
    // Minimum subnormal is 2^-9 = 1/512; half-ULP is 2^-10 = 1/1024.
    if s <= (1.0 / 1024.0) {
        return 0;
    }
    if s < (1.0 / 64.0) {
        // Subnormal range: m * 2^-9, m in 1..=7, RNE.
        let scaled = s * 512.0;
        let fl = scaled.floor();
        let diff = scaled - fl;
        let mut m = fl as u8;
        if diff > 0.5 || (diff == 0.5 && (m & 1) != 0) {
            m += 1;
        }
        return m.min(0x08);
    }
    let bits = s.to_bits();
    let f32_exp = ((bits >> 23) & 0xFF) as i32;
    let f32_mant = bits & 0x7F_FFFF;
    let e_unbiased = f32_exp - 127;
    let mut e_biased = (e_unbiased + 7).clamp(1, 15) as u8;
    // Extract top 3 mantissa bits (bits 22..20) and round on remaining 20 bits.
    let mut mant = ((f32_mant >> 20) & 0x7) as u8;
    let rem = f32_mant & 0xF_FFFF;
    let half_ulp = 0x8_0000;
    if rem > half_ulp || (rem == half_ulp && (mant & 1) != 0) {
        mant += 1;
        if mant == 8 {
            mant = 0;
            e_biased += 1;
        }
    }
    if e_biased > 15 || (e_biased == 15 && mant > 6) {
        0x7E
    } else {
        (e_biased << 3) | mant
    }
}

/// Decodes an unsigned `UE4M3` byte (`0x00..=0x7E`) to `f32`.
#[inline]
pub fn decode_ue4m3(byte: u8) -> f32 {
    let b = (byte & 0x7F).min(0x7E);
    if b < 8 {
        (b as f32) * (1.0 / 512.0)
    } else {
        f32::from_bits(((b as u32) << 20) + 0x3C00_0000)
    }
}

/// Optimal block quantizer for 16 floats given `inv_global_scale = 1.0 / global_scale`:
/// searches a narrow neighborhood around the direct `bmax / 6.0` `UE4M3` code to minimize
/// exact L2 reconstruction error on the 16-element block.
#[inline]
fn quantize_blk16_into(
    src: &[f32],
    global_scale: f32,
    inv_global_scale: f32,
    dst_packed: &mut [u8],
) -> u8 {
    debug_assert_eq!(src.len(), NVFP4_BLK_SIZE);
    debug_assert_eq!(dst_packed.len(), NVFP4_BLK_SIZE / 2);

    let mut bmax = 0.0f32;
    for &v in src {
        bmax = bmax.max(v.abs());
    }
    if bmax == 0.0 || global_scale <= 0.0 {
        dst_packed.fill(0);
        return 0;
    }

    let s_raw = (bmax * (1.0 / 6.0)) * inv_global_scale;
    let base_code = encode_ue4m3(s_raw);
    let lo_code = base_code.saturating_sub(2).max(1);
    let hi_code = (base_code + 2).min(0x7E);

    let mut best_code = base_code;
    let mut best_err = f32::INFINITY;
    for cand in lo_code..=hi_code {
        let eff_scale = decode_ue4m3(cand) * global_scale;
        if eff_scale <= 0.0 {
            continue;
        }
        let inv_s = 1.0 / eff_scale;
        let mut err = 0.0f32;
        for &v in src {
            let q = decode_e2m1(encode_e2m1(v * inv_s)) * eff_scale;
            let d = v - q;
            err = d.mul_add(d, err);
        }
        if err < best_err {
            best_err = err;
            best_code = cand;
        }
    }

    let eff_scale = decode_ue4m3(best_code) * global_scale;
    let inv_s = if eff_scale > 0.0 { 1.0 / eff_scale } else { 0.0 };
    for i in 0..(NVFP4_BLK_SIZE / 2) {
        let n0 = encode_e2m1(src[2 * i] * inv_s);
        let n1 = encode_e2m1(src[2 * i + 1] * inv_s);
        dst_packed[i] = (n0 & 0xF) | ((n1 & 0xF) << 4);
    }
    best_code
}

/// Applies an in-place orthonormal Fast Walsh-Hadamard Transform (`FWHT-256`, normalized by `1/16`)
/// to each contiguous 256-element slice of `x`.
pub fn fwht256_slice(x: &mut [f32]) {
    assert_eq!(
        x.len() % FWHT_BLK_SIZE,
        0,
        "fwht256_slice requires length multiple of {FWHT_BLK_SIZE}, got {}",
        x.len()
    );
    const INV_SQRT_256: f32 = 1.0 / 16.0;
    for chunk in x.chunks_exact_mut(FWHT_BLK_SIZE) {
        let mut span = 1usize;
        while span < FWHT_BLK_SIZE {
            let step = span * 2;
            let mut base = 0usize;
            while base < FWHT_BLK_SIZE {
                for j in 0..span {
                    let a = chunk[base + j];
                    let b = chunk[base + j + span];
                    chunk[base + j] = a + b;
                    chunk[base + j + span] = a - b;
                }
                base += step;
            }
            span = step;
        }
        for v in chunk.iter_mut() {
            *v *= INV_SQRT_256;
        }
    }
}

/// Applies the matching residual-stream rotation `x_rot = H_256 * diag(r1_signs) * x`
/// across one or more row vectors of width `cols`.
pub fn apply_r1_rotation(x: &mut [f32], cols: usize, r1_signs: &[f32]) -> Result<()> {
    if cols == 0 || !cols.is_multiple_of(FWHT_BLK_SIZE) {
        return Err(Error::Invalid(format!(
            "apply_r1_rotation requires cols ({cols}) to be a non-zero multiple of {FWHT_BLK_SIZE}"
        )));
    }
    if !x.len().is_multiple_of(cols) || r1_signs.len() != cols {
        return Err(Error::Invalid(
            "apply_r1_rotation activation or r1_signs length mismatch".into(),
        ));
    }
    for row in x.chunks_exact_mut(cols) {
        for (v, &s) in row.iter_mut().zip(r1_signs) {
            *v *= s;
        }
        fwht256_slice(row);
    }
    Ok(())
}

/// Folds optional `RMSNorm` channel weights `rmsnorm_gamma` and optional residual-stream
/// `r1_signs` + `FWHT-256` rotation into each row of `weights` (`[rows, cols]`):
/// `W_folded = W * diag(gamma) * diag(r1_signs) * H_256`.
///
/// When `r1_signs` is `Some`, `cols` must be a multiple of `256` and `FWHT-256` is applied
/// to every row so `<W_folded, H_256 * diag(r1_signs) * x> == <W * diag(gamma), x>`.
pub fn fold_rmsnorm_and_r1_into_rows(
    weights: &mut [f32],
    cols: usize,
    rmsnorm_gamma: Option<&[f32]>,
    r1_signs: Option<&[f32]>,
) -> Result<()> {
    if cols == 0 || !weights.len().is_multiple_of(cols) {
        return Err(Error::Invalid(format!(
            "fold_rmsnorm_and_r1_into_rows invalid weights len {} for cols {cols}",
            weights.len()
        )));
    }
    if let Some(g) = rmsnorm_gamma
        && g.len() != cols
    {
        return Err(Error::Invalid(format!(
            "rmsnorm_gamma len {} != cols {cols}",
            g.len()
        )));
    }
    if let Some(s) = r1_signs {
        if s.len() != cols {
            return Err(Error::Invalid(format!(
                "r1_signs len {} != cols {cols}",
                s.len()
            )));
        }
        if !cols.is_multiple_of(FWHT_BLK_SIZE) {
            return Err(Error::Invalid(format!(
                "FWHT-256 folding requires cols ({cols}) multiple of {FWHT_BLK_SIZE}"
            )));
        }
    }

    weights.par_chunks_exact_mut(cols).for_each(|row| {
        if let Some(g) = rmsnorm_gamma {
            for (v, &gv) in row.iter_mut().zip(g) {
                *v *= gv;
            }
        }
        if let Some(s) = r1_signs {
            for (v, &sv) in row.iter_mut().zip(s) {
                *v *= sv;
            }
            fwht256_slice(row);
        }
    });
    Ok(())
}

/// Computes exact `K_BLK = 16` block-RMS activation thresholds corresponding to
/// `[25%, 40%, 50%, 60%]` block sparsity across `activations` (`[num_tokens, cols]`).
pub fn calibrate_block_teal_thresholds(activations: &[f32], cols: usize) -> [f32; 4] {
    if cols == 0
        || !cols.is_multiple_of(NVFP4_BLK_SIZE)
        || activations.is_empty()
        || !activations.len().is_multiple_of(cols)
    {
        return [0.0; 4];
    }
    let mut blk_rms: Vec<f32> = activations
        .chunks_exact(NVFP4_BLK_SIZE)
        .map(|blk| {
            let sum_sq: f32 = blk.iter().map(|&v| v * v).sum();
            (sum_sq * (1.0 / NVFP4_BLK_SIZE as f32)).sqrt()
        })
        .collect();
    if blk_rms.is_empty() {
        return [0.0; 4];
    }
    blk_rms.sort_by(|a, b| a.total_cmp(b));
    let n = blk_rms.len();
    let quantiles = [0.25f64, 0.40, 0.50, 0.60];
    let mut out = [0.0f32; 4];
    for (slot, &q) in out.iter_mut().zip(&quantiles) {
        let target = ((n as f64) * q).round() as usize;
        *slot = if target == 0 {
            0.0
        } else if target >= n {
            blk_rms[n - 1]
        } else {
            0.5 * (blk_rms[target - 1] + blk_rms[target])
        };
    }
    out
}

/// Elements per `Q6_K` superblock: 16 `NVFP4` blocks of 16.
pub const Q6K_SUPERBLOCK: usize = 256;
/// Bytes per GGUF `Q6_K` superblock: 128 low nibbles, 64 high bit pairs, 16 `i8` scales, 1 `f16`.
pub const Q6K_SUPERBLOCK_BYTES: usize = 210;

/// Twice the signed `E2M1` value of every nibble: exact integers that fit `Q6_K`'s `-32..=31`
/// quants even after one more doubling.
const E2M1_DOUBLED: [i32; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Largest integer block scale a `Q6_K` superblock can carry for `E2M1` quants: `127` in the
/// `i8` scale, times the doubling the quants can absorb.
const Q6K_MAX_BLOCK_SCALE: u32 = 254;

/// Repacks one superblock (16 `UE4M3` scales, 256 `E2M1` nibbles, low nibble first) into a GGUF
/// `Q6_K` superblock without going through `f32` weights.
///
/// A `UE4M3` scale is `m * 2^(e - 10)` with `m < 16`, so 16 scales share an integer grid whenever
/// the superblock's scales span few octaves; `Q6_K` then holds every weight exactly, up to the
/// `f16` rounding of the superblock scale. Wider superblocks round their smallest scales.
fn nvfp4_superblock_to_q6k(
    nibbles: &[u8],
    scales: &[u8],
    global_scale: f32,
    out: &mut [u8],
) -> Result<()> {
    debug_assert_eq!(nibbles.len(), Q6K_SUPERBLOCK / 2);
    debug_assert_eq!(scales.len(), Q6K_SUPERBLOCK / NVFP4_BLK_SIZE);
    debug_assert_eq!(out.len(), Q6K_SUPERBLOCK_BYTES);
    if !global_scale.is_finite() || scales.iter().any(|&s| s > 0x7E) {
        return Err(Error::Invalid(
            "NVFP4 block has a non-finite or signed scale".into(),
        ));
    }
    // value = mantissa * 2^(exponent - 10); subnormals share the exponent of the first binade.
    let parts = |s: u8| -> (u32, u32) {
        match s >> 3 {
            0 => (u32::from(s), 1),
            e => (8 + u32::from(s & 7), u32::from(e)),
        }
    };
    out.fill(0);
    let Some(unit) = scales
        .iter()
        .map(|&s| parts(s))
        .filter(|&(m, _)| m != 0)
        .map(|(m, e)| e + m.trailing_zeros())
        .min()
    else {
        out[Q6K_SUPERBLOCK / 2..Q6K_SUPERBLOCK * 3 / 4].fill(0xAA); // quant 0 is stored as 32
        return Ok(());
    };
    let grid = |s: u8| -> u32 {
        let (m, e) = parts(s);
        (m << e) >> unit
    };
    let widest = scales.iter().map(|&s| grid(s)).max().unwrap_or(0);
    let mut drop = 0u32;
    while (widest + ((1 << drop) >> 1)) >> drop > Q6K_MAX_BLOCK_SCALE {
        drop += 1;
    }
    // If a subnormal f16 superblock scale loses precision (> 1/256 relative error),
    // coarsen `drop` until `d` fits cleanly in f16 while keeping the widest block non-zero.
    let fits_f16 = |drop: u32| -> bool {
        let exact = global_scale * ((unit + drop) as f32 - 11.0).exp2();
        let d = f16::from_f32(exact);
        d.is_finite() && (d.to_f32() - exact).abs() <= exact.abs() * (1.0 / 256.0)
    };
    while global_scale > 0.0
        && !fits_f16(drop)
        && drop < 30
        && (widest >> (drop + 1)) > 0
    {
        drop += 1;
    }
    let exact = global_scale * ((unit + drop) as f32 - 11.0).exp2();
    let d = f16::from_f32(exact);
    // Subnormal f16 superblock scales lose precision; refuse instead of degrading silently.
    if !d.is_finite() || (d.to_f32() - exact).abs() > exact.abs() * (1.0 / 256.0) {
        return Err(Error::Invalid(format!(
            "NVFP4 superblock scale {exact:e} does not fit the Q6_K f16 scale"
        )));
    }
    out[208..210].copy_from_slice(&d.to_le_bytes());

    for (block, &s) in scales.iter().enumerate() {
        let scale = (grid(s) + ((1 << drop) >> 1)) >> drop;
        let (scale, double) = if scale > 127 {
            (scale.div_ceil(2).min(127), 2)
        } else {
            (scale, 1)
        };
        out[192 + block] = scale as u8;
        for i in 0..NVFP4_BLK_SIZE {
            let at = block * NVFP4_BLK_SIZE + i;
            let nibble = (nibbles[at / 2] >> (4 * (at % 2))) & 0xF;
            let q = (E2M1_DOUBLED[nibble as usize] * double + 32) as u8;
            let (half, lane, quarter) = (at / 128, at % 32, (at % 128) / 32);
            out[half * 64 + lane + (quarter % 2) * 32] |= (q & 15) << (4 * (quarter / 2));
            out[128 + half * 32 + lane] |= (q >> 4) << (2 * quarter);
        }
    }
    Ok(())
}

/// Repacks one `NVFP4` row (`cols / 2` nibble bytes, `cols / 16` scale bytes) into GGUF `Q6_K`
/// (6.56 bits per weight instead of the 8.5 of a `Q8_0` expansion, and closer to the checkpoint).
pub fn nvfp4_row_to_q6k(
    nibbles: &[u8],
    scales: &[u8],
    global_scale: f32,
    out: &mut [u8],
) -> Result<()> {
    let cols = nibbles.len() * 2;
    if cols == 0
        || !cols.is_multiple_of(Q6K_SUPERBLOCK)
        || scales.len() * NVFP4_BLK_SIZE != cols
        || out.len() != cols / Q6K_SUPERBLOCK * Q6K_SUPERBLOCK_BYTES
    {
        return Err(Error::Invalid(format!(
            "NVFP4 to Q6_K row mismatch: {} nibble bytes, {} scales, {} output bytes",
            nibbles.len(),
            scales.len(),
            out.len()
        )));
    }
    for ((n, s), o) in nibbles
        .chunks_exact(Q6K_SUPERBLOCK / 2)
        .zip(scales.chunks_exact(Q6K_SUPERBLOCK / NVFP4_BLK_SIZE))
        .zip(out.chunks_exact_mut(Q6K_SUPERBLOCK_BYTES))
    {
        nvfp4_superblock_to_q6k(n, s, global_scale, o)?;
    }
    Ok(())
}

/// Bytes per native GGUF `NVFP4` superblock (256 weights): 128 nibble bytes, 16 block scales and
/// the tensor's `f32` global scale. Self-contained, so GGUF block readers and row splits work.
pub const NVFP4_SUPERBLOCK_BYTES: usize = 148;

/// Interleaves one checkpoint row into native GGUF superblocks, copying every code verbatim.
pub fn nvfp4_row_to_superblocks(
    nibbles: &[u8],
    scales: &[u8],
    global_scale: f32,
    out: &mut [u8],
) -> Result<()> {
    let blocks = nibbles.len() / 128;
    if blocks == 0
        || nibbles.len() != blocks * 128
        || scales.len() != blocks * 16
        || out.len() != blocks * NVFP4_SUPERBLOCK_BYTES
        || !global_scale.is_finite()
        || scales.iter().any(|&s| s > 0x7E)
    {
        return Err(Error::Invalid(
            "NVFP4 row has an unsupported shape or scale".into(),
        ));
    }
    for ((n, s), o) in nibbles
        .chunks_exact(128)
        .zip(scales.chunks_exact(16))
        .zip(out.chunks_exact_mut(NVFP4_SUPERBLOCK_BYTES))
    {
        o[..128].copy_from_slice(n);
        o[128..144].copy_from_slice(s);
        o[144..].copy_from_slice(&global_scale.to_le_bytes());
    }
    Ok(())
}

fn superblock_global_scale(bytes: &[u8]) -> f32 {
    f32::from_le_bytes([bytes[144], bytes[145], bytes[146], bytes[147]])
}

pub(crate) fn superblock_finite(bytes: &[u8]) -> bool {
    superblock_global_scale(bytes).is_finite() && bytes[128..144].iter().all(|&s| s <= 0x7E)
}

pub(crate) fn decode_superblock(bytes: &[u8], out: &mut [f32]) {
    let global_scale = superblock_global_scale(bytes);
    for (i, v) in out.iter_mut().enumerate() {
        let scale = decode_ue4m3(bytes[128 + i / 16]) * global_scale;
        *v = decode_e2m1(bytes[i / 2] >> (4 * (i % 2))) * scale;
    }
}

/// Device layout of a native `NVFP4` matrix: `[rows, width / 2]` nibbles, `[rows, width / 16]`
/// scales, then one little-endian `f32` global scale (4.5 bits per weight).
pub fn superblocks_to_planes(bytes: &[u8], width: usize, rows: usize) -> Result<Vec<u8>> {
    let count = rows
        .checked_mul(width)
        .filter(|n| *n > 0 && width.is_multiple_of(Q6K_SUPERBLOCK))
        .map(|n| n / Q6K_SUPERBLOCK)
        .filter(|n| n.checked_mul(NVFP4_SUPERBLOCK_BYTES) == Some(bytes.len()))
        .ok_or_else(|| Error::Invalid(format!("NVFP4 matrix {rows}x{width} has the wrong size")))?;
    if !bytes
        .chunks_exact(NVFP4_SUPERBLOCK_BYTES)
        .all(|b| superblock_finite(b) && b[144..] == bytes[144..148])
    {
        return Err(Error::Invalid(
            "NVFP4 matrix needs finite scales and one global scale".into(),
        ));
    }
    let mut out = vec![0u8; count * 144 + 4];
    let (nibbles, rest) = out.split_at_mut(count * 128);
    let (scales, global_scale) = rest.split_at_mut(count * 16);
    nibbles
        .par_chunks_exact_mut(128)
        .zip(scales.par_chunks_exact_mut(16))
        .zip(bytes.par_chunks_exact(NVFP4_SUPERBLOCK_BYTES))
        .for_each(|((n, s), b)| {
            n.copy_from_slice(&b[..128]);
            s.copy_from_slice(&b[128..144]);
        });
    global_scale.copy_from_slice(&bytes[144..148]);
    Ok(out)
}

/// Host representation of a 2D Blackwell `NVFP4` (`Codec::NvFp4Blk16`) tensor.
#[derive(Clone, Debug, PartialEq)]
pub struct NvFp4TensorHost {
    pub rows: usize,
    pub cols: usize,
    pub global_scale: f32,
    /// Row-major packed `E2M1` nibbles (`[rows, cols / 2]`): low nibble = even `k`, high nibble = odd `k`.
    pub packed_e2m1: Vec<u8>,
    /// Row-major `UE4M3` unsigned FP8 block scales (`[rows, cols / 16]`), 1 byte per 16 K-elements.
    pub block_scales_ue4m3: Vec<u8>,
}

impl NvFp4TensorHost {
    /// Quantizes row-major `[rows, cols]` `f32` weights into Blackwell `NVFP4` (`E2M1 + UE4M3` blk16).
    pub fn quantize(weights: &[f32], rows: usize, cols: usize) -> Result<Self> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_BLK_SIZE) {
            return Err(Error::Invalid(format!(
                "NvFp4TensorHost requires non-zero rows ({rows}) and cols ({cols}) multiple of {NVFP4_BLK_SIZE}"
            )));
        }
        if weights.len() != rows.checked_mul(cols).ok_or_else(|| Error::Invalid("NvFp4 shape overflow".into()))? {
            return Err(Error::Invalid(format!(
                "NvFp4TensorHost::quantize len {} != {rows} * {cols}",
                weights.len()
            )));
        }

        let max_abs = weights
            .par_iter()
            .copied()
            .map(f32::abs)
            .reduce(|| 0.0f32, f32::max);
        // Map global max block scale to 256.0 (well inside UE4M3 [0..448] sweet spot with full 3-bit mantissa).
        let global_scale = if max_abs > 0.0 {
            (max_abs / (256.0 * 6.0)).max(1e-30)
        } else {
            1.0
        };
        let inv_global_scale = 1.0 / global_scale;

        let row_packed_len = cols / 2;
        let row_scale_len = cols / NVFP4_BLK_SIZE;
        let mut packed_e2m1 = vec![0u8; rows * row_packed_len];
        let mut block_scales_ue4m3 = vec![0u8; rows * row_scale_len];

        if rows >= 64 {
            packed_e2m1
                .par_chunks_exact_mut(row_packed_len)
                .zip(block_scales_ue4m3.par_chunks_exact_mut(row_scale_len))
                .zip(weights.par_chunks_exact(cols))
                .for_each(|((p_row, s_row), w_row)| {
                    for (blk_idx, src_blk) in w_row.chunks_exact(NVFP4_BLK_SIZE).enumerate() {
                        s_row[blk_idx] = quantize_blk16_into(
                            src_blk,
                            global_scale,
                            inv_global_scale,
                            &mut p_row[blk_idx * 8..(blk_idx + 1) * 8],
                        );
                    }
                });
        } else {
            for r in 0..rows {
                let w_row = &weights[r * cols..(r + 1) * cols];
                let p_row = &mut packed_e2m1[r * row_packed_len..(r + 1) * row_packed_len];
                let s_row = &mut block_scales_ue4m3[r * row_scale_len..(r + 1) * row_scale_len];
                for (blk_idx, src_blk) in w_row.chunks_exact(NVFP4_BLK_SIZE).enumerate() {
                    s_row[blk_idx] = quantize_blk16_into(
                        src_blk,
                        global_scale,
                        inv_global_scale,
                        &mut p_row[blk_idx * 8..(blk_idx + 1) * 8],
                    );
                }
            }
        }

        Ok(Self {
            rows,
            cols,
            global_scale,
            packed_e2m1,
            block_scales_ue4m3,
        })
    }

    /// Dequantizes the `NVFP4` tensor back to row-major `[rows, cols]` `f32`.
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        let row_packed_len = self.cols / 2;
        let row_scale_len = self.cols / NVFP4_BLK_SIZE;
        for r in 0..self.rows {
            let p_row = &self.packed_e2m1[r * row_packed_len..(r + 1) * row_packed_len];
            let s_row = &self.block_scales_ue4m3[r * row_scale_len..(r + 1) * row_scale_len];
            let dst_row = &mut out[r * self.cols..(r + 1) * self.cols];
            for (blk_idx, &s_byte) in s_row.iter().enumerate() {
                let eff_scale = decode_ue4m3(s_byte) * self.global_scale;
                let p_blk = &p_row[blk_idx * 8..(blk_idx + 1) * 8];
                let dst_blk = &mut dst_row[blk_idx * 16..(blk_idx + 1) * 16];
                for i in 0..8 {
                    let byte = p_blk[i];
                    dst_blk[2 * i] = decode_e2m1(byte & 0xF) * eff_scale;
                    dst_blk[2 * i + 1] = decode_e2m1(byte >> 4) * eff_scale;
                }
            }
        }
        out
    }

    /// Serializes `NvFp4TensorHost` into a self-contained 16B-header binary payload.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.packed_e2m1.len() + self.block_scales_ue4m3.len());
        out.extend_from_slice(&NVFP4_MAGIC);
        out.extend_from_slice(&NVFP4_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.global_scale.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&self.packed_e2m1);
        out.extend_from_slice(&self.block_scales_ue4m3);
        out
    }

    /// Reconstructs `NvFp4TensorHost` from bytes produced by `to_bytes`.
    pub fn from_bytes(bytes: &[u8], rows: usize, cols: usize) -> Result<Self> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_BLK_SIZE) {
            return Err(Error::Invalid(format!(
                "NvFp4TensorHost::from_bytes invalid shape {rows}x{cols}"
            )));
        }
        let packed_len = rows
            .checked_mul(cols / 2)
            .ok_or_else(|| Error::Invalid("NvFp4 packed_len overflow".into()))?;
        let scales_len = rows
            .checked_mul(cols / NVFP4_BLK_SIZE)
            .ok_or_else(|| Error::Invalid("NvFp4 scales_len overflow".into()))?;
        let expected = 16usize
            .checked_add(packed_len)
            .and_then(|n| n.checked_add(scales_len))
            .ok_or_else(|| Error::Invalid("NvFp4 byte size overflow".into()))?;
        if bytes.len() != expected {
            return Err(Error::Invalid(format!(
                "NvFp4TensorHost::from_bytes len {} != expected {expected}",
                bytes.len()
            )));
        }
        if bytes[0..4] != NVFP4_MAGIC {
            return Err(Error::Invalid("invalid NvFp4TensorHost magic".into()));
        }
        let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if ver != NVFP4_FORMAT_VERSION {
            return Err(Error::Invalid(format!("unsupported NvFp4 version {ver}")));
        }
        let global_scale = f32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let packed_e2m1 = bytes[16..16 + packed_len].to_vec();
        let block_scales_ue4m3 = bytes[16 + packed_len..expected].to_vec();
        Ok(Self {
            rows,
            cols,
            global_scale,
            packed_e2m1,
            block_scales_ue4m3,
        })
    }

    /// Exact host reference `NVFP4` matrix-vector product `y = W_q * x` with optional
    /// `Block-TEAL` (`K_BLK = 16`) block-RMS skipping (`k_blk_skip_thresh > 0.0`).
    pub fn reference_matvec(&self, x: &[f32], k_blk_skip_thresh: f32) -> Vec<f32> {
        assert_eq!(x.len(), self.cols, "reference_matvec x.len() != cols");
        let n_blks = self.cols / NVFP4_BLK_SIZE;
        let active_blks: Vec<bool> = if k_blk_skip_thresh > 0.0 {
            x.chunks_exact(NVFP4_BLK_SIZE)
                .map(|blk| {
                    let sum_sq: f32 = blk.iter().map(|&v| v * v).sum();
                    let rms = (sum_sq * (1.0 / NVFP4_BLK_SIZE as f32)).sqrt();
                    rms >= k_blk_skip_thresh
                })
                .collect()
        } else {
            vec![true; n_blks]
        };

        let row_packed_len = self.cols / 2;
        let mut y = vec![0.0f32; self.rows];
        for (r, out) in y.iter_mut().enumerate() {
            let p_row = &self.packed_e2m1[r * row_packed_len..(r + 1) * row_packed_len];
            let s_row = &self.block_scales_ue4m3[r * n_blks..(r + 1) * n_blks];
            let mut acc = 0.0f32;
            for blk_idx in 0..n_blks {
                if !active_blks[blk_idx] {
                    continue;
                }
                let s_blk = decode_ue4m3(s_row[blk_idx]);
                let p_blk = &p_row[blk_idx * 8..(blk_idx + 1) * 8];
                let x_blk = &x[blk_idx * 16..(blk_idx + 1) * 16];
                let mut sub = 0.0f32;
                for i in 0..8 {
                    let byte = p_blk[i];
                    let w0 = decode_e2m1(byte & 0xF);
                    let w1 = decode_e2m1(byte >> 4);
                    sub = w0.mul_add(x_blk[2 * i], w1.mul_add(x_blk[2 * i + 1], sub));
                }
                acc = sub.mul_add(s_blk, acc);
            }
            *out = acc * self.global_scale;
        }
        y
    }

    /// Batched host reference `[m, cols] -> [m, rows]`.
    pub fn reference_matmul(&self, x: &[f32], m: usize, k_blk_skip_thresh: f32) -> Vec<f32> {
        assert_eq!(x.len(), m * self.cols);
        let mut out = Vec::with_capacity(m * self.rows);
        for tok in 0..m {
            out.extend_from_slice(
                &self.reference_matvec(&x[tok * self.cols..(tok + 1) * self.cols], k_blk_skip_thresh),
            );
        }
        out
    }
}

/// Host representation of a 3D MoE `NVFP4` expert stack (`[n_experts, rows, cols]`) with
/// independent per-expert `f32` global scales (`scales: Vec<f32>`).
#[derive(Clone, Debug, PartialEq)]
pub struct NvFp4MoeTensorHost {
    pub n_experts: usize,
    pub rows: usize,
    pub cols: usize,
    pub scales: Vec<f32>,
    pub packed_e2m1: Vec<u8>,
    pub block_scales_ue4m3: Vec<u8>,
}

impl NvFp4MoeTensorHost {
    pub fn quantize(weights: &[f32], n_experts: usize, rows: usize, cols: usize) -> Result<Self> {
        if n_experts == 0 || rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_BLK_SIZE) {
            return Err(Error::Invalid(format!(
                "NvFp4MoeTensorHost invalid shape {n_experts}x{rows}x{cols}"
            )));
        }
        let exp_elems = rows
            .checked_mul(cols)
            .ok_or_else(|| Error::Invalid("MoE expert shape overflow".into()))?;
        let total_elems = n_experts
            .checked_mul(exp_elems)
            .ok_or_else(|| Error::Invalid("MoE total shape overflow".into()))?;
        if weights.len() != total_elems {
            return Err(Error::Invalid(format!(
                "NvFp4MoeTensorHost len {} != {total_elems}",
                weights.len()
            )));
        }

        let exp_packed = rows * (cols / 2);
        let exp_scales = rows * (cols / NVFP4_BLK_SIZE);
        let mut scales = vec![0.0f32; n_experts];
        let mut packed_e2m1 = vec![0u8; n_experts * exp_packed];
        let mut block_scales_ue4m3 = vec![0u8; n_experts * exp_scales];

        scales
            .par_iter_mut()
            .zip(packed_e2m1.par_chunks_exact_mut(exp_packed))
            .zip(block_scales_ue4m3.par_chunks_exact_mut(exp_scales))
            .zip(weights.par_chunks_exact(exp_elems))
            .try_for_each(|(((sc_out, p_out), s_out), w_exp)| -> Result<()> {
                let t = NvFp4TensorHost::quantize(w_exp, rows, cols)?;
                *sc_out = t.global_scale;
                p_out.copy_from_slice(&t.packed_e2m1);
                s_out.copy_from_slice(&t.block_scales_ue4m3);
                Ok(())
            })?;

        Ok(Self {
            n_experts,
            rows,
            cols,
            scales,
            packed_e2m1,
            block_scales_ue4m3,
        })
    }

    pub fn expert_tensor(&self, expert: usize) -> NvFp4TensorHost {
        let exp_packed = self.rows * (self.cols / 2);
        let exp_scales = self.rows * (self.cols / NVFP4_BLK_SIZE);
        NvFp4TensorHost {
            rows: self.rows,
            cols: self.cols,
            global_scale: self.scales[expert],
            packed_e2m1: self.packed_e2m1[expert * exp_packed..(expert + 1) * exp_packed].to_vec(),
            block_scales_ue4m3: self.block_scales_ue4m3
                [expert * exp_scales..(expert + 1) * exp_scales]
                .to_vec(),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            16 + self.scales.len() * 4 + self.packed_e2m1.len() + self.block_scales_ue4m3.len(),
        );
        out.extend_from_slice(&NVFP4_MOE_MAGIC);
        out.extend_from_slice(&NVFP4_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.n_experts as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for &s in &self.scales {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out.extend_from_slice(&self.packed_e2m1);
        out.extend_from_slice(&self.block_scales_ue4m3);
        out
    }

    pub fn from_bytes(
        bytes: &[u8],
        n_experts: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        if n_experts == 0 || rows == 0 || cols == 0 || !cols.is_multiple_of(NVFP4_BLK_SIZE) {
            return Err(Error::Invalid("invalid NvFp4MoeTensorHost shape".into()));
        }
        let sc_bytes = n_experts * 4;
        let p_bytes = n_experts * rows * (cols / 2);
        let s_bytes = n_experts * rows * (cols / NVFP4_BLK_SIZE);
        let expected = 16 + sc_bytes + p_bytes + s_bytes;
        if bytes.len() != expected || bytes[0..4] != NVFP4_MOE_MAGIC {
            return Err(Error::Invalid("invalid NvFp4MoeTensorHost payload".into()));
        }
        let scales: Vec<f32> = bytes[16..16 + sc_bytes]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let packed_e2m1 = bytes[16 + sc_bytes..16 + sc_bytes + p_bytes].to_vec();
        let block_scales_ue4m3 = bytes[16 + sc_bytes + p_bytes..expected].to_vec();
        Ok(Self {
            n_experts,
            rows,
            cols,
            scales,
            packed_e2m1,
            block_scales_ue4m3,
        })
    }
}

/// Host encoder/decoder for `Codec::RouterFp16`: 10-bit-mantissa IEEE `f16` MoE router
/// (`[n_experts, d_model]`) with optional offline `ffn_norm * r1_signs` + `FWHT-256` folding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouterFp16Host {
    pub n_experts: usize,
    pub d_model: usize,
    pub weights_f16: Vec<u16>,
}

impl RouterFp16Host {
    /// Encodes `[n_experts, d_model]` router weights after optionally folding `ffn_norm`
    /// and `r1_signs` + `FWHT-256`.
    pub fn encode_folded(
        weights_f32: &[f32],
        n_experts: usize,
        d_model: usize,
        ffn_norm: Option<&[f32]>,
        r1_signs: Option<&[f32]>,
    ) -> Result<Self> {
        if n_experts < 8 || d_model == 0 || weights_f32.len() != n_experts * d_model {
            return Err(Error::Invalid(format!(
                "RouterFp16Host requires n_experts >= 8 and weights len == {n_experts}*{d_model}, got {}",
                weights_f32.len()
            )));
        }
        let mut folded = weights_f32.to_vec();
        if ffn_norm.is_some() || r1_signs.is_some() {
            fold_rmsnorm_and_r1_into_rows(&mut folded, d_model, ffn_norm, r1_signs)?;
        }
        let weights_f16 = folded
            .into_iter()
            .map(|v| f16::from_f32(v).to_bits())
            .collect();
        Ok(Self {
            n_experts,
            d_model,
            weights_f16,
        })
    }

    /// Direct un-folded `f32 -> f16` router encoding.
    pub fn quantize(weights_f32: &[f32], n_experts: usize, d_model: usize) -> Result<Self> {
        Self::encode_folded(weights_f32, n_experts, d_model, None, None)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.weights_f16.len() * 2);
        for &bits in &self.weights_f16 {
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8], n_experts: usize, d_model: usize) -> Result<Self> {
        let expected = n_experts
            .checked_mul(d_model)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| Error::Invalid("RouterFp16Host shape overflow".into()))?;
        if n_experts < 8 || d_model == 0 || bytes.len() != expected {
            return Err(Error::Invalid(format!(
                "RouterFp16Host::from_bytes len {} != expected {expected}",
                bytes.len()
            )));
        }
        let weights_f16 = bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        Ok(Self {
            n_experts,
            d_model,
            weights_f16,
        })
    }

    /// Computes exact `FP16 -> FP32` router logits `[n_experts]`.
    pub fn logits_ref(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.d_model, "RouterFp16Host x.len() != d_model");
        (0..self.n_experts)
            .map(|e| {
                let row = &self.weights_f16[e * self.d_model..(e + 1) * self.d_model];
                let mut acc = 0.0f32;
                for (&w_bits, &xv) in row.iter().zip(x) {
                    acc = f16::from_bits(w_bits).to_f32().mul_add(xv, acc);
                }
                acc
            })
            .collect()
    }

    /// Computes `[n_experts]` FP16 dot products, selects exact Top-8 experts (breaking ties
    /// by smaller expert index), and returns `(top8_ids, top8_normalized_softmax_weights)`.
    pub fn route_topk8_ref(&self, x: &[f32]) -> ([usize; 8], [f32; 8]) {
        let scores = self.logits_ref(x);
        let mut order: Vec<usize> = (0..self.n_experts).collect();
        order.sort_by(|&a, &b| {
            scores[b]
                .total_cmp(&scores[a])
                .then_with(|| a.cmp(&b))
        });
        let mut ids = [0usize; 8];
        let mut weights = [0.0f32; 8];
        let max_s = scores[order[0]];
        let mut sum_exp = 0.0f32;
        for i in 0..8 {
            ids[i] = order[i];
            let e_val = (scores[order[i]] - max_s).exp();
            weights[i] = e_val;
            sum_exp += e_val;
        }
        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.125 };
        for w in &mut weights {
            *w *= inv_sum;
        }
        (ids, weights)
    }
}

/// Host encoder/decoder for `Codec::LmHeadTwoStage`:
/// - Stage 1: Compact `NVFP4` (`0.5625 B/w`) coarse scan table across all `vocab_size` rows.
/// - Stage 2: Exact `FP16` (`Vec<u16>`) row table from which only `shortlist_k` (`256`)
///   candidate rows (`~1.0 MB/tok` at `d_model = 2048`) are fetched and re-scored per token!
#[derive(Clone, Debug, PartialEq)]
pub struct LmHeadTwoStageHost {
    pub vocab_size: usize,
    pub d_model: usize,
    pub coarse_nvfp4: NvFp4TensorHost,
    pub weights_f16: Vec<u16>,
}

impl LmHeadTwoStageHost {
    /// Encodes `[vocab_size, d_model]` LM head into Stage-1 `NVFP4` + Stage-2 `FP16`,
    /// optionally folding `final_norm` and `r1_signs` + `FWHT-256` beforehand.
    pub fn encode_folded(
        weights_f32: &[f32],
        vocab_size: usize,
        d_model: usize,
        final_norm: Option<&[f32]>,
        r1_signs: Option<&[f32]>,
    ) -> Result<Self> {
        if vocab_size == 0
            || d_model == 0
            || !d_model.is_multiple_of(NVFP4_BLK_SIZE)
            || weights_f32.len() != vocab_size * d_model
        {
            return Err(Error::Invalid(format!(
                "LmHeadTwoStageHost invalid shape {vocab_size}x{d_model} (len {})",
                weights_f32.len()
            )));
        }
        let mut work = weights_f32.to_vec();
        if final_norm.is_some() || r1_signs.is_some() {
            fold_rmsnorm_and_r1_into_rows(&mut work, d_model, final_norm, r1_signs)?;
        }
        let coarse_nvfp4 = NvFp4TensorHost::quantize(&work, vocab_size, d_model)?;
        let weights_f16: Vec<u16> = work
            .par_iter()
            .map(|&v| f16::from_f32(v).to_bits())
            .collect();
        Ok(Self {
            vocab_size,
            d_model,
            coarse_nvfp4,
            weights_f16,
        })
    }

    /// Direct un-folded `LmHeadTwoStageHost` encoding.
    pub fn quantize(weights_f32: &[f32], vocab_size: usize, d_model: usize) -> Result<Self> {
        Self::encode_folded(weights_f32, vocab_size, d_model, None, None)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let coarse_bytes = self.coarse_nvfp4.to_bytes();
        let f16_bytes_len = self.weights_f16.len() * 2;
        let pad = (16 - (coarse_bytes.len() % 16)) % 16;
        let mut out = Vec::with_capacity(16 + coarse_bytes.len() + pad + f16_bytes_len);
        out.extend_from_slice(&LM_TWO_STAGE_MAGIC);
        out.extend_from_slice(&NVFP4_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(coarse_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&coarse_bytes);
        out.resize(out.len() + pad, 0);
        for &bits in &self.weights_f16 {
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    pub fn from_bytes(bytes: &[u8], vocab_size: usize, d_model: usize) -> Result<Self> {
        if bytes.len() < 16 || bytes[0..4] != LM_TWO_STAGE_MAGIC {
            return Err(Error::Invalid("invalid LmHeadTwoStageHost magic".into()));
        }
        let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if ver != NVFP4_FORMAT_VERSION {
            return Err(Error::Invalid(format!(
                "unsupported LmHeadTwoStageHost version {ver}"
            )));
        }
        let coarse_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        if 16 + coarse_len > bytes.len() {
            return Err(Error::Invalid("truncated LmHeadTwoStageHost coarse table".into()));
        }
        let coarse_nvfp4 =
            NvFp4TensorHost::from_bytes(&bytes[16..16 + coarse_len], vocab_size, d_model)?;
        let pad = (16 - (coarse_len % 16)) % 16;
        let f16_start = 16 + coarse_len + pad;
        let f16_bytes_len = vocab_size
            .checked_mul(d_model)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| Error::Invalid("LmHeadTwoStageHost f16 size overflow".into()))?;
        if bytes.len() != f16_start + f16_bytes_len {
            return Err(Error::Invalid(format!(
                "LmHeadTwoStageHost::from_bytes len {} != expected {}",
                bytes.len(),
                f16_start + f16_bytes_len
            )));
        }
        let weights_f16 = bytes[f16_start..f16_start + f16_bytes_len]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        Ok(Self {
            vocab_size,
            d_model,
            coarse_nvfp4,
            weights_f16,
        })
    }

    /// Reference Two-Stage forward pass:
    /// 1. Screens all `vocab_size` rows using the compact `NVFP4` table.
    /// 2. Selects the top `shortlist_k` candidate indices (tie-broken by smaller index).
    /// 3. Computes exact `FP16` dot products ONLY on those `shortlist_k` rows, overwriting
    ///    their coarse scores while preserving Stage-1 coarse logits elsewhere.
    pub fn forward_two_stage_ref(&self, x: &[f32], shortlist_k: usize) -> Vec<f32> {
        assert_eq!(x.len(), self.d_model, "LmHeadTwoStageHost x.len() != d_model");
        let mut logits = self.coarse_nvfp4.reference_matvec(x, 0.0);
        let k = shortlist_k.min(self.vocab_size);
        if k == 0 {
            return logits;
        }

        let mut indices: Vec<usize> = (0..self.vocab_size).collect();
        if k < self.vocab_size {
            indices.select_nth_unstable_by(k - 1, |&a, &b| {
                logits[b]
                    .total_cmp(&logits[a])
                    .then_with(|| a.cmp(&b))
            });
        }
        for &v in &indices[..k] {
            let row = &self.weights_f16[v * self.d_model..(v + 1) * self.d_model];
            let mut acc = 0.0f32;
            for (&w_bits, &xv) in row.iter().zip(x) {
                acc = f16::from_bits(w_bits).to_f32().mul_add(xv, acc);
            }
            logits[v] = acc;
        }
        logits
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

    fn rand_uniform01(state: &mut u64) -> f32 {
        ((splitmix64(state) >> 40) as f32 + 0.5) / ((1u32 << 24) as f32)
    }

    fn rand_normal(state: &mut u64) -> f32 {
        let u1 = rand_uniform01(state).max(1e-7);
        let u2 = rand_uniform01(state);
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    fn sqnr_and_cosine(reference: &[f32], candidate: &[f32]) -> (f64, f64) {
        let mut ref_sq = 0.0f64;
        let mut err_sq = 0.0f64;
        let mut cand_sq = 0.0f64;
        let mut dot = 0.0f64;
        for (&r, &c) in reference.iter().zip(candidate) {
            let rf = f64::from(r);
            let cf = f64::from(c);
            let d = rf - cf;
            ref_sq += rf * rf;
            err_sq += d * d;
            cand_sq += cf * cf;
            dot += rf * cf;
        }
        let sqnr_db = 10.0 * (ref_sq / err_sq.max(1e-30)).log10();
        let cos = dot / (ref_sq * cand_sq).sqrt().max(1e-30);
        (sqnr_db, cos)
    }

    #[test]
    fn nvfp4_quantize_sqnr_above_20db_with_hadamard() {
        let rows = 128usize;
        let cols = 1024usize;
        let mut rng = 0x5041_4C49_544F_3230u64;

        // Synthesize realistic heavy-tailed weights (with 16x channel outliers) + RMSNorm + R_1 Hadamard.
        // Realistic transformer weights (Gaussian + moderate row/channel variation) + RMSNorm + R_1 Hadamard,
        // tested against heavy-tailed activations with 40x massive outlier channels (Qwen3/Llama regime).
        let mut w_orig = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let row_boost = 0.8 + 0.4 * ((r as f32 * 0.13).cos());
            for c in 0..cols {
                w_orig[r * cols + c] = rand_normal(&mut rng) * 0.03 * row_boost;
            }
        }
        let gamma: Vec<f32> = (0..cols)
            .map(|c| if c % 97 == 0 { 3.5 } else { 0.75 + 0.5 * ((c as f32 * 0.1).sin()) })
            .collect();
        let r1_signs: Vec<f32> = (0..cols)
            .map(|_| if splitmix64(&mut rng) & 1 == 0 { 1.0 } else { -1.0 })
            .collect();

        let mut w_folded = w_orig.clone();
        fold_rmsnorm_and_r1_into_rows(&mut w_folded, cols, Some(&gamma), Some(&r1_signs)).unwrap();

        let q = NvFp4TensorHost::quantize(&w_folded, rows, cols).unwrap();
        let roundtrip = NvFp4TensorHost::from_bytes(&q.to_bytes(), rows, cols).unwrap();
        assert_eq!(q, roundtrip);

        let deq = q.dequantize();
        let (w_sqnr_db, w_cos) = sqnr_and_cosine(&w_folded, &deq);
        println!("NVFP4 Hadamard weight reconstruction: SQNR = {w_sqnr_db:.2} dB, cos = {w_cos:.6}");
        assert!(
            w_sqnr_db > 20.0,
            "expected weight SQNR > 20.0 dB (gate > 19.5 dB), got {w_sqnr_db:.2} dB"
        );
        assert!(w_cos > 0.994, "expected weight cosine > 0.994, got {w_cos:.6}");

        // Verify folded matvec invariance + matvec SQNR against exact F32 (W * diag(gamma) * x)
        // under severe 40x activation outlier channels!
        let x: Vec<f32> = (0..cols)
            .map(|c| rand_normal(&mut rng) * if c % 53 == 0 { 40.0 } else if c % 29 == 0 { 8.0 } else { 1.0 })
            .collect();
        let y_exact: Vec<f32> = (0..rows)
            .map(|r| {
                (0..cols)
                    .map(|c| w_orig[r * cols + c] * gamma[c] * x[c])
                    .sum()
            })
            .collect();
        let mut x_rot = x.clone();
        apply_r1_rotation(&mut x_rot, cols, &r1_signs).unwrap();
        let y_folded_f32: Vec<f32> = (0..rows)
            .map(|r| (0..cols).map(|c| w_folded[r * cols + c] * x_rot[c]).sum())
            .collect();
        for (&a, &b) in y_exact.iter().zip(&y_folded_f32) {
            assert!((a - b).abs() < 1e-3, "R_1 folding mismatch: {a} vs {b}");
        }

        let y_nvfp4 = q.reference_matvec(&x_rot, 0.0);
        let (mv_sqnr_db, mv_cos) = sqnr_and_cosine(&y_exact, &y_nvfp4);
        println!("NVFP4 Hadamard matvec vs exact F32: SQNR = {mv_sqnr_db:.2} dB, cos = {mv_cos:.6}");
        assert!(
            mv_sqnr_db > 19.5,
            "expected matvec SQNR > 19.5 dB, got {mv_sqnr_db:.2} dB"
        );
        assert!(mv_cos > 0.994, "expected matvec cos > 0.994, got {mv_cos:.6}");

        // Also check Block-TEAL calibration quantiles on 16 activation vectors.
        let acts: Vec<f32> = (0..16 * cols).map(|_| rand_normal(&mut rng)).collect();
        let th = calibrate_block_teal_thresholds(&acts, cols);
        let total_blks = acts.len() / NVFP4_BLK_SIZE;
        for (&target, &thresh) in [0.25f64, 0.40, 0.50, 0.60].iter().zip(&th) {
            let skipped = acts
                .chunks_exact(NVFP4_BLK_SIZE)
                .filter(|b| {
                    let rms = (b.iter().map(|v| v * v).sum::<f32>() / 16.0).sqrt();
                    rms < thresh
                })
                .count();
            let actual = skipped as f64 / total_blks as f64;
            assert!(
                (actual - target).abs() < 0.015,
                "Block-TEAL target {target} vs actual {actual}"
            );
        }
    }

    /// Reference value from the format definition, independent of the module's tables.
    fn minifloat(code: u8, exp_bits: u32, man_bits: u32) -> f64 {
        let bias = (1i32 << (exp_bits - 1)) - 1;
        let man = f64::from(code & ((1 << man_bits) - 1)) / f64::from(1u32 << man_bits);
        let exp = i32::from(code >> man_bits) & ((1 << exp_bits) - 1);
        if exp == 0 {
            man * 2f64.powi(1 - bias)
        } else {
            (1.0 + man) * 2f64.powi(exp - bias)
        }
    }

    #[test]
    fn every_e2m1_code_and_ue4m3_scale_decodes_to_the_format_value() {
        for code in 0u8..16 {
            let mag = minifloat(code & 7, 2, 1);
            let want = if code & 8 != 0 { -mag } else { mag };
            assert_eq!(f64::from(decode_e2m1(code)), want, "e2m1 {code}");
            assert_eq!(decode_e2m1(code).is_sign_negative(), code & 8 != 0);
            assert_eq!(f64::from(E2M1_DOUBLED[code as usize]), 2.0 * want);
        }
        for code in 0u8..=0x7E {
            assert_eq!(f64::from(decode_ue4m3(code)), minifloat(code, 4, 3), "ue4m3 {code}");
        }
    }

    fn q6k_decode(bytes: &[u8], cols: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; cols];
        for (b, o) in bytes
            .chunks_exact(Q6K_SUPERBLOCK_BYTES)
            .zip(out.chunks_exact_mut(Q6K_SUPERBLOCK))
        {
            crate::gguf::decode(14, b, o);
        }
        out
    }

    fn nvfp4_decode(nibbles: &[u8], scales: &[u8], gs: f32) -> Vec<f32> {
        (0..nibbles.len() * 2)
            .map(|i| {
                decode_e2m1(nibbles[i / 2] >> (4 * (i % 2))) * (decode_ue4m3(scales[i / 16]) * gs)
            })
            .collect()
    }

    #[test]
    fn q6k_repack_is_exact_for_every_code_and_scale() {
        // Each normal scale with all 16 codes; a power-of-two global scale keeps f16 exact.
        let gs = 2.0f32.powi(-9);
        let nibbles: Vec<u8> = (0..128u32)
            .map(|i| {
                let (lo, hi) = (2 * i + i / 8, 2 * i + 1 + i / 8);
                ((lo % 16) | ((hi % 16) << 4)) as u8
            })
            .collect();
        for s in 0u8..=0x7E {
            let mut scales = [s; 16];
            // A neighbour one binade away exercises the shared integer grid.
            scales[5] = (s + 8).min(0x7E);
            let mut out = vec![0u8; Q6K_SUPERBLOCK_BYTES];
            nvfp4_row_to_q6k(&nibbles, &scales, gs, &mut out).unwrap();
            assert_eq!(q6k_decode(&out, 256), nvfp4_decode(&nibbles, &scales, gs), "scale {s:#x}");
        }
    }

    #[test]
    fn q6k_repack_bounds_error_on_wide_scale_ranges_and_zero_blocks() {
        let nibbles = [0x7Fu8; 128];
        let mut scales = [0x7Eu8; 16];
        scales[3] = 0;
        scales[9] = 0x21;
        scales[12] = 0x43;
        let mut out = vec![0u8; Q6K_SUPERBLOCK_BYTES];
        nvfp4_row_to_q6k(&nibbles, &scales, 0.0002, &mut out).unwrap();
        let want = nvfp4_decode(&nibbles, &scales, 0.0002);
        let peak = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        for (g, w) in q6k_decode(&out, 256).iter().zip(&want) {
            assert!((g - w).abs() <= peak / 200.0, "{g} vs {w}");
        }
        nvfp4_row_to_q6k(&nibbles, &[0; 16], 0.0002, &mut out).unwrap();
        assert!(q6k_decode(&out, 256).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn q6k_repack_rejects_bad_rows() {
        let mut out = vec![0u8; Q6K_SUPERBLOCK_BYTES];
        assert!(nvfp4_row_to_q6k(&[0; 128], &[0x7F; 16], 1.0, &mut out).is_err());
        assert!(nvfp4_row_to_q6k(&[0; 128], &[0x40; 16], f32::NAN, &mut out).is_err());
        assert!(nvfp4_row_to_q6k(&[0; 128], &[0x08; 16], 1e-9, &mut out).is_err());
        assert!(nvfp4_row_to_q6k(&[0; 64], &[0x40; 8], 1.0, &mut out).is_err());
        assert!(nvfp4_row_to_q6k(&[0; 128], &[0x40; 15], 1.0, &mut out).is_err());

        // A single tiny outlier scale in a normal superblock rounds cleanly instead of
        // forcing a subnormal f16 superblock scale.
        let mut mixed = [0x48u8; 16];
        mixed[0] = 0x08;
        nvfp4_row_to_q6k(&[0x32; 128], &mixed, 0.0002, &mut out).unwrap();
    }

    #[test]
    fn native_superblocks_round_trip_the_checkpoint_codes() {
        let (rows, width) = (3usize, 512usize);
        let nibbles: Vec<u8> = (0..rows * width / 2).map(|i| (i * 37 + i / 9) as u8).collect();
        let scales: Vec<u8> = (0..rows * width / 16).map(|i| (i % 0x7F) as u8).collect();
        let gs = 0.000_217_982_7f32;
        let row_bytes = width / 256 * NVFP4_SUPERBLOCK_BYTES;
        let mut packed = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            nvfp4_row_to_superblocks(
                &nibbles[r * width / 2..(r + 1) * width / 2],
                &scales[r * width / 16..(r + 1) * width / 16],
                gs,
                &mut packed[r * row_bytes..(r + 1) * row_bytes],
            )
            .unwrap();
        }
        let planes = superblocks_to_planes(&packed, width, rows).unwrap();
        assert_eq!(planes[..nibbles.len()], nibbles[..]);
        assert_eq!(planes[nibbles.len()..nibbles.len() + scales.len()], scales[..]);
        assert_eq!(planes[nibbles.len() + scales.len()..], gs.to_le_bytes());
        let (block, size, _) = crate::gguf::layout(crate::gguf::NVFP4_KIND).unwrap();
        let mut decoded = vec![0.0f32; rows * width];
        for (b, o) in packed.chunks_exact(size).zip(decoded.chunks_exact_mut(block)) {
            assert!(crate::gguf::finite_packed(crate::gguf::NVFP4_KIND, b));
            crate::gguf::decode(crate::gguf::NVFP4_KIND, b, o);
        }
        assert_eq!(decoded, nvfp4_decode(&nibbles, &scales, gs));
        let last = packed.len() - 1;
        packed[last] ^= 1;
        assert!(superblocks_to_planes(&packed, width, rows).is_err());
    }
}

