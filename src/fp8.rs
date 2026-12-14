//! Native 128×128 block-FP8 (`E4M3FN` + per-block `f32` `weight_scale_inv`) storage codec
//! and GPU planar repacker (`FP8_BLOCK128_KIND = 151`).
//!
//! Each GGUF row superblock stores `FP8_BLOCK = 128` raw OCP/IEEE `E4M3FN` `u8` codes
//! followed by a 4-byte little-endian `f32` `weight_scale_inv` (`FP8_BLOCK_BYTES = 132`).
//! For GPU upload, [`superblocks_to_planes`] separates a `[rows, width]` matrix into:
//! - Plane 0 (`0..codes_bytes`): contiguous raw `u8` E4M3FN codes `[rows, width]`.
//! - Plane 1 (`scales_offset..total_bytes`, 16-byte aligned): contiguous little-endian `f32`
//!   block scales `[rows.div_ceil(128), width / 128]`.

use crate::{Error, Result};
use rayon::prelude::*;

/// Elements per `FP8_B128` row superblock (matches Hugging Face 128×128 `weight_block_size`).
pub const FP8_BLOCK: usize = 128;

/// Bytes per `FP8_B128` row superblock: 128 raw `E4M3FN` bytes + 4-byte LE `f32` `weight_scale_inv`.
pub const FP8_BLOCK_BYTES: usize = 132;

/// Decodes an OCP/IEEE FP8 `E4M3FN` byte to `f32`.
///
/// - `0x7f` and `0xff` decode to `f32::NAN`.
/// - `exp == 0` decodes as subnormal `(-1)^s * 2^-6 * (mant / 8)` (preserving `-0.0` for `0x80`).
/// - `exp > 0` decodes as normal `(-1)^s * 2^(exp - 7) * (1 + mant / 8)` (max magnitude `448.0`).
#[inline]
pub fn e4m3_to_f32(bits: u8) -> f32 {
    let abs = bits & 0x7f;
    if abs == 0x7f {
        return f32::NAN;
    }
    let sign = bits & 0x80;
    let exp = abs >> 3;
    let mant = abs & 0x07;
    let mag = if exp == 0 {
        f32::from(mant) * (1.0 / 512.0)
    } else {
        // IEEE f32 bias is 127, E4M3 bias is 7 -> f32_exp = exp + 120 (121..=135, always normal).
        f32::from_bits(((u32::from(exp) + 120) << 23) | (u32::from(mant) << 20))
    };
    if sign != 0 { -mag } else { mag }
}

/// Returns `true` if `codes` contains any `E4M3FN` NaN byte (`0x7f` or `0xff`).
#[inline]
fn has_e4m3_nan(codes: &[u8]) -> bool {
    let (chunks, rem) = codes.as_chunks::<8>();
    let mut bad = 0u64;
    for chunk in chunks {
        let w = u64::from_le_bytes(*chunk);
        // For each byte lane, (b & 0x7f) + 1 sets bit 7 iff (b & 0x7f) == 0x7f, with no carry across lanes.
        bad |= ((w & 0x7f7f_7f7f_7f7f_7f7fu64) + 0x0101_0101_0101_0101u64)
            & 0x8080_8080_8080_8080u64;
    }
    if bad != 0 {
        return true;
    }
    rem.iter().any(|&b| (b & 0x7f) == 0x7f)
}

#[inline]
fn block_scale(bytes: &[u8]) -> f32 {
    f32::from_le_bytes([bytes[128], bytes[129], bytes[130], bytes[131]])
}

/// Returns `true` iff a single 132-byte `FP8_B128` block has no `E4M3FN` NaN codes and a finite `f32` scale.
#[inline]
pub fn block_finite(bytes: &[u8]) -> bool {
    bytes.len() == FP8_BLOCK_BYTES
        && block_scale(bytes).is_finite()
        && !has_e4m3_nan(&bytes[..FP8_BLOCK])
}

/// Validates that every 132-byte `FP8_B128` block in `bytes` has no `E4M3FN` NaN codes
/// (`(b & 0x7f) != 0x7f`) and a finite `f32` scale.
pub fn validate_fp8_bytes(bytes: &[u8]) -> Result<()> {
    if !bytes.len().is_multiple_of(FP8_BLOCK_BYTES) {
        return Err(Error::Invalid(format!(
            "FP8_B128 payload len {} is not a multiple of {FP8_BLOCK_BYTES}",
            bytes.len()
        )));
    }
    for (idx, blk) in bytes.chunks_exact(FP8_BLOCK_BYTES).enumerate() {
        if !block_finite(blk) {
            return Err(Error::Invalid(format!(
                "FP8_B128 block {idx} contains non-finite scale or E4M3 NaN code"
            )));
        }
    }
    Ok(())
}

/// Decodes one 132-byte `FP8_B128` block into 128 `f32` weights (`e4m3_to_f32(q) * scale`).
pub fn decode_block(bytes: &[u8], output: &mut [f32]) -> Result<()> {
    if bytes.len() != FP8_BLOCK_BYTES || output.len() != FP8_BLOCK {
        return Err(Error::Invalid(format!(
            "FP8_B128 decode_block expects {FP8_BLOCK_BYTES} input bytes and {FP8_BLOCK} output floats, got {} and {}",
            bytes.len(),
            output.len()
        )));
    }
    let scale = block_scale(bytes);
    for (&q, dst) in bytes[..FP8_BLOCK].iter().zip(output.iter_mut()) {
        *dst = e4m3_to_f32(q) * scale;
    }
    Ok(())
}

/// Packs one raw `E4M3FN` row (`cols` bytes, multiple of 128) and its `cols / 128` `f32` block scales
/// directly into `FP8_B128` superblocks (`[e4m3_128, scale.to_le_bytes()]`) with zero float conversion.
pub fn encode_row_from_raw(e4m3_row: &[u8], block_scales: &[f32], dst: &mut [u8]) -> Result<()> {
    if e4m3_row.is_empty() || !e4m3_row.len().is_multiple_of(FP8_BLOCK) {
        return Err(Error::Invalid(format!(
            "FP8_B128 encode_row_from_raw requires non-zero cols multiple of {FP8_BLOCK}, got {}",
            e4m3_row.len()
        )));
    }
    let blocks = e4m3_row.len() / FP8_BLOCK;
    if block_scales.len() != blocks || dst.len() != blocks * FP8_BLOCK_BYTES {
        return Err(Error::Invalid(format!(
            "FP8_B128 encode_row_from_raw size mismatch: {} cols, {} scales, {} dst bytes",
            e4m3_row.len(),
            block_scales.len(),
            dst.len()
        )));
    }
    if has_e4m3_nan(e4m3_row) {
        return Err(Error::Invalid(
            "FP8_B128 encode_row_from_raw encountered E4M3 NaN code (0x7f/0xff)".into(),
        ));
    }
    if block_scales.iter().any(|s| !s.is_finite()) {
        return Err(Error::Invalid(
            "FP8_B128 encode_row_from_raw encountered non-finite block scale".into(),
        ));
    }
    for ((codes, &scale), out) in e4m3_row
        .chunks_exact(FP8_BLOCK)
        .zip(block_scales.iter())
        .zip(dst.chunks_exact_mut(FP8_BLOCK_BYTES))
    {
        out[..FP8_BLOCK].copy_from_slice(codes);
        out[FP8_BLOCK..FP8_BLOCK_BYTES].copy_from_slice(&scale.to_le_bytes());
    }
    Ok(())
}

/// Computes the GPU planar byte layout `(codes_bytes, scales_offset, total_bytes)` for a
/// `[rows, width]` `FP8_B128` matrix.
///
/// - Plane 0 (`0..codes_bytes`): contiguous raw `u8` E4M3FN matrix `[rows, width]`.
/// - `scales_offset`: `codes_bytes.next_multiple_of(16)` (16-byte aligned).
/// - Plane 1 (`scales_offset..total_bytes`): contiguous LE `f32` scales `[rows.div_ceil(128), width / 128]`.
pub fn fp8_planes_layout(width: usize, rows: usize) -> Result<(usize, usize, usize)> {
    if rows == 0 || width == 0 || !width.is_multiple_of(FP8_BLOCK) {
        return Err(Error::Invalid(format!(
            "FP8_B128 planar layout requires rows > 0 and width > 0 multiple of {FP8_BLOCK}, got {rows}x{width}"
        )));
    }
    let codes_bytes = rows
        .checked_mul(width)
        .ok_or_else(|| Error::Invalid("FP8_B128 codes plane size overflow".into()))?;
    let scales_offset = codes_bytes
        .checked_next_multiple_of(16)
        .ok_or_else(|| Error::Invalid("FP8_B128 scales_offset alignment overflow".into()))?;
    let scale_rows = rows.div_ceil(FP8_BLOCK);
    let scale_cols = width / FP8_BLOCK;
    let scales_bytes = scale_rows
        .checked_mul(scale_cols)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| Error::Invalid("FP8_B128 scales plane size overflow".into()))?;
    let total_bytes = scales_offset
        .checked_add(scales_bytes)
        .ok_or_else(|| Error::Invalid("FP8_B128 total planar size overflow".into()))?;
    Ok((codes_bytes, scales_offset, total_bytes))
}

/// Repacks row-major `FP8_B128` GGUF superblocks into the 2-plane GPU device layout described by
/// [`fp8_planes_layout`].
///
/// Verifies that every block has no E4M3 NaN codes, a finite `f32` scale, and that every row
/// within each 128-row group `[g * 128 .. min((g + 1) * 128, rows)]` shares the exact same `f32`
/// scale bit pattern (`to_bits()`) for each `kb in 0..(width / 128)`.
pub fn superblocks_to_planes(raw: &[u8], width: usize, rows: usize) -> Result<Vec<u8>> {
    let (codes_bytes, scales_offset, total_bytes) = fp8_planes_layout(width, rows)?;
    let scale_cols = width / FP8_BLOCK;
    let row_sb_bytes = scale_cols
        .checked_mul(FP8_BLOCK_BYTES)
        .ok_or_else(|| Error::Invalid("FP8_B128 row byte size overflow".into()))?;
    let expected_raw = rows
        .checked_mul(row_sb_bytes)
        .ok_or_else(|| Error::Invalid("FP8_B128 raw byte size overflow".into()))?;
    if raw.len() != expected_raw {
        return Err(Error::Invalid(format!(
            "FP8_B128 matrix {rows}x{width} expects {expected_raw} raw bytes, got {}",
            raw.len()
        )));
    }

    let mut out = vec![0u8; total_bytes];
    let (codes_and_pad, scales_plane) = out.split_at_mut(scales_offset);
    let codes_plane = &mut codes_and_pad[..codes_bytes];

    let group_codes_bytes = FP8_BLOCK * width;
    let group_scale_bytes = scale_cols * 4;
    let group_raw_bytes = FP8_BLOCK * row_sb_bytes;

    let process_group =
        |(g, ((c_grp, s_grp), r_grp)): (usize, ((&mut [u8], &mut [u8]), &[u8]))| -> Result<()> {
            let r_start = g * FP8_BLOCK;
            let grp_rows = r_grp.len() / row_sb_bytes;
            for local_r in 0..grp_rows {
                let r = r_start + local_r;
                let src_row = &r_grp[local_r * row_sb_bytes..(local_r + 1) * row_sb_bytes];
                let dst_row = &mut c_grp[local_r * width..(local_r + 1) * width];
                for kb in 0..scale_cols {
                    let blk = &src_row[kb * FP8_BLOCK_BYTES..(kb + 1) * FP8_BLOCK_BYTES];
                    if !block_finite(blk) {
                        return Err(Error::Invalid(format!(
                            "FP8_B128 non-finite scale or E4M3 NaN code at row {r}, k-block {kb}"
                        )));
                    }
                    dst_row[kb * FP8_BLOCK..(kb + 1) * FP8_BLOCK]
                        .copy_from_slice(&blk[..FP8_BLOCK]);
                    let sb = &blk[FP8_BLOCK..FP8_BLOCK_BYTES];
                    let dst_s = &mut s_grp[kb * 4..(kb + 1) * 4];
                    if local_r == 0 {
                        dst_s.copy_from_slice(sb);
                    } else if dst_s != sb {
                        let expected = f32::from_le_bytes([dst_s[0], dst_s[1], dst_s[2], dst_s[3]]);
                        let got = f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]);
                        return Err(Error::Invalid(format!(
                            "FP8_B128 scale mismatch in 128-row group {g} (row {r} vs row {r_start}), k-block {kb}: expected {expected} ({:#010x}), got {got} ({:#010x})",
                            expected.to_bits(),
                            got.to_bits()
                        )));
                    }
                }
            }
            Ok(())
        };

    if rows >= 256 {
        codes_plane
            .par_chunks_mut(group_codes_bytes)
            .zip(scales_plane.par_chunks_exact_mut(group_scale_bytes))
            .zip(raw.par_chunks(group_raw_bytes))
            .enumerate()
            .try_for_each(process_group)?;
    } else {
        codes_plane
            .chunks_mut(group_codes_bytes)
            .zip(scales_plane.chunks_exact_mut(group_scale_bytes))
            .zip(raw.chunks(group_raw_bytes))
            .enumerate()
            .try_for_each(process_group)?;
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    /// Independent reference matching `src/hub/safetensors.rs::decode_e4m3fn`.
    fn ref_safetensors_e4m3fn(x: u8) -> f32 {
        let v = u16::from(x & 0x7f);
        let sign_bit = u16::from((x >> 7) & 1) << 15;
        let u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
        f16::from_bits(u).to_f32() * 256.0
    }

    #[test]
    fn e4m3_to_f32_exact_ocp_and_matches_safetensors_bit_for_bit() {
        // Explicit spot checks: +0, -0, min subnormal, max subnormal, 1.0, max normal 448, -448, NaNs.
        assert_eq!(e4m3_to_f32(0x00).to_bits(), 0.0f32.to_bits());
        assert_eq!(e4m3_to_f32(0x80).to_bits(), (-0.0f32).to_bits());
        assert_eq!(e4m3_to_f32(0x01), 1.0 / 512.0);
        assert_eq!(e4m3_to_f32(0x81), -1.0 / 512.0);
        assert_eq!(e4m3_to_f32(0x07), 7.0 / 512.0);
        assert_eq!(e4m3_to_f32(0x08), 1.0 / 64.0);
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(e4m3_to_f32(0xb8), -1.0);
        assert_eq!(e4m3_to_f32(0x7e), 448.0);
        assert_eq!(e4m3_to_f32(0xfe), -448.0);
        assert!(e4m3_to_f32(0x7f).is_nan());
        assert!(e4m3_to_f32(0xff).is_nan());

        // Exhaustive check across all 256 codes against both formula and safetensors decoder.
        for code in 0u8..=255 {
            let got = e4m3_to_f32(code);
            let st = ref_safetensors_e4m3fn(code);
            if (code & 0x7f) == 0x7f {
                assert!(got.is_nan(), "expected NaN for {code:#04x}");
                assert!(st.is_nan(), "expected safetensors NaN for {code:#04x}");
                continue;
            }
            let exp = i32::from((code >> 3) & 0x0f);
            let mant = f32::from(code & 0x07) / 8.0;
            let mag = if exp == 0 {
                mant * 2f32.powi(-6)
            } else {
                (1.0 + mant) * 2f32.powi(exp - 7)
            };
            let want = if code & 0x80 != 0 { -mag } else { mag };
            assert_eq!(got.to_bits(), want.to_bits(), "formula mismatch at {code:#04x}");
            assert_eq!(got.to_bits(), st.to_bits(), "safetensors mismatch at {code:#04x}");
        }
    }

    #[test]
    fn encode_row_from_raw_and_decode_block_roundtrip_exact() {
        let cols = 256usize;
        // Cycle through all valid non-NaN E4M3 codes.
        let e4m3_row: Vec<u8> = (0..cols)
            .map(|i| {
                let b = (i as u8).wrapping_mul(3).wrapping_add(1);
                if (b & 0x7f) == 0x7f { b - 1 } else { b }
            })
            .collect();
        let scales = [0.125f32, 0.031_25f32];
        let mut packed = vec![0u8; 2 * FP8_BLOCK_BYTES];
        encode_row_from_raw(&e4m3_row, &scales, &mut packed).unwrap();
        validate_fp8_bytes(&packed).unwrap();

        let mut decoded = vec![0.0f32; cols];
        for kb in 0..2 {
            decode_block(
                &packed[kb * FP8_BLOCK_BYTES..(kb + 1) * FP8_BLOCK_BYTES],
                &mut decoded[kb * FP8_BLOCK..(kb + 1) * FP8_BLOCK],
            )
            .unwrap();
        }
        for c in 0..cols {
            let want = e4m3_to_f32(e4m3_row[c]) * scales[c / FP8_BLOCK];
            assert_eq!(decoded[c].to_bits(), want.to_bits(), "col {c}");
        }

        // Reject NaN code and non-finite scale.
        let mut bad_code = e4m3_row.clone();
        bad_code[13] = 0x7f;
        assert!(encode_row_from_raw(&bad_code, &scales, &mut packed).is_err());
        bad_code[13] = 0xff;
        assert!(encode_row_from_raw(&bad_code, &scales, &mut packed).is_err());
        assert!(encode_row_from_raw(&e4m3_row, &[f32::INFINITY, 1.0], &mut packed).is_err());
        assert!(encode_row_from_raw(&e4m3_row, &[f32::NAN, 1.0], &mut packed).is_err());
    }

    #[test]
    fn superblocks_to_planes_layout_alignment_and_mismatch_rejection() {
        // Non-multiple-of-128 rows (130 -> 2 scale rows) and 256 cols (2 scale cols).
        let rows = 130usize;
        let width = 256usize;
        let (codes_bytes, scales_offset, total_bytes) = fp8_planes_layout(width, rows).unwrap();
        assert_eq!(codes_bytes, rows * width);
        assert_eq!(scales_offset % 16, 0);
        assert_eq!(scales_offset, (rows * width).next_multiple_of(16));
        assert_eq!(total_bytes, scales_offset + 2 * 2 * 4);

        // Also test a shape where rows*width is NOT 16-byte aligned? (width % 128 == 0 so rows*width is always % 128 == 0 % 16 == 0).
        let group_scales = [[0.25f32, 0.5f32], [0.75f32, 1.25f32]];
        let scale_cols = width / FP8_BLOCK;
        let row_sb_bytes = scale_cols * FP8_BLOCK_BYTES;
        let mut raw = vec![0u8; rows * row_sb_bytes];
        let mut expected_codes = vec![0u8; rows * width];
        for r in 0..rows {
            let g = r / FP8_BLOCK;
            for c in 0..width {
                let mut code = ((r * 7 + c * 3) & 0xff) as u8;
                if (code & 0x7f) == 0x7f {
                    code ^= 0x01;
                }
                expected_codes[r * width + c] = code;
            }
            encode_row_from_raw(
                &expected_codes[r * width..(r + 1) * width],
                &group_scales[g],
                &mut raw[r * row_sb_bytes..(r + 1) * row_sb_bytes],
            )
            .unwrap();
        }

        let planes = superblocks_to_planes(&raw, width, rows).unwrap();
        assert_eq!(planes.len(), total_bytes);
        assert_eq!(&planes[..codes_bytes], &expected_codes[..]);
        let scales_out: Vec<f32> = planes[scales_offset..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(scales_out, vec![0.25, 0.5, 0.75, 1.25]);

        // Perturb a scale in row 5 (same group 0 as row 0) -> must error with clear message!
        let mut bad_raw = raw.clone();
        let bad_off = 5 * row_sb_bytes + FP8_BLOCK;
        bad_raw[bad_off..bad_off + 4].copy_from_slice(&0.30f32.to_le_bytes());
        let err = superblocks_to_planes(&bad_raw, width, rows).unwrap_err();
        assert!(
            err.to_string().contains("scale mismatch"),
            "unexpected error: {err}"
        );

        // Inject an E4M3 NaN code -> must error!
        let mut nan_raw = raw.clone();
        nan_raw[row_sb_bytes + 42] = 0xff;
        assert!(superblocks_to_planes(&nan_raw, width, rows).is_err());

        // Bad dimensions -> must error!
        assert!(fp8_planes_layout(100, 128).is_err());
        assert!(fp8_planes_layout(128, 0).is_err());
    }
}
