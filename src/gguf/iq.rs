//! CPU dequantization of the ggml i-quant ("IQ") block formats used by the
//! unsloth `UD-IQ*` and AtomicChat `AD-IQ*` GGUFs: IQ2_XXS, IQ2_XS, IQ3_S,
//! IQ1_S and IQ1_M. Each function decodes one 256-element super-block and
//! follows ggml's `dequantize_row_*` (`ggml-quants.c`, MIT License) exactly.

use super::half;
use super::iq_tables::{IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
use half::f16;

pub(crate) const IQ2_XXS: u32 = 16;
pub(crate) const IQ2_XS: u32 = 17;
pub(crate) const IQ1_S: u32 = 19;
pub(crate) const IQ3_S: u32 = 21;
pub(crate) const IQ1_M: u32 = 29;

/// `(block_elements, block_bytes, label)` for the IQ kinds, `None` otherwise.
pub(crate) fn layout(kind: u32) -> Option<(usize, usize, &'static str)> {
    match kind {
        IQ2_XXS => Some((256, 66, "IQ2_XXS")),
        IQ2_XS => Some((256, 74, "IQ2_XS")),
        IQ1_S => Some((256, 50, "IQ1_S")),
        IQ3_S => Some((256, 110, "IQ3_S")),
        IQ1_M => Some((256, 56, "IQ1_M")),
        _ => None,
    }
}

const IQ1S_DELTA: f32 = 0.125;

#[inline(always)]
fn u16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

#[inline(always)]
fn grid_byte_u64(grid: u64, j: usize) -> u8 {
    (grid >> (8 * j)) as u8
}

#[inline(always)]
fn sign(signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 }
}

/// IQ1_M super-block scale bits, reassembled from the top nibble of each
/// of the four 16-bit scale words.
pub(crate) fn iq1m_scale_bits(bytes: &[u8]) -> u16 {
    let sc = |i: usize| u16_at(bytes, 48 + 2 * i);
    (sc(0) >> 12) | ((sc(1) >> 8) & 0x00f0) | ((sc(2) >> 4) & 0x0f00) | (sc(3) & 0xf000)
}

/// Decodes one 256-element IQ super-block into `out`.
pub(crate) fn decode(kind: u32, bytes: &[u8], out: &mut [f32]) {
    match kind {
        IQ2_XXS => decode_iq2_xxs(bytes, out),
        IQ2_XS => decode_iq2_xs(bytes, out),
        IQ3_S => decode_iq3_s(bytes, out),
        IQ1_S => decode_iq1_s(bytes, out),
        IQ1_M => decode_iq1_m(bytes, out),
        _ => unreachable!("not an IQ kind: {kind}"),
    }
}

fn decode_iq2_xxs(bytes: &[u8], out: &mut [f32]) {
    let d = half(bytes, 0);
    for ib32 in 0..8 {
        let base = 2 + 8 * ib32;
        let grid_idx = &bytes[base..base + 4];
        let aux1 = u32::from_le_bytes(bytes[base + 4..base + 8].try_into().expect("4 bytes"));
        let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[usize::from(grid_idx[l])];
            let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            let dst = &mut out[ib32 * 32 + l * 8..ib32 * 32 + l * 8 + 8];
            for (j, v) in dst.iter_mut().enumerate() {
                *v = db * f32::from(grid_byte_u64(grid, j)) * sign(signs, j);
            }
        }
    }
}

fn decode_iq2_xs(bytes: &[u8], out: &mut [f32]) {
    let d = half(bytes, 0);
    for ib32 in 0..8 {
        let scale = bytes[66 + ib32];
        let db = [
            d * (0.5 + f32::from(scale & 0x0f)) * 0.25,
            d * (0.5 + f32::from(scale >> 4)) * 0.25,
        ];
        for l in 0..4 {
            let q = u16_at(bytes, 2 + 2 * (4 * ib32 + l));
            let grid = IQ2XS_GRID[usize::from(q & 511)];
            let signs = KSIGNS_IQ2XS[usize::from(q >> 9)];
            let dst = &mut out[ib32 * 32 + l * 8..ib32 * 32 + l * 8 + 8];
            for (j, v) in dst.iter_mut().enumerate() {
                *v = db[l / 2] * f32::from(grid_byte_u64(grid, j)) * sign(signs, j);
            }
        }
    }
}

fn decode_iq3_s(bytes: &[u8], out: &mut [f32]) {
    const QS: usize = 2;
    const QH: usize = 66;
    const SIGNS: usize = 74;
    const SCALES: usize = 106;
    let d = half(bytes, 0);
    let mut y = 0usize;
    for ib64 in 0..4 {
        let scale = bytes[SCALES + ib64];
        for half_idx in 0..2 {
            let ib32 = 2 * ib64 + half_idx;
            let db = d * f32::from(1 + 2 * ((scale >> (4 * half_idx)) & 0x0f));
            let qs = &bytes[QS + 8 * ib32..QS + 8 * ib32 + 8];
            let qh = u16::from(bytes[QH + ib32]);
            let signs = &bytes[SIGNS + 4 * ib32..SIGNS + 4 * ib32 + 4];
            for l in 0..4 {
                let i1 = usize::from(qs[2 * l]) | usize::from((qh << (8 - 2 * l)) & 256);
                let i2 = usize::from(qs[2 * l + 1]) | usize::from((qh << (7 - 2 * l)) & 256);
                let (g1, g2) = (IQ3S_GRID[i1], IQ3S_GRID[i2]);
                for j in 0..4 {
                    out[y + j] = db * f32::from((g1 >> (8 * j)) as u8) * sign(signs[l], j);
                    out[y + j + 4] = db * f32::from((g2 >> (8 * j)) as u8) * sign(signs[l], j + 4);
                }
                y += 8;
            }
        }
    }
}

fn decode_iq1_s(bytes: &[u8], out: &mut [f32]) {
    let d = half(bytes, 0);
    for ib in 0..8 {
        let qh = u16_at(bytes, 34 + 2 * ib);
        let dl = d * f32::from(2 * ((qh >> 12) & 7) + 1);
        let delta = if qh & 0x8000 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
        for l in 0..4 {
            let idx = usize::from(bytes[2 + 4 * ib + l]) | (usize::from((qh >> (3 * l)) & 7) << 8);
            let grid = IQ1S_GRID[idx];
            let dst = &mut out[ib * 32 + l * 8..ib * 32 + l * 8 + 8];
            for (j, v) in dst.iter_mut().enumerate() {
                *v = dl * (f32::from(grid_byte_u64(grid, j) as i8) + delta);
            }
        }
    }
}

fn decode_iq1_m(bytes: &[u8], out: &mut [f32]) {
    const QS: usize = 0;
    const QH: usize = 32;
    const SC: usize = 48;
    let d = f16::from_bits(iq1m_scale_bits(bytes)).to_f32();
    for ib in 0..8 {
        let sc = u16_at(bytes, SC + 2 * (ib / 2));
        let shift = 6 * (ib % 2);
        let dl = [
            d * f32::from(2 * ((sc >> shift) & 7) + 1),
            d * f32::from(2 * ((sc >> (shift + 3)) & 7) + 1),
        ];
        let qs = &bytes[QS + 4 * ib..QS + 4 * ib + 4];
        let qh = [u16::from(bytes[QH + 2 * ib]), u16::from(bytes[QH + 2 * ib + 1])];
        let idx = [
            usize::from(qs[0]) | usize::from((qh[0] << 8) & 0x700),
            usize::from(qs[1]) | usize::from((qh[0] << 4) & 0x700),
            usize::from(qs[2]) | usize::from((qh[1] << 8) & 0x700),
            usize::from(qs[3]) | usize::from((qh[1] << 4) & 0x700),
        ];
        let delta = [
            if qh[0] & 0x08 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
            if qh[0] & 0x80 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
            if qh[1] & 0x08 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
            if qh[1] & 0x80 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
        ];
        for l in 0..4 {
            let grid = IQ1S_GRID[idx[l]];
            let dst = &mut out[ib * 32 + l * 8..ib * 32 + l * 8 + 8];
            for (j, v) in dst.iter_mut().enumerate() {
                *v = dl[l / 2] * (f32::from(grid_byte_u64(grid, j) as i8) + delta[l]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_match_ggml_block_sizes() {
        assert_eq!(layout(IQ2_XXS), Some((256, 66, "IQ2_XXS")));
        assert_eq!(layout(IQ2_XS), Some((256, 74, "IQ2_XS")));
        assert_eq!(layout(IQ1_S), Some((256, 50, "IQ1_S")));
        assert_eq!(layout(IQ3_S), Some((256, 110, "IQ3_S")));
        assert_eq!(layout(IQ1_M), Some((256, 56, "IQ1_M")));
        assert_eq!(layout(23), None);
    }

    /// Golden vectors produced by `gguf-py 0.17.1` (`gguf.quants.dequantize`) from
    /// the deterministic byte patterns below; see `fixtures/iq_golden.json`.
    #[test]
    fn matches_gguf_py_golden_vectors() {
        let golden: serde_json::Value = serde_json::from_str(include_str!(
            "../../fixtures/iq_golden.json"
        ))
        .expect("golden json");
        for case in golden.as_array().expect("cases") {
            let kind = case["kind"].as_u64().expect("kind") as u32;
            let bytes: Vec<u8> = case["bytes"]
                .as_array()
                .expect("bytes")
                .iter()
                .map(|b| b.as_u64().expect("byte") as u8)
                .collect();
            let expected: Vec<f32> = case["values"]
                .as_array()
                .expect("values")
                .iter()
                .map(|v| v.as_f64().expect("value") as f32)
                .collect();
            let (block, size, label) = layout(kind).expect("iq kind");
            assert_eq!(bytes.len() % size, 0, "{label}");
            let mut out = vec![0.0f32; bytes.len() / size * block];
            for (inp, dst) in bytes.chunks_exact(size).zip(out.chunks_exact_mut(block)) {
                decode(kind, inp, dst);
            }
            assert_eq!(out.len(), expected.len(), "{label}");
            for (i, (got, want)) in out.iter().zip(&expected).enumerate() {
                assert!(
                    got == want || (got - want).abs() <= 1e-6 * want.abs().max(1.0),
                    "{label}[{i}]: got {got}, want {want}"
                );
            }
        }
    }
}
