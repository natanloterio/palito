use crate::autotune::BIT1_BLOCK_COLS;
use crate::{Error, Result};
use half::f16;
use rayon::prelude::*;

const F16_MAX: f32 = 65_504.0;
const PARALLEL_WORK_THRESHOLD: usize = 131_072;
const BLOCK_SIGN_BYTES: usize = BIT1_BLOCK_COLS / 8;

/// Rank-1 scaled 1-bit weight matrix representing `[cols, rows]` (`cols % 256 == 0`):
/// $\hat{W}_{r,c} = \alpha_{r, \lfloor c / 256 \rfloor} \cdot S_{r,c} \cdot \gamma_c$.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bit1Matrix {
    cols: usize,
    rows: usize,
    /// Per-column `f16` scales $\gamma_c$ stored as raw IEEE-754 binary16 bits (`len == cols`).
    col_scales: Vec<u16>,
    /// Per-(row, 256-column block) `f16` scales $\alpha_{r,b}$ stored as raw binary16 bits,
    /// laid out row-major `[rows, cols / BIT1_BLOCK_COLS]`.
    row_block_scales: Vec<u16>,
    /// Packed sign bits (`1` for $W_{r,c} \ge 0$, `0` for $W_{r,c} < 0$),
    /// laid out row-major `[rows, cols / 8]`.
    signs: Vec<u8>,
}

#[inline]
fn f64_to_f16_bits(v: f64) -> u16 {
    let clamped = if v.is_finite() {
        (v as f32).clamp(-F16_MAX, F16_MAX)
    } else {
        0.0
    };
    f16::from_f32(clamped).to_bits()
}

#[inline]
fn abs_finite(w: f32) -> f64 {
    if w.is_finite() { (w as f64).abs() } else { 0.0 }
}

impl Bit1Matrix {
    /// Quantizes row-major `[rows, cols]` F32 weights into a calibration-aware rank-1 scaled
    /// 1-bit block matrix using per-column activation energy `col_energy`.
    pub fn quantize(
        weights: &[f32],
        cols: usize,
        rows: usize,
        col_energy: &[f64],
    ) -> Result<Self> {
        if cols == 0 || !cols.is_multiple_of(BIT1_BLOCK_COLS) || rows == 0 {
            return Err(Error::Invalid(format!(
                "Bit1Matrix::quantize requires rows > 0 and cols > 0 multiple of {BIT1_BLOCK_COLS}, got cols={cols}, rows={rows}"
            )));
        }
        let expected_weights = rows
            .checked_mul(cols)
            .ok_or_else(|| Error::Invalid("Bit1Matrix dimensions overflow".into()))?;
        if weights.len() != expected_weights {
            return Err(Error::Invalid(format!(
                "Bit1Matrix::quantize weights length mismatch: expected {expected_weights}, got {}",
                weights.len()
            )));
        }
        if col_energy.len() != cols {
            return Err(Error::Invalid(format!(
                "Bit1Matrix::quantize col_energy length mismatch: expected {cols}, got {}",
                col_energy.len()
            )));
        }

        let n_blocks = cols / BIT1_BLOCK_COLS;
        let row_sign_bytes = cols / 8;

        // 1. Effective per-column calibration weights.
        let max_energy = col_energy
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(0.0f64, f64::max);
        let eff_energy: Vec<f64> = if max_energy > 0.0 {
            col_energy
                .iter()
                .map(|&e| if e.is_finite() { e.max(0.0) + 1e-8 } else { 1e-8 })
                .collect()
        } else {
            vec![1.0f64; cols]
        };

        // 2. Pack sign bits: bit k (0..8) in byte `r * (cols / 8) + c / 8` is 1 iff W[r, c] >= 0.
        let mut signs = vec![0u8; rows * row_sign_bytes];
        for r in 0..rows {
            let w_row = &weights[r * cols..(r + 1) * cols];
            let s_row = &mut signs[r * row_sign_bytes..(r + 1) * row_sign_bytes];
            for (byte_idx, chunk) in w_row.chunks_exact(8).enumerate() {
                let mut packed = 0u8;
                for (k, &w) in chunk.iter().enumerate() {
                    if w >= 0.0 {
                        packed |= 1u8 << k;
                    }
                }
                s_row[byte_idx] = packed;
            }
        }

        // 3. Initialize gamma_c = max(mean_r |W[r, c]|, 1e-6), normalized per 256-col block.
        let inv_rows = 1.0 / (rows as f64);
        let mut gamma = vec![0.0f64; cols];
        for r in 0..rows {
            let w_row = &weights[r * cols..(r + 1) * cols];
            for (g, &w) in gamma.iter_mut().zip(w_row) {
                *g += abs_finite(w);
            }
        }
        for g in &mut gamma {
            *g = (*g * inv_rows).max(1e-6);
        }
        for b in 0..n_blocks {
            let start = b * BIT1_BLOCK_COLS;
            let block_gamma = &mut gamma[start..start + BIT1_BLOCK_COLS];
            let mean = block_gamma.iter().sum::<f64>() / (BIT1_BLOCK_COLS as f64);
            let inv_mean = 1.0 / mean;
            for g in block_gamma {
                *g *= inv_mean;
            }
        }

        // 4. Two alternating least-squares updates for alpha_{r,b} and gamma_c.
        let mut alpha = vec![0.0f64; rows * n_blocks];
        let mut alpha_denom = vec![0.0f64; n_blocks];
        let mut e_gamma = vec![0.0f64; cols];

        for _ in 0..2 {
            // Update alpha_{r,b}.
            for b in 0..n_blocks {
                let start = b * BIT1_BLOCK_COLS;
                let mut denom = 1e-12f64;
                for c in start..start + BIT1_BLOCK_COLS {
                    let eg = eff_energy[c] * gamma[c];
                    e_gamma[c] = eg;
                    denom += eg * gamma[c];
                }
                let inv_denom = 1.0 / denom;
                for r in 0..rows {
                    let w_block = &weights[r * cols + start..r * cols + start + BIT1_BLOCK_COLS];
                    let eg_block = &e_gamma[start..start + BIT1_BLOCK_COLS];
                    let mut num = 0.0f64;
                    for (&w, &eg) in w_block.iter().zip(eg_block) {
                        num += eg * abs_finite(w);
                    }
                    alpha[r * n_blocks + b] = num * inv_denom;
                }
            }

            // Update gamma_c.
            alpha_denom.fill(1e-12f64);
            for r in 0..rows {
                let a_row = &alpha[r * n_blocks..(r + 1) * n_blocks];
                for (d, &a) in alpha_denom.iter_mut().zip(a_row) {
                    *d += a * a;
                }
            }

            gamma.fill(0.0f64);
            for r in 0..rows {
                let w_row = &weights[r * cols..(r + 1) * cols];
                let a_row = &alpha[r * n_blocks..(r + 1) * n_blocks];
                for (b, &a) in a_row.iter().enumerate() {
                    let start = b * BIT1_BLOCK_COLS;
                    let w_block = &w_row[start..start + BIT1_BLOCK_COLS];
                    let g_block = &mut gamma[start..start + BIT1_BLOCK_COLS];
                    for (g, &w) in g_block.iter_mut().zip(w_block) {
                        *g += abs_finite(w) * a;
                    }
                }
            }

            for b in 0..n_blocks {
                let start = b * BIT1_BLOCK_COLS;
                let inv_denom = 1.0 / alpha_denom[b];
                let block_gamma = &mut gamma[start..start + BIT1_BLOCK_COLS];
                let mut sum_g = 0.0f64;
                for g in block_gamma.iter_mut() {
                    *g *= inv_denom;
                    sum_g += *g;
                }
                let mean = sum_g / (BIT1_BLOCK_COLS as f64);
                if mean > 1e-12 {
                    let inv_mean = 1.0 / mean;
                    for g in block_gamma {
                        *g *= inv_mean;
                    }
                    for r in 0..rows {
                        alpha[r * n_blocks + b] *= mean;
                    }
                } else {
                    block_gamma.fill(1.0);
                    for r in 0..rows {
                        alpha[r * n_blocks + b] = 0.0;
                    }
                }
            }
        }

        let col_scales: Vec<u16> = gamma.into_iter().map(f64_to_f16_bits).collect();
        let row_block_scales: Vec<u16> = alpha.into_iter().map(f64_to_f16_bits).collect();

        Ok(Self {
            cols,
            rows,
            col_scales,
            row_block_scales,
            signs,
        })
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn allocated_bytes(&self) -> u64 {
        (self.col_scales.len() * std::mem::size_of::<u16>()
            + self.row_block_scales.len() * std::mem::size_of::<u16>()
            + self.signs.len()) as u64
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn col_scales_bits(&self) -> &[u16] {
        &self.col_scales
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn row_block_scales_bits(&self) -> &[u16] {
        &self.row_block_scales
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn signs_bytes(&self) -> &[u8] {
        &self.signs
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn from_raw_parts(
        cols: usize,
        rows: usize,
        col_scales: Vec<u16>,
        row_block_scales: Vec<u16>,
        signs: Vec<u8>,
    ) -> Result<Self> {
        if cols == 0 || !cols.is_multiple_of(BIT1_BLOCK_COLS) || rows == 0 {
            return Err(Error::Invalid(format!(
                "Bit1Matrix::from_raw_parts requires rows > 0 and cols > 0 multiple of {BIT1_BLOCK_COLS}, got cols={cols}, rows={rows}"
            )));
        }
        let n_blocks = cols / BIT1_BLOCK_COLS;
        let expected_row_scales = rows
            .checked_mul(n_blocks)
            .ok_or_else(|| Error::Invalid("Bit1Matrix row_block_scales overflow".into()))?;
        let expected_signs = rows
            .checked_mul(cols / 8)
            .ok_or_else(|| Error::Invalid("Bit1Matrix signs overflow".into()))?;
        if col_scales.len() != cols
            || row_block_scales.len() != expected_row_scales
            || signs.len() != expected_signs
        {
            return Err(Error::Invalid(
                "Bit1Matrix::from_raw_parts buffer length mismatch".into(),
            ));
        }
        Ok(Self {
            cols,
            rows,
            col_scales,
            row_block_scales,
            signs,
        })
    }

    /// Computes `output[t * rows + r] = sum_c W_hat[r, c] * input[t * cols + c]` for `t in 0..count`.
    pub fn multiply(&self, input: &[f32], count: usize, output: &mut [f32]) {
        if count == 0 {
            return;
        }
        let out_len = count * self.rows;
        assert!(
            output.len() >= out_len,
            "Bit1Matrix::multiply output too small: need {out_len}, got {}",
            output.len()
        );
        output[..out_len].fill(0.0);
        self.multiply_add(input, count, output);
    }

    /// Accumulates `output[t * rows + r] += sum_c W_hat[r, c] * input[t * cols + c]` for `t in 0..count`.
    pub fn multiply_add(&self, input: &[f32], count: usize, output: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                self.multiply_add_dispatch(input, count, output, true);
                return;
            }
        }
        self.multiply_add_scalar(input, count, output);
    }

    pub(crate) fn multiply_add_scalar(&self, input: &[f32], count: usize, output: &mut [f32]) {
        self.multiply_add_dispatch(input, count, output, false);
    }

    fn multiply_add_dispatch(
        &self,
        input: &[f32],
        count: usize,
        output: &mut [f32],
        use_avx2: bool,
    ) {
        if count == 0 || self.cols == 0 || self.rows == 0 {
            return;
        }
        let in_len = count * self.cols;
        let out_len = count * self.rows;
        assert!(
            input.len() >= in_len,
            "Bit1Matrix::multiply_add input too small: need {in_len}, got {}",
            input.len()
        );
        assert!(
            output.len() >= out_len,
            "Bit1Matrix::multiply_add output too small: need {out_len}, got {}",
            output.len()
        );

        let cols = self.cols;
        let rows = self.rows;
        let n_blocks = cols / BIT1_BLOCK_COLS;
        let row_sign_bytes = cols / 8;

        // Precompute x_scaled[t * cols + c] = input[t * cols + c] * col_scales[c].to_f32().
        let mut x_scaled = vec![0.0f32; in_len];
        for t in 0..count {
            let x_in = &input[t * cols..(t + 1) * cols];
            let x_out = &mut x_scaled[t * cols..(t + 1) * cols];
            for ((dst, &src), &scale_bits) in x_out.iter_mut().zip(x_in).zip(&self.col_scales) {
                *dst = src * f16::from_bits(scale_bits).to_f32();
            }
        }

        let work = count.saturating_mul(rows).saturating_mul(cols);
        let parallel = work > PARALLEL_WORK_THRESHOLD;

        let eval_row = |t: usize, r: usize| -> f32 {
            let x_tok = &x_scaled[t * cols..(t + 1) * cols];
            let r_signs = &self.signs[r * row_sign_bytes..(r + 1) * row_sign_bytes];
            let r_scales = &self.row_block_scales[r * n_blocks..(r + 1) * n_blocks];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: Caller verified `avx2` and `fma` via `std::is_x86_feature_detected!`.
                return unsafe { dot_row_avx2(x_tok, r_signs, r_scales) };
            }
            let _ = use_avx2;
            dot_row_scalar(x_tok, r_signs, r_scales)
        };

        if parallel {
            output[..out_len]
                .par_iter_mut()
                .enumerate()
                .for_each(|(idx, dst)| {
                    let t = idx / rows;
                    let r = idx % rows;
                    *dst += eval_row(t, r);
                });
        } else {
            for t in 0..count {
                let out_tok = &mut output[t * rows..(t + 1) * rows];
                for (r, dst) in out_tok.iter_mut().enumerate() {
                    *dst += eval_row(t, r);
                }
            }
        }
    }

    /// Extracts a new `Bit1Matrix` containing only the selected 256-column blocks in `keep_positions`.
    pub fn extract_subblocks(&self, keep_positions: &[usize]) -> Self {
        let old_n_blocks = self.cols / BIT1_BLOCK_COLS;
        let new_n_blocks = keep_positions.len();
        let new_cols = new_n_blocks * BIT1_BLOCK_COLS;
        let old_row_bytes = self.cols / 8;

        for &b in keep_positions {
            assert!(
                b < old_n_blocks,
                "Bit1Matrix::extract_subblocks block index {b} out of bounds (n_blocks={old_n_blocks})"
            );
        }

        let mut col_scales = Vec::with_capacity(new_cols);
        for &b in keep_positions {
            let start = b * BIT1_BLOCK_COLS;
            col_scales.extend_from_slice(&self.col_scales[start..start + BIT1_BLOCK_COLS]);
        }

        let mut row_block_scales = Vec::with_capacity(self.rows * new_n_blocks);
        let mut signs = Vec::with_capacity(self.rows * new_n_blocks * BLOCK_SIGN_BYTES);
        for r in 0..self.rows {
            let old_scales = &self.row_block_scales[r * old_n_blocks..(r + 1) * old_n_blocks];
            let old_signs = &self.signs[r * old_row_bytes..(r + 1) * old_row_bytes];
            for &b in keep_positions {
                row_block_scales.push(old_scales[b]);
                let s_start = b * BLOCK_SIGN_BYTES;
                signs.extend_from_slice(&old_signs[s_start..s_start + BLOCK_SIGN_BYTES]);
            }
        }

        Self {
            cols: new_cols,
            rows: self.rows,
            col_scales,
            row_block_scales,
            signs,
        }
    }

    /// Merges two disjoint sorted ascending 256-column block sets (`existing_blocks` backed by
    /// `existing` and `added_blocks` backed by `added`, with identical `rows`) into a single
    /// ascending `(merged_blocks, merged_bit1)` without re-quantizing.
    pub fn merge_sorted_blocks(
        existing_blocks: &[u16],
        existing: &Self,
        added_blocks: &[u16],
        added: &Self,
    ) -> Result<(Vec<u16>, Self)> {
        if existing.rows == 0 || existing.rows != added.rows {
            return Err(Error::Invalid(format!(
                "Bit1Matrix::merge_sorted_blocks row mismatch: existing={}, added={}",
                existing.rows, added.rows
            )));
        }
        if existing_blocks.len() * BIT1_BLOCK_COLS != existing.cols {
            return Err(Error::Invalid(format!(
                "Bit1Matrix::merge_sorted_blocks existing block count ({}) does not match cols ({})",
                existing_blocks.len(),
                existing.cols
            )));
        }
        if added_blocks.len() * BIT1_BLOCK_COLS != added.cols {
            return Err(Error::Invalid(format!(
                "Bit1Matrix::merge_sorted_blocks added block count ({}) does not match cols ({})",
                added_blocks.len(),
                added.cols
            )));
        }
        if existing_blocks.windows(2).any(|w| w[0] >= w[1]) {
            return Err(Error::Invalid(
                "Bit1Matrix::merge_sorted_blocks existing_blocks must be strictly ascending".into(),
            ));
        }
        if added_blocks.windows(2).any(|w| w[0] >= w[1]) {
            return Err(Error::Invalid(
                "Bit1Matrix::merge_sorted_blocks added_blocks must be strictly ascending".into(),
            ));
        }

        let merged_n_blocks = existing_blocks.len() + added_blocks.len();
        if merged_n_blocks == 0 {
            return Err(Error::Invalid(
                "Bit1Matrix::merge_sorted_blocks requires at least one block".into(),
            ));
        }

        let mut merged_blocks = Vec::with_capacity(merged_n_blocks);
        // (from_added, source_block_pos)
        let mut sources: Vec<(bool, usize)> = Vec::with_capacity(merged_n_blocks);
        let (mut i, mut j) = (0usize, 0usize);
        while i < existing_blocks.len() && j < added_blocks.len() {
            match existing_blocks[i].cmp(&added_blocks[j]) {
                std::cmp::Ordering::Less => {
                    merged_blocks.push(existing_blocks[i]);
                    sources.push((false, i));
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    merged_blocks.push(added_blocks[j]);
                    sources.push((true, j));
                    j += 1;
                }
                std::cmp::Ordering::Equal => {
                    return Err(Error::Invalid(format!(
                        "Bit1Matrix::merge_sorted_blocks duplicate block index {}",
                        existing_blocks[i]
                    )));
                }
            }
        }
        while i < existing_blocks.len() {
            merged_blocks.push(existing_blocks[i]);
            sources.push((false, i));
            i += 1;
        }
        while j < added_blocks.len() {
            merged_blocks.push(added_blocks[j]);
            sources.push((true, j));
            j += 1;
        }

        let rows = existing.rows;
        let merged_cols = merged_n_blocks * BIT1_BLOCK_COLS;
        let mut col_scales = Vec::with_capacity(merged_cols);
        for &(from_added, pos) in &sources {
            let src = if from_added { added } else { existing };
            let start = pos * BIT1_BLOCK_COLS;
            col_scales.extend_from_slice(&src.col_scales[start..start + BIT1_BLOCK_COLS]);
        }

        let existing_n_blocks = existing_blocks.len();
        let added_n_blocks = added_blocks.len();
        let existing_row_bytes = existing.cols / 8;
        let added_row_bytes = added.cols / 8;

        let mut row_block_scales = Vec::with_capacity(rows * merged_n_blocks);
        let mut signs = Vec::with_capacity(rows * merged_n_blocks * BLOCK_SIGN_BYTES);
        for r in 0..rows {
            for &(from_added, pos) in &sources {
                if from_added {
                    row_block_scales.push(added.row_block_scales[r * added_n_blocks + pos]);
                    let s_start = r * added_row_bytes + pos * BLOCK_SIGN_BYTES;
                    signs.extend_from_slice(&added.signs[s_start..s_start + BLOCK_SIGN_BYTES]);
                } else {
                    row_block_scales.push(existing.row_block_scales[r * existing_n_blocks + pos]);
                    let s_start = r * existing_row_bytes + pos * BLOCK_SIGN_BYTES;
                    signs.extend_from_slice(&existing.signs[s_start..s_start + BLOCK_SIGN_BYTES]);
                }
            }
        }

        Ok((
            merged_blocks,
            Self {
                cols: merged_cols,
                rows,
                col_scales,
                row_block_scales,
                signs,
            },
        ))
    }

    /// Appends the binary payload (`col_scales`, `row_block_scales`, `signs`) to `out`.
    pub fn encode(&self, out: &mut Vec<u8>) {
        out.reserve(self.allocated_bytes() as usize);
        for &bits in &self.col_scales {
            out.extend_from_slice(&bits.to_le_bytes());
        }
        for &bits in &self.row_block_scales {
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out.extend_from_slice(&self.signs);
    }

    /// Decodes a `Bit1Matrix` of known `(cols, rows)` from `bytes`, returning `(matrix, bytes_consumed)`.
    pub fn decode(bytes: &[u8], cols: usize, rows: usize) -> Result<(Self, usize)> {
        if cols == 0 || !cols.is_multiple_of(BIT1_BLOCK_COLS) || rows == 0 {
            return Err(Error::Invalid(format!(
                "Bit1Matrix::decode requires rows > 0 and cols > 0 multiple of {BIT1_BLOCK_COLS}, got cols={cols}, rows={rows}"
            )));
        }
        let n_blocks = cols / BIT1_BLOCK_COLS;
        let col_scale_bytes = cols
            .checked_mul(2)
            .ok_or_else(|| Error::Invalid("Bit1Matrix::decode size overflow".into()))?;
        let row_scale_count = rows
            .checked_mul(n_blocks)
            .ok_or_else(|| Error::Invalid("Bit1Matrix::decode size overflow".into()))?;
        let row_scale_bytes = row_scale_count
            .checked_mul(2)
            .ok_or_else(|| Error::Invalid("Bit1Matrix::decode size overflow".into()))?;
        let sign_bytes = rows
            .checked_mul(cols / 8)
            .ok_or_else(|| Error::Invalid("Bit1Matrix::decode size overflow".into()))?;
        let total = col_scale_bytes
            .checked_add(row_scale_bytes)
            .and_then(|v| v.checked_add(sign_bytes))
            .ok_or_else(|| Error::Invalid("Bit1Matrix::decode size overflow".into()))?;

        if bytes.len() < total {
            return Err(Error::Invalid(format!(
                "truncated Bit1Matrix payload: need {total} bytes, got {}",
                bytes.len()
            )));
        }

        let mut offset = 0usize;
        let mut col_scales = Vec::with_capacity(cols);
        for chunk in bytes[offset..offset + col_scale_bytes].chunks_exact(2) {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            if (bits & 0x7c00) == 0x7c00 {
                return Err(Error::Invalid(
                    "Bit1Matrix::decode encountered non-finite f16 column scale".into(),
                ));
            }
            col_scales.push(bits);
        }
        offset += col_scale_bytes;

        let mut row_block_scales = Vec::with_capacity(row_scale_count);
        for chunk in bytes[offset..offset + row_scale_bytes].chunks_exact(2) {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            if (bits & 0x7c00) == 0x7c00 {
                return Err(Error::Invalid(
                    "Bit1Matrix::decode encountered non-finite f16 row-block scale".into(),
                ));
            }
            row_block_scales.push(bits);
        }
        offset += row_scale_bytes;

        let signs = bytes[offset..offset + sign_bytes].to_vec();

        Ok((
            Self {
                cols,
                rows,
                col_scales,
                row_block_scales,
                signs,
            },
            total,
        ))
    }
}

#[inline]
fn dot_row_scalar(x_scaled: &[f32], row_signs: &[u8], row_scales: &[u16]) -> f32 {
    let mut total = 0.0f32;
    for (b, &scale_bits) in row_scales.iter().enumerate() {
        let x_block = &x_scaled[b * BIT1_BLOCK_COLS..(b + 1) * BIT1_BLOCK_COLS];
        let s_block = &row_signs[b * BLOCK_SIGN_BYTES..(b + 1) * BLOCK_SIGN_BYTES];
        let mut acc = 0.0f32;
        for (byte_idx, &bits) in s_block.iter().enumerate() {
            let x8 = &x_block[byte_idx * 8..byte_idx * 8 + 8];
            for (k, &xv) in x8.iter().enumerate() {
                if (bits >> k) & 1 != 0 {
                    acc += xv;
                } else {
                    acc -= xv;
                }
            }
        }
        total = acc.mul_add(f16::from_bits(scale_bits).to_f32(), total);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_row_avx2(x_scaled: &[f32], row_signs: &[u8], row_scales: &[u16]) -> f32 {
    use std::arch::x86_64::*;

    let bit_mask = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let sign_bit = _mm256_set1_epi32(i32::MIN);
    let zero = _mm256_setzero_si256();
    let mut total_vec = _mm256_setzero_ps();

    let x_base = x_scaled.as_ptr();
    let s_base = row_signs.as_ptr();

    for (b, &scale_bits) in row_scales.iter().enumerate() {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let x_block = unsafe { x_base.add(b * BIT1_BLOCK_COLS) };
        let s_block = unsafe { s_base.add(b * BLOCK_SIGN_BYTES) };

        let mut byte_idx = 0usize;
        while byte_idx < BLOCK_SIGN_BYTES {
            let bits0 = unsafe { *s_block.add(byte_idx) } as i32;
            let bits1 = unsafe { *s_block.add(byte_idx + 1) } as i32;

            let neg0 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(bits0), bit_mask), zero);
            let neg1 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(bits1), bit_mask), zero);

            let flip0 = _mm256_castsi256_ps(_mm256_and_si256(neg0, sign_bit));
            let flip1 = _mm256_castsi256_ps(_mm256_and_si256(neg1, sign_bit));

            let x0 = unsafe { _mm256_loadu_ps(x_block.add(byte_idx * 8)) };
            let x1 = unsafe { _mm256_loadu_ps(x_block.add((byte_idx + 1) * 8)) };

            acc0 = _mm256_add_ps(acc0, _mm256_xor_ps(x0, flip0));
            acc1 = _mm256_add_ps(acc1, _mm256_xor_ps(x1, flip1));

            byte_idx += 2;
        }

        let acc = _mm256_add_ps(acc0, acc1);
        let scale = _mm256_set1_ps(f16::from_bits(scale_bits).to_f32());
        total_vec = _mm256_fmadd_ps(acc, scale, total_vec);
    }

    let hi = _mm256_extractf128_ps(total_vec, 1);
    let lo = _mm256_castps256_ps128(total_vec);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_movehl_ps(sum2, sum2);
    let sum1 = _mm_add_ss(sum2, shuf2);
    _mm_cvtss_f32(sum1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_on_rank1_signed_matrix_and_avx2_matches_scalar() {
        let cols = 512usize;
        let rows = 16usize;
        let row_factors: Vec<f32> = (0..rows * 2).map(|i| 0.25 + (i as f32) * 0.1).collect();
        let col_factors: Vec<f32> = (0..cols).map(|c| 0.5 + ((c % 17) as f32) * 0.05).collect();
        let mut weights = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let sign = if (r * 7 + c * 13) % 3 == 0 { -1.0 } else { 1.0 };
                weights[r * cols + c] = row_factors[r * 2 + c / 256] * sign * col_factors[c];
            }
        }
        let energy: Vec<f64> = (0..cols).map(|c| 1.0 + (c % 5) as f64).collect();
        let bit1 = Bit1Matrix::quantize(&weights, cols, rows, &energy).unwrap();
        // Exact footprint: signs (1024 B) + row_block_scales (64 B) + col_scales (1024 B) = 2112 B vs 32768 B F32.
        assert_eq!(bit1.allocated_bytes(), 2112);

        let input: Vec<f32> = (0..2 * cols).map(|i| ((i as f32) * 0.03).sin()).collect();
        let mut ref_out = vec![0.0f32; 2 * rows];
        for t in 0..2 {
            for r in 0..rows {
                ref_out[t * rows + r] = (0..cols)
                    .map(|c| weights[r * cols + c] * input[t * cols + c])
                    .sum();
            }
        }
        let mut got = vec![0.0f32; 2 * rows];
        bit1.multiply(&input, 2, &mut got);
        for (a, b) in got.iter().zip(&ref_out) {
            assert!((a - b).abs() < 0.08, "got {a} vs ref {b}");
        }

        let mut scalar_out = vec![1.5f32; 2 * rows];
        let mut simd_out = vec![1.5f32; 2 * rows];
        bit1.multiply_add_scalar(&input, 2, &mut scalar_out);
        bit1.multiply_add(&input, 2, &mut simd_out);
        for (a, b) in simd_out.iter().zip(&scalar_out) {
            assert!((a - b).abs() < 1e-4, "simd {a} vs scalar {b}");
        }
    }

    #[test]
    fn quantize_handles_zero_channel_energy_without_nan() {
        let cols = 256usize;
        let rows = 4usize;
        let weights: Vec<f32> = (0..rows * cols).map(|i| (i as f32 - 500.0) * 0.001).collect();
        let zero_energy = vec![0.0f64; cols];
        let bit1 = Bit1Matrix::quantize(&weights, cols, rows, &zero_energy).unwrap();

        let mut buf = Vec::new();
        bit1.encode(&mut buf);
        let (decoded, used) = Bit1Matrix::decode(&buf, cols, rows).unwrap();
        assert_eq!(used, buf.len());
        assert_eq!(decoded, bit1);

        let mut out = vec![0.0f32; rows];
        decoded.multiply(&vec![1.0f32; cols], 1, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn extract_subblocks_keeps_selected_256_col_slabs() {
        let cols = 512usize;
        let rows = 4usize;
        let weights: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.17).cos()).collect();
        let energy = vec![1.0f64; cols];
        let full = Bit1Matrix::quantize(&weights, cols, rows, &energy).unwrap();
        let second = full.extract_subblocks(&[1]);
        assert_eq!(second.cols(), 256);
        assert_eq!(second.rows(), 4);

        let mut x_full = vec![0.0f32; 512];
        for c in 256..512 {
            x_full[c] = (c as f32) * 0.01;
        }
        let mut out_full = vec![0.0f32; rows];
        let mut out_sub = vec![0.0f32; rows];
        full.multiply(&x_full, 1, &mut out_full);
        second.multiply(&x_full[256..512], 1, &mut out_sub);
        for (a, b) in out_full.iter().zip(&out_sub) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn parallel_path_matches_scalar_and_achieves_near_1bit_footprint() {
        // count * rows * cols = 1 * 512 * 512 = 262_144 > PARALLEL_WORK_THRESHOLD (131_072).
        let cols = 512usize;
        let rows = 512usize;
        let weights: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.013).sin() * 0.25)
            .collect();
        let energy: Vec<f64> = (0..cols).map(|c| 0.5 + (c % 7) as f64).collect();
        let bit1 = Bit1Matrix::quantize(&weights, cols, rows, &energy).unwrap();
        // ~1.09 bpw at rows=512 (35840 B vs 1_048_576 B F32), well under rows * cols / 6 (43690 B).
        assert!(bit1.allocated_bytes() < (rows * cols / 6) as u64);

        let input: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.05).cos()).collect();
        let mut scalar_out = vec![0.25f32; rows];
        let mut simd_out = vec![0.25f32; rows];
        bit1.multiply_add_scalar(&input, 1, &mut scalar_out);
        bit1.multiply_add(&input, 1, &mut simd_out);
        for (a, b) in simd_out.iter().zip(&scalar_out) {
            assert!((a - b).abs() < 1e-4, "simd {a} vs scalar {b}");
        }
    }

    #[test]
    fn rejects_invalid_dimensions_and_truncated_decode() {
        assert!(Bit1Matrix::quantize(&[0.0; 128], 128, 1, &[1.0; 128]).is_err());
        assert!(Bit1Matrix::quantize(&[0.0; 256], 256, 0, &[1.0; 256]).is_err());
        assert!(Bit1Matrix::quantize(&[0.0; 255], 256, 1, &[1.0; 256]).is_err());
        assert!(Bit1Matrix::quantize(&[0.0; 256], 256, 1, &[1.0; 255]).is_err());

        let bit1 = Bit1Matrix::quantize(&vec![0.5f32; 256 * 2], 256, 2, &vec![1.0; 256]).unwrap();
        let mut buf = Vec::new();
        bit1.encode(&mut buf);
        assert!(Bit1Matrix::decode(&buf[..buf.len() - 1], 256, 2).is_err());
        assert!(Bit1Matrix::decode(&buf, 128, 2).is_err());
    }

    #[test]
    fn rejects_non_finite_f16_scales_in_decode() {
        let bit1 = Bit1Matrix::quantize(&vec![0.5f32; 256 * 2], 256, 2, &vec![1.0; 256]).unwrap();
        let mut buf = Vec::new();
        bit1.encode(&mut buf);

        // Corrupt a col_scale to +Inf (0x7c00) and NaN (0x7e00).
        for bad_bits in [0x7c00u16, 0xfc00u16, 0x7e00u16] {
            let mut corrupted = buf.clone();
            corrupted[0..2].copy_from_slice(&bad_bits.to_le_bytes());
            let err = Bit1Matrix::decode(&corrupted, 256, 2).unwrap_err();
            assert!(matches!(err, Error::Invalid(_)), "expected Invalid, got {err}");
            assert!(err.to_string().contains("non-finite"), "{err}");
        }

        // Corrupt a row_block_scale (immediately after 256 * 2 = 512 bytes of col_scales).
        for bad_bits in [0x7c00u16, 0x7e00u16] {
            let mut corrupted = buf.clone();
            corrupted[512..514].copy_from_slice(&bad_bits.to_le_bytes());
            let err = Bit1Matrix::decode(&corrupted, 256, 2).unwrap_err();
            assert!(matches!(err, Error::Invalid(_)), "expected Invalid, got {err}");
            assert!(err.to_string().contains("non-finite"), "{err}");
        }
    }

    #[test]
    fn merge_sorted_blocks_interleaves_without_requantizing() {
        let cols = 1024usize; // 4 blocks: 0, 1, 2, 3
        let rows = 8usize;
        let weights: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.037).sin() * 0.5)
            .collect();
        let energy: Vec<f64> = (0..cols).map(|c| 0.25 + ((c % 13) as f64) * 0.1).collect();

        let full = Bit1Matrix::quantize(&weights, cols, rows, &energy).unwrap();
        let b_13 = full.extract_subblocks(&[1, 3]);
        let b_02 = full.extract_subblocks(&[0, 2]);

        let (merged_blocks, merged) =
            Bit1Matrix::merge_sorted_blocks(&[1, 3], &b_13, &[0, 2], &b_02).unwrap();
        assert_eq!(merged_blocks, vec![0, 1, 2, 3]);
        assert_eq!(merged, full);

        // Reject duplicate block indices, unsorted blocks, and mismatched rows.
        assert!(Bit1Matrix::merge_sorted_blocks(&[1, 3], &b_13, &[1, 2], &b_02).is_err());
        assert!(Bit1Matrix::merge_sorted_blocks(&[3, 1], &b_13, &[0, 2], &b_02).is_err());
        let wrong_rows =
            Bit1Matrix::quantize(&vec![0.1f32; 256 * 2], 256, 2, &vec![1.0; 256]).unwrap();
        assert!(Bit1Matrix::merge_sorted_blocks(&[1, 3], &b_13, &[0], &wrong_rows).is_err());
    }
}
