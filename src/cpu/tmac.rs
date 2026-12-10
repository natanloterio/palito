//! Dual-ISA `T-MAC` `vpshufb` bit-plane LUT CPU kernels, `Block-TEAL` skipping, and 8MB P/E dispatcher.
//!
//! Implements Tier 1C of `.palito v2`:
//! 1. **Full-M `K_BLK = 16` `T-MAC` Bit-Plane Matrix (`TmacMatrix`)** supporting `bits = 2`
//!    (`{-1.5, -0.5, +0.5, +1.5}`) and `bits = 3` (`{-3.5..+3.5}` 8-level symmetric) under
//!    `Codec::TmacBitPlane`. Outer slabs are `[K / 16]` × `[padded_rows / 64]` so each slab on
//!    `M = 2048` is `8 KiB` (2-bit) or `12 KiB` (3-bit) — strictly larger than a 4 KiB OS page
//!    to prevent hardware L2 streamer prefetcher over-fetch across `Block-TEAL` skipped slabs.
//! 2. **x86_64 `AVX2` `_mm256_shuffle_epi8` (`vpshufb`) LUT Kernel** + aarch64 `NEON` `vqtbl1q_s8`
//!    + bit-exact portable scalar fallback (`gemv_slab_scalar`).
//! 3. **Hybrid-CPU Topology Detector & 8 MiB Payload Dispatcher (`HybridCpuDispatcher`)**:
//!    parses Linux sysfs `thread_siblings_list` to separate SMT-free P-cores from E-cores, pins
//!    persistent workers via `sched_setaffinity`, dispatches `< 8 MiB` payloads exclusively to
//!    P-cores (`8P`), and wakes `P + E` cores (`8P + 16E`) with lock-free `AtomicUsize` tile
//!    work-stealing when active touched weight bytes `>= 8 MiB`.
//! 4. **Install-Time Host ISA Cache (`HostIsaCache`)** with `$PALITO_ISA_CACHE_DIR` /
//!    `$XDG_CACHE_HOME/palito/isa/<isa-tag>/` / `~/.cache/palito/isa/<isa-tag>/` resolution.

use crate::{Error, Result, plt1::Codec};
use half::f16;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
};

/// Column block width per outer `Block-TEAL` slab (`4` groups of `4` consecutive weights).
pub const K_BLK: usize = 16;

/// Number of 4-weight `T-MAC` LUT groups inside one `K_BLK = 16` slab.
pub const GROUPS_PER_K_BLK: usize = 4;

/// Output rows packed per 256-bit `YMM` nibble tile (`32` low nibbles + `32` high nibbles).
pub const ROW_TILE: usize = 64;

/// Bytes per `(group_of_4_k, bit_plane)` across 64 rows (`32` bytes = 1 AVX2 `YMM` register).
pub const BYTES_PER_GROUP_PLANE: usize = 32;

/// Rubber-Duck verified hybrid dispatch threshold (`8 MiB` of active touched weight bytes).
pub const TOUCHED_BYTES_THRESHOLD: usize = 8 * 1024 * 1024;

const TMAC_MAGIC: [u8; 8] = *b"TMAC16V2";
const TMAC_FORMAT_VERSION: u32 = 1;
const TMAC_ALIGN: usize = 64;

/// Controls `Block-TEAL` `K_BLK = 16` outer-slab skipping prior to `T-MAC` GEMV.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BlockTealMode {
    /// Dense execution: evaluate all `K_BLK = 16` outer slabs.
    Dense,
    /// Use calibrated `teal_thresholds[level]` (`0 -> 25%`, `1 -> 40%`, `2 -> 50%`, `3 -> 60%`).
    Level(usize),
    /// Skip any `K_BLK = 16` slab whose activation RMS norm is strictly below `rms_threshold`.
    Threshold(f32),
    /// Dynamically skip the coldest `sparsity_ratio` (`0.0..1.0`) fraction of `K_BLK = 16` slabs.
    TargetSparsity(f32),
}

impl BlockTealMode {
    #[inline]
    pub fn from_level(teal_sparsity_level: Option<usize>) -> Self {
        match teal_sparsity_level {
            Some(lvl) => Self::Level(lvl),
            None => Self::Dense,
        }
    }
}

/// Execution telemetry returned by `TmacMatrix` GEMV calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TealExecStats {
    pub active_slabs: usize,
    pub total_slabs: usize,
    pub touched_bytes: usize,
    pub used_e_cores: bool,
}

/// Precomputed L1-resident INT8 activation sum lookup tables across `K_BLK = 16` slabs.
#[derive(Clone, Debug)]
pub struct TmacActivationLut {
    /// Active `K_BLK = 16` slab indices in ascending column order.
    pub active_k_blocks: Vec<usize>,
    /// Compact 16-entry signed INT8 LUTs (`4` groups per active `K_BLK = 16` slab).
    /// Matches `active_k_blocks` 1-to-1 so skipped slabs do not even materialize LUTs.
    pub active_luts: Vec<[[i8; 16]; GROUPS_PER_K_BLK]>,
    /// Per-active-slab activation scale (`0.5 * s_lut`) converting odd bit-plane sums to half-integer levels.
    pub active_scales: Vec<f32>,
}

/// Full-M `K_BLK = 16` `T-MAC` bit-plane weight matrix (`Codec::TmacBitPlane`).
#[derive(Clone, Debug, PartialEq)]
pub struct TmacMatrix {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub padded_cols: usize,
    pub bits: u8,
    pub codec: Codec,
    /// Packed outer `[k_blk][row_tile_64][bit_plane][group_4][32 bytes]`.
    pub packed: Vec<u8>,
    /// Per-row FP32 scales (`padded_rows` length; tail `rows..padded_rows` is `0.0`).
    pub row_scales: Vec<f32>,
    /// Optional lossless channel permutation `perm_k[new_k] = old_k` (`len == cols`).
    pub perm_k: Option<Vec<u16>>,
    /// Calibrated `Block-TEAL` slab RMS thresholds `[t_25, t_40, t_50, t_60]`.
    pub teal_thresholds: [f32; 4],
}

impl TmacMatrix {
    /// Quantizes row-major `weights` (`[rows, cols]`) into Full-M `K_BLK = 16` bit-plane slabs.
    ///
    /// Supports `bits = 2` (`{-1.5, -0.5, +0.5, +1.5}`) and `bits = 3` (`{-3.5..+3.5}`).
    /// When `perm_k` is `Some(perm)`, column `new_k` packs `old_k = perm[new_k]` so hot channels
    /// cluster into leading `K_BLK = 16` slabs and cold channels cluster into skippable slabs.
    pub fn quantize(
        weights: &[f32],
        rows: usize,
        cols: usize,
        bits: u8,
        perm_k: Option<Vec<u16>>,
        teal_thresholds: [f32; 4],
    ) -> Result<Self> {
        if bits != 2 && bits != 3 {
            return Err(Error::Invalid(format!(
                "TmacMatrix::quantize supports bits in {{2, 3}}, got {bits}"
            )));
        }
        if rows == 0 || cols == 0 {
            return Err(Error::Invalid(
                "TmacMatrix::quantize requires non-zero rows and cols".into(),
            ));
        }
        let expected_len = rows
            .checked_mul(cols)
            .ok_or_else(|| Error::Invalid("TmacMatrix dimensions overflow usize".into()))?;
        if weights.len() != expected_len {
            return Err(Error::Invalid(format!(
                "TmacMatrix::quantize expected {expected_len} weights for {rows}x{cols}, got {}",
                weights.len()
            )));
        }
        if let Some(ref perm) = perm_k {
            validate_perm_k(perm, cols)?;
        }

        let padded_rows = rows.div_ceil(ROW_TILE) * ROW_TILE;
        let padded_cols = cols.div_ceil(K_BLK) * K_BLK;
        let num_k_blocks = padded_cols / K_BLK;
        let num_row_tiles = padded_rows / ROW_TILE;
        let tile_bytes = (bits as usize) * GROUPS_PER_K_BLK * BYTES_PER_GROUP_PLANE;
        let slab_bytes = num_row_tiles * tile_bytes;

        let mut packed = vec![0u8; num_k_blocks * slab_bytes];
        let mut row_scales = vec![0.0f32; padded_rows];

        // Quantize 64 rows at a time so quantized indices stay in a tiny L1 buffer before slab scatter.
        let mut tile_q = vec![0u8; ROW_TILE * padded_cols];
        let mut row_buf = vec![0.0f32; cols];

        for rt in 0..num_row_tiles {
            tile_q.fill(0);
            let row_start = rt * ROW_TILE;
            let valid_rows = (rows - row_start).min(ROW_TILE);

            for local_r in 0..valid_rows {
                let r = row_start + local_r;
                let src_row = &weights[r * cols..(r + 1) * cols];
                if let Some(ref perm) = perm_k {
                    for (new_k, &old_k) in perm.iter().enumerate() {
                        row_buf[new_k] = src_row[old_k as usize];
                    }
                } else {
                    row_buf.copy_from_slice(src_row);
                }

                let scale = quantize_row_optimal(
                    &row_buf,
                    bits,
                    &mut tile_q[local_r * padded_cols..][..cols],
                )?;
                row_scales[r] = scale;
            }

            // Scatter this 64-row tile across all Full-M K_BLK = 16 outer slabs.
            for kb in 0..num_k_blocks {
                let dst_tile =
                    &mut packed[kb * slab_bytes + rt * tile_bytes..][..tile_bytes];
                let k_base = kb * K_BLK;

                for b in 0..(bits as usize) {
                    let plane_base = b * GROUPS_PER_K_BLK * BYTES_PER_GROUP_PLANE;
                    for g in 0..GROUPS_PER_K_BLK {
                        let grp_dst = &mut dst_tile
                            [plane_base + g * BYTES_PER_GROUP_PLANE..][..BYTES_PER_GROUP_PLANE];
                        let col_off = k_base + g * 4;
                        for i in 0..32 {
                            let q_lo_row = &tile_q[i * padded_cols + col_off..][..4];
                            let q_hi_row = &tile_q[(32 + i) * padded_cols + col_off..][..4];
                            let mut nib_lo = 0u8;
                            let mut nib_hi = 0u8;
                            for c in 0..4 {
                                nib_lo |= ((q_lo_row[c] >> b) & 1) << c;
                                nib_hi |= ((q_hi_row[c] >> b) & 1) << c;
                            }
                            grp_dst[i] = nib_lo | (nib_hi << 4);
                        }
                    }
                }
            }
        }

        Ok(Self {
            rows,
            cols,
            padded_rows,
            padded_cols,
            bits,
            codec: Codec::TmacBitPlane,
            packed,
            row_scales,
            perm_k,
            teal_thresholds,
        })
    }

    #[inline]
    pub const fn num_k_blocks(&self) -> usize {
        self.padded_cols / K_BLK
    }

    #[inline]
    pub const fn num_row_tiles(&self) -> usize {
        self.padded_rows / ROW_TILE
    }

    #[inline]
    pub const fn tile_bytes(&self) -> usize {
        (self.bits as usize) * GROUPS_PER_K_BLK * BYTES_PER_GROUP_PLANE
    }

    /// Bytes in one Full-M `K_BLK = 16` outer slab (`8 KiB` @ 2-bit, `12 KiB` @ 3-bit for `M = 2048`).
    #[inline]
    pub const fn slab_bytes(&self) -> usize {
        self.num_row_tiles() * self.tile_bytes()
    }

    /// Converts per-row FP32 scales to IEEE-754 `FP16` (`u16`) bits for compact header export.
    pub fn row_scales_f16(&self) -> Vec<u16> {
        self.row_scales[..self.rows]
            .iter()
            .map(|&s| f16::from_f32(s).to_bits())
            .collect()
    }

    /// Reconstructs the exact dequantized FP32 `[rows, cols]` matrix represented by the bit-planes
    /// (in original unpermuted column order if `perm_k` is `Some`).
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        let max_lvl = ((1usize << self.bits) - 1) as f32 * 0.5;
        let slab_bytes = self.slab_bytes();
        let tile_bytes = self.tile_bytes();

        for kb in 0..self.num_k_blocks() {
            for rt in 0..self.num_row_tiles() {
                let tile = &self.packed[kb * slab_bytes + rt * tile_bytes..][..tile_bytes];
                for g in 0..GROUPS_PER_K_BLK {
                    for c in 0..4 {
                        let new_k = kb * K_BLK + g * 4 + c;
                        if new_k >= self.cols {
                            continue;
                        }
                        let orig_k = match self.perm_k {
                            Some(ref p) => p[new_k] as usize,
                            None => new_k,
                        };
                        for i in 0..32 {
                            let mut q_lo = 0u8;
                            let mut q_hi = 0u8;
                            for b in 0..(self.bits as usize) {
                                let byte = tile
                                    [b * GROUPS_PER_K_BLK * BYTES_PER_GROUP_PLANE + g * 32 + i];
                                let bit_lo = (byte >> c) & 1;
                                let bit_hi = (byte >> (4 + c)) & 1;
                                q_lo |= bit_lo << b;
                                q_hi |= bit_hi << b;
                            }
                            let r_lo = rt * ROW_TILE + i;
                            if r_lo < self.rows {
                                let lvl = f32::from(q_lo) - max_lvl;
                                out[r_lo * self.cols + orig_k] = lvl * self.row_scales[r_lo];
                            }
                            let r_hi = rt * ROW_TILE + 32 + i;
                            if r_hi < self.rows {
                                let lvl = f32::from(q_hi) - max_lvl;
                                out[r_hi * self.cols + orig_k] = lvl * self.row_scales[r_hi];
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Serializes `TmacMatrix` into a self-describing, 64-byte-slab-aligned binary image.
    pub fn to_bytes(&self) -> Vec<u8> {
        let header_bytes = 64usize;
        let scales_bytes = self.padded_rows * 4;
        let perm_bytes = if self.perm_k.is_some() {
            self.cols * 2
        } else {
            0
        };
        let meta_end = header_bytes + scales_bytes + perm_bytes;
        let packed_offset = meta_end.div_ceil(TMAC_ALIGN) * TMAC_ALIGN;
        let total_bytes = packed_offset + self.packed.len();

        let mut buf = Vec::with_capacity(total_bytes);
        buf.extend_from_slice(&TMAC_MAGIC);
        buf.extend_from_slice(&TMAC_FORMAT_VERSION.to_le_bytes());
        buf.extend_from_slice(&(self.codec as u16).to_le_bytes());
        buf.push(self.bits);
        buf.push(u8::from(self.perm_k.is_some()));
        buf.extend_from_slice(&(self.rows as u32).to_le_bytes());
        buf.extend_from_slice(&(self.cols as u32).to_le_bytes());
        buf.extend_from_slice(&(self.padded_rows as u32).to_le_bytes());
        buf.extend_from_slice(&(self.padded_cols as u32).to_le_bytes());
        for &t in &self.teal_thresholds {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        buf.extend_from_slice(&(packed_offset as u64).to_le_bytes());
        buf.extend_from_slice(&(self.packed.len() as u64).to_le_bytes());
        debug_assert_eq!(buf.len(), header_bytes);

        for &s in &self.row_scales {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        if let Some(ref perm) = self.perm_k {
            for &idx in perm {
                buf.extend_from_slice(&idx.to_le_bytes());
            }
        }
        buf.resize(packed_offset, 0u8);
        buf.extend_from_slice(&self.packed);
        buf
    }

    /// Deserializes and validates a `TmacMatrix` binary image produced by `to_bytes`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 64 {
            return Err(Error::Invalid(
                "TmacMatrix::from_bytes: buffer shorter than 64-byte header".into(),
            ));
        }
        if bytes[0..8] != TMAC_MAGIC {
            return Err(Error::Invalid(
                "TmacMatrix::from_bytes: invalid magic header".into(),
            ));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != TMAC_FORMAT_VERSION {
            return Err(Error::Invalid(format!(
                "TmacMatrix::from_bytes: unsupported format version {version}"
            )));
        }
        let codec_raw = u16::from_le_bytes(bytes[12..14].try_into().unwrap());
        let codec = Codec::from_u16(codec_raw)?;
        if codec != Codec::TmacBitPlane {
            return Err(Error::Invalid(format!(
                "TmacMatrix::from_bytes: expected TmacBitPlane codec, got {codec:?}"
            )));
        }
        let bits = bytes[14];
        if bits != 2 && bits != 3 {
            return Err(Error::Invalid(format!(
                "TmacMatrix::from_bytes: invalid bit width {bits}"
            )));
        }
        let has_perm = bytes[15];
        if has_perm > 1 {
            return Err(Error::Invalid(
                "TmacMatrix::from_bytes: invalid perm_k presence flag".into(),
            ));
        }
        let rows = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let cols = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        let padded_rows = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
        let padded_cols = u32::from_le_bytes(bytes[28..32].try_into().unwrap()) as usize;

        if rows == 0
            || cols == 0
            || padded_rows != rows.div_ceil(ROW_TILE) * ROW_TILE
            || padded_cols != cols.div_ceil(K_BLK) * K_BLK
        {
            return Err(Error::Invalid(
                "TmacMatrix::from_bytes: inconsistent matrix / padded dimensions".into(),
            ));
        }

        let mut teal_thresholds = [0.0f32; 4];
        for (i, slot) in teal_thresholds.iter_mut().enumerate() {
            let off = 32 + i * 4;
            *slot = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        }
        let packed_offset = u64::from_le_bytes(bytes[48..56].try_into().unwrap()) as usize;
        let packed_len = u64::from_le_bytes(bytes[56..64].try_into().unwrap()) as usize;

        let expected_packed_len = (padded_cols / K_BLK)
            .checked_mul(padded_rows / ROW_TILE)
            .and_then(|n| n.checked_mul((bits as usize) * GROUPS_PER_K_BLK * BYTES_PER_GROUP_PLANE))
            .ok_or_else(|| Error::Invalid("TmacMatrix::from_bytes: packed length overflow".into()))?;
        if packed_len != expected_packed_len {
            return Err(Error::Invalid(format!(
                "TmacMatrix::from_bytes: expected packed_len {expected_packed_len}, got {packed_len}"
            )));
        }

        let scales_bytes = padded_rows
            .checked_mul(4)
            .ok_or_else(|| Error::Invalid("TmacMatrix::from_bytes: scales overflow".into()))?;
        let perm_bytes = if has_perm == 1 {
            cols.checked_mul(2)
                .ok_or_else(|| Error::Invalid("TmacMatrix::from_bytes: perm overflow".into()))?
        } else {
            0
        };
        let min_packed_offset = 64usize
            .checked_add(scales_bytes)
            .and_then(|v| v.checked_add(perm_bytes))
            .ok_or_else(|| Error::Invalid("TmacMatrix::from_bytes: offset overflow".into()))?;
        let required_end = packed_offset
            .checked_add(packed_len)
            .ok_or_else(|| Error::Invalid("TmacMatrix::from_bytes: end overflow".into()))?;

        if packed_offset < min_packed_offset || bytes.len() < required_end {
            return Err(Error::Invalid(
                "TmacMatrix::from_bytes: truncated serialized payload".into(),
            ));
        }

        let mut row_scales = Vec::with_capacity(padded_rows);
        for i in 0..padded_rows {
            let off = 64 + i * 4;
            row_scales.push(f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
        }

        let perm_k = if has_perm == 1 {
            let base = 64 + scales_bytes;
            let mut perm = Vec::with_capacity(cols);
            for i in 0..cols {
                let off = base + i * 2;
                perm.push(u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap()));
            }
            validate_perm_k(&perm, cols)?;
            Some(perm)
        } else {
            None
        };

        let packed = bytes[packed_offset..packed_offset + packed_len].to_vec();
        Ok(Self {
            rows,
            cols,
            padded_rows,
            padded_cols,
            bits,
            codec,
            packed,
            row_scales,
            perm_k,
            teal_thresholds,
        })
    }

    /// Calibrates `[t_25, t_40, t_50, t_60]` `K_BLK = 16` slab RMS thresholds from calibration activations.
    pub fn calibrate_teal_thresholds(
        calibration_acts: &[&[f32]],
        cols: usize,
        perm_k: Option<&[u16]>,
    ) -> Result<[f32; 4]> {
        if cols == 0 || calibration_acts.is_empty() {
            return Ok([0.0; 4]);
        }
        if let Some(perm) = perm_k {
            validate_perm_k(perm, cols)?;
        }
        let num_k_blocks = cols.div_ceil(K_BLK);
        let mut norms = Vec::with_capacity(calibration_acts.len() * num_k_blocks);

        for &act in calibration_acts {
            if act.len() != cols {
                return Err(Error::Invalid(format!(
                    "calibrate_teal_thresholds expected vector of len {cols}, got {}",
                    act.len()
                )));
            }
            for kb in 0..num_k_blocks {
                norms.push(slab_rms(act, cols, perm_k, kb));
            }
        }
        norms.sort_by(|a, b| a.total_cmp(b));

        let pick = |q: f64| -> f32 {
            let idx = ((norms.len() as f64 * q).floor() as usize).min(norms.len() - 1);
            norms[idx]
        };
        Ok([pick(0.25), pick(0.40), pick(0.50), pick(0.60)])
    }

    /// Evaluates each `K_BLK = 16` input slice's RMS norm and returns the sorted active slab indices.
    pub fn select_active_k_blocks(&self, x: &[f32], mode: BlockTealMode) -> Result<Vec<usize>> {
        if x.len() != self.cols {
            return Err(Error::Invalid(format!(
                "TmacMatrix input length mismatch: expected {}, got {}",
                self.cols,
                x.len()
            )));
        }
        let num_kb = self.num_k_blocks();
        let perm_ref = self.perm_k.as_deref();

        match mode {
            BlockTealMode::Dense => Ok((0..num_kb).collect()),
            BlockTealMode::Level(lvl) => {
                if lvl >= 4 {
                    return Err(Error::Invalid(format!(
                        "teal_sparsity_level must be in 0..4, got {lvl}"
                    )));
                }
                let threshold = self.teal_thresholds[lvl];
                Ok(filter_slabs_by_threshold(x, self.cols, perm_ref, num_kb, threshold))
            }
            BlockTealMode::Threshold(threshold) => {
                Ok(filter_slabs_by_threshold(x, self.cols, perm_ref, num_kb, threshold))
            }
            BlockTealMode::TargetSparsity(ratio) => {
                let clamped = ratio.clamp(0.0, 1.0);
                if clamped <= 0.0 {
                    return Ok((0..num_kb).collect());
                }
                let n_drop = ((num_kb as f32 * clamped).round() as usize).min(num_kb);
                if n_drop == 0 {
                    return Ok((0..num_kb).collect());
                }
                if n_drop >= num_kb {
                    return Ok(Vec::new());
                }
                let mut indexed: Vec<(f32, usize)> = (0..num_kb)
                    .map(|kb| (slab_rms(x, self.cols, perm_ref, kb), kb))
                    .collect();
                indexed.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let mut active: Vec<usize> = indexed[n_drop..].iter().map(|&(_, kb)| kb).collect();
                active.sort_unstable();
                Ok(active)
            }
        }
    }

    /// Builds the compact 16-entry INT8 activation sum LUTs ONLY for active `K_BLK = 16` slabs.
    pub fn build_activation_lut(&self, x: &[f32], mode: BlockTealMode) -> Result<TmacActivationLut> {
        let active_k_blocks = self.select_active_k_blocks(x, mode)?;
        let perm_ref = self.perm_k.as_deref();
        let mut active_luts = Vec::with_capacity(active_k_blocks.len());
        let mut active_scales = Vec::with_capacity(active_k_blocks.len());

        for &kb in &active_k_blocks {
            let mut slab_x = [0.0f32; K_BLK];
            let k_base = kb * K_BLK;
            if let Some(perm) = perm_ref {
                for (i, slot) in slab_x.iter_mut().enumerate() {
                    let k = k_base + i;
                    if k < self.cols {
                        *slot = x[perm[k] as usize];
                    }
                }
            } else {
                let valid = self.cols.saturating_sub(k_base).min(K_BLK);
                slab_x[..valid].copy_from_slice(&x[k_base..k_base + valid]);
            }

            let (luts, act_lut_scale) = build_slab_int8_lut(&slab_x);
            active_luts.push(luts);
            active_scales.push(act_lut_scale);
        }

        Ok(TmacActivationLut {
            active_k_blocks,
            active_luts,
            active_scales,
        })
    }

    /// Portable single-threaded scalar `T-MAC` GEMV (exact reference & non-SIMD fallback).
    pub fn gemv_scalar(
        &self,
        x: &[f32],
        y: &mut [f32],
        teal_sparsity_level: Option<usize>,
    ) -> Result<TealExecStats> {
        self.gemv_scalar_mode(x, y, BlockTealMode::from_level(teal_sparsity_level))
    }

    /// Portable single-threaded scalar `T-MAC` GEMV with explicit `BlockTealMode`.
    pub fn gemv_scalar_mode(
        &self,
        x: &[f32],
        y: &mut [f32],
        mode: BlockTealMode,
    ) -> Result<TealExecStats> {
        if y.len() != self.rows {
            return Err(Error::Invalid(format!(
                "TmacMatrix output length mismatch: expected {}, got {}",
                self.rows,
                y.len()
            )));
        }
        let lut = self.build_activation_lut(x, mode)?;
        let mut y_pad = vec![0.0f32; self.padded_rows];
        let slab_bytes = self.slab_bytes();

        for (slot, &kb) in lut.active_k_blocks.iter().enumerate() {
            let slab = &self.packed[kb * slab_bytes..(kb + 1) * slab_bytes];
            gemv_slab_scalar(
                slab,
                &lut.active_luts[slot],
                lut.active_scales[slot],
                &self.row_scales,
                &mut y_pad,
                self.bits,
            );
        }
        y.copy_from_slice(&y_pad[..self.rows]);

        Ok(TealExecStats {
            active_slabs: lut.active_k_blocks.len(),
            total_slabs: self.num_k_blocks(),
            touched_bytes: lut.active_k_blocks.len() * slab_bytes,
            used_e_cores: false,
        })
    }

    /// Single-threaded runtime-dispatched SIMD (`AVX2` `vpshufb` / `NEON` `tbl` / scalar) `T-MAC` GEMV.
    pub fn gemv_simd_single_thread(
        &self,
        x: &[f32],
        y: &mut [f32],
        mode: BlockTealMode,
    ) -> Result<TealExecStats> {
        if y.len() != self.rows {
            return Err(Error::Invalid(format!(
                "TmacMatrix output length mismatch: expected {}, got {}",
                self.rows,
                y.len()
            )));
        }
        let lut = self.build_activation_lut(x, mode)?;
        let mut y_pad = vec![0.0f32; self.padded_rows];
        let slab_bytes = self.slab_bytes();

        for (slot, &kb) in lut.active_k_blocks.iter().enumerate() {
            let slab = &self.packed[kb * slab_bytes..(kb + 1) * slab_bytes];
            gemv_slab_dispatch(
                slab,
                &lut.active_luts[slot],
                lut.active_scales[slot],
                &self.row_scales,
                &mut y_pad,
                self.bits,
            );
        }
        y.copy_from_slice(&y_pad[..self.rows]);

        Ok(TealExecStats {
            active_slabs: lut.active_k_blocks.len(),
            total_slabs: self.num_k_blocks(),
            touched_bytes: lut.active_k_blocks.len() * slab_bytes,
            used_e_cores: false,
        })
    }

    /// Parallel `T-MAC` GEMV routed through the global `HybridCpuDispatcher` (`8P` vs `8P+16E`).
    pub fn gemv(
        &self,
        x: &[f32],
        y: &mut [f32],
        teal_sparsity_level: Option<usize>,
    ) -> Result<TealExecStats> {
        self.gemv_with_mode(
            x,
            y,
            BlockTealMode::from_level(teal_sparsity_level),
            HybridCpuDispatcher::global(),
        )
    }

    /// Parallel `T-MAC` GEMV with an explicit `Block-TEAL` RMS threshold.
    pub fn gemv_with_threshold(
        &self,
        x: &[f32],
        y: &mut [f32],
        threshold: f32,
        dispatcher: &HybridCpuDispatcher,
    ) -> Result<TealExecStats> {
        self.gemv_with_mode(x, y, BlockTealMode::Threshold(threshold), dispatcher)
    }

    /// Parallel `T-MAC` GEMV with explicit `BlockTealMode` and `HybridCpuDispatcher`.
    pub fn gemv_with_mode(
        &self,
        x: &[f32],
        y: &mut [f32],
        mode: BlockTealMode,
        dispatcher: &HybridCpuDispatcher,
    ) -> Result<TealExecStats> {
        self.gemv_with_override_bytes(x, y, mode, dispatcher, None)
    }

    /// Internal/testing entry point allowing `touched_bytes` override to directly compare
    /// `< 8 MiB` (`8P`) vs `>= 8 MiB` (`8P + 16E`) execution on identical inputs.
    pub fn gemv_with_override_bytes(
        &self,
        x: &[f32],
        y: &mut [f32],
        mode: BlockTealMode,
        dispatcher: &HybridCpuDispatcher,
        override_touched_bytes: Option<usize>,
    ) -> Result<TealExecStats> {
        if y.len() != self.rows {
            return Err(Error::Invalid(format!(
                "TmacMatrix output length mismatch: expected {}, got {}",
                self.rows,
                y.len()
            )));
        }

        let lut = self.build_activation_lut(x, mode)?;
        let slab_bytes = self.slab_bytes();
        let actual_touched_bytes = lut.active_k_blocks.len() * slab_bytes;
        if lut.active_k_blocks.is_empty() {
            y.fill(0.0);
            return Ok(TealExecStats {
                active_slabs: 0,
                total_slabs: self.num_k_blocks(),
                touched_bytes: 0,
                used_e_cores: false,
            });
        }

        let dispatch_bytes = override_touched_bytes.unwrap_or(actual_touched_bytes);
        let num_tiles = self.num_row_tiles();
        let tile_bytes = self.tile_bytes();
        let wake_e = dispatcher.should_wake_e_cores(dispatch_bytes, num_tiles);
        let active_workers = if wake_e {
            dispatcher.topology().total_physical_cores().max(1)
        } else {
            dispatcher.topology().p_cores.len().max(1)
        };
        // Group up to 4 contiguous 64-row tiles per stolen unit when `num_tiles` is large
        // (`>= 4 * active_workers` tasks preserved for dynamic P/E load balancing).
        let tiles_per_job = (num_tiles / (active_workers * 4)).clamp(1, 4);
        let num_jobs = num_tiles.div_ceil(tiles_per_job);

        // Disjoint output slices per job — zero locks and deterministic per-row accumulation order.
        let y_base_addr = y.as_mut_ptr() as usize;
        let rows = self.rows;

        let used_e_cores = dispatcher.dispatch_tiles(dispatch_bytes, num_jobs, |job_idx| {
            let rt_start = job_idx * tiles_per_job;
            let rt_count = (num_tiles - rt_start).min(tiles_per_job);
            let row_count_padded = rt_count * ROW_TILE;
            let mut chunk_acc = [0.0f32; ROW_TILE * 4];
            let acc_slice = &mut chunk_acc[..row_count_padded];
            let scales_slice =
                &self.row_scales[rt_start * ROW_TILE..(rt_start + rt_count) * ROW_TILE];
            let byte_count = rt_count * tile_bytes;

            for (slot, &kb) in lut.active_k_blocks.iter().enumerate() {
                let tile_packed =
                    &self.packed[kb * slab_bytes + rt_start * tile_bytes..][..byte_count];
                gemv_slab_dispatch(
                    tile_packed,
                    &lut.active_luts[slot],
                    lut.active_scales[slot],
                    scales_slice,
                    acc_slice,
                    self.bits,
                );
            }

            let row_start = rt_start * ROW_TILE;
            let valid = (rows - row_start).min(row_count_padded);
            // SAFETY: Each `job_idx in 0..num_jobs` is claimed at most once via `AtomicUsize::fetch_add`
            // and writes exclusively to the disjoint subslice `y[row_start..row_start + valid]`.
            unsafe {
                let dst = (y_base_addr as *mut f32).add(row_start);
                std::ptr::copy_nonoverlapping(acc_slice.as_ptr(), dst, valid);
            }
        });

        Ok(TealExecStats {
            active_slabs: lut.active_k_blocks.len(),
            total_slabs: self.num_k_blocks(),
            touched_bytes: actual_touched_bytes,
            used_e_cores,
        })
    }

    /// Executes a batch of `TmacMatrix` GEMVs (e.g. routed MoE experts) in a single lock-free
    /// dynamic work-stealing pass, summing active weight bytes across the batch against `8 MiB`.
    pub fn gemv_batch(
        matrices: &[&Self],
        xs: &[&[f32]],
        ys: &mut [&mut [f32]],
        mode: BlockTealMode,
        dispatcher: &HybridCpuDispatcher,
    ) -> Result<TealExecStats> {
        if matrices.len() != xs.len() || matrices.len() != ys.len() {
            return Err(Error::Invalid(
                "TmacMatrix::gemv_batch: matrices, xs, and ys slice lengths must match".into(),
            ));
        }
        if matrices.is_empty() {
            return Ok(TealExecStats {
                active_slabs: 0,
                total_slabs: 0,
                touched_bytes: 0,
                used_e_cores: false,
            });
        }

        let mut luts = Vec::with_capacity(matrices.len());
        let mut y_ptrs = Vec::with_capacity(matrices.len());
        let mut active_slabs = 0usize;
        let mut total_slabs = 0usize;
        let mut touched_bytes = 0usize;

        for ((&mat, &x), y_out) in matrices.iter().zip(xs.iter()).zip(ys.iter_mut()) {
            if y_out.len() != mat.rows {
                return Err(Error::Invalid(format!(
                    "TmacMatrix::gemv_batch output len {} != matrix rows {}",
                    y_out.len(),
                    mat.rows
                )));
            }
            let lut = mat.build_activation_lut(x, mode)?;
            active_slabs += lut.active_k_blocks.len();
            total_slabs += mat.num_k_blocks();
            touched_bytes += lut.active_k_blocks.len() * mat.slab_bytes();
            luts.push(lut);
            y_ptrs.push(y_out.as_mut_ptr() as usize);
        }

        // If enough independent matrices exist, steal whole matrices (zero cross-thread slab contention,
        // full Full-M sequential slab sweep per core); otherwise steal `(matrix, row_tile)` pairs.
        let total_cores = dispatcher.topology().total_physical_cores().max(1);
        let used_e_cores = if matrices.len() >= total_cores * 2 {
            dispatcher.dispatch_tiles(touched_bytes, matrices.len(), |m_idx| {
                let mat = matrices[m_idx];
                let lut = &luts[m_idx];
                let mut stack_y = [0.0f32; 4096];
                let mut heap_y;
                let y_pad: &mut [f32] = if mat.padded_rows <= stack_y.len() {
                    &mut stack_y[..mat.padded_rows]
                } else {
                    heap_y = vec![0.0f32; mat.padded_rows];
                    &mut heap_y
                };
                let sb = mat.slab_bytes();
                for (slot, &kb) in lut.active_k_blocks.iter().enumerate() {
                    let slab = &mat.packed[kb * sb..(kb + 1) * sb];
                    gemv_slab_dispatch(
                        slab,
                        &lut.active_luts[slot],
                        lut.active_scales[slot],
                        &mat.row_scales,
                        y_pad,
                        mat.bits,
                    );
                }
                // SAFETY: `m_idx` uniquely owns `ys[m_idx]`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        y_pad.as_ptr(),
                        y_ptrs[m_idx] as *mut f32,
                        mat.rows,
                    );
                }
            })
        } else {
            let mut tile_map = Vec::new();
            for (m_idx, &mat) in matrices.iter().enumerate() {
                for rt in 0..mat.num_row_tiles() {
                    tile_map.push((m_idx, rt));
                }
            }
            dispatcher.dispatch_tiles(touched_bytes, tile_map.len(), |job_idx| {
                let (m_idx, rt) = tile_map[job_idx];
                let mat = matrices[m_idx];
                let lut = &luts[m_idx];
                let mut tile_acc = [0.0f32; ROW_TILE];
                let sb = mat.slab_bytes();
                let tb = mat.tile_bytes();
                let scales = &mat.row_scales[rt * ROW_TILE..(rt + 1) * ROW_TILE];
                for (slot, &kb) in lut.active_k_blocks.iter().enumerate() {
                    let tile_packed = &mat.packed[kb * sb + rt * tb..][..tb];
                    gemv_slab_dispatch(
                        tile_packed,
                        &lut.active_luts[slot],
                        lut.active_scales[slot],
                        scales,
                        &mut tile_acc,
                        mat.bits,
                    );
                }
                let row_start = rt * ROW_TILE;
                let valid = (mat.rows - row_start).min(ROW_TILE);
                // SAFETY: `(m_idx, rt)` uniquely owns `ys[m_idx][row_start..row_start + valid]`.
                unsafe {
                    let dst = (y_ptrs[m_idx] as *mut f32).add(row_start);
                    std::ptr::copy_nonoverlapping(tile_acc.as_ptr(), dst, valid);
                }
            })
        };

        Ok(TealExecStats {
            active_slabs,
            total_slabs,
            touched_bytes,
            used_e_cores,
        })
    }
}

// ---------------------------------------------------------------------------
// Quantization, Permutation, and Activation LUT Helpers
// ---------------------------------------------------------------------------

fn validate_perm_k(perm: &[u16], cols: usize) -> Result<()> {
    if cols > u16::MAX as usize + 1 {
        return Err(Error::Invalid(format!(
            "cols {cols} exceeds u16 permutation index limit"
        )));
    }
    if perm.len() != cols {
        return Err(Error::Invalid(format!(
            "perm_k length mismatch: expected {cols}, got {}",
            perm.len()
        )));
    }
    let mut seen = vec![false; cols];
    for &idx in perm {
        let k = idx as usize;
        if k >= cols || seen[k] {
            return Err(Error::Invalid(format!(
                "perm_k is not a valid bijection of 0..{cols} (duplicate or out-of-bounds {k})"
            )));
        }
        seen[k] = true;
    }
    Ok(())
}

/// Finds the MSE-optimal symmetric row scale `s` and quantized indices `q in 0..(1 << bits)`
/// for half-integer codebook levels `l(q) = q - ((1 << bits) - 1) / 2`.
fn quantize_row_optimal(row: &[f32], bits: u8, out_q: &mut [u8]) -> Result<f32> {
    let mut max_abs = 0.0f32;
    for &v in row {
        if !v.is_finite() {
            return Err(Error::Invalid(
                "non-finite weight encountered in TmacMatrix::quantize".into(),
            ));
        }
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 {
        out_q.fill(0);
        return Ok(0.0);
    }

    let n_levels = 1u8 << bits;
    let max_q = f32::from(n_levels - 1);
    let max_lvl = max_q * 0.5; // 1.5 for 2-bit, 3.5 for 3-bit
    let base_scale = max_abs / max_lvl;

    let mut best_scale = base_scale;
    let mut best_mse = f64::INFINITY;

    // Grid search over clipping ratios [0.40..=1.00] + 2 alternating Lloyd-Max LS refinements.
    for step in 0..=24 {
        let alpha = 0.40 + (step as f32) * (0.60 / 24.0);
        let mut s = base_scale * alpha;

        for _ in 0..2 {
            if s <= 0.0 {
                break;
            }
            let inv_s = 1.0 / s;
            let mut wl_dot = 0.0f64;
            let mut ll_dot = 0.0f64;
            for &w in row {
                let q = (w * inv_s + max_lvl).round().clamp(0.0, max_q);
                let lvl = f64::from(q - max_lvl);
                wl_dot += f64::from(w) * lvl;
                ll_dot += lvl * lvl;
            }
            if ll_dot > 0.0 {
                s = (wl_dot / ll_dot) as f32;
            }
        }

        if s <= 0.0 {
            continue;
        }
        let inv_s = 1.0 / s;
        let mut mse = 0.0f64;
        for &w in row {
            let q = (w * inv_s + max_lvl).round().clamp(0.0, max_q);
            let recon = (q - max_lvl) * s;
            let diff = f64::from(w - recon);
            mse += diff * diff;
        }
        if mse < best_mse {
            best_mse = mse;
            best_scale = s;
        }
    }

    let inv_best = 1.0 / best_scale;
    for (dst, &w) in out_q.iter_mut().zip(row.iter()) {
        *dst = (w * inv_best + max_lvl).round().clamp(0.0, max_q) as u8;
    }
    Ok(best_scale)
}

#[inline]
fn slab_rms(x: &[f32], cols: usize, perm_k: Option<&[u16]>, kb: usize) -> f32 {
    let k_base = kb * K_BLK;
    let valid = cols.saturating_sub(k_base).min(K_BLK);
    if valid == 0 {
        return 0.0;
    }
    let mut sum_sq = 0.0f32;
    if let Some(perm) = perm_k {
        for i in 0..valid {
            let v = x[perm[k_base + i] as usize];
            sum_sq = v.mul_add(v, sum_sq);
        }
    } else {
        for &v in &x[k_base..k_base + valid] {
            sum_sq = v.mul_add(v, sum_sq);
        }
    }
    (sum_sq * (1.0 / K_BLK as f32)).sqrt()
}

fn filter_slabs_by_threshold(
    x: &[f32],
    cols: usize,
    perm_k: Option<&[u16]>,
    num_kb: usize,
    threshold: f32,
) -> Vec<usize> {
    if threshold <= 0.0 {
        return (0..num_kb).collect();
    }
    let mut active = Vec::with_capacity(num_kb);
    let mut best_kb = 0usize;
    let mut best_rms = 0.0f32;

    for kb in 0..num_kb {
        let rms = slab_rms(x, cols, perm_k, kb);
        if rms > best_rms {
            best_rms = rms;
            best_kb = kb;
        }
        if rms >= threshold {
            active.push(kb);
        }
    }
    // Preserve at least the hottest slab whenever input is non-zero.
    if active.is_empty() && best_rms > 0.0 {
        active.push(best_kb);
    }
    active
}

/// Builds 4 × 16-entry signed INT8 LUTs quantized to `[-63, +63]` for one `K_BLK = 16` slice.
///
/// Bounding each entry to `[-63, +63]` guarantees two `vpshufb` outputs sum in `i8` (`[-126, +126]`)
/// with zero overflow before widening to `i16`. Returning `act_lut_scale = 0.5 * s_lut` folds the
/// factor of `1/2` between odd bit-serial sums `{-3,-1,+1,+3}` / `{-7..+7}` and half-integer
/// codebooks `{-1.5,-0.5,+0.5,+1.5}` / `{-3.5..+3.5}` at zero runtime cost.
#[inline]
fn build_slab_int8_lut(slab_x: &[f32; K_BLK]) -> ([[i8; 16]; GROUPS_PER_K_BLK], f32) {
    let mut max_l1 = 0.0f32;
    for g in 0..GROUPS_PER_K_BLK {
        let l1 = slab_x[g * 4].abs()
            + slab_x[g * 4 + 1].abs()
            + slab_x[g * 4 + 2].abs()
            + slab_x[g * 4 + 3].abs();
        if l1 > max_l1 {
            max_l1 = l1;
        }
    }
    if max_l1 == 0.0 {
        return ([[0i8; 16]; GROUPS_PER_K_BLK], 0.0);
    }

    let s_lut = max_l1 / 63.0;
    let inv_s = 63.0 / max_l1;
    let mut luts = [[0i8; 16]; GROUPS_PER_K_BLK];

    for g in 0..GROUPS_PER_K_BLK {
        let a0 = slab_x[g * 4];
        let a1 = slab_x[g * 4 + 1];
        let a2 = slab_x[g * 4 + 2];
        let a3 = slab_x[g * 4 + 3];
        for idx in 0..16usize {
            let s0 = if (idx & 1) != 0 { a0 } else { -a0 };
            let s1 = if (idx & 2) != 0 { a1 } else { -a1 };
            let s2 = if (idx & 4) != 0 { a2 } else { -a2 };
            let s3 = if (idx & 8) != 0 { a3 } else { -a3 };
            let q = ((s0 + s1 + s2 + s3) * inv_s).round().clamp(-63.0, 63.0) as i8;
            luts[g][idx] = q;
        }
    }

    (luts, 0.5 * s_lut)
}

// ---------------------------------------------------------------------------
// Dual-ISA Slab Microkernels: x86_64 AVX2 (`vpshufb`), ARM64 NEON (`tbl`), Scalar
// ---------------------------------------------------------------------------

/// Runtime-dispatched `K_BLK = 16` slab kernel across one or more `ROW_TILE = 64` tiles.
#[inline]
pub fn gemv_slab_dispatch(
    slab_packed: &[u8],
    slab_luts: &[[i8; 16]; GROUPS_PER_K_BLK],
    act_lut_scale: f32,
    row_scales: &[f32],
    y_acc: &mut [f32],
    bits: u8,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA availability were checked above.
            unsafe {
                gemv_slab_avx2(slab_packed, slab_luts, act_lut_scale, row_scales, y_acc, bits);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            gemv_slab_neon(slab_packed, slab_luts, act_lut_scale, row_scales, y_acc, bits);
        }
        return;
    }
    #[allow(unreachable_code)]
    gemv_slab_scalar(slab_packed, slab_luts, act_lut_scale, row_scales, y_acc, bits);
}

/// Portable scalar reference fallback for one `K_BLK = 16` slab across `y_acc.len() / 64` row tiles.
pub fn gemv_slab_scalar(
    slab_packed: &[u8],
    slab_luts: &[[i8; 16]; GROUPS_PER_K_BLK],
    act_lut_scale: f32,
    row_scales: &[f32],
    y_acc: &mut [f32],
    bits: u8,
) {
    debug_assert_eq!(y_acc.len() % ROW_TILE, 0);
    debug_assert_eq!(row_scales.len(), y_acc.len());
    let n_tiles = y_acc.len() / ROW_TILE;
    let tile_stride = (bits as usize) * GROUPS_PER_K_BLK * BYTES_PER_GROUP_PLANE;
    debug_assert_eq!(slab_packed.len(), n_tiles * tile_stride);

    for t in 0..n_tiles {
        let tile = &slab_packed[t * tile_stride..(t + 1) * tile_stride];
        let scales = &row_scales[t * ROW_TILE..(t + 1) * ROW_TILE];
        let y_tile = &mut y_acc[t * ROW_TILE..(t + 1) * ROW_TILE];

        let mut tot = [0i16; ROW_TILE];
        for b in 0..(bits as usize) {
            let p_base = b * 128;
            let g0 = &tile[p_base..p_base + 32];
            let g1 = &tile[p_base + 32..p_base + 64];
            let g2 = &tile[p_base + 64..p_base + 96];
            let g3 = &tile[p_base + 96..p_base + 128];

            for i in 0..32 {
                let w0 = g0[i];
                let w1 = g1[i];
                let w2 = g2[i];
                let w3 = g3[i];

                let s01_lo = slab_luts[0][(w0 & 0x0F) as usize]
                    + slab_luts[1][(w1 & 0x0F) as usize];
                let s23_lo = slab_luts[2][(w2 & 0x0F) as usize]
                    + slab_luts[3][(w3 & 0x0F) as usize];
                let plane_lo = i16::from(s01_lo) + i16::from(s23_lo);
                tot[i] += plane_lo << b;

                let s01_hi = slab_luts[0][(w0 >> 4) as usize]
                    + slab_luts[1][(w1 >> 4) as usize];
                let s23_hi = slab_luts[2][(w2 >> 4) as usize]
                    + slab_luts[3][(w3 >> 4) as usize];
                let plane_hi = i16::from(s01_hi) + i16::from(s23_hi);
                tot[32 + i] += plane_hi << b;
            }
        }

        for r in 0..ROW_TILE {
            let s = act_lut_scale * scales[r];
            y_tile[r] = f32::from(tot[r]).mul_add(s, y_tile[r]);
        }
    }
}

/// x86_64 `AVX2 + FMA` `_mm256_shuffle_epi8` (`vpshufb`) bit-plane LUT microkernel.
///
/// Zero FMA per weight, zero runtime weight dequantization, and zero gather instructions:
/// - Broadcasts the 4 16-byte INT8 LUTs into both 128-bit lanes of 4 `YMM` registers once per slab.
/// - Decodes 64 rows × 16 weights (`1,024` weights) per tile purely via `vpshufb` + `vpaddb` + `vpaddw`.
/// - Scales once at the end of the `K_BLK = 16` block by `act_lut_scale * row_scale[r]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemv_slab_avx2(
    slab_packed: &[u8],
    slab_luts: &[[i8; 16]; GROUPS_PER_K_BLK],
    act_lut_scale: f32,
    row_scales: &[f32],
    y_acc: &mut [f32],
    bits: u8,
) {
    use std::arch::x86_64::*;

    debug_assert_eq!(y_acc.len() % ROW_TILE, 0);
    debug_assert_eq!(row_scales.len(), y_acc.len());
    let n_tiles = y_acc.len() / ROW_TILE;
    let tile_stride = (bits as usize) * GROUPS_PER_K_BLK * BYTES_PER_GROUP_PLANE;
    debug_assert_eq!(slab_packed.len(), n_tiles * tile_stride);

    unsafe {
        let lut0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            slab_luts[0].as_ptr() as *const __m128i,
        ));
        let lut1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            slab_luts[1].as_ptr() as *const __m128i,
        ));
        let lut2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            slab_luts[2].as_ptr() as *const __m128i,
        ));
        let lut3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
            slab_luts[3].as_ptr() as *const __m128i,
        ));
        let mask_lo = _mm256_set1_epi8(0x0F);
        let v_act_scale = _mm256_set1_ps(act_lut_scale);

        #[inline(always)]
        unsafe fn decode_plane_avx2(
            p_ptr: *const u8,
            lut0: __m256i,
            lut1: __m256i,
            lut2: __m256i,
            lut3: __m256i,
            mask_lo: __m256i,
        ) -> (__m256i, __m256i, __m256i, __m256i) {
            unsafe {
                let w0 = _mm256_loadu_si256(p_ptr as *const __m256i);
                let w1 = _mm256_loadu_si256(p_ptr.add(32) as *const __m256i);
                let s01_lo = _mm256_add_epi8(
                    _mm256_shuffle_epi8(lut0, _mm256_and_si256(w0, mask_lo)),
                    _mm256_shuffle_epi8(lut1, _mm256_and_si256(w1, mask_lo)),
                );
                let s01_hi = _mm256_add_epi8(
                    _mm256_shuffle_epi8(lut0, _mm256_and_si256(_mm256_srli_epi16(w0, 4), mask_lo)),
                    _mm256_shuffle_epi8(lut1, _mm256_and_si256(_mm256_srli_epi16(w1, 4), mask_lo)),
                );

                let w2 = _mm256_loadu_si256(p_ptr.add(64) as *const __m256i);
                let w3 = _mm256_loadu_si256(p_ptr.add(96) as *const __m256i);
                let s23_lo = _mm256_add_epi8(
                    _mm256_shuffle_epi8(lut2, _mm256_and_si256(w2, mask_lo)),
                    _mm256_shuffle_epi8(lut3, _mm256_and_si256(w3, mask_lo)),
                );
                let s23_hi = _mm256_add_epi8(
                    _mm256_shuffle_epi8(lut2, _mm256_and_si256(_mm256_srli_epi16(w2, 4), mask_lo)),
                    _mm256_shuffle_epi8(lut3, _mm256_and_si256(_mm256_srli_epi16(w3, 4), mask_lo)),
                );

                let p0 = _mm256_add_epi16(
                    _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s01_lo)),
                    _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s23_lo)),
                );
                let p1 = _mm256_add_epi16(
                    _mm256_cvtepi8_epi16(_mm256_extracti128_si256(s01_lo, 1)),
                    _mm256_cvtepi8_epi16(_mm256_extracti128_si256(s23_lo, 1)),
                );
                let p2 = _mm256_add_epi16(
                    _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s01_hi)),
                    _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s23_hi)),
                );
                let p3 = _mm256_add_epi16(
                    _mm256_cvtepi8_epi16(_mm256_extracti128_si256(s01_hi, 1)),
                    _mm256_cvtepi8_epi16(_mm256_extracti128_si256(s23_hi, 1)),
                );
                (p0, p1, p2, p3)
            }
        }

        #[inline(always)]
        unsafe fn scale_and_acc_16(
            tot16: __m256i,
            v_act_scale: __m256,
            scales_ptr: *const f32,
            y_ptr: *mut f32,
        ) {
            unsafe {
                let lo_f = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(tot16)));
                let hi_f =
                    _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(tot16, 1)));
                let sc_lo = _mm256_mul_ps(v_act_scale, _mm256_loadu_ps(scales_ptr));
                let sc_hi = _mm256_mul_ps(v_act_scale, _mm256_loadu_ps(scales_ptr.add(8)));
                _mm256_storeu_ps(y_ptr, _mm256_fmadd_ps(lo_f, sc_lo, _mm256_loadu_ps(y_ptr)));
                _mm256_storeu_ps(
                    y_ptr.add(8),
                    _mm256_fmadd_ps(hi_f, sc_hi, _mm256_loadu_ps(y_ptr.add(8))),
                );
            }
        }

        let packed_base = slab_packed.as_ptr();
        let scales_base = row_scales.as_ptr();
        let y_base = y_acc.as_mut_ptr();

        for t in 0..n_tiles {
            let tile_ptr = packed_base.add(t * tile_stride);
            let (mut tot0, mut tot1, mut tot2, mut tot3) =
                decode_plane_avx2(tile_ptr, lut0, lut1, lut2, lut3, mask_lo);

            let (p1_0, p1_1, p1_2, p1_3) =
                decode_plane_avx2(tile_ptr.add(128), lut0, lut1, lut2, lut3, mask_lo);
            tot0 = _mm256_add_epi16(tot0, _mm256_slli_epi16(p1_0, 1));
            tot1 = _mm256_add_epi16(tot1, _mm256_slli_epi16(p1_1, 1));
            tot2 = _mm256_add_epi16(tot2, _mm256_slli_epi16(p1_2, 1));
            tot3 = _mm256_add_epi16(tot3, _mm256_slli_epi16(p1_3, 1));

            if bits == 3 {
                let (p2_0, p2_1, p2_2, p2_3) =
                    decode_plane_avx2(tile_ptr.add(256), lut0, lut1, lut2, lut3, mask_lo);
                tot0 = _mm256_add_epi16(tot0, _mm256_slli_epi16(p2_0, 2));
                tot1 = _mm256_add_epi16(tot1, _mm256_slli_epi16(p2_1, 2));
                tot2 = _mm256_add_epi16(tot2, _mm256_slli_epi16(p2_2, 2));
                tot3 = _mm256_add_epi16(tot3, _mm256_slli_epi16(p2_3, 2));
            }

            let sp = scales_base.add(t * ROW_TILE);
            let yp = y_base.add(t * ROW_TILE);
            scale_and_acc_16(tot0, v_act_scale, sp, yp);
            scale_and_acc_16(tot1, v_act_scale, sp.add(16), yp.add(16));
            scale_and_acc_16(tot2, v_act_scale, sp.add(32), yp.add(32));
            scale_and_acc_16(tot3, v_act_scale, sp.add(48), yp.add(48));
        }
    }
}

/// aarch64 `NEON` `vqtbl1q_s8` (`tbl`) bit-plane LUT microkernel.
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemv_slab_neon(
    slab_packed: &[u8],
    slab_luts: &[[i8; 16]; GROUPS_PER_K_BLK],
    act_lut_scale: f32,
    row_scales: &[f32],
    y_acc: &mut [f32],
    bits: u8,
) {
    use std::arch::aarch64::*;

    debug_assert_eq!(y_acc.len() % ROW_TILE, 0);
    debug_assert_eq!(row_scales.len(), y_acc.len());
    let n_tiles = y_acc.len() / ROW_TILE;
    let tile_stride = (bits as usize) * GROUPS_PER_K_BLK * BYTES_PER_GROUP_PLANE;

    unsafe {
        let lut0 = vld1q_s8(slab_luts[0].as_ptr());
        let lut1 = vld1q_s8(slab_luts[1].as_ptr());
        let lut2 = vld1q_s8(slab_luts[2].as_ptr());
        let lut3 = vld1q_s8(slab_luts[3].as_ptr());
        let mask_lo = vdupq_n_u8(0x0F);
        let v_act = vdupq_n_f32(act_lut_scale);

        for t in 0..n_tiles {
            let tile_ptr = slab_packed.as_ptr().add(t * tile_stride);
            let mut tot = [vdupq_n_s16(0); 8];

            for b in 0..(bits as usize) {
                let p_ptr = tile_ptr.add(b * 128);
                for half in 0..2usize {
                    let off = half * 16;
                    let w0 = vld1q_u8(p_ptr.add(off));
                    let w1 = vld1q_u8(p_ptr.add(32 + off));
                    let w2 = vld1q_u8(p_ptr.add(64 + off));
                    let w3 = vld1q_u8(p_ptr.add(96 + off));

                    let s01_lo = vaddq_s8(
                        vqtbl1q_s8(lut0, vandq_u8(w0, mask_lo)),
                        vqtbl1q_s8(lut1, vandq_u8(w1, mask_lo)),
                    );
                    let s23_lo = vaddq_s8(
                        vqtbl1q_s8(lut2, vandq_u8(w2, mask_lo)),
                        vqtbl1q_s8(lut3, vandq_u8(w3, mask_lo)),
                    );
                    let s01_hi = vaddq_s8(
                        vqtbl1q_s8(lut0, vshrq_n_u8(w0, 4)),
                        vqtbl1q_s8(lut1, vshrq_n_u8(w1, 4)),
                    );
                    let s23_hi = vaddq_s8(
                        vqtbl1q_s8(lut2, vshrq_n_u8(w2, 4)),
                        vqtbl1q_s8(lut3, vshrq_n_u8(w3, 4)),
                    );

                    let sh = vdupq_n_s16(b as i16);
                    let p_lo_0 = vshlq_s16(vaddl_s8(vget_low_s8(s01_lo), vget_low_s8(s23_lo)), sh);
                    let p_lo_1 = vshlq_s16(vaddl_high_s8(s01_lo, s23_lo), sh);
                    let p_hi_0 = vshlq_s16(vaddl_s8(vget_low_s8(s01_hi), vget_low_s8(s23_hi)), sh);
                    let p_hi_1 = vshlq_s16(vaddl_high_s8(s01_hi, s23_hi), sh);

                    tot[half * 2] = vaddq_s16(tot[half * 2], p_lo_0);
                    tot[half * 2 + 1] = vaddq_s16(tot[half * 2 + 1], p_lo_1);
                    tot[4 + half * 2] = vaddq_s16(tot[4 + half * 2], p_hi_0);
                    tot[4 + half * 2 + 1] = vaddq_s16(tot[4 + half * 2 + 1], p_hi_1);
                }
            }

            let sp = row_scales.as_ptr().add(t * ROW_TILE);
            let yp = y_acc.as_mut_ptr().add(t * ROW_TILE);
            for (chunk, &v16) in tot.iter().enumerate() {
                let off = chunk * 8;
                let f_lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16)));
                let f_hi = vcvtq_f32_s32(vmovl_high_s16(v16));
                let sc_lo = vmulq_f32(v_act, vld1q_f32(sp.add(off)));
                let sc_hi = vmulq_f32(v_act, vld1q_f32(sp.add(off + 4)));
                vst1q_f32(yp.add(off), vfmaq_f32(vld1q_f32(yp.add(off)), f_lo, sc_lo));
                vst1q_f32(
                    yp.add(off + 4),
                    vfmaq_f32(vld1q_f32(yp.add(off + 4)), f_hi, sc_hi),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Hybrid-CPU Topology Detector & 8 MiB Adaptive P / P+E Dispatcher
// ---------------------------------------------------------------------------

/// Physical core topology partitioned into SMT-free P-cores and E-cores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuTopology {
    /// Lowest logical CPU ID per physical P-core (SMT sibling threads excluded).
    pub p_cores: Vec<usize>,
    /// Physical E-core logical CPU IDs (`1` sibling per core).
    pub e_cores: Vec<usize>,
    /// Whether this topology was parsed from Linux sysfs `thread_siblings_list`.
    pub from_sysfs: bool,
}

impl CpuTopology {
    /// Detects host hybrid CPU topology from `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list`
    /// with clean fallback when sysfs is unavailable.
    pub fn detect() -> Self {
        if let Some(topo) = Self::from_sysfs_root(Path::new("/sys/devices/system/cpu")) {
            return topo;
        }
        let n = thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1);
        Self {
            p_cores: (0..n).collect(),
            e_cores: Vec::new(),
            from_sysfs: false,
        }
    }

    /// Parses a Linux `/sys/devices/system/cpu`-shaped directory tree.
    pub fn from_sysfs_root(cpu_root: &Path) -> Option<Self> {
        let entries = fs::read_dir(cpu_root).ok()?;
        // Map canonical physical core (lowest sibling ID) -> sibling count.
        let mut core_sibling_counts: BTreeMap<usize, usize> = BTreeMap::new();

        for entry in entries.flatten() {
            let file_name = entry.file_name();
            let Some(name) = file_name.to_str() else {
                continue;
            };
            let Some(id_str) = name.strip_prefix("cpu") else {
                continue;
            };
            if id_str.is_empty() || !id_str.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }

            let siblings_path = entry.path().join("topology/thread_siblings_list");
            let Ok(raw) = fs::read_to_string(&siblings_path) else {
                continue;
            };
            let siblings = parse_linux_cpulist(&raw);
            if siblings.is_empty() {
                continue;
            }
            let primary_cpu = siblings[0];
            let count = siblings.len();
            core_sibling_counts
                .entry(primary_cpu)
                .and_modify(|c| *c = (*c).max(count))
                .or_insert(count);
        }

        if core_sibling_counts.is_empty() {
            return None;
        }

        let mut p_cores = Vec::new();
        let mut e_cores = Vec::new();
        for (primary_cpu, sibling_count) in core_sibling_counts {
            if sibling_count > 1 {
                p_cores.push(primary_cpu);
            } else {
                e_cores.push(primary_cpu);
            }
        }

        // Homogeneous non-SMT host fallback: if no core has >1 sibling, all physical cores serve as P-cores.
        if p_cores.is_empty() {
            p_cores = std::mem::take(&mut e_cores);
        }

        Some(Self {
            p_cores,
            e_cores,
            from_sysfs: true,
        })
    }

    #[inline]
    pub fn total_physical_cores(&self) -> usize {
        self.p_cores.len() + self.e_cores.len()
    }
}

/// Parses Linux kernel `cpulist` syntax (e.g. `"0-1\n"`, `"16\n"`, `"0,2,4-7"`).
pub fn parse_linux_cpulist(raw: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for part in raw.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((lo_s, hi_s)) = part.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (lo_s.trim().parse::<usize>(), hi_s.trim().parse::<usize>())
                && lo <= hi
            {
                cpus.extend(lo..=hi);
            }
        } else if let Ok(id) = part.parse::<usize>() {
            cpus.push(id);
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    cpus
}

/// Pins the calling thread to `cpu_id` on Linux via `libc::sched_setaffinity`.
#[cfg(target_os = "linux")]
pub(crate) fn pin_current_thread_to_cpu(cpu_id: usize) -> bool {
    #[repr(C, align(8))]
    struct CpuSet {
        bits: [u64; 16], // 128 bytes = 1024 CPUs (glibc `cpu_set_t`)
    }

    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const CpuSet) -> i32;
    }

    if cpu_id >= 1024 {
        return false;
    }
    let mut set = CpuSet { bits: [0u64; 16] };
    set.bits[cpu_id / 64] |= 1u64 << (cpu_id % 64);
    // SAFETY: `pid == 0` targets the calling OS thread; `set` matches Linux/glibc 128-byte `cpu_set_t`.
    unsafe { sched_setaffinity(0, std::mem::size_of::<CpuSet>(), &set) == 0 }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn pin_current_thread_to_cpu(_cpu_id: usize) -> bool {
    false
}

/// Returns up to `num_threads` logical CPU IDs ordered to maximize per-thread L1/L2/VNNI
/// throughput on hybrid/SMT CPUs:
/// 1. Primary physical P-cores (one thread per physical P-core, no SMT sibling collisions)
/// 2. Primary physical E-cores (one thread per physical E-core)
/// 3. Secondary SMT hyperthread siblings (only when `num_threads` exceeds physical core count)
///
/// Intersected with the calling thread's `sched_getaffinity` mask so `taskset`/cgroup limits
/// are strictly honored.
#[cfg(target_os = "linux")]
pub(crate) fn preferred_cpu_ids_for_pool(num_threads: usize) -> Option<Vec<usize>> {
    #[repr(C, align(8))]
    struct CpuSet {
        bits: [u64; 16],
    }

    unsafe extern "C" {
        fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut CpuSet) -> i32;
    }

    if num_threads == 0 {
        return None;
    }
    let mut allowed = CpuSet { bits: [0u64; 16] };
    // SAFETY: `pid == 0` queries the calling thread's 128-byte `cpu_set_t` affinity mask.
    if unsafe { sched_getaffinity(0, std::mem::size_of::<CpuSet>(), &mut allowed) } != 0 {
        return None;
    }
    let is_allowed = |cpu: usize| -> bool {
        cpu < 1024 && (allowed.bits[cpu / 64] & (1u64 << (cpu % 64))) != 0
    };

    let entries = fs::read_dir(Path::new("/sys/devices/system/cpu")).ok()?;
    let mut core_siblings: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for entry in entries.flatten() {
        let fname = entry.file_name();
        let Some(name) = fname.to_str() else { continue };
        let Some(id_str) = name.strip_prefix("cpu") else { continue };
        if id_str.is_empty() || !id_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(raw) = fs::read_to_string(entry.path().join("topology/thread_siblings_list")) else {
            continue;
        };
        let sibs = parse_linux_cpulist(&raw);
        if let Some(&canon) = sibs.first() {
            core_siblings.entry(canon).or_insert(sibs);
        }
    }
    if core_siblings.is_empty() {
        return None;
    }

    let mut p_primary = Vec::new();
    let mut e_primary = Vec::new();
    let mut smt_extra = Vec::new();
    for (_canon, sibs) in core_siblings {
        let is_smt_core = sibs.len() > 1;
        let mut allowed_sibs = sibs.into_iter().filter(|&c| is_allowed(c));
        if let Some(first) = allowed_sibs.next() {
            if is_smt_core {
                p_primary.push(first);
            } else {
                e_primary.push(first);
            }
            smt_extra.extend(allowed_sibs);
        }
    }
    let mut ordered = Vec::with_capacity(p_primary.len() + e_primary.len() + smt_extra.len());
    ordered.extend(p_primary);
    ordered.extend(e_primary);
    ordered.extend(smt_extra);
    if ordered.len() < num_threads {
        return None;
    }
    ordered.truncate(num_threads);
    Some(ordered)
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn preferred_cpu_ids_for_pool(_num_threads: usize) -> Option<Vec<usize>> {
    None
}

#[derive(Clone, Copy)]
struct ErasedTileJob {
    call: unsafe fn(*const (), usize),
    data: *const (),
    next_tile: *const AtomicUsize,
    num_tiles: usize,
}

// SAFETY: `ErasedTileJob` is only constructed from `F: Fn(usize) + Sync` and `AtomicUsize`,
// and every woken worker is joined at the job barrier before stack references expire.
unsafe impl Send for ErasedTileJob {}
unsafe impl Sync for ErasedTileJob {}

unsafe fn call_tile_closure<F: Fn(usize) + Sync>(data: *const (), tile_idx: usize) {
    let f = unsafe { &*(data as *const F) };
    f(tile_idx);
}

struct WorkerGroupState {
    generation: u64,
    shutdown: bool,
    job: Option<ErasedTileJob>,
    completed_workers: usize,
    panic_payload: Option<Box<dyn std::any::Any + Send + 'static>>,
}

struct PinnedWorkerGroup {
    shared: Arc<(Mutex<WorkerGroupState>, Condvar, Condvar)>,
    handles: Vec<JoinHandle<()>>,
    num_workers: usize,
}

impl PinnedWorkerGroup {
    fn spawn(name_prefix: &str, core_ids: &[usize]) -> Self {
        let num_workers = core_ids.len();
        let shared = Arc::new((
            Mutex::new(WorkerGroupState {
                generation: 0,
                shutdown: false,
                job: None,
                completed_workers: 0,
                panic_payload: None,
            }),
            Condvar::new(), // worker wake condvar
            Condvar::new(), // coordinator completion condvar
        ));

        let mut handles = Vec::with_capacity(num_workers);
        for (idx, &cpu_id) in core_ids.iter().enumerate() {
            let group_shared = Arc::clone(&shared);
            let th_name = format!("{name_prefix}-{idx}-cpu{cpu_id}");
            let handle = thread::Builder::new()
                .name(th_name)
                .spawn(move || {
                    let _ = pin_current_thread_to_cpu(cpu_id);
                    let (lock, wake_cv, done_cv) = &*group_shared;
                    let mut seen_gen = 0u64;

                    loop {
                        let job = {
                            let mut st = lock.lock().unwrap();
                            while st.generation == seen_gen && !st.shutdown {
                                st = wake_cv.wait(st).unwrap();
                            }
                            if st.shutdown {
                                return;
                            }
                            seen_gen = st.generation;
                            st.job
                        };

                        let mut caught_panic = None;
                        if let Some(job) = job {
                            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                // SAFETY: `next_tile` and `job.data` remain valid until all workers
                                // increment `completed_workers` and wake `done_cv`.
                                let counter = unsafe { &*job.next_tile };
                                loop {
                                    let tile = counter.fetch_add(1, Ordering::Relaxed);
                                    if tile >= job.num_tiles {
                                        break;
                                    }
                                    unsafe { (job.call)(job.data, tile) };
                                }
                            }));
                            if let Err(payload) = res {
                                caught_panic = Some(payload);
                            }
                        }

                        let mut st = lock.lock().unwrap();
                        if let Some(payload) = caught_panic
                            && st.panic_payload.is_none()
                        {
                            st.panic_payload = Some(payload);
                        }
                        st.completed_workers += 1;
                        if st.completed_workers == num_workers {
                            done_cv.notify_one();
                        }
                    }
                })
                .expect("failed to spawn T-MAC pinned worker thread");
            handles.push(handle);
        }

        Self {
            shared,
            handles,
            num_workers,
        }
    }

    fn launch(&self, job: ErasedTileJob) {
        if self.num_workers == 0 {
            return;
        }
        let (lock, wake_cv, _) = &*self.shared;
        let mut st = lock.lock().unwrap();
        st.job = Some(job);
        st.completed_workers = 0;
        st.panic_payload = None;
        st.generation = st.generation.wrapping_add(1);
        wake_cv.notify_all();
    }

    fn join_round(&self) -> Option<Box<dyn std::any::Any + Send + 'static>> {
        if self.num_workers == 0 {
            return None;
        }
        let (lock, _, done_cv) = &*self.shared;
        let mut st = lock.lock().unwrap();
        while st.completed_workers < self.num_workers {
            st = done_cv.wait(st).unwrap();
        }
        st.job = None;
        st.panic_payload.take()
    }
}

impl Drop for PinnedWorkerGroup {
    fn drop(&mut self) {
        let (lock, wake_cv, _) = &*self.shared;
        {
            let mut st = lock.lock().unwrap();
            st.shutdown = true;
            wake_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Persistent hybrid-CPU worker pool implementing the 8 MiB P-only vs P+E dynamic dispatch law.
pub struct HybridCpuDispatcher {
    topology: CpuTopology,
    dispatch_gate: Mutex<()>,
    p_group: PinnedWorkerGroup,
    e_group: PinnedWorkerGroup,
}

impl HybridCpuDispatcher {
    /// Creates a new persistent pinned worker pool from `topology`.
    pub fn with_topology(topology: CpuTopology) -> Self {
        let p_group = PinnedWorkerGroup::spawn("palito-tmac-p", &topology.p_cores);
        let e_group = PinnedWorkerGroup::spawn("palito-tmac-e", &topology.e_cores);
        Self {
            topology,
            dispatch_gate: Mutex::new(()),
            p_group,
            e_group,
        }
    }

    /// Creates a new dispatcher by probing host topology (`CpuTopology::detect()`).
    pub fn new() -> Self {
        Self::with_topology(CpuTopology::detect())
    }

    /// Lazily initialized process-global `HybridCpuDispatcher`.
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<HybridCpuDispatcher> = OnceLock::new();
        GLOBAL.get_or_init(Self::new)
    }

    #[inline]
    pub fn topology(&self) -> &CpuTopology {
        &self.topology
    }

    /// Returns whether a payload touching `touched_bytes` wakes E-cores (`>= 8 MiB`).
    #[inline]
    pub fn should_wake_e_cores(&self, touched_bytes: usize, num_tiles: usize) -> bool {
        touched_bytes >= TOUCHED_BYTES_THRESHOLD
            && !self.topology.e_cores.is_empty()
            && num_tiles > 1
    }

    /// Executes `f(tile_idx)` for `tile_idx in 0..num_tiles` using lock-free dynamic work-stealing:
    /// - `touched_bytes < 8 MiB`: wakes **only P-cores (`8P`)**, keeping E-cores asleep (`0 µs` E-core barrier).
    /// - `touched_bytes >= 8 MiB`: wakes **all physical `P + E` cores (`24` cores)** stealing from one
    ///   shared `AtomicUsize::fetch_add(1, Ordering::Relaxed)` counter.
    ///
    /// Returns `true` if E-cores were woken for this dispatch.
    pub fn dispatch_tiles<F>(&self, touched_bytes: usize, num_tiles: usize, f: F) -> bool
    where
        F: Fn(usize) + Sync,
    {
        if num_tiles == 0 {
            return false;
        }
        if num_tiles == 1 || self.p_group.num_workers == 0 {
            for t in 0..num_tiles {
                f(t);
            }
            return false;
        }

        let _guard = self.dispatch_gate.lock().unwrap();
        let wake_e = self.should_wake_e_cores(touched_bytes, num_tiles);
        let next_tile = AtomicUsize::new(0);

        let job = ErasedTileJob {
            call: call_tile_closure::<F>,
            data: (&raw const f) as *const (),
            next_tile: &raw const next_tile,
            num_tiles,
        };

        struct JoinGuard<'a> {
            p_group: &'a PinnedWorkerGroup,
            e_group: Option<&'a PinnedWorkerGroup>,
            joined: bool,
        }

        impl Drop for JoinGuard<'_> {
            fn drop(&mut self) {
                if !self.joined {
                    let _ = self.p_group.join_round();
                    if let Some(eg) = self.e_group {
                        let _ = eg.join_round();
                    }
                }
            }
        }

        let mut join_guard = JoinGuard {
            p_group: &self.p_group,
            e_group: wake_e.then_some(&self.e_group),
            joined: false,
        };

        self.p_group.launch(job);
        if wake_e {
            self.e_group.launch(job);
        }

        let panic_p = self.p_group.join_round();
        let panic_e = if wake_e {
            self.e_group.join_round()
        } else {
            None
        };
        join_guard.joined = true;

        if let Some(payload) = panic_p.or(panic_e) {
            std::panic::resume_unwind(payload);
        }

        wake_e
    }
}

impl Default for HybridCpuDispatcher {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Install-Time Host ISA Cache (`HostIsaCache`)
// ---------------------------------------------------------------------------

/// Manages host-ISA specialized `TmacMatrix` artifacts on disk.
pub struct HostIsaCache;

impl HostIsaCache {
    /// Returns the deterministic host ISA specialization tag used for cache directory isolation.
    pub fn host_isa_tag() -> &'static str {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return "x86_64-avx2-vpshufb-k16";
            }
            return "x86_64-scalar-k16";
        }
        #[cfg(target_arch = "aarch64")]
        {
            return "aarch64-neon-tbl-k16";
        }
        #[allow(unreachable_code)]
        "generic-scalar-k16"
    }

    /// Resolves the base ISA cache directory:
    /// 1. `$PALITO_ISA_CACHE_DIR/<isa-tag>` (hermetic override)
    /// 2. `$XDG_CACHE_HOME/palito/isa/<isa-tag>`
    /// 3. `~/.cache/palito/isa/<isa-tag>`
    pub fn base_dir() -> PathBuf {
        let isa_tag = Self::host_isa_tag();
        if let Some(override_dir) = non_empty_env_path("PALITO_ISA_CACHE_DIR") {
            return override_dir.join(isa_tag);
        }
        if let Some(xdg) = non_empty_env_path("XDG_CACHE_HOME") {
            return xdg.join("palito").join("isa").join(isa_tag);
        }
        if let Some(home) = non_empty_env_path("HOME") {
            return home.join(".cache").join("palito").join("isa").join(isa_tag);
        }
        PathBuf::from(".palito-isa-cache").join(isa_tag)
    }

    /// Computes the canonical host-ISA cache path for `(model_sha256, tensor_name, bits)`.
    pub fn cache_path_for(model_sha256: &str, tensor_name: &str, bits: u8) -> PathBuf {
        let model_dir = sanitize_component(model_sha256);
        let tensor_stem = sanitize_component(tensor_name);
        let name_hash = fnv1a_64(tensor_name.as_bytes());
        let filename = format!("{tensor_stem}_{name_hash:016x}.b{bits}.tmac");
        Self::base_dir().join(model_dir).join(filename)
    }

    /// Atomically serializes and saves `matrix` under the resolved host ISA cache path.
    pub fn save_tensor(
        model_sha256: &str,
        tensor_name: &str,
        matrix: &TmacMatrix,
    ) -> Result<PathBuf> {
        static NEXT_SEQ: AtomicU64 = AtomicU64::new(0);

        let target_path = Self::cache_path_for(model_sha256, tensor_name, matrix.bits);
        if let Some(parent) = target_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let seq = NEXT_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let staging_path = target_path.with_extension(format!("tmac.staging.{pid}.{seq}"));
        let payload = matrix.to_bytes();
        fs::write(&staging_path, &payload)?;
        if let Err(err) = fs::rename(&staging_path, &target_path) {
            let _ = fs::remove_file(&staging_path);
            return Err(Error::Io(err));
        }
        Ok(target_path)
    }

    /// Loads and validates a cached `TmacMatrix` for `(model_sha256, tensor_name, bits)`.
    pub fn load_tensor(model_sha256: &str, tensor_name: &str, bits: u8) -> Result<TmacMatrix> {
        let path = Self::cache_path_for(model_sha256, tensor_name, bits);
        let bytes = fs::read(&path)?;
        let mat = TmacMatrix::from_bytes(&bytes)?;
        if mat.bits != bits {
            return Err(Error::Invalid(format!(
                "HostIsaCache::load_tensor bit mismatch: requested {bits}, cached {}",
                mat.bits
            )));
        }
        Ok(mat)
    }

    /// Transcodes eligible tensors inside a `.palito` (`PLT1`/`PLT2`) file into
    /// host-native `TmacMatrix` bit-plane slabs under `~/.cache/palito/isa/<isa-tag>/`.
    /// Returns the number of tensors cached.
    pub fn optimize_palito_file(
        path: &Path,
        model_sha256: Option<&str>,
        bits: u8,
    ) -> Result<usize> {
        use crate::{
            nvfp4::NvFp4TensorHost,
            plt1::{Codec, Plt1Index, is_plt1_file},
        };
        use std::io::{Read, Seek, SeekFrom};

        if !is_plt1_file(path) {
            return Ok(0);
        }
        let mut file = fs::File::open(path)?;
        let index = Plt1Index::read_from(&mut file)?;
        let fallback_id;
        let model_id = match model_sha256 {
            Some(s) if !s.is_empty() => s,
            _ => {
                let len = file.metadata().map_or(0, |m| m.len());
                fallback_id = format!("{:016x}-{len}", fnv1a_64(path.to_string_lossy().as_bytes()));
                &fallback_id
            }
        };

        let mut cached_count = 0usize;
        for desc in &index.tensors {
            if Self::cache_path_for(model_id, &desc.name, bits).is_file() {
                cached_count += 1;
                continue;
            }
            match desc.codec {
                Codec::NvFp4Blk16 => {
                    file.seek(SeekFrom::Start(desc.data_offset))?;
                    let mut raw = vec![0u8; desc.data_size as usize];
                    file.read_exact(&mut raw)?;
                    let host = NvFp4TensorHost::from_bytes(&raw, desc.rows as usize, desc.cols as usize)?;
                    let f32_w = host.dequantize();
                    let tmac = TmacMatrix::quantize(
                        &f32_w,
                        desc.rows as usize,
                        desc.cols as usize,
                        bits,
                        None,
                        desc.teal_thresholds,
                    )?;
                    Self::save_tensor(model_id, &desc.name, &tmac)?;
                    cached_count += 1;
                }
                Codec::TmacBitPlane => {
                    file.seek(SeekFrom::Start(desc.data_offset))?;
                    let mut raw = vec![0u8; desc.data_size as usize];
                    file.read_exact(&mut raw)?;
                    let tmac = TmacMatrix::from_bytes(&raw)?;
                    Self::save_tensor(model_id, &desc.name, &tmac)?;
                    cached_count += 1;
                }
                _ => {}
            }
        }
        Ok(cached_count)
    }
}

fn non_empty_env_path(var: &str) -> Option<PathBuf> {
    let val = std::env::var_os(var)?;
    if val.is_empty() {
        return None;
    }
    Some(PathBuf::from(val))
}

fn sanitize_component(raw: &str) -> String {
    if raw.is_empty() {
        return "_empty".into();
    }
    let mapped: String = raw
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '.' || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    if mapped == "." || mapped == ".." {
        format!("_{}", mapped.len())
    } else {
        mapped
    }
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

// ---------------------------------------------------------------------------
// Live Unit & Hardware Verification Tests (`i9-14900K`)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_f32_unit(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
        }

        fn next_normal(&mut self) -> f32 {
            let u1 = self.next_f32_unit().max(1e-7);
            let u2 = self.next_f32_unit();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        }
    }

    fn fp32_matvec(weights: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0.0f64;
            let row = &weights[r * cols..(r + 1) * cols];
            for c in 0..cols {
                acc += f64::from(row[c]) * f64::from(x[c]);
            }
            y[r] = acc as f32;
        }
        y
    }

    fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&va, &vb) in a.iter().zip(b.iter()) {
            dot += f64::from(va) * f64::from(vb);
            na += f64::from(va) * f64::from(va);
            nb += f64::from(vb) * f64::from(vb);
        }
        dot / ((na * nb).sqrt() + 1e-18)
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()))
    }

    #[test]
    fn tmac_2bit_and_3bit_avx2_match_scalar_bit_exact_and_fp32_cosine() {
        let mut rng = SplitMix64::new(0x51C0_1490_0001);
        let rows = 512usize;
        let cols = 768usize;

        let x: Vec<f32> = (0..cols).map(|_| rng.next_normal()).collect();

        for &bits in &[2u8, 3u8] {
            // Generate continuous ParetoQ/QAT-style weights (row-scaled symmetric levels + continuous
            // fine-tuning perturbation) so pre-quantization FP32 `W * x` is genuinely continuous while
            // testing end-to-end quantize -> AVX2 vpshufb vs scalar & exact FP32 matvec.
            let n_lvls = 1usize << bits;
            let max_lvl = (n_lvls - 1) as f32 * 0.5;
            let jitter_std = if bits == 2 { 0.14f32 } else { 0.16f32 };

            let mut weights = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let row_scale = 0.03 + 0.05 * rng.next_f32_unit();
                for c in 0..cols {
                    let q = (rng.next_u64() as usize) % n_lvls;
                    let centroid = (q as f32) - max_lvl;
                    let perturbed = centroid + jitter_std * rng.next_normal();
                    weights[r * cols + c] = row_scale * perturbed;
                }
            }

            let mat = TmacMatrix::quantize(&weights, rows, cols, bits, None, [0.0; 4])
                .expect("quantize should succeed");

            // Verify serialization round-trip preserves exact struct equality.
            let encoded = mat.to_bytes();
            let decoded = TmacMatrix::from_bytes(&encoded).expect("from_bytes should succeed");
            assert_eq!(mat, decoded);

            let mut y_scalar = vec![0.0f32; rows];
            let mut y_avx2_st = vec![0.0f32; rows];
            let mut y_dispatched = vec![0.0f32; rows];

            mat.gemv_scalar(&x, &mut y_scalar, None).unwrap();
            mat.gemv_simd_single_thread(&x, &mut y_avx2_st, BlockTealMode::Dense)
                .unwrap();
            mat.gemv(&x, &mut y_dispatched, None).unwrap();

            let diff_st = max_abs_diff(&y_scalar, &y_avx2_st);
            let diff_mt = max_abs_diff(&y_scalar, &y_dispatched);
            assert!(
                diff_st < 1e-6 && diff_mt < 1e-6,
                "bits={bits}: AVX2 vs scalar diff exceeded 1e-6 (st={diff_st}, mt={diff_mt})"
            );
            // Verify bit-for-bit identity between scalar and AVX2 vpshufb!
            for r in 0..rows {
                assert_eq!(
                    y_scalar[r].to_bits(),
                    y_avx2_st[r].to_bits(),
                    "bits={bits} row={r}: AVX2 and scalar differed in ULP"
                );
            }

            // 1. Compare against exact FP32 matvec on dequantized bit-planes (isolates INT8 LUT fidelity).
            let w_deq = mat.dequantize_f32();
            let y_deq_fp32 = fp32_matvec(&w_deq, &x, rows, cols);
            let cos_lut = cosine_similarity(&y_avx2_st, &y_deq_fp32);

            // 2. Compare against exact pre-quantization continuous FP32 matvec.
            let y_orig_fp32 = fp32_matvec(&weights, &x, rows, cols);
            let cos_fp32 = cosine_similarity(&y_avx2_st, &y_orig_fp32);

            println!(
                "[Test 1] bits={bits}: max_diff={diff_st:.2e}, cos_vs_deq_fp32={cos_lut:.6}, cos_vs_orig_fp32={cos_fp32:.6}"
            );

            assert!(
                cos_lut > 0.9995,
                "bits={bits}: INT8 vpshufb LUT cosine too low ({cos_lut})"
            );
            if bits == 3 {
                assert!(
                    cos_fp32 > 0.995,
                    "3-bit cosine vs FP32 matvec expected > 0.995, got {cos_fp32}"
                );
            } else {
                assert!(
                    cos_fp32 > 0.985,
                    "2-bit cosine vs FP32 matvec expected > 0.985, got {cos_fp32}"
                );
            }
        }

        // Also test unaligned ragged shapes (rows not multiple of 64, cols not multiple of 16).
        let ragged_r = 131usize;
        let ragged_c = 150usize;
        let ragged_w: Vec<f32> = (0..ragged_r * ragged_c)
            .map(|_| rng.next_normal() * 0.1)
            .collect();
        let ragged_x: Vec<f32> = (0..ragged_c).map(|_| rng.next_normal()).collect();
        let ragged_mat =
            TmacMatrix::quantize(&ragged_w, ragged_r, ragged_c, 3, None, [0.0; 4]).unwrap();
        let mut ry_s = vec![0.0f32; ragged_r];
        let mut ry_v = vec![0.0f32; ragged_r];
        ragged_mat.gemv_scalar(&ragged_x, &mut ry_s, None).unwrap();
        ragged_mat.gemv(&ragged_x, &mut ry_v, None).unwrap();
        assert_eq!(max_abs_diff(&ry_s, &ry_v), 0.0);
    }

    #[test]
    fn block_teal_channel_sorted_preserves_cosine_and_skips_cold_slabs() {
        // Exact Qwen3-30B-A3B expert W_down shape: M = 2048, K = 768 (48 slabs of K_BLK = 16).
        let rows = 2048usize;
        let cols = 768usize;
        let mut rng = SplitMix64::new(0x51C0_1490_0002);

        let w_down: Vec<f32> = (0..rows * cols)
            .map(|_| rng.next_normal() * (1.0 / (cols as f32).sqrt()))
            .collect();

        // Realistic SwiGLU channel distribution (`h_c = SiLU(g_c) * u_c` with persistent hot/cold channels).
        let mut ch_bias = vec![0.0f32; cols];
        let mut ch_scale = vec![0.0f32; cols];
        for c in 0..cols {
            ch_bias[c] = -0.30 + 0.75 * rng.next_normal();
            ch_scale[c] = (0.50 * rng.next_normal()).exp();
        }

        let sample_swiglu = |rng: &mut SplitMix64| -> Vec<f32> {
            (0..cols)
                .map(|c| {
                    let g = rng.next_normal() * ch_scale[c] + ch_bias[c];
                    let u = rng.next_normal() * ch_scale[c];
                    let silu = g / (1.0 + (-g).exp());
                    silu * u
                })
                .collect()
        };

        // Offline calibration over 128 tokens to rank channels by E[|h_c|] and calibrate TEAL thresholds.
        let mut mean_abs = vec![0.0f64; cols];
        let mut cal_vecs: Vec<Vec<f32>> = Vec::with_capacity(128);
        for _ in 0..128 {
            let h = sample_swiglu(&mut rng);
            for (c, &v) in h.iter().enumerate() {
                mean_abs[c] += f64::from(v.abs());
            }
            cal_vecs.push(h);
        }

        let mut perm: Vec<u16> = (0..cols as u16).collect();
        perm.sort_by(|&a, &b| {
            mean_abs[b as usize]
                .total_cmp(&mean_abs[a as usize])
                .then_with(|| a.cmp(&b))
        });

        let cal_refs: Vec<&[f32]> = cal_vecs.iter().map(Vec::as_slice).collect();
        let teal_thresholds =
            TmacMatrix::calibrate_teal_thresholds(&cal_refs, cols, Some(&perm)).unwrap();

        let mat_2b =
            TmacMatrix::quantize(&w_down, rows, cols, 2, Some(perm.clone()), teal_thresholds)
                .unwrap();
        let mat_3b =
            TmacMatrix::quantize(&w_down, rows, cols, 3, Some(perm.clone()), teal_thresholds)
                .unwrap();

        // Crucial Silicon Discovery Check: Full-M K_BLK = 16 slab size > 4 KiB OS page!
        assert_eq!(mat_2b.slab_bytes(), 8 * 1024);
        assert_eq!(mat_3b.slab_bytes(), 12 * 1024);
        assert!(mat_2b.slab_bytes() > 4096 && mat_3b.slab_bytes() > 4096);

        // Evaluate 40% (`level = 1`) and 50% (`level = 2`) Block-TEAL over 16 unseen test tokens.
        let n_eval = 16usize;
        let mut cos_40_sum = 0.0f64;
        let mut cos_50_sum = 0.0f64;
        let mut active_40_sum = 0usize;
        let mut active_50_sum = 0usize;

        for tok in 0..n_eval {
            let h = sample_swiglu(&mut rng);
            let mut y_dense = vec![0.0f32; rows];
            let mut y_sp40 = vec![0.0f32; rows];
            let mut y_sp50 = vec![0.0f32; rows];

            let st_dense = mat_3b.gemv(&h, &mut y_dense, None).unwrap();
            let st_40 = mat_3b.gemv(&h, &mut y_sp40, Some(1)).unwrap();
            let st_50 = mat_3b.gemv(&h, &mut y_sp50, Some(2)).unwrap();

            assert_eq!(st_dense.active_slabs, 48);
            assert!(st_40.active_slabs < 48);
            assert!(st_50.active_slabs < st_40.active_slabs);

            // On token 0, poison EVERY inactive slab in a cloned matrix with 0xFF and prove
            // the AVX2 GEMV output is bit-for-bit unchanged (zero cold-slab memory reads!).
            if tok == 0 {
                let active_set = mat_3b
                    .select_active_k_blocks(&h, BlockTealMode::Level(2))
                    .unwrap();
                let mut poisoned = mat_3b.clone();
                let sb = poisoned.slab_bytes();
                for kb in 0..poisoned.num_k_blocks() {
                    if !active_set.contains(&kb) {
                        poisoned.packed[kb * sb..(kb + 1) * sb].fill(0xFF);
                    }
                }
                let mut y_poisoned = vec![0.0f32; rows];
                poisoned.gemv(&h, &mut y_poisoned, Some(2)).unwrap();
                for r in 0..rows {
                    assert_eq!(
                        y_sp50[r].to_bits(),
                        y_poisoned[r].to_bits(),
                        "cold slab was read despite Block-TEAL skip!"
                    );
                }
            }

            cos_40_sum += cosine_similarity(&y_dense, &y_sp40);
            cos_50_sum += cosine_similarity(&y_dense, &y_sp50);
            active_40_sum += st_40.active_slabs;
            active_50_sum += st_50.active_slabs;
        }

        let mean_cos_40 = cos_40_sum / (n_eval as f64);
        let mean_cos_50 = cos_50_sum / (n_eval as f64);
        let mean_act_40 = (active_40_sum as f64) / (n_eval as f64);
        let mean_act_50 = (active_50_sum as f64) / (n_eval as f64);

        println!(
            "[Test 2] Block-TEAL W_down (2048x768, sorted): 40% sp -> active={mean_act_40:.1}/48, cos={mean_cos_40:.5} | 50% sp -> active={mean_act_50:.1}/48, cos={mean_cos_50:.5}"
        );

        assert!(
            mean_cos_40 > 0.99,
            "40% Block-TEAL expected cosine > 0.99, got {mean_cos_40}"
        );
        assert!(
            mean_cos_50 > 0.99,
            "50% Block-TEAL expected cosine > 0.99, got {mean_cos_50}"
        );
    }

    #[test]
    fn hybrid_topology_detects_p_and_e_cores_without_smt_and_dispatches_cleanly() {
        let dispatcher = HybridCpuDispatcher::global();
        let topo = dispatcher.topology();

        println!(
            "[Test 3] Detected topology (from_sysfs={}): p_cores={:?} ({}), e_cores={:?} ({})",
            topo.from_sysfs,
            topo.p_cores,
            topo.p_cores.len(),
            topo.e_cores,
            topo.e_cores.len()
        );

        assert!(!topo.p_cores.is_empty());
        for &p in &topo.p_cores {
            assert!(
                !topo.e_cores.contains(&p),
                "core {p} cannot be in both p_cores and e_cores"
            );
        }

        // On i9-14900K (32 logical CPUs = 8P x 2HT + 16E), verify exact 8P + 16E SMT-free detection.
        if topo.from_sysfs
            && Path::new("/sys/devices/system/cpu/cpu31/topology/thread_siblings_list").exists()
            && !Path::new("/sys/devices/system/cpu/cpu32").exists()
            && !topo.e_cores.is_empty()
        {
            assert_eq!(topo.p_cores.len(), 8, "expected 8 P-cores on i9-14900K");
            assert_eq!(topo.e_cores.len(), 16, "expected 16 E-cores on i9-14900K");
            assert_eq!(topo.p_cores, vec![0, 2, 4, 6, 8, 10, 12, 14]);
        }

        // Verify < 8 MiB dispatches exclusively to P-cores, and >= 8 MiB wakes P + E cores
        // with bit-for-bit identical numerical outputs!
        let mut rng = SplitMix64::new(0x51C0_1490_0003);
        let rows = 2048usize;
        let cols = 768usize;
        let weights: Vec<f32> = (0..rows * cols).map(|_| rng.next_normal() * 0.05).collect();
        let x: Vec<f32> = (0..cols).map(|_| rng.next_normal()).collect();
        let mat = TmacMatrix::quantize(&weights, rows, cols, 3, None, [0.0; 4]).unwrap();

        let mut y_8p = vec![0.0f32; rows];
        let mut y_24pe = vec![0.0f32; rows];

        let st_small = mat
            .gemv_with_override_bytes(&x, &mut y_8p, BlockTealMode::Dense, dispatcher, None)
            .unwrap();
        assert!(st_small.touched_bytes < TOUCHED_BYTES_THRESHOLD);
        assert!(!st_small.used_e_cores);

        let st_large = mat
            .gemv_with_override_bytes(
                &x,
                &mut y_24pe,
                BlockTealMode::Dense,
                dispatcher,
                Some(TOUCHED_BYTES_THRESHOLD),
            )
            .unwrap();
        if !topo.e_cores.is_empty() {
            assert!(st_large.used_e_cores);
        }

        for r in 0..rows {
            assert_eq!(
                y_8p[r].to_bits(),
                y_24pe[r].to_bits(),
                "row {r} differed between <8MB 8P and >=8MB 8P+16E dynamic dispatch"
            );
        }

        // Also test a genuinely >= 8 MiB matrix (`16384 x 2048 @ 2-bit = 8,388,608 B == 8 MiB`)
        // to exercise natural threshold activation and measure live throughput.
        let big_rows = 16_384usize;
        let big_cols = 2_048usize;
        let big_packed = vec![0x5Au8; (big_cols / K_BLK) * (big_rows / ROW_TILE) * 2 * 4 * 32];
        let big_mat = TmacMatrix {
            rows: big_rows,
            cols: big_cols,
            padded_rows: big_rows,
            padded_cols: big_cols,
            bits: 2,
            codec: Codec::TmacBitPlane,
            packed: big_packed,
            row_scales: vec![0.02f32; big_rows],
            perm_k: None,
            teal_thresholds: [0.0; 4],
        };
        assert_eq!(big_mat.packed.len(), TOUCHED_BYTES_THRESHOLD);

        let big_x: Vec<f32> = (0..big_cols).map(|_| rng.next_normal()).collect();
        let mut big_y = vec![0.0f32; big_rows];
        let _ = big_mat.gemv(&big_x, &mut big_y, None).unwrap(); // warmup
        let mut best_big = f64::INFINITY;
        let mut big_stats = TealExecStats {
            active_slabs: 0,
            total_slabs: 0,
            touched_bytes: 0,
            used_e_cores: false,
        };
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            big_stats = big_mat.gemv(&big_x, &mut big_y, None).unwrap();
            best_big = best_big.min(t0.elapsed().as_secs_f64());
        }
        if !topo.e_cores.is_empty() {
            assert!(big_stats.used_e_cores);
        }
        let mut big_y_scalar = vec![0.0f32; big_rows];
        big_mat.gemv_scalar(&big_x, &mut big_y_scalar, None).unwrap();
        for r in 0..big_rows {
            assert_eq!(big_y[r].to_bits(), big_y_scalar[r].to_bits());
        }

        // Also benchmark a 96-expert MoE batch (96 * 2048 * 768 @ 3b = 56.6 MB > 36 MiB L3)
        // across 8P+16E dynamic work-stealing to verify real sustained DDR5 bandwidth!
        let n_exps = 96usize;
        let exp_mats: Vec<TmacMatrix> = (0..n_exps)
            .map(|e| TmacMatrix {
                rows,
                cols,
                padded_rows: rows,
                padded_cols: cols,
                bits: 3,
                codec: Codec::TmacBitPlane,
                packed: vec![(0x35u8).wrapping_add(e as u8); (cols / K_BLK) * (rows / ROW_TILE) * 3 * 4 * 32],
                row_scales: vec![0.02f32; rows],
                perm_k: None,
                teal_thresholds: [0.0; 4],
            })
            .collect();
        let exp_refs: Vec<&TmacMatrix> = exp_mats.iter().collect();
        let exp_xs: Vec<&[f32]> = (0..n_exps).map(|_| x.as_slice()).collect();
        let mut exp_ys_buf: Vec<Vec<f32>> = (0..n_exps).map(|_| vec![0.0f32; rows]).collect();
        {
            let mut ys_slices: Vec<&mut [f32]> =
                exp_ys_buf.iter_mut().map(Vec::as_mut_slice).collect();
            TmacMatrix::gemv_batch(&exp_refs, &exp_xs, &mut ys_slices, BlockTealMode::Dense, dispatcher).unwrap();
        }
        let mut best_batch = f64::INFINITY;
        let mut batch_stats = big_stats;
        for _ in 0..5 {
            let mut ys_slices: Vec<&mut [f32]> =
                exp_ys_buf.iter_mut().map(Vec::as_mut_slice).collect();
            let t0 = std::time::Instant::now();
            batch_stats = TmacMatrix::gemv_batch(
                &exp_refs,
                &exp_xs,
                &mut ys_slices,
                BlockTealMode::Dense,
                dispatcher,
            )
            .unwrap();
            best_batch = best_batch.min(t0.elapsed().as_secs_f64());
        }
        if !topo.e_cores.is_empty() {
            assert!(batch_stats.used_e_cores);
        }

        println!(
            "[Test 3] 8 MiB single-mat P+E: {:.3} ms ({:.2} GB/s) | 56.6 MB L3-busted 96-exp batch P+E: {:.3} ms ({:.2} GB/s)",
            best_big * 1e3,
            (big_stats.touched_bytes as f64) / best_big / 1e9,
            best_batch * 1e3,
            (batch_stats.touched_bytes as f64) / best_batch / 1e9
        );
    }

    #[test]
    fn host_isa_cache_round_trips_hermetically() {
        static ENV_LOCK: Mutex<()> = Mutex::new(());
        let _env_guard = ENV_LOCK.lock().unwrap();

        let test_dir = std::env::current_dir()
            .unwrap()
            .join(format!(".palito-isa-cache-test-{}", std::process::id()));

        struct CleanupGuard {
            dir: PathBuf,
            prev_env: Option<std::ffi::OsString>,
        }

        impl Drop for CleanupGuard {
            fn drop(&mut self) {
                match &self.prev_env {
                    Some(val) => unsafe { std::env::set_var("PALITO_ISA_CACHE_DIR", val) },
                    None => unsafe { std::env::remove_var("PALITO_ISA_CACHE_DIR") },
                }
                let _ = fs::remove_dir_all(&self.dir);
            }
        }

        let _cleanup = CleanupGuard {
            dir: test_dir.clone(),
            prev_env: std::env::var_os("PALITO_ISA_CACHE_DIR"),
        };

        // SAFETY: Serialized by `ENV_LOCK` within unit tests.
        unsafe {
            std::env::set_var("PALITO_ISA_CACHE_DIR", &test_dir);
        }

        let model_sha = "a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0";
        let tensor_name = "blk.17.ffn_down_exps.weight/expert_3";

        let expected_prefix = test_dir.join(HostIsaCache::host_isa_tag());
        let resolved_path = HostIsaCache::cache_path_for(model_sha, tensor_name, 3);
        assert!(
            resolved_path.starts_with(&expected_prefix),
            "cache_path_for ({resolved_path:?}) did not start with {expected_prefix:?}"
        );

        let mut rng = SplitMix64::new(0x51C0_1490_0004);
        let rows = 128usize;
        let cols = 64usize;
        let weights: Vec<f32> = (0..rows * cols).map(|_| rng.next_normal() * 0.08).collect();
        let perm: Vec<u16> = (0..cols as u16).rev().collect();
        let thresholds = [0.05, 0.12, 0.19, 0.27];

        let orig = TmacMatrix::quantize(&weights, rows, cols, 3, Some(perm), thresholds).unwrap();
        let saved_path = HostIsaCache::save_tensor(model_sha, tensor_name, &orig).unwrap();
        assert_eq!(saved_path, resolved_path);
        assert!(saved_path.is_file());

        let loaded = HostIsaCache::load_tensor(model_sha, tensor_name, 3).unwrap();
        assert_eq!(orig, loaded);

        // Verify bit-mismatch guard rejects loading with wrong bit width.
        assert!(HostIsaCache::load_tensor(model_sha, tensor_name, 2).is_err());

        // Verify GEMV parity after reload.
        let x: Vec<f32> = (0..cols).map(|_| rng.next_normal()).collect();
        let mut y_orig = vec![0.0f32; rows];
        let mut y_load = vec![0.0f32; rows];
        orig.gemv(&x, &mut y_orig, Some(1)).unwrap();
        loaded.gemv(&x, &mut y_load, Some(1)).unwrap();
        assert_eq!(y_orig, y_load);

        println!(
            "[Test 4] Hermetic HostIsaCache round-trip verified at {:?}",
            saved_path
        );
    }
}

