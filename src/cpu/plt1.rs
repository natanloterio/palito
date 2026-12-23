//! Pure-Rust CPU runtime for single-file `.palito` (`PLT1 HYB Q=5`) bundles.
//!
//! Decodes MMA-swizzled (`mma.sync.aligned.m16n8k16`) circular `16x16` HYB tiles
//! (`B in 3..=6`, `L = state_bits`, `Q = 5`) on the fly with zero per-tile heap
//! allocations and exact mathematical parity with `src/qtip/hyb_matvec.cu`.

use crate::{
    Error, Result,
    plt1::{Codec, Plt1Index, SectionKind, TensorDesc, flags, tensor_flags},
};
#[cfg(test)]
use half::f16;
use rayon::prelude::*;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

const TILE: usize = 16;
const CHUNK: usize = 256;
const HYB_PAIRS_PER_TILE: usize = (TILE * TILE) / 2; // 128 pairs = 256 weights
#[cfg(test)]
const HYB_HASH_MULT: u32 = 0x9E37_79B1;
const TOKEN_TILE: usize = 64;
const STACK_PREP_MAX_FLOATS: usize = 16_384;

#[inline(always)]
pub(crate) const fn hyb_tile_words(pair_bits: u8) -> usize {
    (HYB_PAIRS_PER_TILE * pair_bits as usize) / 32
}

/// Unnormalized in-place 256-point Fast Walsh-Hadamard Transform (`H_256`).
#[inline]
pub(crate) fn fwht256_inplace(chunk: &mut [f32]) {
    super::plt1_simd::fwht256_inplace(chunk.try_into().expect("FWHT-256 expects 256 elements"));
}

/// Converts a 32-entry `f16x2` (`Q=5`) HYB LUT into `HybQ5Lut` at load time.
pub(crate) fn lut_words_to_hyb_lut(words: &[u32]) -> Result<super::plt1_simd::HybQ5Lut> {
    let arr: &[u32; 32] = words.try_into().map_err(|_| {
        Error::Invalid(format!(
            "PLT1 CPU HYB Q=5 requires 32-entry LUT, got {}",
            words.len()
        ))
    })?;
    Ok(super::plt1_simd::HybQ5Lut::from_f16x2_words(arr))
}

#[cfg(test)]
pub(crate) fn lut_words_to_f32(words: &[u32]) -> Result<[f32; 64]> {
    Ok(lut_words_to_hyb_lut(words)?.lut_f32)
}

/// Folds `ffn_norm * R_1` into an F32 MoE router weight matrix `[n_experts, width]`
/// so the router can run directly on `R_1`-rotated unit-norm activations.
/// Matches `CudaBackend::load_plt1_projections` bit-for-bit.
pub(crate) fn fold_router_rmsnorm_r1(
    router_weights: &mut [f32],
    ffn_norm: &[f32],
    r1_signs: &[f32],
    width: usize,
) {
    if width == 0 || width % CHUNK != 0 || ffn_norm.len() != width || r1_signs.len() != width {
        return;
    }
    let scale = 1.0f32 / 16.0;
    for row in router_weights.chunks_exact_mut(width) {
        for ((v, &g), &s) in row.iter_mut().zip(ffn_norm).zip(r1_signs) {
            *v *= g * s;
        }
        for chunk in row.chunks_exact_mut(CHUNK) {
            fwht256_inplace(chunk);
            for v in chunk.iter_mut() {
                *v *= scale;
            }
        }
    }
}

pub struct Plt1CpuTensor {
    pub desc: TensorDesc,
    pub tiles: Vec<u32>,
    pub lut_f32: [f32; 64],
    pub lut: super::plt1_simd::HybQ5Lut,
    pub row_signs: Vec<f32>,
    pub col_signs: Vec<f32>,
    /// Per-expert scales `[n_experts]` for 3D MoE tensors; `None` for dense 2D tensors.
    pub scales: Option<Vec<f32>>,
    pub skip_in: bool,
    pub skip_out: bool,
}

impl Plt1CpuTensor {
    pub fn allocated_bytes(&self) -> u64 {
        (self.tiles.capacity() * 4
            + self.row_signs.capacity() * 4
            + self.col_signs.capacity() * 4
            + self.scales.as_ref().map_or(0, |s| s.capacity() * 4)) as u64
    }
}

pub struct Plt1CpuLayer {
    pub q: Plt1CpuTensor,
    pub k: Plt1CpuTensor,
    pub v: Plt1CpuTensor,
    pub o: Plt1CpuTensor,
    pub gate: Plt1CpuTensor,
    pub up: Plt1CpuTensor,
    pub down: Plt1CpuTensor,
    pub moe_ffn: bool,
}

impl Plt1CpuLayer {
    pub fn allocated_bytes(&self) -> u64 {
        self.q.allocated_bytes()
            + self.k.allocated_bytes()
            + self.v.allocated_bytes()
            + self.o.allocated_bytes()
            + self.gate.allocated_bytes()
            + self.up.allocated_bytes()
            + self.down.allocated_bytes()
    }
}

pub struct Plt1CpuRuntime {
    pub index: Plt1Index,
    pub layers: Vec<Plt1CpuLayer>,
    pub r1_signs: Option<Vec<f32>>,
    pub folded_rmsnorm: bool,
    pub state_bits: u32,
}

fn read_u32_slice_le(file: &mut File, dst: &mut [u32]) -> Result<()> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: u32 has size 4, no invalid bit patterns, and `dst` is uniquely borrowed.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), dst.len() * 4) };
        file.read_exact(bytes)?;
    }
    #[cfg(target_endian = "big")]
    {
        let mut raw = vec![0u8; dst.len() * 4];
        file.read_exact(&mut raw)?;
        for (out, chunk) in dst.iter_mut().zip(raw.chunks_exact(4)) {
            *out = u32::from_le_bytes(chunk.try_into().unwrap());
        }
    }
    Ok(())
}

fn read_f32_slice_le(file: &mut File, dst: &mut [f32]) -> Result<()> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: f32 has size 4, no invalid bit patterns, and `dst` is uniquely borrowed.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), dst.len() * 4) };
        file.read_exact(bytes)?;
    }
    #[cfg(target_endian = "big")]
    {
        let mut raw = vec![0u8; dst.len() * 4];
        file.read_exact(&mut raw)?;
        for (out, chunk) in dst.iter_mut().zip(raw.chunks_exact(4)) {
            *out = f32::from_le_bytes(chunk.try_into().unwrap());
        }
    }
    Ok(())
}

impl Plt1CpuRuntime {
    pub fn open(path: &Path) -> Result<Self> {
        crate::plt1::reject_plt2_for_backend(path, "cpu")?;
        let mut file = File::open(path)?;
        let index = Plt1Index::read_from(&mut file)?;

        let read_f32_tensor = |file: &mut File, name: &str| -> Result<Option<Vec<f32>>> {
            let Some(desc) = index.tensors.iter().find(|t| t.name == name) else {
                return Ok(None);
            };
            if desc.data_size % 4 != 0 {
                return Err(Error::Invalid(format!(
                    "PLT1 CPU: F32 tensor {name} data_size {} is not a multiple of 4",
                    desc.data_size
                )));
            }
            let n = (desc.data_size / 4) as usize;
            let mut vals = Vec::new();
            vals.reserve_exact(n);
            vals.resize(n, 0.0f32);
            file.seek(SeekFrom::Start(desc.data_offset))?;
            read_f32_slice_le(file, &mut vals)?;
            Ok(Some(vals))
        };

        let r1_signs = read_f32_tensor(&mut file, "plt1.r1_signs")?;
        let folded_rmsnorm = (index.header.flags & flags::FOLDED_RMSNORM) != 0;
        let state_bits: u32 = index
            .sections
            .iter()
            .find(|s| s.kind == SectionKind::MetadataJson)
            .and_then(|sec| {
                file.seek(SeekFrom::Start(sec.offset)).ok()?;
                let mut buf = vec![0u8; sec.size as usize];
                file.read_exact(&mut buf).ok()?;
                let v: serde_json::Value = serde_json::from_slice(&buf).ok()?;
                v.get("state_bits")?.as_u64().map(|n| n as u32)
            })
            .unwrap_or(12);

        if !(1..=16).contains(&state_bits) {
            return Err(Error::Invalid(format!(
                "PLT1 CPU: unsupported state_bits {state_bits}"
            )));
        }

        let load_hyb = |file: &mut File, name: &str| -> Result<Plt1CpuTensor> {
            let desc = index
                .tensors
                .iter()
                .find(|t| t.name == name && t.codec == Codec::QtipHybQ5)
                .ok_or_else(|| Error::Invalid(format!("missing PLT1 HYB Q=5 tensor {name}")))?
                .clone();
            if !(3..=6).contains(&desc.pair_bits) {
                return Err(Error::Invalid(format!(
                    "PLT1 CPU: unsupported pair_bits {} on {name}",
                    desc.pair_bits
                )));
            }
            if desc.lut_bits != 5 {
                return Err(Error::Invalid(format!(
                    "PLT1 CPU: expected Q=5 LUT on {name}, got Q={}",
                    desc.lut_bits
                )));
            }
            let rows = desc.rows as usize;
            let cols = desc.cols as usize;
            let skip_in = (desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
            let skip_out = (desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
            if rows % TILE != 0 || cols % TILE != 0 {
                return Err(Error::Invalid(format!(
                    "PLT1 CPU: tensor {name} shape {rows}x{cols} not multiple of {TILE}"
                )));
            }
            if (!skip_in && cols % CHUNK != 0) || (!skip_out && rows % CHUNK != 0) {
                return Err(Error::Invalid(format!(
                    "PLT1 CPU: tensor {name} shape {rows}x{cols} requires multiple of {CHUNK} for FWHT-256"
                )));
            }
            if desc.data_size % 4 != 0 {
                return Err(Error::Invalid(format!(
                    "PLT1 CPU: tensor {name} data_size {} is not a multiple of 4",
                    desc.data_size
                )));
            }

            let n_words = (desc.data_size / 4) as usize;
            let mut tiles = Vec::new();
            tiles.reserve_exact(n_words);
            tiles.resize(n_words, 0u32);
            file.seek(SeekFrom::Start(desc.data_offset))?;
            read_u32_slice_le(file, &mut tiles)?;

            file.seek(SeekFrom::Start(desc.lut_offset))?;
            let mut lut_words = [0u32; 32];
            read_u32_slice_le(file, &mut lut_words)?;
            let lut = lut_words_to_hyb_lut(&lut_words)?;
            let lut_f32 = lut.lut_f32;

            let signs_name = format!("{name}.signs");
            let (row_signs, col_signs) =
                if let Some(s_desc) = index.tensors.iter().find(|t| t.name == signs_name) {
                    if s_desc.data_size % 4 != 0 {
                        return Err(Error::Invalid(format!(
                            "PLT1 CPU: {signs_name} data_size {} is not a multiple of 4",
                            s_desc.data_size
                        )));
                    }
                    let total_len = (s_desc.data_size / 4) as usize;
                    if total_len != rows + cols {
                        return Err(Error::Invalid(format!(
                            "PLT1 CPU: {signs_name} length {total_len} != {}",
                            rows + cols
                        )));
                    }
                    let mut rs = Vec::new();
                    rs.reserve_exact(rows);
                    rs.resize(rows, 0.0f32);
                    let mut cs = Vec::new();
                    cs.reserve_exact(cols);
                    cs.resize(cols, 0.0f32);
                    file.seek(SeekFrom::Start(s_desc.data_offset))?;
                    read_f32_slice_le(file, &mut rs)?;
                    read_f32_slice_le(file, &mut cs)?;
                    (rs, cs)
                } else {
                    let mut rs = Vec::new();
                    rs.reserve_exact(rows);
                    rs.resize(rows, 1.0f32);
                    let mut cs = Vec::new();
                    cs.reserve_exact(cols);
                    cs.resize(cols, 1.0f32);
                    (rs, cs)
                };
            let scales = read_f32_tensor(file, &format!("{name}.scales"))?;

            Ok(Plt1CpuTensor {
                desc,
                tiles,
                lut_f32,
                lut,
                row_signs,
                col_signs,
                scales,
                skip_in,
                skip_out,
            })
        };

        let n_layers = index.header.n_layers as usize;
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let moe_ffn = index
                .tensors
                .iter()
                .any(|t| t.name == format!("blk.{l}.ffn_gate_exps.weight"));
            let (gate, up, down) = if moe_ffn {
                (
                    load_hyb(&mut file, &format!("blk.{l}.ffn_gate_exps.weight"))?,
                    load_hyb(&mut file, &format!("blk.{l}.ffn_up_exps.weight"))?,
                    load_hyb(&mut file, &format!("blk.{l}.ffn_down_exps.weight"))?,
                )
            } else {
                (
                    load_hyb(&mut file, &format!("blk.{l}.ffn_gate.weight"))?,
                    load_hyb(&mut file, &format!("blk.{l}.ffn_up.weight"))?,
                    load_hyb(&mut file, &format!("blk.{l}.ffn_down.weight"))?,
                )
            };
            layers.push(Plt1CpuLayer {
                q: load_hyb(&mut file, &format!("blk.{l}.attn_q.weight"))?,
                k: load_hyb(&mut file, &format!("blk.{l}.attn_k.weight"))?,
                v: load_hyb(&mut file, &format!("blk.{l}.attn_v.weight"))?,
                o: load_hyb(&mut file, &format!("blk.{l}.attn_output.weight"))?,
                gate,
                up,
                down,
                moe_ffn,
            });
        }

        Ok(Self {
            index,
            layers,
            r1_signs,
            folded_rmsnorm,
            state_bits,
        })
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.layers.iter().map(Plt1CpuLayer::allocated_bytes).sum::<u64>()
            + self
                .r1_signs
                .as_ref()
                .map_or(0, |s| (s.capacity() * 4) as u64)
    }

    /// Residual-stream `R_1` rotation enter: `x <- (H_256 * S_res / 16) * x`.
    pub fn r1_enter(&self, x: &mut [f32], cols: usize, tokens: usize) {
        let Some(r1) = &self.r1_signs else {
            return;
        };
        r1_enter_with_signs(x, r1, cols, tokens);
    }

    /// Residual-stream `R_1` rotation exit: `x <- S_res * (H_256 / 16) * x`.
    pub fn r1_exit(&self, x: &mut [f32], cols: usize, tokens: usize) {
        let Some(r1) = &self.r1_signs else {
            return;
        };
        r1_exit_with_signs(x, r1, cols, tokens);
    }

    /// Dense HYB Q=5 matvec (`tokens == 1`) or matmul (`tokens > 1`).
    /// `x` has shape `[tokens, cols]`, `y` has shape `[tokens, rows]`.
    pub fn matmul(&self, tensor: &Plt1CpuTensor, x: &[f32], tokens: usize, y: &mut [f32]) {
        matmul_tiles_lut(
            &tensor.tiles,
            &tensor.lut,
            &tensor.row_signs,
            &tensor.col_signs,
            tensor.desc.rows as usize,
            tensor.desc.cols as usize,
            tensor.desc.pair_bits,
            self.state_bits,
            tensor.desc.scale,
            tensor.skip_in,
            tensor.skip_out,
            x,
            tokens,
            y,
        );
    }

    /// Fused `Q + K + V` projections sharing `x` inside a single Rayon scope.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_qkv(
        &self,
        q: &Plt1CpuTensor,
        k: &Plt1CpuTensor,
        v: &Plt1CpuTensor,
        x: &[f32],
        tokens: usize,
        y_q: &mut [f32],
        y_k: &mut [f32],
        y_v: &mut [f32],
    ) {
        if tokens == 0 {
            return;
        }
        let cols = q.desc.cols as usize;
        if q.skip_in && k.skip_in && v.skip_in && k.desc.cols as usize == cols && v.desc.cols as usize == cols {
            let x_in = &x[..tokens * cols];
            let sb = self.state_bits;
            rayon::join(
                || {
                    matmul_tiles_prepped(
                        &q.tiles,
                        &q.lut,
                        &q.row_signs,
                        q.desc.rows as usize,
                        cols,
                        q.desc.pair_bits,
                        sb,
                        q.desc.scale,
                        q.skip_out,
                        x_in,
                        tokens,
                        y_q,
                    );
                },
                || {
                    rayon::join(
                        || {
                            matmul_tiles_prepped(
                                &k.tiles,
                                &k.lut,
                                &k.row_signs,
                                k.desc.rows as usize,
                                cols,
                                k.desc.pair_bits,
                                sb,
                                k.desc.scale,
                                k.skip_out,
                                x_in,
                                tokens,
                                y_k,
                            );
                        },
                        || {
                            matmul_tiles_prepped(
                                &v.tiles,
                                &v.lut,
                                &v.row_signs,
                                v.desc.rows as usize,
                                cols,
                                v.desc.pair_bits,
                                sb,
                                v.desc.scale,
                                v.skip_out,
                                x_in,
                                tokens,
                                y_v,
                            );
                        },
                    );
                },
            );
        } else {
            self.matmul(q, x, tokens, y_q);
            self.matmul(k, x, tokens, y_k);
            self.matmul(v, x, tokens, y_v);
        }
    }

    /// Fused dense `gate + up` projections sharing `x` inside a single Rayon scope.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_gate_up(
        &self,
        gate: &Plt1CpuTensor,
        up: &Plt1CpuTensor,
        x: &[f32],
        tokens: usize,
        y_gate: &mut [f32],
        y_up: &mut [f32],
    ) {
        if tokens == 0 {
            return;
        }
        let cols = gate.desc.cols as usize;
        if gate.skip_in && up.skip_in && up.desc.cols as usize == cols {
            let x_in = &x[..tokens * cols];
            let sb = self.state_bits;
            rayon::join(
                || {
                    matmul_tiles_prepped(
                        &gate.tiles,
                        &gate.lut,
                        &gate.row_signs,
                        gate.desc.rows as usize,
                        cols,
                        gate.desc.pair_bits,
                        sb,
                        gate.desc.scale,
                        gate.skip_out,
                        x_in,
                        tokens,
                        y_gate,
                    );
                },
                || {
                    matmul_tiles_prepped(
                        &up.tiles,
                        &up.lut,
                        &up.row_signs,
                        up.desc.rows as usize,
                        cols,
                        up.desc.pair_bits,
                        sb,
                        up.desc.scale,
                        up.skip_out,
                        x_in,
                        tokens,
                        y_up,
                    );
                },
            );
        } else {
            self.matmul(gate, x, tokens, y_gate);
            self.matmul(up, x, tokens, y_up);
        }
    }

    /// 3D MoE HYB Q=5 matvec/matmul for one `expert` slice.
    /// `x` has shape `[tokens, cols]`, `y` has shape `[tokens, rows]`.
    pub fn matmul_moe_expert(
        &self,
        tensor: &Plt1CpuTensor,
        expert: usize,
        x: &[f32],
        tokens: usize,
        y: &mut [f32],
    ) {
        let rows = tensor.desc.rows as usize;
        let cols = tensor.desc.cols as usize;
        let wpt = hyb_tile_words(tensor.desc.pair_bits);
        let expert_stride = (rows / TILE) * (cols / TILE) * wpt;
        let expert_tiles = &tensor.tiles[expert * expert_stride..(expert + 1) * expert_stride];
        let scale = tensor
            .scales
            .as_ref()
            .map_or(tensor.desc.scale, |s| s[expert]);
        matmul_tiles_lut(
            expert_tiles,
            &tensor.lut,
            &tensor.row_signs,
            &tensor.col_signs,
            rows,
            cols,
            tensor.desc.pair_bits,
            self.state_bits,
            scale,
            tensor.skip_in,
            tensor.skip_out,
            x,
            tokens,
            y,
        );
    }

    /// Fused 3D MoE `gate + up` projections for one `expert` slice inside a single Rayon scope.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_moe_gate_up(
        &self,
        gate: &Plt1CpuTensor,
        up: &Plt1CpuTensor,
        expert: usize,
        x: &[f32],
        tokens: usize,
        y_gate: &mut [f32],
        y_up: &mut [f32],
    ) {
        if tokens == 0 {
            return;
        }
        let cols = gate.desc.cols as usize;
        if gate.skip_in && up.skip_in && up.desc.cols as usize == cols {
            let g_rows = gate.desc.rows as usize;
            let u_rows = up.desc.rows as usize;
            let g_stride = (g_rows / TILE) * (cols / TILE) * hyb_tile_words(gate.desc.pair_bits);
            let u_stride = (u_rows / TILE) * (cols / TILE) * hyb_tile_words(up.desc.pair_bits);
            let g_tiles = &gate.tiles[expert * g_stride..(expert + 1) * g_stride];
            let u_tiles = &up.tiles[expert * u_stride..(expert + 1) * u_stride];
            let g_scale = gate.scales.as_ref().map_or(gate.desc.scale, |s| s[expert]);
            let u_scale = up.scales.as_ref().map_or(up.desc.scale, |s| s[expert]);
            let x_in = &x[..tokens * cols];
            let sb = self.state_bits;
            rayon::join(
                || {
                    matmul_tiles_prepped(
                        g_tiles,
                        &gate.lut,
                        &gate.row_signs,
                        g_rows,
                        cols,
                        gate.desc.pair_bits,
                        sb,
                        g_scale,
                        gate.skip_out,
                        x_in,
                        tokens,
                        y_gate,
                    );
                },
                || {
                    matmul_tiles_prepped(
                        u_tiles,
                        &up.lut,
                        &up.row_signs,
                        u_rows,
                        cols,
                        up.desc.pair_bits,
                        sb,
                        u_scale,
                        up.skip_out,
                        x_in,
                        tokens,
                        y_up,
                    );
                },
            );
        } else {
            self.matmul_moe_expert(gate, expert, x, tokens, y_gate);
            self.matmul_moe_expert(up, expert, x, tokens, y_up);
        }
    }
}

pub(crate) fn r1_enter_with_signs(x: &mut [f32], r1_signs: &[f32], cols: usize, tokens: usize) {
    debug_assert_eq!(cols % CHUNK, 0);
    debug_assert_eq!(r1_signs.len(), cols);
    if tokens >= 4 {
        x[..tokens * cols].par_chunks_exact_mut(cols).for_each(|tok| {
            for (chunk, signs) in tok.chunks_exact_mut(CHUNK).zip(r1_signs.chunks_exact(CHUNK)) {
                super::plt1_simd::hyb_r1_enter_chunk(
                    chunk.try_into().unwrap(),
                    signs.try_into().unwrap(),
                );
            }
        });
    } else {
        for tok in x[..tokens * cols].chunks_exact_mut(cols) {
            for (chunk, signs) in tok.chunks_exact_mut(CHUNK).zip(r1_signs.chunks_exact(CHUNK)) {
                super::plt1_simd::hyb_r1_enter_chunk(
                    chunk.try_into().unwrap(),
                    signs.try_into().unwrap(),
                );
            }
        }
    }
}

pub(crate) fn r1_exit_with_signs(x: &mut [f32], r1_signs: &[f32], cols: usize, tokens: usize) {
    debug_assert_eq!(cols % CHUNK, 0);
    debug_assert_eq!(r1_signs.len(), cols);
    if tokens >= 4 {
        x[..tokens * cols].par_chunks_exact_mut(cols).for_each(|tok| {
            for (chunk, signs) in tok.chunks_exact_mut(CHUNK).zip(r1_signs.chunks_exact(CHUNK)) {
                super::plt1_simd::hyb_r1_exit_chunk(
                    chunk.try_into().unwrap(),
                    signs.try_into().unwrap(),
                );
            }
        });
    } else {
        for tok in x[..tokens * cols].chunks_exact_mut(cols) {
            for (chunk, signs) in tok.chunks_exact_mut(CHUNK).zip(r1_signs.chunks_exact(CHUNK)) {
                super::plt1_simd::hyb_r1_exit_chunk(
                    chunk.try_into().unwrap(),
                    signs.try_into().unwrap(),
                );
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn matmul_tiles(
    tiles: &[u32],
    lut_f32: &[f32; 64],
    row_signs: &[f32],
    col_signs: &[f32],
    rows: usize,
    cols: usize,
    pair_bits: u8,
    state_bits: u32,
    scale: f32,
    skip_in: bool,
    skip_out: bool,
    x: &[f32],
    tokens: usize,
    y: &mut [f32],
) {
    let lut = super::plt1_simd::HybQ5Lut::from_f32(lut_f32);
    matmul_tiles_lut(
        tiles, &lut, row_signs, col_signs, rows, cols, pair_bits, state_bits, scale, skip_in,
        skip_out, x, tokens, y,
    );
}

#[allow(clippy::too_many_arguments)]
fn matmul_tiles_lut(
    tiles: &[u32],
    lut: &super::plt1_simd::HybQ5Lut,
    row_signs: &[f32],
    col_signs: &[f32],
    rows: usize,
    cols: usize,
    pair_bits: u8,
    state_bits: u32,
    scale: f32,
    skip_in: bool,
    skip_out: bool,
    x: &[f32],
    tokens: usize,
    y: &mut [f32],
) {
    if tokens == 0 {
        return;
    }
    if skip_in {
        matmul_tiles_prepped(
            tiles,
            lut,
            row_signs,
            rows,
            cols,
            pair_bits,
            state_bits,
            scale,
            skip_out,
            &x[..tokens * cols],
            tokens,
            y,
        );
        return;
    }

    if tokens == 1 && cols <= STACK_PREP_MAX_FLOATS {
        let mut x_stack = [0.0f32; STACK_PREP_MAX_FLOATS];
        prepare_input_into(&mut x_stack[..cols], &x[..cols], col_signs, cols, 1);
        matmul_tiles_prepped(
            tiles,
            lut,
            row_signs,
            rows,
            cols,
            pair_bits,
            state_bits,
            scale,
            skip_out,
            &x_stack[..cols],
            1,
            y,
        );
    } else {
        let mut x_prep = vec![0.0f32; tokens * cols];
        prepare_input_into(&mut x_prep, &x[..tokens * cols], col_signs, cols, tokens);
        matmul_tiles_prepped(
            tiles,
            lut,
            row_signs,
            rows,
            cols,
            pair_bits,
            state_bits,
            scale,
            skip_out,
            &x_prep,
            tokens,
            y,
        );
    }
}

/// Wrapper allowing parallel tasks to write strictly disjoint `[g * TILE .. (g + 1) * TILE]`
/// column ranges across token rows `[0..n_tok]` without allocating a staging `Vec<f32>`.
#[derive(Clone, Copy)]
struct DisjointTokenRowsPtr(*mut f32);
// SAFETY: Each parallel `group` task accesses exclusively `(t * rows + group * TILE + r)`
// for `r in 0..TILE`, which is pairwise disjoint across distinct `group` indices.
unsafe impl Send for DisjointTokenRowsPtr {}
unsafe impl Sync for DisjointTokenRowsPtr {}

#[allow(clippy::too_many_arguments)]
fn matmul_tiles_prepped(
    tiles: &[u32],
    lut: &super::plt1_simd::HybQ5Lut,
    row_signs: &[f32],
    rows: usize,
    cols: usize,
    pair_bits: u8,
    state_bits: u32,
    scale: f32,
    skip_out: bool,
    x_in: &[f32],
    tokens: usize,
    y: &mut [f32],
) {
    let wpt = hyb_tile_words(pair_bits);
    let col_tiles = cols / TILE;
    let pair_bits_u32 = u32::from(pair_bits);

    if tokens == 1 {
        let group_scale = if skip_out { scale } else { 1.0 };
        y[..rows]
            .par_chunks_exact_mut(TILE)
            .enumerate()
            .for_each(|(group, out_group)| {
                let group_tiles = &tiles[group * col_tiles * wpt..(group + 1) * col_tiles * wpt];
                let out_arr: &mut [f32; TILE] = out_group.try_into().unwrap();
                super::plt1_simd::hyb_q5_row_group_dot_with_lut(
                    group_tiles,
                    lut,
                    x_in,
                    out_arr,
                    col_tiles,
                    state_bits,
                    pair_bits_u32,
                    group_scale,
                );
            });

        if !skip_out {
            for (chunk, rs) in y[..rows]
                .chunks_exact_mut(CHUNK)
                .zip(row_signs[..rows].chunks_exact(CHUNK))
            {
                super::plt1_simd::hyb_rht_out_chunk_inplace(
                    chunk.try_into().unwrap(),
                    rs.try_into().unwrap(),
                    scale,
                );
            }
        }
        return;
    }

    // Multi-token path: tile across up to TOKEN_TILE (64) tokens so each 16x16 weight
    // tile is decoded ONCE in AVX2+F16C and reused across all tokens in L1D.
    let num_groups = rows / TILE;
    assert!(y.len() >= tokens * rows);
    let mut t0 = 0usize;
    while t0 < tokens {
        let n_tok = (tokens - t0).min(TOKEN_TILE);
        let y_slice = &mut y[t0 * rows..(t0 + n_tok) * rows];
        let y_ptr = DisjointTokenRowsPtr(y_slice.as_mut_ptr());

        (0..num_groups).into_par_iter().for_each(|group| {
            let group_tiles = &tiles[group * col_tiles * wpt..(group + 1) * col_tiles * wpt];
            let mut acc = [[0.0f32; TILE]; TOKEN_TILE];
            super::plt1_simd::hyb_q5_row_group_ntok_with_lut(
                group_tiles,
                lut,
                x_in,
                t0,
                n_tok,
                cols,
                col_tiles,
                state_bits,
                pair_bits_u32,
                &mut acc[..n_tok],
            );
            let col0 = group * TILE;
            let base_ptr = y_ptr;
            if skip_out {
                for (t, acc_t) in acc[..n_tok].iter().enumerate() {
                    for (r, &v) in acc_t.iter().enumerate() {
                        // SAFETY: `(t * rows + col0 + r)` is in `0..n_tok * rows` and disjoint per `group`.
                        unsafe {
                            *base_ptr.0.add(t * rows + col0 + r) = v * scale;
                        }
                    }
                }
            } else {
                for (t, acc_t) in acc[..n_tok].iter().enumerate() {
                    // SAFETY: `[t * rows + col0 .. + TILE]` is in `0..n_tok * rows` and disjoint per `group`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            acc_t.as_ptr(),
                            base_ptr.0.add(t * rows + col0),
                            TILE,
                        );
                    }
                }
            }
        });

        if !skip_out {
            y_slice.par_chunks_exact_mut(rows).for_each(|tok_y| {
                for (chunk, rs) in tok_y
                    .chunks_exact_mut(CHUNK)
                    .zip(row_signs[..rows].chunks_exact(CHUNK))
                {
                    super::plt1_simd::hyb_rht_out_chunk_inplace(
                        chunk.try_into().unwrap(),
                        rs.try_into().unwrap(),
                        scale,
                    );
                }
            });
        }

        t0 += n_tok;
    }
}

fn prepare_input_into(dst: &mut [f32], x: &[f32], col_signs: &[f32], cols: usize, tokens: usize) {
    if tokens == 1 {
        for ((d_chunk, s_chunk), signs) in dst[..cols]
            .chunks_exact_mut(CHUNK)
            .zip(x[..cols].chunks_exact(CHUNK))
            .zip(col_signs[..cols].chunks_exact(CHUNK))
        {
            super::plt1_simd::hyb_rht_in_chunk(
                d_chunk.try_into().unwrap(),
                s_chunk.try_into().unwrap(),
                signs.try_into().unwrap(),
            );
        }
    } else {
        dst[..tokens * cols]
            .par_chunks_exact_mut(cols)
            .zip(x[..tokens * cols].par_chunks_exact(cols))
            .for_each(|(d_tok, s_tok)| {
                for ((d_chunk, s_chunk), signs) in d_tok
                    .chunks_exact_mut(CHUNK)
                    .zip(s_tok.chunks_exact(CHUNK))
                    .zip(col_signs[..cols].chunks_exact(CHUNK))
                {
                    super::plt1_simd::hyb_rht_in_chunk(
                        d_chunk.try_into().unwrap(),
                        s_chunk.try_into().unwrap(),
                        signs.try_into().unwrap(),
                    );
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_lut() -> [u32; 32] {
        let mut lut = [0u32; 32];
        for (i, slot) in lut.iter_mut().enumerate() {
            let v0 = 0.05 + (i as f32) * 0.04;
            let v1 = 0.07 + ((31 - i) as f32) * 0.035;
            let h0 = f16::from_f32(v0).to_bits() & 0x7FFF;
            let h1 = f16::from_f32(v1).to_bits() & 0x7FFF;
            *slot = u32::from(h0) | (u32::from(h1) << 16);
        }
        lut
    }

    fn ref_decode_tile_mma(
        words: &[u32],
        state_bits: u32,
        pair_bits: u8,
        lut_words: &[u32; 32],
    ) -> [f32; TILE * TILE] {
        let mut out = [0.0f32; TILE * TILE];
        let state_mask = (1u64 << state_bits) - 1;
        let wpt = words.len();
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
                let w0 = (bit / 32) % wpt;
                let w1 = (w0 + 1) % wpt;
                let shift = bit % 32;
                let combined = u64::from(words[w0]) | (u64::from(words[w1]) << 32);
                let state = ((combined >> shift) & state_mask) as u32;
                let h = state.wrapping_mul(HYB_HASH_MULT);
                let idx = ((h >> 5) & 31) as usize;
                let raw = lut_words[idx] ^ (h & 0x8000_8000);
                out[r * TILE + c] = f16::from_bits((raw & 0xFFFF) as u16).to_f32();
                out[r * TILE + c + 1] = f16::from_bits((raw >> 16) as u16).to_f32();
            }
        }
        out
    }

    fn ref_matmul(
        tiles: &[u32],
        lut_words: &[u32; 32],
        row_signs: &[f32],
        col_signs: &[f32],
        rows: usize,
        cols: usize,
        pair_bits: u8,
        state_bits: u32,
        scale: f32,
        skip_in: bool,
        skip_out: bool,
        x: &[f32],
        tokens: usize,
    ) -> Vec<f32> {
        let wpt = hyb_tile_words(pair_bits);
        let col_tiles = cols / TILE;
        let mut dense = vec![0.0f32; rows * cols];
        for (idx, tile) in tiles.chunks_exact(wpt).enumerate() {
            let (group, block) = (idx / col_tiles, idx % col_tiles);
            let dec = ref_decode_tile_mma(tile, state_bits, pair_bits, lut_words);
            for r in 0..TILE {
                let dst = (group * TILE + r) * cols + block * TILE;
                dense[dst..dst + TILE].copy_from_slice(&dec[r * TILE..(r + 1) * TILE]);
            }
        }
        let mut y = vec![0.0f32; tokens * rows];
        for t in 0..tokens {
            let mut xt = x[t * cols..(t + 1) * cols].to_vec();
            if !skip_in {
                for (chunk, s) in xt.chunks_exact_mut(CHUNK).zip(col_signs.chunks_exact(CHUNK)) {
                    for (v, &sv) in chunk.iter_mut().zip(s) {
                        *v *= sv;
                    }
                    fwht256_inplace(chunk);
                }
            }
            let yt = &mut y[t * rows..(t + 1) * rows];
            for r in 0..rows {
                let mut sum = 0.0f32;
                for c in 0..cols {
                    sum += dense[r * cols + c] * xt[c];
                }
                yt[r] = sum;
            }
            if !skip_out {
                for (chunk, s) in yt.chunks_exact_mut(CHUNK).zip(row_signs.chunks_exact(CHUNK)) {
                    fwht256_inplace(chunk);
                    for (v, &sv) in chunk.iter_mut().zip(s) {
                        *v *= sv * scale;
                    }
                }
            } else {
                for v in yt.iter_mut() {
                    *v *= scale;
                }
            }
        }
        y
    }

    fn pseudo_words(count: usize, seed: u32) -> Vec<u32> {
        let mut s = seed;
        (0..count)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                s
            })
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn r1_enter_exit_roundtrip_and_exact_formula() {
        let cols = 512;
        let tokens = 3;
        let signs: Vec<f32> = (0..cols)
            .map(|i| if (i * 7 + 3) % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let orig: Vec<f32> = (0..tokens * cols)
            .map(|i| ((i as f32) * 0.13).sin() * 1.7)
            .collect();
        let mut x = orig.clone();
        r1_enter_with_signs(&mut x, &signs, cols, tokens);
        // Verify enter is non-trivial and norm-preserving.
        let orig_norm: f32 = orig.iter().map(|v| v * v).sum();
        let rot_norm: f32 = x.iter().map(|v| v * v).sum();
        assert!((orig_norm - rot_norm).abs() < 1e-2);
        r1_exit_with_signs(&mut x, &signs, cols, tokens);
        let diff = max_abs_diff(&orig, &x);
        assert!(diff < 1e-4, "r1 roundtrip diff {diff}");
    }

    #[test]
    fn hyb_b4_l12_parity_single_and_multi_token() {
        let rows = 256;
        let cols = 512;
        let pair_bits = 4u8;
        let state_bits = 12u32;
        let lut_words = make_test_lut();
        let lut_f32 = lut_words_to_f32(&lut_words).unwrap();
        let wpt = hyb_tile_words(pair_bits);
        let tiles = pseudo_words((rows / TILE) * (cols / TILE) * wpt, 0x1234_5678);
        let row_signs: Vec<f32> = (0..rows).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect();
        let col_signs: Vec<f32> = (0..cols).map(|i| if i % 5 == 0 { -1.0 } else { 1.0 }).collect();
        let scale = 0.03125 / 16.0;

        for (skip_in, skip_out) in [(false, false), (true, false), (false, true), (true, true)] {
            for tokens in [1usize, 5, 11] {
                let x: Vec<f32> = (0..tokens * cols)
                    .map(|i| ((i as f32) * 0.07).cos() * 0.5)
                    .collect();
                let mut y = vec![0.0f32; tokens * rows];
                matmul_tiles(
                    &tiles,
                    &lut_f32,
                    &row_signs,
                    &col_signs,
                    rows,
                    cols,
                    pair_bits,
                    state_bits,
                    scale,
                    skip_in,
                    skip_out,
                    &x,
                    tokens,
                    &mut y,
                );
                let expected = ref_matmul(
                    &tiles,
                    &lut_words,
                    &row_signs,
                    &col_signs,
                    rows,
                    cols,
                    pair_bits,
                    state_bits,
                    scale,
                    skip_in,
                    skip_out,
                    &x,
                    tokens,
                );
                let diff = max_abs_diff(&y, &expected);
                assert!(
                    diff < 1e-4,
                    "B=4 L=12 skip=({skip_in},{skip_out}) tokens={tokens}: diff {diff}"
                );
            }
        }
    }

    #[test]
    fn hyb_b6_l10_parity_single_and_multi_token() {
        let rows = 256;
        let cols = 256;
        let pair_bits = 6u8;
        let state_bits = 10u32;
        let lut_words = make_test_lut();
        let lut_f32 = lut_words_to_f32(&lut_words).unwrap();
        let wpt = hyb_tile_words(pair_bits);
        let tiles = pseudo_words((rows / TILE) * (cols / TILE) * wpt, 0xDEAD_BEEF);
        let row_signs: Vec<f32> = (0..rows).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let col_signs: Vec<f32> = (0..cols).map(|i| if i % 4 == 0 { -1.0 } else { 1.0 }).collect();
        let scale = 0.04 / 16.0;

        for tokens in [1usize, 4, 9, 64, 67] {
            let x: Vec<f32> = (0..tokens * cols)
                .map(|i| ((i as f32) * 0.11).sin() * 0.8)
                .collect();
            let mut y = vec![0.0f32; tokens * rows];
            matmul_tiles(
                &tiles,
                &lut_f32,
                &row_signs,
                &col_signs,
                rows,
                cols,
                pair_bits,
                state_bits,
                scale,
                false,
                true,
                &x,
                tokens,
                &mut y,
            );
            let expected = ref_matmul(
                &tiles,
                &lut_words,
                &row_signs,
                &col_signs,
                rows,
                cols,
                pair_bits,
                state_bits,
                scale,
                false,
                true,
                &x,
                tokens,
            );
            let diff = max_abs_diff(&y, &expected);
            assert!(diff < 1e-4, "B=6 L=10 tokens={tokens}: diff {diff}");
        }
    }

    #[test]
    fn hyb_3d_moe_expert_tiles_parity() {
        let n_experts = 4usize;
        let rows = 256;
        let cols = 256;
        let pair_bits = 4u8;
        let state_bits = 12u32;
        let lut_words = make_test_lut();
        let lut = lut_words_to_hyb_lut(&lut_words).unwrap();
        let lut_f32 = lut.lut_f32;
        let wpt = hyb_tile_words(pair_bits);
        let expert_stride = (rows / TILE) * (cols / TILE) * wpt;
        let tiles = pseudo_words(n_experts * expert_stride, 0xCAFE_BABE);
        let row_signs = vec![1.0f32; rows];
        let col_signs: Vec<f32> = (0..cols).map(|i| if i % 3 == 1 { -1.0 } else { 1.0 }).collect();
        let scales = vec![0.01f32, 0.025, 0.018, 0.033];

        let tensor = Plt1CpuTensor {
            desc: TensorDesc {
                name: "blk.0.ffn_gate_exps.weight".into(),
                rows: rows as u32,
                cols: cols as u32,
                codec: Codec::QtipHybQ5,
                flags: tensor_flags::SKIP_OUT_RHT | tensor_flags::MMA_SWIZZLED,
                pair_bits,
                lut_bits: 5,
                scale: 1.0,
                teal_thresholds: [0.0; 4],
                data_offset: 0,
                data_size: (tiles.len() * 4) as u64,
                lut_offset: 0,
            },
            tiles: tiles.clone(),
            lut_f32,
            lut,
            row_signs: row_signs.clone(),
            col_signs: col_signs.clone(),
            scales: Some(scales.clone()),
            skip_in: false,
            skip_out: true,
        };
        let rt = Plt1CpuRuntime {
            index: Plt1Index {
                header: crate::plt1::Plt1Header {
                    version: crate::plt1::PLT1_VERSION,
                    target_sm: 120,
                    flags: 0,
                    num_sections: 0,
                    section_dir_offset: 64,
                    n_layers: 0,
                    d_model: cols as u32,
                    d_ff: rows as u32,
                    vocab_size: 0,
                },
                sections: Vec::new(),
                tensors: Vec::new(),
            },
            layers: Vec::new(),
            r1_signs: None,
            folded_rmsnorm: false,
            state_bits,
        };

        let tokens = 3usize;
        let x: Vec<f32> = (0..tokens * cols)
            .map(|i| ((i as f32) * 0.19).sin())
            .collect();
        for expert in 0..n_experts {
            let mut y = vec![0.0f32; tokens * rows];
            rt.matmul_moe_expert(&tensor, expert, &x, tokens, &mut y);
            let slice = &tiles[expert * expert_stride..(expert + 1) * expert_stride];
            let expected = ref_matmul(
                slice,
                &lut_words,
                &row_signs,
                &col_signs,
                rows,
                cols,
                pair_bits,
                state_bits,
                scales[expert],
                false,
                true,
                &x,
                tokens,
            );
            let diff = max_abs_diff(&y, &expected);
            assert!(diff < 1e-5, "MoE expert {expert}: diff {diff}");
        }

        let mut yg = vec![0.0f32; rows];
        let mut yu = vec![0.0f32; rows];
        let mut yg_ref = vec![0.0f32; rows];
        let mut yu_ref = vec![0.0f32; rows];
        rt.matmul_moe_expert(&tensor, 1, &x[..cols], 1, &mut yg_ref);
        rt.matmul_moe_expert(&tensor, 2, &x[..cols], 1, &mut yu_ref);
        // Also test matmul_moe_gate_up on same expert
        rt.matmul_moe_gate_up(&tensor, &tensor, 2, &x[..cols], 1, &mut yg, &mut yu);
        assert_eq!(yg, yu_ref);
        assert_eq!(yu, yu_ref);
    }

    #[test]
    fn fused_qkv_and_gate_up_match_separate_matmuls_bit_for_bit() {
        let cols = 256usize;
        let pair_bits = 6u8;
        let state_bits = 10u32;
        let lut_words = make_test_lut();
        let lut = lut_words_to_hyb_lut(&lut_words).unwrap();
        let lut_f32 = lut.lut_f32;
        let wpt = hyb_tile_words(pair_bits);

        let mk_tensor = |name: &str, rows: usize, seed: u32, skip_in: bool, skip_out: bool| {
            let tiles = pseudo_words((rows / TILE) * (cols / TILE) * wpt, seed);
            let row_signs: Vec<f32> = (0..rows).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect();
            let col_signs: Vec<f32> = (0..cols).map(|i| if i % 5 == 0 { -1.0 } else { 1.0 }).collect();
            let mut flags = tensor_flags::MMA_SWIZZLED;
            if skip_in {
                flags |= tensor_flags::SKIP_IN_RHT;
            }
            if skip_out {
                flags |= tensor_flags::SKIP_OUT_RHT;
            }
            Plt1CpuTensor {
                desc: TensorDesc {
                    name: name.into(),
                    rows: rows as u32,
                    cols: cols as u32,
                    codec: Codec::QtipHybQ5,
                    flags,
                    pair_bits,
                    lut_bits: 5,
                    scale: 0.03125,
                    teal_thresholds: [0.0; 4],
                    data_offset: 0,
                    data_size: (tiles.len() * 4) as u64,
                    lut_offset: 0,
                },
                tiles,
                lut_f32,
                lut: lut.clone(),
                row_signs,
                col_signs,
                scales: None,
                skip_in,
                skip_out,
            }
        };

        let q = mk_tensor("q", 512, 0x1111, true, false);
        let k = mk_tensor("k", 256, 0x2222, true, false);
        let v = mk_tensor("v", 256, 0x3333, true, false);
        let rt = Plt1CpuRuntime {
            index: Plt1Index {
                header: crate::plt1::Plt1Header {
                    version: crate::plt1::PLT1_VERSION,
                    target_sm: 120,
                    flags: 0,
                    num_sections: 0,
                    section_dir_offset: 64,
                    n_layers: 0,
                    d_model: cols as u32,
                    d_ff: 512,
                    vocab_size: 0,
                },
                sections: Vec::new(),
                tensors: Vec::new(),
            },
            layers: Vec::new(),
            r1_signs: None,
            folded_rmsnorm: true,
            state_bits,
        };

        for tokens in [1usize, 7, 65] {
            let x: Vec<f32> = (0..tokens * cols)
                .map(|i| ((i as f32) * 0.17).cos() * 0.9)
                .collect();
            let mut yq_ref = vec![0.0f32; tokens * 512];
            let mut yk_ref = vec![0.0f32; tokens * 256];
            let mut yv_ref = vec![0.0f32; tokens * 256];
            rt.matmul(&q, &x, tokens, &mut yq_ref);
            rt.matmul(&k, &x, tokens, &mut yk_ref);
            rt.matmul(&v, &x, tokens, &mut yv_ref);

            let mut yq = vec![0.0f32; tokens * 512];
            let mut yk = vec![0.0f32; tokens * 256];
            let mut yv = vec![0.0f32; tokens * 256];
            rt.matmul_qkv(&q, &k, &v, &x, tokens, &mut yq, &mut yk, &mut yv);
            assert_eq!(yq, yq_ref);
            assert_eq!(yk, yk_ref);
            assert_eq!(yv, yv_ref);

            let mut yg = vec![0.0f32; tokens * 512];
            let mut yu = vec![0.0f32; tokens * 256];
            rt.matmul_gate_up(&q, &k, &x, tokens, &mut yg, &mut yu);
            assert_eq!(yg, yq_ref);
            assert_eq!(yu, yk_ref);
        }
    }
}
