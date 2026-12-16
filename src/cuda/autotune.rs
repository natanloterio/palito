//! Native CUDA `Bit1` kernels and device-side telemetry accumulators for Living Model auto-tuning.

use super::failure;
use crate::autotune::BIT1_BLOCK_COLS;
use crate::autotune::bit1::Bit1Matrix;
use crate::autotune::telemetry::{InputDomain, LayerTelemetrySpec, TelemetryStore};
use crate::{Error, Result};
use cudarc::{
    driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, sys},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use std::sync::Arc;

const SOURCE: &str = include_str!("autotune.cu");
const DOMAIN_COUNT: usize = 4;
const ALL_DOMAINS: [InputDomain; DOMAIN_COUNT] = [
    InputDomain::AttnNorm,
    InputDomain::AttnOut,
    InputDomain::FfnNorm,
    InputDomain::FfnDown,
];

fn to_i32(value: usize, name: &str) -> Result<i32> {
    i32::try_from(value)
        .map_err(|_| Error::Invalid(format!("CUDA autotune {name} ({value}) exceeds i32::MAX")))
}

fn to_u32_grid(blocks: usize, name: &str) -> Result<u32> {
    u32::try_from(blocks)
        .map_err(|_| Error::Invalid(format!("CUDA autotune {name} grid ({blocks}) exceeds u32::MAX")))
}

/// Compiled NVRTC kernel module for `Bit1` projections and device-side telemetry accumulation.
pub struct CudaAutoTuneKernels {
    accum_energy_f32: CudaFunction,
    accum_moe_hits_u32: CudaFunction,
    bit1_gather_blocks_f32: CudaFunction,
    bit1_matmul_add_f32: CudaFunction,
}

impl CudaAutoTuneKernels {
    pub fn compile(ctx: &Arc<CudaContext>) -> Result<Self> {
        let major = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(failure)?;
        let minor = ctx
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(failure)?;
        let ptx = compile_ptx_with_opts(
            SOURCE,
            CompileOptions {
                fmad: Some(true),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )
        .map_err(failure)?;
        let module = ctx.load_module(ptx).map_err(failure)?;
        let load = |name: &str| module.load_function(name).map_err(failure);
        Ok(Self {
            accum_energy_f32: load("autotune_accum_energy_f32")?,
            accum_moe_hits_u32: load("autotune_accum_moe_hits_u32")?,
            bit1_gather_blocks_f32: load("bit1_gather_blocks_f32")?,
            bit1_matmul_add_f32: load("bit1_matmul_add_f32")?,
        })
    }
}

/// Device-resident rank-1 scaled 1-bit weight matrix (`[cols, rows]`, `cols % 256 == 0`).
pub struct CudaBit1Matrix {
    cols: usize,
    rows: usize,
    signs: CudaSlice<u8>,
    row_block_scales: CudaSlice<u16>,
    col_scales: CudaSlice<u16>,
}

impl CudaBit1Matrix {
    pub fn upload(host: &Bit1Matrix, stream: &Arc<CudaStream>) -> Result<Self> {
        let cols = host.cols();
        let rows = host.rows();
        if cols == 0 || !cols.is_multiple_of(BIT1_BLOCK_COLS) || rows == 0 {
            return Err(Error::Invalid(format!(
                "CudaBit1Matrix::upload requires rows > 0 and cols > 0 multiple of {BIT1_BLOCK_COLS}, got cols={cols}, rows={rows}"
            )));
        }
        let signs = stream.clone_htod(host.signs_bytes()).map_err(failure)?;
        let row_block_scales = stream
            .clone_htod(host.row_block_scales_bits())
            .map_err(failure)?;
        let col_scales = stream.clone_htod(host.col_scales_bits()).map_err(failure)?;
        Ok(Self {
            cols,
            rows,
            signs,
            row_block_scales,
            col_scales,
        })
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn allocated_bytes(&self) -> u64 {
        (self.signs.len() + self.row_block_scales.len() * 2 + self.col_scales.len() * 2) as u64
    }

    pub fn matmul(
        &self,
        kernels: &CudaAutoTuneKernels,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        count: usize,
        y: &mut CudaSlice<f32>,
        accumulate: bool,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let needed_x = count
            .checked_mul(self.cols)
            .ok_or_else(|| Error::Invalid("CudaBit1Matrix::matmul input size overflow".into()))?;
        let needed_y = count
            .checked_mul(self.rows)
            .ok_or_else(|| Error::Invalid("CudaBit1Matrix::matmul output size overflow".into()))?;
        if x.len() < needed_x {
            return Err(Error::Invalid(format!(
                "CudaBit1Matrix::matmul input too small: need {needed_x}, got {}",
                x.len()
            )));
        }
        if y.len() < needed_y {
            return Err(Error::Invalid(format!(
                "CudaBit1Matrix::matmul output too small: need {needed_y}, got {}",
                y.len()
            )));
        }

        let count_i = to_i32(count, "count")?;
        let cols_i = to_i32(self.cols, "cols")?;
        let rows_i = to_i32(self.rows, "rows")?;
        let accum_i: i32 = i32::from(accumulate);
        let grid_x = to_u32_grid(needed_y.div_ceil(8), "bit1_matmul_add_f32")?;

        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&kernels.bit1_matmul_add_f32);
        launch.arg(&self.signs);
        launch.arg(&self.row_block_scales);
        launch.arg(&self.col_scales);
        launch.arg(x);
        launch.arg(&count_i);
        launch.arg(&cols_i);
        launch.arg(&rows_i);
        launch.arg(y);
        launch.arg(&accum_i);
        // SAFETY: Kernel argument types and buffer lengths were validated above.
        unsafe { launch.launch(cfg) }.map_err(failure)?;
        Ok(())
    }
}

/// Extracts `n_blocks` 256-column blocks specified by `blocks_dev` from `x_in[count, full_cols]`
/// into contiguous `x_out[count, n_blocks * 256]`.
#[allow(clippy::too_many_arguments)]
pub fn gather_col_blocks(
    kernels: &CudaAutoTuneKernels,
    stream: &Arc<CudaStream>,
    x_in: &CudaSlice<f32>,
    count: usize,
    full_cols: usize,
    blocks_dev: &CudaSlice<u16>,
    n_blocks: usize,
    x_out: &mut CudaSlice<f32>,
) -> Result<()> {
    if count == 0 || n_blocks == 0 {
        return Ok(());
    }
    if full_cols < BIT1_BLOCK_COLS || !full_cols.is_multiple_of(BIT1_BLOCK_COLS) {
        return Err(Error::Invalid(format!(
            "gather_col_blocks requires full_cols >= {BIT1_BLOCK_COLS} and multiple of {BIT1_BLOCK_COLS}, got {full_cols}"
        )));
    }
    let out_cols = n_blocks
        .checked_mul(BIT1_BLOCK_COLS)
        .ok_or_else(|| Error::Invalid("gather_col_blocks output cols overflow".into()))?;
    let needed_in = count
        .checked_mul(full_cols)
        .ok_or_else(|| Error::Invalid("gather_col_blocks input size overflow".into()))?;
    let needed_out = count
        .checked_mul(out_cols)
        .ok_or_else(|| Error::Invalid("gather_col_blocks output size overflow".into()))?;
    if blocks_dev.len() < n_blocks {
        return Err(Error::Invalid(format!(
            "gather_col_blocks blocks_dev too small: need {n_blocks}, got {}",
            blocks_dev.len()
        )));
    }
    if x_in.len() < needed_in {
        return Err(Error::Invalid(format!(
            "gather_col_blocks x_in too small: need {needed_in}, got {}",
            x_in.len()
        )));
    }
    if x_out.len() < needed_out {
        return Err(Error::Invalid(format!(
            "gather_col_blocks x_out too small: need {needed_out}, got {}",
            x_out.len()
        )));
    }

    let count_i = to_i32(count, "count")?;
    let full_cols_i = to_i32(full_cols, "full_cols")?;
    let n_blocks_i = to_i32(n_blocks, "n_blocks")?;
    let grid_x = to_u32_grid(needed_out.div_ceil(256), "bit1_gather_blocks_f32")?;

    let cfg = LaunchConfig {
        grid_dim: (grid_x, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut launch = stream.launch_builder(&kernels.bit1_gather_blocks_f32);
    launch.arg(x_in);
    launch.arg(&count_i);
    launch.arg(&full_cols_i);
    launch.arg(blocks_dev);
    launch.arg(&n_blocks_i);
    launch.arg(x_out);
    // SAFETY: Kernel argument types and buffer lengths were validated above.
    unsafe { launch.launch(cfg) }.map_err(failure)?;
    Ok(())
}

/// Device-side delta accumulators for per-layer activation energy and MoE expert routing hits.
pub struct CudaTelemetryBuffers {
    domain_offsets: Vec<[(usize, usize); DOMAIN_COUNT]>,
    expert_offsets: Vec<(usize, usize)>,
    energy_dev: Option<CudaSlice<f32>>,
    hits_dev: Option<CudaSlice<u32>>,
    energy_host: Vec<f32>,
    sqrt_scratch: Vec<f32>,
    hits_host: Vec<u32>,
    routed_scratch: Vec<usize>,
}

impl CudaTelemetryBuffers {
    pub fn new(specs: &[LayerTelemetrySpec], stream: &Arc<CudaStream>) -> Result<Self> {
        let mut domain_offsets = Vec::with_capacity(specs.len());
        let mut expert_offsets = Vec::with_capacity(specs.len());
        let mut total_energy = 0usize;
        let mut total_hits = 0usize;
        let mut max_domain_cols = 0usize;

        for spec in specs {
            let cols = [
                spec.attn_norm_cols,
                spec.attn_out_cols,
                spec.ffn_norm_cols,
                spec.ffn_down_cols,
            ];
            let mut layer_dom = [(0usize, 0usize); DOMAIN_COUNT];
            for (d, &c) in cols.iter().enumerate() {
                layer_dom[d] = (total_energy, c);
                total_energy = total_energy.checked_add(c).ok_or_else(|| {
                    Error::Invalid("CudaTelemetryBuffers energy size overflow".into())
                })?;
                max_domain_cols = max_domain_cols.max(c);
            }
            domain_offsets.push(layer_dom);

            expert_offsets.push((total_hits, spec.experts));
            total_hits = total_hits
                .checked_add(spec.experts)
                .ok_or_else(|| Error::Invalid("CudaTelemetryBuffers hits size overflow".into()))?;
        }

        let energy_dev = if total_energy > 0 {
            Some(stream.alloc_zeros::<f32>(total_energy).map_err(failure)?)
        } else {
            None
        };
        let hits_dev = if total_hits > 0 {
            Some(stream.alloc_zeros::<u32>(total_hits).map_err(failure)?)
        } else {
            None
        };

        Ok(Self {
            domain_offsets,
            expert_offsets,
            energy_dev,
            hits_dev,
            energy_host: vec![0.0f32; total_energy],
            sqrt_scratch: Vec::with_capacity(max_domain_cols),
            hits_host: vec![0u32; total_hits],
            routed_scratch: Vec::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_domain(
        &mut self,
        kernels: &CudaAutoTuneKernels,
        stream: &Arc<CudaStream>,
        layer: usize,
        domain: InputDomain,
        x: &CudaSlice<f32>,
        count: usize,
        cols: usize,
    ) -> Result<()> {
        if count == 0 || cols == 0 {
            return Ok(());
        }
        let Some(layer_doms) = self.domain_offsets.get(layer) else {
            return Ok(());
        };
        let (offset, expected_cols) = layer_doms[domain as usize];
        if expected_cols != cols {
            return Ok(());
        }
        let needed_x = count
            .checked_mul(cols)
            .ok_or_else(|| Error::Invalid("record_domain input size overflow".into()))?;
        if x.len() < needed_x {
            return Err(Error::Invalid(format!(
                "CudaTelemetryBuffers::record_domain x too small: need {needed_x}, got {}",
                x.len()
            )));
        }
        let Some(energy_dev) = self.energy_dev.as_mut() else {
            return Ok(());
        };

        let count_i = to_i32(count, "count")?;
        let cols_i = to_i32(cols, "cols")?;
        let grid_x = to_u32_grid(cols.div_ceil(256), "autotune_accum_energy_f32")?;
        let mut acc_view = energy_dev.slice_mut(offset..offset + cols);

        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&kernels.accum_energy_f32);
        launch.arg(x);
        launch.arg(&count_i);
        launch.arg(&cols_i);
        launch.arg(&mut acc_view);
        // SAFETY: Kernel argument types and slice bounds were validated above.
        unsafe { launch.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    pub fn record_moe_hits(
        &mut self,
        kernels: &CudaAutoTuneKernels,
        stream: &Arc<CudaStream>,
        layer: usize,
        ids: &CudaSlice<i32>,
        total_sel: usize,
        n_experts: usize,
    ) -> Result<()> {
        if total_sel == 0 || n_experts == 0 {
            return Ok(());
        }
        let Some(&(offset, expected_experts)) = self.expert_offsets.get(layer) else {
            return Ok(());
        };
        if expected_experts != n_experts {
            return Ok(());
        }
        if ids.len() < total_sel {
            return Err(Error::Invalid(format!(
                "CudaTelemetryBuffers::record_moe_hits ids too small: need {total_sel}, got {}",
                ids.len()
            )));
        }
        let Some(hits_dev) = self.hits_dev.as_mut() else {
            return Ok(());
        };

        let total_sel_i = to_i32(total_sel, "total_sel")?;
        let n_experts_i = to_i32(n_experts, "n_experts")?;
        let grid_x = to_u32_grid(total_sel.div_ceil(256), "autotune_accum_moe_hits_u32")?;
        let mut hits_view = hits_dev.slice_mut(offset..offset + n_experts);

        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&kernels.accum_moe_hits_u32);
        launch.arg(ids);
        launch.arg(&total_sel_i);
        launch.arg(&n_experts_i);
        launch.arg(&mut hits_view);
        // SAFETY: Kernel argument types and slice bounds were validated above.
        unsafe { launch.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    /// Copies accumulated device deltas into `store` (updating both cumulative and recent windows),
    /// zeroes the device delta buffers, and calls `store.finish_tokens(tokens)`.
    pub fn sync_into_store(
        &mut self,
        stream: &Arc<CudaStream>,
        store: &mut TelemetryStore,
        tokens: usize,
    ) -> Result<bool> {
        if let Some(energy_dev) = self.energy_dev.as_mut() {
            stream
                .memcpy_dtoh(energy_dev, &mut self.energy_host)
                .map_err(failure)?;
            stream.memset_zeros(energy_dev).map_err(failure)?;

            for (layer, layer_doms) in self.domain_offsets.iter().enumerate() {
                for &domain in &ALL_DOMAINS {
                    let (offset, cols) = layer_doms[domain as usize];
                    if cols == 0 {
                        continue;
                    }
                    let slice = &self.energy_host[offset..offset + cols];
                    if slice.iter().all(|&v| v == 0.0) {
                        continue;
                    }
                    self.sqrt_scratch.clear();
                    self.sqrt_scratch.extend(slice.iter().map(|&e| {
                        if e.is_finite() && e > 0.0 {
                            e.sqrt()
                        } else {
                            0.0
                        }
                    }));
                    store.record_domain_batch(layer, domain, &self.sqrt_scratch, cols, 1);
                }
            }
        }

        if let Some(hits_dev) = self.hits_dev.as_mut() {
            stream
                .memcpy_dtoh(hits_dev, &mut self.hits_host)
                .map_err(failure)?;
            stream.memset_zeros(hits_dev).map_err(failure)?;

            for (layer, &(offset, n_experts)) in self.expert_offsets.iter().enumerate() {
                if n_experts == 0 {
                    continue;
                }
                let slice = &self.hits_host[offset..offset + n_experts];
                self.routed_scratch.clear();
                for (expert, &hits) in slice.iter().enumerate() {
                    if hits > 0 {
                        self.routed_scratch
                            .extend(std::iter::repeat_n(expert, hits as usize));
                    }
                }
                if !self.routed_scratch.is_empty() {
                    store.record_moe_hits(layer, &self.routed_scratch);
                }
            }
        }

        Ok(store.finish_tokens(tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autotune::VaultFingerprint;

    #[test]
    fn cuda_bit1_matmul_matches_cpu_single_and_batched() {
        crate::cuda::nvrtc::ensure_libraries().unwrap();
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let kernels = CudaAutoTuneKernels::compile(&ctx).unwrap();

        let cols = 512usize;
        let rows = 37usize;
        let weights: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let r = i / cols;
                let c = i % cols;
                (((r * 13 + c * 7) as f32) * 0.031).sin() * (0.25 + (c % 11) as f32 * 0.07)
            })
            .collect();
        let energy: Vec<f64> = (0..cols).map(|c| 0.5 + (c % 9) as f64 * 0.25).collect();
        let host_mat = Bit1Matrix::quantize(&weights, cols, rows, &energy).unwrap();
        let dev_mat = CudaBit1Matrix::upload(&host_mat, &stream).unwrap();

        assert_eq!(dev_mat.cols(), cols);
        assert_eq!(dev_mat.rows(), rows);
        assert_eq!(dev_mat.allocated_bytes(), host_mat.allocated_bytes());

        // Single-token decode (count = 1, accumulate = false)
        let x1: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.043).cos() * 1.2).collect();
        let mut cpu_y1 = vec![0.0f32; rows];
        host_mat.multiply(&x1, 1, &mut cpu_y1);

        let x1_dev = stream.clone_htod(&x1).unwrap();
        let mut y1_dev = stream.clone_htod(&vec![99.0f32; rows]).unwrap();
        dev_mat
            .matmul(&kernels, &stream, &x1_dev, 1, &mut y1_dev, false)
            .unwrap();
        let gpu_y1 = stream.clone_dtoh(&y1_dev).unwrap();

        let max_diff_1 = cpu_y1
            .iter()
            .zip(&gpu_y1)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_1 < 1e-4,
            "single-token bit1 matmul max_abs_diff={max_diff_1}"
        );

        // Batched prefill (count = 5, accumulate = true)
        let count = 5usize;
        let x5: Vec<f32> = (0..count * cols)
            .map(|i| ((i as f32) * 0.019).sin() * 0.9)
            .collect();
        let init_y5: Vec<f32> = (0..count * rows)
            .map(|i| ((i as f32) * 0.11).cos() * 0.5)
            .collect();

        let mut cpu_y5 = init_y5.clone();
        host_mat.multiply_add(&x5, count, &mut cpu_y5);

        let x5_dev = stream.clone_htod(&x5).unwrap();
        let mut y5_dev = stream.clone_htod(&init_y5).unwrap();
        dev_mat
            .matmul(&kernels, &stream, &x5_dev, count, &mut y5_dev, true)
            .unwrap();
        let gpu_y5 = stream.clone_dtoh(&y5_dev).unwrap();

        let max_diff_5 = cpu_y5
            .iter()
            .zip(&gpu_y5)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_5 < 1e-4,
            "batched bit1 matmul_add max_abs_diff={max_diff_5}"
        );
    }

    #[test]
    fn cuda_gather_and_telemetry_accum_exact() {
        crate::cuda::nvrtc::ensure_libraries().unwrap();
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let kernels = CudaAutoTuneKernels::compile(&ctx).unwrap();

        // 1. Test gather_col_blocks on [count=2, full_cols=768] extracting blocks [0, 2] -> [2, 512]
        let count = 2usize;
        let full_cols = 768usize;
        let blocks = [0u16, 2u16];
        let x_in: Vec<f32> = (0..count * full_cols).map(|i| i as f32 * 0.25).collect();
        let x_in_dev = stream.clone_htod(&x_in).unwrap();
        let blocks_dev = stream.clone_htod(&blocks).unwrap();
        let mut x_out_dev = stream.alloc_zeros::<f32>(count * 512).unwrap();

        gather_col_blocks(
            &kernels,
            &stream,
            &x_in_dev,
            count,
            full_cols,
            &blocks_dev,
            blocks.len(),
            &mut x_out_dev,
        )
        .unwrap();
        let x_out = stream.clone_dtoh(&x_out_dev).unwrap();

        let mut expected_out = Vec::with_capacity(count * 512);
        for t in 0..count {
            for &b in &blocks {
                let start = t * full_cols + (b as usize) * BIT1_BLOCK_COLS;
                expected_out.extend_from_slice(&x_in[start..start + BIT1_BLOCK_COLS]);
            }
        }
        assert_eq!(x_out, expected_out);

        // Verify defensive bounds checks: full_cols == 0 is rejected and out-of-range block indices yield 0.0f.
        let err = gather_col_blocks(
            &kernels,
            &stream,
            &x_in_dev,
            count,
            0,
            &blocks_dev,
            blocks.len(),
            &mut x_out_dev,
        )
        .unwrap_err();
        assert!(matches!(err, Error::Invalid(_)), "expected Invalid, got {err}");

        let oob_blocks_dev = stream.clone_htod(&[0u16, 99u16]).unwrap();
        let mut oob_out_dev = stream.clone_htod(&vec![7.0f32; count * 512]).unwrap();
        gather_col_blocks(
            &kernels,
            &stream,
            &x_in_dev,
            count,
            full_cols,
            &oob_blocks_dev,
            2,
            &mut oob_out_dev,
        )
        .unwrap();
        let oob_out = stream.clone_dtoh(&oob_out_dev).unwrap();
        for t in 0..count {
            let base = t * 512;
            let src_start = t * full_cols;
            assert_eq!(
                &oob_out[base..base + BIT1_BLOCK_COLS],
                &x_in[src_start..src_start + BIT1_BLOCK_COLS]
            );
            assert!(
                oob_out[base + BIT1_BLOCK_COLS..base + 512]
                    .iter()
                    .all(|&v| v == 0.0),
                "out-of-range block index must zero-fill output"
            );
        }

        // 2. Test CudaTelemetryBuffers against CPU TelemetryStore
        let specs = [
            LayerTelemetrySpec {
                attn_norm_cols: 8,
                attn_out_cols: 4,
                ffn_norm_cols: 8,
                ffn_down_cols: 16,
                experts: 6,
            },
            LayerTelemetrySpec {
                attn_norm_cols: 8,
                attn_out_cols: 4,
                ffn_norm_cols: 8,
                ffn_down_cols: 16,
                experts: 0,
            },
        ];
        let fp = VaultFingerprint {
            file_bytes: 1234,
            header_hash: 0xdead_beef,
        };
        let mut cpu_store = TelemetryStore::new(fp, &specs, 3);
        let mut gpu_store = TelemetryStore::new(fp, &specs, 3);
        let mut gpu_bufs = CudaTelemetryBuffers::new(&specs, &stream).unwrap();

        let act_l0_an: Vec<f32> = vec![
            1.0, -2.0, 0.5, 3.0, -1.5, 0.0, 2.0, -0.5, // token 0
            2.0, 1.0, -0.5, 0.0, 1.5, -3.0, 0.0, 0.5, // token 1
        ];
        let act_l1_ffn: Vec<f32> = vec![
            -1.0, 0.0, 2.0, -2.0, 1.0, 3.0, -0.5, 0.5, // token 0
            0.5, 1.0, -1.0, 2.0, 0.0, -1.0, 1.5, -0.5, // token 1
        ];
        let ids_l0: Vec<i32> = vec![0, 3, 5, 3, 1, 3, -1, 99];

        cpu_store.record_domain_batch(0, InputDomain::AttnNorm, &act_l0_an, 8, 2);
        cpu_store.record_domain_batch(1, InputDomain::FfnNorm, &act_l1_ffn, 8, 2);
        cpu_store.record_moe_hits(0, &[0, 3, 5, 3, 1, 3]);
        let cpu_heal_1 = cpu_store.finish_tokens(2);

        let act_l0_dev = stream.clone_htod(&act_l0_an).unwrap();
        let act_l1_dev = stream.clone_htod(&act_l1_ffn).unwrap();
        let ids_l0_dev = stream.clone_htod(&ids_l0).unwrap();

        gpu_bufs
            .record_domain(&kernels, &stream, 0, InputDomain::AttnNorm, &act_l0_dev, 2, 8)
            .unwrap();
        gpu_bufs
            .record_domain(&kernels, &stream, 1, InputDomain::FfnNorm, &act_l1_dev, 2, 8)
            .unwrap();
        gpu_bufs
            .record_moe_hits(&kernels, &stream, 0, &ids_l0_dev, ids_l0.len(), 6)
            .unwrap();

        let gpu_heal_1 = gpu_bufs.sync_into_store(&stream, &mut gpu_store, 2).unwrap();
        assert_eq!(gpu_heal_1, cpu_heal_1);
        assert!(!gpu_heal_1);

        // Second sync with zero new records should NOT double-count (device buffers were zeroed)
        // and should trigger heal_window_tokens (2 + 1 >= 3).
        let cpu_heal_2 = cpu_store.finish_tokens(1);
        let gpu_heal_2 = gpu_bufs.sync_into_store(&stream, &mut gpu_store, 1).unwrap();
        assert_eq!(gpu_heal_2, cpu_heal_2);
        assert!(gpu_heal_2);
        assert_eq!(gpu_store.total_tokens(), cpu_store.total_tokens());

        for (layer, domain) in [
            (0, InputDomain::AttnNorm),
            (0, InputDomain::AttnOut),
            (1, InputDomain::FfnNorm),
        ] {
            let cpu_tot = cpu_store.domain_energy(layer, domain);
            let gpu_tot = gpu_store.domain_energy(layer, domain);
            assert_eq!(cpu_tot.len(), gpu_tot.len());
            for (c, (a, b)) in cpu_tot.iter().zip(gpu_tot).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "layer {layer} domain {domain:?} col {c}: cpu={a} gpu={b}"
                );
            }
            let cpu_rec = cpu_store.recent_domain_energy(layer, domain);
            let gpu_rec = gpu_store.recent_domain_energy(layer, domain);
            for (c, (a, b)) in cpu_rec.iter().zip(gpu_rec).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "recent layer {layer} domain {domain:?} col {c}: cpu={a} gpu={b}"
                );
            }
        }

        assert_eq!(gpu_store.expert_hits(0), cpu_store.expert_hits(0));
        assert_eq!(gpu_store.recent_expert_hits(0), cpu_store.recent_expert_hits(0));
        assert_eq!(gpu_store.expert_hits(1), cpu_store.expert_hits(1));
    }
}
