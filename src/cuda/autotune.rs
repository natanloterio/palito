//! Native CUDA `Bit1` kernels and device-side telemetry accumulators for Living Model auto-tuning.

use super::{DeviceTensor, failure};
use crate::autotune::bit1::Bit1Matrix;
use crate::autotune::overlay::{OverlayEntry, VaultReader};
use crate::autotune::telemetry::{
    AsyncTelemetrySink, InputDomain, LayerTelemetrySpec, TelemetryStore,
};
use crate::autotune::{AutoTuneConfig, BIT1_BLOCK_COLS, SidecarPaths, VaultFingerprint};
use crate::{Error, Result};
use cudarc::{
    driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, sys},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use std::collections::BTreeSet;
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
    silu_mul_f32: CudaFunction,
    gelu_mul_f32: CudaFunction,
    axpy_f32: CudaFunction,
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
            silu_mul_f32: load("autotune_silu_mul_f32")?,
            gelu_mul_f32: load("autotune_gelu_mul_f32")?,
            axpy_f32: load("autotune_axpy_f32")?,
        })
    }

    pub(super) fn gated_activation(
        &self,
        stream: &Arc<CudaStream>,
        gate: &mut CudaSlice<f32>,
        up: &CudaSlice<f32>,
        n: usize,
        use_gelu: bool,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let n_i = to_i32(n, "activation n")?;
        let grid_x = to_u32_grid(n.div_ceil(256), "autotune_activation")?;
        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = if use_gelu {
            &self.gelu_mul_f32
        } else {
            &self.silu_mul_f32
        };
        let mut launch = stream.launch_builder(func);
        launch.arg(gate);
        launch.arg(up);
        launch.arg(&n_i);
        // SAFETY: Kernel argument types and buffer sizes are validated by caller.
        unsafe { launch.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    pub(super) fn axpy(
        &self,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<f32>,
        alpha: f32,
        dst: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let n_i = to_i32(n, "axpy n")?;
        let grid_x = to_u32_grid(n.div_ceil(256), "autotune_axpy_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&self.axpy_f32);
        launch.arg(src);
        launch.arg(&alpha);
        launch.arg(dst);
        launch.arg(&n_i);
        // SAFETY: Kernel argument types and buffer sizes are validated by caller.
        unsafe { launch.launch(cfg) }.map_err(failure)?;
        Ok(())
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

    pub fn to_host(&self, stream: &Arc<CudaStream>) -> Result<Bit1Matrix> {
        let signs = stream.clone_dtoh(&self.signs).map_err(failure)?;
        let row_block_scales = stream
            .clone_dtoh(&self.row_block_scales)
            .map_err(failure)?;
        let col_scales = stream.clone_dtoh(&self.col_scales).map_err(failure)?;
        Bit1Matrix::from_raw_parts(self.cols, self.rows, col_scales, row_block_scales, signs)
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

pub(super) fn median_f32(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f32::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fn slice_bit1_blocks(
    matrix: &Bit1Matrix,
    old_blocks: &[u16],
    keep_blocks: &[u16],
) -> Result<Bit1Matrix> {
    let old_n = old_blocks.len();
    let new_n = keep_blocks.len();
    let rows = matrix.rows();
    let mut pos_map = Vec::with_capacity(new_n);
    for &b in keep_blocks {
        let pos = old_blocks
            .iter()
            .position(|&ob| ob == b)
            .ok_or_else(|| Error::Invalid(format!("missing cold block {b} in Bit1Matrix slice")))?;
        pos_map.push(pos);
    }

    let old_col_scales = matrix.col_scales_bits();
    let mut new_col_scales = Vec::with_capacity(new_n * BIT1_BLOCK_COLS);
    for &pos in &pos_map {
        let start = pos * BIT1_BLOCK_COLS;
        new_col_scales.extend_from_slice(&old_col_scales[start..start + BIT1_BLOCK_COLS]);
    }

    let old_row_scales = matrix.row_block_scales_bits();
    let mut new_row_scales = Vec::with_capacity(rows * new_n);
    for r in 0..rows {
        let base = r * old_n;
        for &pos in &pos_map {
            new_row_scales.push(old_row_scales[base + pos]);
        }
    }

    let block_sign_bytes = BIT1_BLOCK_COLS / 8;
    let old_signs = matrix.signs_bytes();
    let mut new_signs = Vec::with_capacity(rows * new_n * block_sign_bytes);
    for r in 0..rows {
        let row_base = r * old_n * block_sign_bytes;
        for &pos in &pos_map {
            let start = row_base + pos * block_sign_bytes;
            new_signs.extend_from_slice(&old_signs[start..start + block_sign_bytes]);
        }
    }

    Bit1Matrix::from_raw_parts(
        new_n * BIT1_BLOCK_COLS,
        rows,
        new_col_scales,
        new_row_scales,
        new_signs,
    )
}

/// Adaptive GPU dense projection: untuned uses the layer's normal `DeviceTensor`;
/// tuned splits column blocks into a compact hot `DeviceTensor` + cold `CudaBit1Matrix`
/// while freeing the full-width `DeviceTensor` from VRAM.
pub(super) enum CudaAdaptiveDense {
    Untuned,
    Tuned {
        hot: Option<DeviceTensor>,
        hot_blocks_dev: Option<CudaSlice<u16>>,
        hot_blocks: Vec<u16>,
        cold: CudaBit1Matrix,
        cold_blocks_dev: CudaSlice<u16>,
        cold_blocks: Vec<u16>,
        width: usize,
        rows: usize,
    },
}

impl CudaAdaptiveDense {
    pub(super) fn is_tuned(&self) -> bool {
        matches!(self, Self::Tuned { .. })
    }

    pub(super) fn cold_blocks(&self) -> &[u16] {
        match self {
            Self::Untuned => &[],
            Self::Tuned { cold_blocks, .. } => cold_blocks,
        }
    }

    pub(super) fn dims(&self, base_slot: &DeviceTensor) -> (usize, usize) {
        match self {
            Self::Untuned => (base_slot.width as usize, base_slot.rows as usize),
            Self::Tuned { width, rows, .. } => (*width, *rows),
        }
    }

    pub(super) fn allocated_bytes(&self) -> u64 {
        match self {
            Self::Untuned => 0,
            Self::Tuned {
                hot,
                hot_blocks_dev,
                cold,
                cold_blocks_dev,
                ..
            } => {
                let hot_bytes = hot.as_ref().map_or(0, |dt| dt.bytes.len() as u64);
                let hot_idx_bytes = hot_blocks_dev.as_ref().map_or(0, |s| (s.len() * 2) as u64);
                let cold_idx_bytes = (cold_blocks_dev.len() * 2) as u64;
                hot_bytes + hot_idx_bytes + cold.allocated_bytes() + cold_idx_bytes
            }
        }
    }

    /// Zero-peak VRAM load from an `OverlayEntry::DenseBlocks`: surgically reads only
    /// hot column blocks from `vault` and uploads `bit1` directly to `CudaBit1Matrix`.
    pub(super) fn from_overlay(
        tensor_name: &str,
        width: usize,
        rows: usize,
        cold_blocks: Vec<u16>,
        bit1: &Bit1Matrix,
        vault: &VaultReader,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        let total_blocks = width / BIT1_BLOCK_COLS;
        let cold_set: BTreeSet<u16> = cold_blocks.iter().copied().collect();
        let hot_blocks: Vec<u16> = (0..total_blocks as u16)
            .filter(|b| !cold_set.contains(b))
            .collect();
        let (hot, hot_blocks_dev) = if hot_blocks.is_empty() {
            (None, None)
        } else {
            let hot_tensor = vault.read_dense_col_blocks(tensor_name, &hot_blocks)?;
            let hot_dt = DeviceTensor::upload(hot_tensor, stream)?;
            let hot_idx = stream.clone_htod(&hot_blocks).map_err(failure)?;
            (Some(hot_dt), Some(hot_idx))
        };
        let cold = CudaBit1Matrix::upload(bit1, stream)?;
        let cold_blocks_dev = stream.clone_htod(&cold_blocks).map_err(failure)?;
        Ok(Self::Tuned {
            hot,
            hot_blocks_dev,
            hot_blocks,
            cold,
            cold_blocks_dev,
            cold_blocks,
            width,
            rows,
        })
    }

    /// Demotes `target_cold` blocks (merged with any existing cold blocks) to `CudaBit1Matrix`
    /// and replaces `base_slot` with a tiny placeholder so the full-width VRAM buffer is freed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn demote_blocks(
        &mut self,
        base_slot: &mut DeviceTensor,
        target_cold: &[u16],
        col_energy: &[f64],
        vault: &VaultReader,
        tensor_name: &str,
        stream: &Arc<CudaStream>,
    ) -> Result<usize> {
        let (width, rows) = self.dims(base_slot);
        if width < 512 || !width.is_multiple_of(BIT1_BLOCK_COLS) || rows == 0 {
            return Ok(0);
        }
        let existing: BTreeSet<u16> = self.cold_blocks().iter().copied().collect();
        let mut merged: BTreeSet<u16> = existing.clone();
        for &b in target_cold {
            merged.insert(b);
        }
        let newly_demoted = merged.len().saturating_sub(existing.len());
        if newly_demoted == 0 {
            return Ok(0);
        }

        let cold_blocks: Vec<u16> = merged.iter().copied().collect();
        let total_blocks = width / BIT1_BLOCK_COLS;
        let hot_blocks: Vec<u16> = (0..total_blocks as u16)
            .filter(|b| !merged.contains(b))
            .collect();

        let cold_tensor = vault.read_dense_col_blocks(tensor_name, &cold_blocks)?;
        let weights_f32 = cold_tensor.to_f32_vec()?;
        let mut cold_energy = Vec::with_capacity(cold_blocks.len() * BIT1_BLOCK_COLS);
        for &b in &cold_blocks {
            let start = (b as usize) * BIT1_BLOCK_COLS;
            if start + BIT1_BLOCK_COLS <= col_energy.len() {
                cold_energy.extend_from_slice(&col_energy[start..start + BIT1_BLOCK_COLS]);
            } else {
                cold_energy.extend(std::iter::repeat_n(1.0f64, BIT1_BLOCK_COLS));
            }
        }
        let bit1 = Bit1Matrix::quantize(
            &weights_f32,
            cold_blocks.len() * BIT1_BLOCK_COLS,
            rows,
            &cold_energy,
        )?;
        let cold = CudaBit1Matrix::upload(&bit1, stream)?;
        let cold_blocks_dev = stream.clone_htod(&cold_blocks).map_err(failure)?;

        let (hot, hot_blocks_dev) = if hot_blocks.is_empty() {
            (None, None)
        } else {
            let hot_tensor = vault.read_dense_col_blocks(tensor_name, &hot_blocks)?;
            let hot_dt = DeviceTensor::upload(hot_tensor, stream)?;
            let hot_idx = stream.clone_htod(&hot_blocks).map_err(failure)?;
            (Some(hot_dt), Some(hot_idx))
        };

        // Free the full-width GGUF DeviceTensor in `base_slot`.
        *base_slot = DeviceTensor::placeholder(stream)?;
        *self = Self::Tuned {
            hot,
            hot_blocks_dev,
            hot_blocks,
            cold,
            cold_blocks_dev,
            cold_blocks,
            width,
            rows,
        };
        Ok(newly_demoted)
    }

    /// Surgically heals `blocks_to_heal` from the read-only Vault back to full precision.
    pub(super) fn heal_blocks(
        &mut self,
        base_slot: &mut DeviceTensor,
        blocks_to_heal: &[u16],
        vault: &VaultReader,
        tensor_name: &str,
        stream: &Arc<CudaStream>,
    ) -> Result<usize> {
        let Self::Tuned {
            cold,
            cold_blocks,
            width,
            rows,
            ..
        } = self
        else {
            return Ok(0);
        };
        let heal_set: BTreeSet<u16> = blocks_to_heal.iter().copied().collect();
        let remaining_cold: Vec<u16> = cold_blocks
            .iter()
            .copied()
            .filter(|b| !heal_set.contains(b))
            .collect();
        let healed_count = cold_blocks.len().saturating_sub(remaining_cold.len());
        if healed_count == 0 {
            return Ok(0);
        }

        if remaining_cold.is_empty() {
            let full_tensor = vault.read_full_tensor(tensor_name)?;
            let full_dt = DeviceTensor::upload(full_tensor, stream)?;
            *base_slot = full_dt;
            *self = Self::Untuned;
            return Ok(healed_count);
        }

        let width_val = *width;
        let rows_val = *rows;
        let total_blocks = width_val / BIT1_BLOCK_COLS;
        let rem_set: BTreeSet<u16> = remaining_cold.iter().copied().collect();
        let new_hot_blocks: Vec<u16> = (0..total_blocks as u16)
            .filter(|b| !rem_set.contains(b))
            .collect();

        let host_cold = cold.to_host(stream)?;
        let sliced_cold = slice_bit1_blocks(&host_cold, cold_blocks, &remaining_cold)?;
        let new_cold = CudaBit1Matrix::upload(&sliced_cold, stream)?;
        let new_cold_dev = stream.clone_htod(&remaining_cold).map_err(failure)?;

        let hot_tensor = vault.read_dense_col_blocks(tensor_name, &new_hot_blocks)?;
        let new_hot = DeviceTensor::upload(hot_tensor, stream)?;
        let new_hot_dev = stream.clone_htod(&new_hot_blocks).map_err(failure)?;

        *self = Self::Tuned {
            hot: Some(new_hot),
            hot_blocks_dev: Some(new_hot_dev),
            hot_blocks: new_hot_blocks,
            cold: new_cold,
            cold_blocks_dev: new_cold_dev,
            cold_blocks: remaining_cold,
            width: width_val,
            rows: rows_val,
        };
        Ok(healed_count)
    }

    pub(super) fn heal_all(
        &mut self,
        base_slot: &mut DeviceTensor,
        vault: &VaultReader,
        tensor_name: &str,
        stream: &Arc<CudaStream>,
    ) -> Result<usize> {
        let cold_len = self.cold_blocks().len();
        if cold_len == 0 {
            return Ok(0);
        }
        let full_tensor = vault.read_full_tensor(tensor_name)?;
        let full_dt = DeviceTensor::upload(full_tensor, stream)?;
        *base_slot = full_dt;
        *self = Self::Untuned;
        Ok(cold_len)
    }

    pub(super) fn to_overlay_entry(
        &self,
        tensor_name: String,
        stream: &Arc<CudaStream>,
    ) -> Result<Option<OverlayEntry>> {
        let Self::Tuned {
            cold,
            cold_blocks,
            width,
            rows,
            ..
        } = self
        else {
            return Ok(None);
        };
        if cold_blocks.is_empty() {
            return Ok(None);
        }
        let bit1 = cold.to_host(stream)?;
        Ok(Some(OverlayEntry::DenseBlocks {
            tensor_name,
            width: *width as u32,
            rows: *rows as u32,
            cold_blocks: cold_blocks.clone(),
            bit1,
        }))
    }
}

pub(super) enum CudaExpertSlot {
    Hot(DeviceTensor),
    Cold(CudaBit1Matrix),
}

/// Adaptive GPU 3D MoE projection (`[width, rows, experts]`): untuned uses the layer's
/// normal 3D `DeviceTensor`; tuned stores per-expert `Hot(DeviceTensor)` or `Cold(CudaBit1Matrix)`
/// while freeing the full 3D `DeviceTensor` from VRAM.
pub(super) enum CudaAdaptiveMoe {
    Untuned,
    Tuned {
        experts: Vec<CudaExpertSlot>,
        width: usize,
        rows: usize,
    },
}

impl CudaAdaptiveMoe {
    pub(super) fn is_tuned(&self) -> bool {
        matches!(self, Self::Tuned { .. })
    }

    pub(super) fn has_cold_experts(&self) -> bool {
        match self {
            Self::Untuned => false,
            Self::Tuned { experts, .. } => {
                experts.iter().any(|s| matches!(s, CudaExpertSlot::Cold(_)))
            }
        }
    }

    pub(super) fn is_expert_cold(&self, expert: usize) -> bool {
        match self {
            Self::Untuned => false,
            Self::Tuned { experts, .. } => {
                matches!(experts.get(expert), Some(CudaExpertSlot::Cold(_)))
            }
        }
    }

    pub(super) fn dims(&self, base_slot: &DeviceTensor, total_experts: usize) -> (usize, usize, usize) {
        match self {
            Self::Untuned => (
                base_slot.width as usize,
                base_slot.rows as usize,
                total_experts,
            ),
            Self::Tuned {
                experts,
                width,
                rows,
            } => (*width, *rows, experts.len()),
        }
    }

    pub(super) fn allocated_bytes(&self) -> u64 {
        match self {
            Self::Untuned => 0,
            Self::Tuned { experts, .. } => experts
                .iter()
                .map(|slot| match slot {
                    CudaExpertSlot::Hot(dt) => dt.bytes.len() as u64,
                    CudaExpertSlot::Cold(bit1) => bit1.allocated_bytes(),
                })
                .sum(),
        }
    }

    /// Zero-peak VRAM load from an `OverlayEntry::MoeExperts`.
    pub(super) fn from_overlay(
        tensor_name: &str,
        width: usize,
        rows: usize,
        total_experts: usize,
        cold_experts: &[(u16, Bit1Matrix)],
        vault: &VaultReader,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        let mut cold_map = std::collections::HashMap::with_capacity(cold_experts.len());
        for (idx, bit1) in cold_experts {
            cold_map.insert(*idx as usize, bit1);
        }
        let mut experts = Vec::with_capacity(total_experts);
        for e in 0..total_experts {
            if let Some(bit1) = cold_map.get(&e) {
                experts.push(CudaExpertSlot::Cold(CudaBit1Matrix::upload(bit1, stream)?));
            } else {
                let hot_tensor = vault.read_moe_expert(tensor_name, e)?;
                experts.push(CudaExpertSlot::Hot(DeviceTensor::upload(
                    hot_tensor, stream,
                )?));
            }
        }
        Ok(Self::Tuned {
            experts,
            width,
            rows,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn demote_experts(
        &mut self,
        base_slot: &mut DeviceTensor,
        total_experts: usize,
        target_cold: &[usize],
        col_energy: &[f64],
        vault: &VaultReader,
        tensor_name: &str,
        stream: &Arc<CudaStream>,
    ) -> Result<Vec<usize>> {
        let (width, rows, n_exp) = self.dims(base_slot, total_experts);
        if width == 0 || !width.is_multiple_of(BIT1_BLOCK_COLS) || rows == 0 || n_exp < 2 {
            return Ok(Vec::new());
        }
        let cold_set: BTreeSet<usize> = target_cold.iter().copied().filter(|&e| e < n_exp).collect();
        if cold_set.is_empty() {
            return Ok(Vec::new());
        }

        let mut newly_demoted = Vec::new();
        match self {
            Self::Untuned => {
                let mut experts = Vec::with_capacity(n_exp);
                for e in 0..n_exp {
                    let tensor = vault.read_moe_expert(tensor_name, e)?;
                    if cold_set.contains(&e) {
                        let weights_f32 = tensor.to_f32_vec()?;
                        let bit1 = Bit1Matrix::quantize(&weights_f32, width, rows, col_energy)?;
                        experts.push(CudaExpertSlot::Cold(CudaBit1Matrix::upload(&bit1, stream)?));
                        newly_demoted.push(e);
                    } else {
                        experts.push(CudaExpertSlot::Hot(DeviceTensor::upload(tensor, stream)?));
                    }
                }
                *base_slot = DeviceTensor::placeholder(stream)?;
                *self = Self::Tuned {
                    experts,
                    width,
                    rows,
                };
            }
            Self::Tuned { experts, .. } => {
                for &e in &cold_set {
                    if matches!(experts.get(e), Some(CudaExpertSlot::Hot(_))) {
                        let tensor = vault.read_moe_expert(tensor_name, e)?;
                        let weights_f32 = tensor.to_f32_vec()?;
                        let bit1 = Bit1Matrix::quantize(&weights_f32, width, rows, col_energy)?;
                        experts[e] = CudaExpertSlot::Cold(CudaBit1Matrix::upload(&bit1, stream)?);
                        newly_demoted.push(e);
                    }
                }
            }
        }
        Ok(newly_demoted)
    }

    pub(super) fn heal_experts(
        &mut self,
        base_slot: &mut DeviceTensor,
        to_heal: &[usize],
        vault: &VaultReader,
        tensor_name: &str,
        stream: &Arc<CudaStream>,
    ) -> Result<usize> {
        let Self::Tuned { experts, .. } = self else {
            return Ok(0);
        };
        let mut healed = 0usize;
        for &e in to_heal {
            if matches!(experts.get(e), Some(CudaExpertSlot::Cold(_))) {
                let tensor = vault.read_moe_expert(tensor_name, e)?;
                experts[e] = CudaExpertSlot::Hot(DeviceTensor::upload(tensor, stream)?);
                healed += 1;
            }
        }
        if healed > 0 && experts.iter().all(|s| matches!(s, CudaExpertSlot::Hot(_))) {
            // All experts are hot again: collapse back to native 3D DeviceTensor.
            if let Ok(full_tensor) = vault.read_full_tensor(tensor_name)
                && let Ok(full_dt) = DeviceTensor::upload(full_tensor, stream)
            {
                *base_slot = full_dt;
                *self = Self::Untuned;
            }
        }
        Ok(healed)
    }

    pub(super) fn heal_all(
        &mut self,
        base_slot: &mut DeviceTensor,
        vault: &VaultReader,
        tensor_name: &str,
        stream: &Arc<CudaStream>,
    ) -> Result<Vec<usize>> {
        let Self::Tuned { experts, .. } = self else {
            return Ok(Vec::new());
        };
        let cold: Vec<usize> = experts
            .iter()
            .enumerate()
            .filter_map(|(e, s)| matches!(s, CudaExpertSlot::Cold(_)).then_some(e))
            .collect();
        let full_tensor = vault.read_full_tensor(tensor_name)?;
        let full_dt = DeviceTensor::upload(full_tensor, stream)?;
        *base_slot = full_dt;
        *self = Self::Untuned;
        Ok(cold)
    }

    pub(super) fn to_overlay_entry(
        &self,
        tensor_name: String,
        stream: &Arc<CudaStream>,
    ) -> Result<Option<OverlayEntry>> {
        let Self::Tuned {
            experts,
            width,
            rows,
        } = self
        else {
            return Ok(None);
        };
        let mut cold_experts = Vec::new();
        for (e, slot) in experts.iter().enumerate() {
            if let CudaExpertSlot::Cold(bit1_dev) = slot {
                cold_experts.push((e as u16, bit1_dev.to_host(stream)?));
            }
        }
        if cold_experts.is_empty() {
            return Ok(None);
        }
        Ok(Some(OverlayEntry::MoeExperts {
            tensor_name,
            width: *width as u32,
            rows: *rows as u32,
            total_experts: experts.len() as u32,
            cold_experts,
        }))
    }
}

pub(super) struct CudaLayerAutoTune {
    pub q: CudaAdaptiveDense,
    pub k: CudaAdaptiveDense,
    pub v: CudaAdaptiveDense,
    pub output: CudaAdaptiveDense,
    pub gate: CudaAdaptiveDense,
    pub up: CudaAdaptiveDense,
    pub down: CudaAdaptiveDense,
    pub moe_gate: CudaAdaptiveMoe,
    pub moe_up: CudaAdaptiveMoe,
    pub moe_down: CudaAdaptiveMoe,
}

impl CudaLayerAutoTune {
    pub(super) fn untuned() -> Self {
        Self {
            q: CudaAdaptiveDense::Untuned,
            k: CudaAdaptiveDense::Untuned,
            v: CudaAdaptiveDense::Untuned,
            output: CudaAdaptiveDense::Untuned,
            gate: CudaAdaptiveDense::Untuned,
            up: CudaAdaptiveDense::Untuned,
            down: CudaAdaptiveDense::Untuned,
            moe_gate: CudaAdaptiveMoe::Untuned,
            moe_up: CudaAdaptiveMoe::Untuned,
            moe_down: CudaAdaptiveMoe::Untuned,
        }
    }

    pub(super) fn has_tuned_moe(&self) -> bool {
        self.moe_gate.is_tuned() || self.moe_up.is_tuned() || self.moe_down.is_tuned()
    }

    pub(super) fn allocated_bytes(&self) -> u64 {
        self.q.allocated_bytes()
            + self.k.allocated_bytes()
            + self.v.allocated_bytes()
            + self.output.allocated_bytes()
            + self.gate.allocated_bytes()
            + self.up.allocated_bytes()
            + self.down.allocated_bytes()
            + self.moe_gate.allocated_bytes()
            + self.moe_up.allocated_bytes()
            + self.moe_down.allocated_bytes()
    }
}

pub(super) struct CudaAutoTuneState {
    pub config: AutoTuneConfig,
    pub fingerprint: VaultFingerprint,
    pub sidecars: SidecarPaths,
    pub telemetry: TelemetryStore,
    pub sink: AsyncTelemetrySink,
    pub vault: VaultReader,
    pub kernels: CudaAutoTuneKernels,
    pub dev_telemetry: CudaTelemetryBuffers,
    pub(crate) stream: Arc<CudaStream>,
    pub(crate) pending_tokens: usize,
    pub layers: Vec<CudaLayerAutoTune>,
    pub scratch_hot: CudaSlice<f32>,
    pub scratch_cold: CudaSlice<f32>,
    pub overlay_applied: bool,
    pub overlay_dirty: bool,
}

impl CudaAutoTuneState {
    pub(super) fn allocated_bytes(&self) -> u64 {
        self.layers.iter().map(CudaLayerAutoTune::allocated_bytes).sum()
    }
}

impl Drop for CudaAutoTuneState {
    fn drop(&mut self) {
        if self.pending_tokens > 0 {
            let pending = std::mem::take(&mut self.pending_tokens);
            let _ = self
                .dev_telemetry
                .sync_into_store(&self.stream, &mut self.telemetry, pending);
        }
        let _ = self.sink.flush_sync(&self.telemetry);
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
