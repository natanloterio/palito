//! Dynamic shared memory for kernels whose tiles exceed the 48 KB static limit.
//! The device reports each kernel's size (`mmq_dynamic_shared`, sizeof of its
//! shared structs), the functions are opted in to it, and `launch_shared!` passes
//! it at launch.

use super::failure;
use crate::Result;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, LaunchConfig, PushKernelArg,
    sys::CUfunction_attribute_enum,
};
use std::{collections::HashMap, sync::Arc};

/// Kernels sized by `mmq_dynamic_shared`, in its output order.
pub(super) const DYNAMIC_MMQ: [&str; 3] =
    ["mmq_c1_pipe128", "mmq_c1_pipe128_splitk", "mmq_c1_pipe64"];

/// Queries the dynamic sizes and opts the loaded kernels in to them.
pub(super) fn configure(
    context: &Arc<CudaContext>,
    module: &Arc<CudaModule>,
    functions: &HashMap<&'static str, CudaFunction>,
) -> Result<HashMap<&'static str, u32>> {
    let stream = context.default_stream();
    let query = module
        .load_function("mmq_dynamic_shared")
        .map_err(failure)?;
    let mut bytes = stream
        .alloc_zeros::<i32>(DYNAMIC_MMQ.len())
        .map_err(failure)?;
    let mut args = stream.launch_builder(&query);
    args.arg(&mut bytes);
    // One thread writes DYNAMIC_MMQ.len() ints.
    unsafe { args.launch(LaunchConfig::for_num_elems(1)) }.map_err(failure)?;
    let sizes = stream.clone_dtoh(&bytes).map_err(failure)?;
    let mut shared = HashMap::new();
    for (name, size) in DYNAMIC_MMQ.into_iter().zip(sizes) {
        let size = validate(name, size)?;
        let Some(function) = functions.get(name) else {
            continue;
        };
        function
            .set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                size as i32,
            )
            .map_err(failure)?;
        shared.insert(name, size);
    }
    Ok(shared)
}

/// A reported size must be positive and within the 227 KB per-block hardware limit.
fn validate(name: &str, size: i32) -> Result<u32> {
    if !(1..=227 * 1024).contains(&size) {
        return Err(failure(format!(
            "{name}: invalid dynamic shared size {size}"
        )));
    }
    Ok(size as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_are_validated() {
        assert_eq!(validate("k", 78_000).ok(), Some(78_000));
        assert!(validate("k", 0).is_err());
        assert!(validate("k", 300 * 1024).is_err());
    }

    #[test]
    fn dynamic_kernels_are_unique() {
        let mut names = DYNAMIC_MMQ.to_vec();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), DYNAMIC_MMQ.len());
    }
}

/// Kernels a backend loads to run int8-fast prefill projections with [`MmqWork`].
pub(super) const MMQ_PROJECTION_KERNELS: [&str; 3] =
    ["quantize32_q8", "mmq_c1_pipe128", "mmq_c1_pipe32"];

/// Sources a module needs (after kernels.cu) for [`MMQ_PROJECTION_KERNELS`].
pub(super) fn mmq_projection_source() -> String {
    format!(
        "#define MMQ_C3_GROUPED_BLOCKS 1\n{}\n{}\n{}\n{}",
        include_str!("residual.cu"),
        include_str!("residual_precise.cu"),
        include_str!("residual_mma.cu"),
        include_str!("mmq.cu")
    )
}

/// Quantized-activation workspace of int8-fast dense prefill projections:
/// quantize32_q8 (one s8 plane per 32 activations, llama.cpp's q8_1 precision)
/// followed by the INT8 tensor-core MMQ of the main backend (output [token][rows]).
pub(super) struct MmqWork {
    pub(super) values: cudarc::driver::CudaSlice<i8>,
    pub(super) scales: cudarc::driver::CudaSlice<f32>,
    pub(super) sums: cudarc::driver::CudaSlice<i32>,
    status: cudarc::driver::CudaSlice<i32>,
    zero_ids: cudarc::driver::CudaSlice<i32>,
    shared: HashMap<&'static str, u32>,
    /// S16 residual-pair activations (quantize32_residual_pair + mmq_s16): ~15-bit
    /// activation precision instead of one q8_1 plane.
    pair: bool,
    /// Split-K partial sums (pair mode only).
    partials: Option<cudarc::driver::CudaSlice<f32>>,
}

/// Kernels of [`MmqWork::new_pair`].
pub(super) const MMQ_PAIR_KERNELS: [&str; 6] = [
    "quantize32_residual_pair",
    "quantize32_residual_pair_q8w",
    "mmq_s16",
    "mmq_s16_rows32",
    "mmq_s16_rows32_splitk",
    "mmq_splitk_reduce",
];

/// Blocks (128 rows x 32 tokens each) a split-K S16 projection may have: two per SM of an
/// RTX 5090.
const MMQ_PAIR_SPLIT_BLOCKS: u32 = 340;
/// Split-K partials of [`MmqWork::new_pair`] (floats): what that many blocks write (5.3 MiB).
const MMQ_PAIR_SPLIT_FLOATS: usize = MMQ_PAIR_SPLIT_BLOCKS as usize * 128 * 32;

impl MmqWork {
    /// Loads [`MMQ_PROJECTION_KERNELS`] into `functions`, opts the pipelined kernels in to
    /// their dynamic shared memory and sizes activations for `max_inputs` values.
    pub(super) fn new(
        context: &Arc<CudaContext>,
        module: &Arc<CudaModule>,
        stream: &Arc<cudarc::driver::CudaStream>,
        functions: &mut HashMap<&'static str, CudaFunction>,
        max_inputs: usize,
    ) -> crate::Result<Self> {
        for name in MMQ_PROJECTION_KERNELS {
            functions.insert(name, module.load_function(name).map_err(failure)?);
        }
        let shared = configure(context, module, functions)?;
        let max_inputs = max_inputs.next_multiple_of(32);
        Ok(Self {
            values: stream.alloc_zeros::<i8>(max_inputs).map_err(failure)?,
            scales: stream.alloc_zeros::<f32>(max_inputs / 32).map_err(failure)?,
            sums: stream.alloc_zeros::<i32>(max_inputs / 32).map_err(failure)?,
            status: stream.alloc_zeros::<i32>(1).map_err(failure)?,
            zero_ids: stream.alloc_zeros::<i32>(1).map_err(failure)?,
            shared,
            pair: false,
            partials: None,
        })
    }

    /// Like [`MmqWork::new`] with S16 residual-pair activations (two s8 planes per value).
    pub(super) fn new_pair(
        context: &Arc<CudaContext>,
        module: &Arc<CudaModule>,
        stream: &Arc<cudarc::driver::CudaStream>,
        functions: &mut HashMap<&'static str, CudaFunction>,
        max_inputs: usize,
    ) -> crate::Result<Self> {
        for name in MMQ_PAIR_KERNELS {
            functions.insert(name, module.load_function(name).map_err(failure)?);
        }
        let mut work = Self::new(context, module, stream, functions, 2 * max_inputs)?;
        work.pair = true;
        work.partials = Some(
            stream
                .alloc_zeros::<f32>(MMQ_PAIR_SPLIT_FLOATS)
                .map_err(failure)?,
        );
        Ok(work)
    }

    /// VRAM of [`MmqWork::new_pair`] for `max_inputs` values.
    pub(super) fn pair_bytes(max_inputs: usize) -> u64 {
        let values = 2 * max_inputs.next_multiple_of(16);
        // One s8 per value, an f32 scale and an i32 sum per 32 of them.
        (values + values / 32 * 8 + MMQ_PAIR_SPLIT_FLOATS * 4) as u64
    }

    /// Whether `tokens` inputs of `width` values fit in the activation buffers.
    pub(super) fn holds(&self, width: i32, tokens: usize) -> bool {
        let planes = if self.pair { 2 } else { 1 };
        planes * tokens * width as usize <= self.values.len()
    }

    /// Quantizes `x[..count]` into the two s8 planes `values[..count]` and `values[count..]`,
    /// with a factor small enough for any s8 weights.
    pub(super) fn quantize_pair(
        &mut self,
        stream: &Arc<cudarc::driver::CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        x: &cudarc::driver::CudaSlice<f32>,
        count: i32,
    ) -> crate::Result<()> {
        debug_assert!(self.pair && count % 32 == 0);
        debug_assert!(2 * count as usize <= self.values.len());
        let mut args = stream.launch_builder(&functions["quantize32_residual_pair_q8w"]);
        args.arg(x);
        args.arg(&mut self.values);
        args.arg(&mut self.scales);
        args.arg(&mut self.sums);
        args.arg(&count);
        args.arg(&mut self.status);
        unsafe {
            args.launch(cudarc::driver::LaunchConfig {
                grid_dim: ((count as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        Ok(())
    }

    /// Whether a (kind, width, rows) projection of `tokens` inputs runs on MMQ:
    /// Q4_K / Q5_K / Q6_K / Q8_0, 256-multiple widths, whole 128-row tiles.
    pub(super) fn fits(&self, kind: i32, width: i32, rows: i32, tokens: usize) -> bool {
        matches!(kind, 8 | 12 | 13 | 14)
            && width % 256 == 0
            && rows % 128 == 0
            && self.holds(width, tokens)
    }

    /// y[token][rows] = x[token][width] . W^T on INT8 tensor cores.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project(
        &mut self,
        stream: &Arc<cudarc::driver::CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        weights: &cudarc::driver::CudaSlice<u8>,
        kind: i32,
        width: i32,
        rows: i32,
        x: &cudarc::driver::CudaSlice<f32>,
        y: &mut cudarc::driver::CudaSlice<f32>,
        tokens: i32,
    ) -> crate::Result<()> {
        let count = tokens * width;
        // Q8_0 weights need the smaller pair factor (integer accumulator bound).
        let quantizer = match (self.pair, kind) {
            (false, _) => "quantize32_q8",
            (true, 8) => "quantize32_residual_pair_q8w",
            (true, _) => "quantize32_residual_pair",
        };
        let mut args = stream.launch_builder(&functions[quantizer]);
        args.arg(x);
        args.arg(&mut self.values);
        args.arg(&mut self.scales);
        args.arg(&mut self.sums);
        args.arg(&count);
        args.arg(&mut self.status);
        let cfg = LaunchConfig {
            grid_dim: ((count as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(cfg) }.map_err(failure)?;
        let row_tiles = (rows as u32).div_ceil(128);
        let tiles = |bn: u32| (tokens as u32).div_ceil(bn);
        // Same choice as the main backend's int8-fast dense projections.
        if self.pair && row_tiles * tiles(64) < 256 {
            let splits = pair_splits(width, rows, tokens, row_tiles * tiles(32));
            if splits > 1 {
                return self.project_pair_splitk(stream, functions, weights, kind, width, rows, y, tokens, splits);
            }
        }
        let (kernel, columns) = if self.pair {
            if row_tiles * tiles(64) >= 256 {
                ("mmq_s16", tiles(64))
            } else {
                ("mmq_s16_rows32", tiles(32))
            }
        } else if row_tiles * tiles(64) >= 100 {
            ("mmq_c1_pipe128", tiles(128))
        } else {
            ("mmq_c1_pipe32", tiles(32))
        };
        let cfg = LaunchConfig {
            grid_dim: (row_tiles, columns, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: self.shared.get(kernel).copied().unwrap_or(0),
        };
        let (zero, one) = (0i32, 1i32);
        let mut args = stream.launch_builder(&functions[kernel]);
        args.arg(weights);
        args.arg(&kind);
        args.arg(&self.values);
        args.arg(&self.scales);
        args.arg(&self.sums);
        args.arg(y);
        args.arg(&width);
        args.arg(&rows);
        args.arg(&tokens);
        args.arg(&self.zero_ids);
        args.arg(&one);
        args.arg(&zero);
        args.arg(&zero);
        args.arg(&mut self.status);
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    /// S16 32-token tiles over `splits` K ranges into `partials`, then a fixed-order reduce.
    #[allow(clippy::too_many_arguments)]
    fn project_pair_splitk(
        &mut self,
        stream: &Arc<cudarc::driver::CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        weights: &cudarc::driver::CudaSlice<u8>,
        kind: i32,
        width: i32,
        rows: i32,
        y: &mut cudarc::driver::CudaSlice<f32>,
        tokens: i32,
        splits: u32,
    ) -> crate::Result<()> {
        let partials = self.partials.as_mut().expect("pair split-K partials");
        let cfg = LaunchConfig {
            grid_dim: ((rows as u32).div_ceil(128), (tokens as u32).div_ceil(32), splits),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (zero, one) = (0i32, 1i32);
        let mut args = stream.launch_builder(&functions["mmq_s16_rows32_splitk"]);
        args.arg(weights);
        args.arg(&kind);
        args.arg(&self.values);
        args.arg(&self.scales);
        args.arg(&self.sums);
        args.arg(&mut *partials);
        args.arg(&width);
        args.arg(&rows);
        args.arg(&tokens);
        args.arg(&self.zero_ids);
        args.arg(&one);
        args.arg(&zero);
        args.arg(&zero);
        args.arg(&mut self.status);
        unsafe { args.launch(cfg) }.map_err(failure)?;
        let count = tokens * rows;
        let splits_i32 = splits as i32;
        let mut args = stream.launch_builder(&functions["mmq_splitk_reduce"]);
        args.arg(&*partials);
        args.arg(y);
        args.arg(&count);
        args.arg(&splits_i32);
        args.arg(&mut self.status);
        let cfg = LaunchConfig {
            grid_dim: ((count as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
    }
}

/// K splits (powers of two, each a multiple of 256 columns) bringing a few-block S16
/// projection towards two blocks per SM (RTX 5090: 170 SMs), within the partials buffer.
fn pair_splits(width: i32, rows: i32, tokens: i32, blocks: u32) -> u32 {
    let mut splits = 1u32;
    while (width as u32).is_multiple_of(splits * 2 * 256)
        && blocks * splits * 2 <= MMQ_PAIR_SPLIT_BLOCKS
        && (splits as usize * 2) * tokens as usize * rows as usize <= MMQ_PAIR_SPLIT_FLOATS
    {
        splits *= 2;
    }
    splits
}

/// Loads tensor-core GQA prefill attention kernels (attention_gqa_mma.cu) and opts
/// each in to the dynamic shared memory of its layout: `kernels` pairs a name with
/// its layout index in `gqa_attend_prefill_mma_shared` (0: D = 256, 1: D = 512).
/// Returns the byte sizes of both layouts.
pub(super) fn load_gqa_prefill_attention(
    context: &Arc<CudaContext>,
    module: &Arc<CudaModule>,
    functions: &mut HashMap<&'static str, CudaFunction>,
    kernels: &[(&'static str, usize)],
) -> crate::Result<[u32; 2]> {
    let stream = context.default_stream();
    let query = module
        .load_function("gqa_attend_prefill_mma_shared")
        .map_err(failure)?;
    let mut bytes = stream.alloc_zeros::<i32>(2).map_err(failure)?;
    let mut args = stream.launch_builder(&query);
    args.arg(&mut bytes);
    unsafe { args.launch(LaunchConfig::for_num_elems(1)) }.map_err(failure)?;
    let sizes = stream.clone_dtoh(&bytes).map_err(failure)?;
    let mut out = [0u32; 2];
    for (i, &size) in sizes.iter().enumerate() {
        // sm_86 / sm_89 / sm_120 allow at most 99 KB of shared memory per block.
        if !(1..=99 * 1024).contains(&size) {
            return Err(failure(format!(
                "gqa_attend_prefill_mma layout {i}: invalid dynamic shared size {size}"
            )));
        }
        out[i] = size as u32;
    }
    for &(name, layout) in kernels {
        let function = module.load_function(name).map_err(failure)?;
        function
            .set_attribute(
                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                out[layout] as i32,
            )
            .map_err(failure)?;
        functions.insert(name, function);
    }
    Ok(out)
}
