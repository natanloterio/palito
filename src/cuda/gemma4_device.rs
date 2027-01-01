//! Native CUDA + NVRTC execution for `general.architecture = "gemma4"` (`e2b`, `e4b`,
//! `12b`, `26b`, `medgemma2`) and `general.architecture = "gemma-embedding2"` (`embeddinggemma-2`).
//!
//! Features:
//! - Streaming deferred disk->GPU upload (`Gguf::open_deferred`) for minimal Host RSS.
//! - Lazy `pread` (`FileExt::read_exact_at`) off-GPU Per-Layer Token Embeddings (`ple.tok_embd`),
//!   eliminating `1.84 GiB` of idle GPU VRAM on `gemma4:e2b` (`7.35 KB` pinned HtoD per decode step).
//! - `shared_kv_layers` KV cache aliasing: zero duplicate KV VRAM allocated on shared layers.
//! - Position-dynamic per-slot `CudaGraph` single-token decode + fused QKV, GeGLU, PLE-GeGLU,
//!   PostNorm+Scale+NextNorm, `uint4` BF16, and vectorized multi-token Q6_K/Q4_K/BF16/Q8_0 prefill.

use crate::cuda::{
    Backend, CompileOptions, CudaContext, CudaFunction, CudaMatmul, CudaOptions, CudaSlice,
    CudaStream, DeviceTensor, HashMap, KvCacheType, LaunchConfig, PushKernelArg, cache, failure,
    kv::{KvBuffer, KvFormat},
    matvec_grid, result as cuda_result, sys,
};
use crate::reference::gemma4::{Gemma4, Gemma4MoeExperts, Gemma4Params};
use crate::reference::state::{State, greedy};
use crate::{
    Config, Error, Result,
    backend::{MemoryUsage, ModelInfo, l2_normalize},
    gguf::{Gguf, Storage, Tensor, finite_packed, layout},
    slots::SlotBackend,
    tokenizer::Tokenizer,
    transformer::invalid,
};
use cudarc::driver::{CudaGraph, PinnedHostSlice};
use rayon::prelude::*;
use std::{
    fs::File,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

const ATTN_MAX_SPLITS: usize = 170;
const ARGMAX_BLOCKS: usize = 248;

enum HostPleTokEmbd {
    DeferredPacked {
        #[cfg_attr(not(unix), allow(dead_code))]
        pread_file: File,
        kind: u32,
        block: usize,
        block_bytes: usize,
        offset: u64,
        row_bytes: usize,
        vocab: usize,
        name: String,
        validated: Vec<AtomicU64>,
    },
    Packed {
        bytes: Vec<u8>,
        kind: u32,
        block: usize,
        block_bytes: usize,
        row_bytes: usize,
        vocab: usize,
        validated: Vec<AtomicU64>,
    },
    F32 {
        values: Vec<f32>,
        ple_row: usize,
        vocab: usize,
    },
}

impl HostPleTokEmbd {
    fn from_tensor(t: Tensor, ple_row: usize, vocab: usize) -> Result<Self> {
        if t.dims != [ple_row, vocab] {
            return Err(invalid("invalid per_layer_token_embd.weight dimensions"));
        }
        let make_validated = || (0..vocab.div_ceil(64)).map(|_| AtomicU64::new(0)).collect();
        match t.storage {
            Storage::DeferredPacked {
                file,
                kind,
                offset,
                length,
                name,
                ..
            } => {
                let (block, block_bytes, _) = layout(kind)?;
                if !ple_row.is_multiple_of(block) {
                    return Err(invalid("unaligned per_layer_token_embd row"));
                }
                let row_bytes = (ple_row / block) * block_bytes;
                if row_bytes.checked_mul(vocab) != Some(length) {
                    return Err(invalid("per_layer_token_embd byte length mismatch"));
                }
                let pread_file = file
                    .lock()
                    .map_err(|_| failure("poisoned GGUF stream file lock"))?
                    .try_clone()?;
                Ok(Self::DeferredPacked {
                    pread_file,
                    kind,
                    block,
                    block_bytes,
                    offset,
                    row_bytes,
                    vocab,
                    name,
                    validated: make_validated(),
                })
            }
            Storage::Packed { kind, bytes } => {
                let (block, block_bytes, _) = layout(kind)?;
                if !ple_row.is_multiple_of(block) {
                    return Err(invalid("unaligned per_layer_token_embd row"));
                }
                let row_bytes = (ple_row / block) * block_bytes;
                if row_bytes.checked_mul(vocab) != Some(bytes.len()) {
                    return Err(invalid("per_layer_token_embd byte length mismatch"));
                }
                Ok(Self::Packed {
                    bytes,
                    kind,
                    block,
                    block_bytes,
                    row_bytes,
                    vocab,
                    validated: make_validated(),
                })
            }
            Storage::F32(values) => {
                if ple_row.checked_mul(vocab) != Some(values.len()) {
                    return Err(invalid("per_layer_token_embd F32 length mismatch"));
                }
                Ok(Self::F32 {
                    values,
                    ple_row,
                    vocab,
                })
            }
        }
    }

    #[inline]
    fn kind_i32(&self) -> i32 {
        match self {
            Self::DeferredPacked { kind, .. } | Self::Packed { kind, .. } => *kind as i32,
            Self::F32 { .. } => 0,
        }
    }

    #[inline]
    fn row_bytes(&self) -> usize {
        match self {
            Self::DeferredPacked { row_bytes, .. } | Self::Packed { row_bytes, .. } => *row_bytes,
            Self::F32 { ple_row, .. } => *ple_row * 4,
        }
    }

    #[inline]
    fn prefix_bytes(&self, active_ple_row: usize) -> usize {
        match self {
            Self::DeferredPacked {
                block,
                block_bytes,
                row_bytes,
                ..
            }
            | Self::Packed {
                block,
                block_bytes,
                row_bytes,
                ..
            } => {
                if active_ple_row.is_multiple_of(*block) {
                    ((active_ple_row / *block) * *block_bytes).min(*row_bytes)
                } else {
                    *row_bytes
                }
            }
            Self::F32 { ple_row, .. } => active_ple_row.min(*ple_row) * 4,
        }
    }

    fn gather_rows(&self, tokens: &[i32], dst: &mut [u8]) -> Result<()> {
        let rb = self.row_bytes();
        self.gather_rows_prefix_bytes(tokens, rb, dst)
    }

    fn gather_rows_prefix_bytes(
        &self,
        tokens: &[i32],
        active_rb: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        debug_assert_eq!(dst.len(), tokens.len() * active_rb);
        if tokens.is_empty() || active_rb == 0 {
            return Ok(());
        }
        match self {
            Self::DeferredPacked {
                pread_file,
                kind,
                block_bytes,
                offset,
                row_bytes,
                vocab,
                name,
                validated,
                ..
            } => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt;
                    let full = active_rb == *row_bytes;
                    let gather_one = |(row_dst, &tok): (&mut [u8], &i32)| -> Result<()> {
                        if tok < 0 || (tok as usize) >= *vocab {
                            return Err(invalid("token ID out of range in PLE lookup"));
                        }
                        let u = tok as usize;
                        let file_off = *offset + (u as u64) * (*row_bytes as u64);
                        pread_file.read_exact_at(row_dst, file_off)?;
                        let word = &validated[u >> 6];
                        let bit = 1u64 << (u & 63);
                        if (word.load(Ordering::Relaxed) & bit) == 0 {
                            for blk in row_dst.chunks_exact(*block_bytes) {
                                if !finite_packed(*kind, blk) {
                                    return Err(Error::Invalid(format!(
                                        "GGUF: non-finite weights in {name}"
                                    )));
                                }
                            }
                            if full {
                                word.fetch_or(bit, Ordering::Relaxed);
                            }
                        }
                        Ok(())
                    };
                    if tokens.len() >= 64 {
                        dst.par_chunks_exact_mut(active_rb)
                            .zip(tokens.par_iter())
                            .try_for_each(gather_one)
                    } else {
                        dst.chunks_exact_mut(active_rb)
                            .zip(tokens.iter())
                            .try_for_each(gather_one)
                    }
                }
                #[cfg(not(unix))]
                {
                    let _ = (pread_file, kind, block_bytes, offset, row_bytes, vocab, name, validated);
                    Err(invalid("Gemma 4 deferred PLE requires Unix pread"))
                }
            }
            Self::Packed {
                bytes,
                kind,
                block_bytes,
                row_bytes,
                vocab,
                validated,
                ..
            } => {
                let full = active_rb == *row_bytes;
                for (row_dst, &tok) in dst.chunks_exact_mut(active_rb).zip(tokens) {
                    if tok < 0 || (tok as usize) >= *vocab {
                        return Err(invalid("token ID out of range in PLE lookup"));
                    }
                    let u = tok as usize;
                    let src_off = u * *row_bytes;
                    let row_src = &bytes[src_off..src_off + active_rb];
                    let word = &validated[u >> 6];
                    let bit = 1u64 << (u & 63);
                    if (word.load(Ordering::Relaxed) & bit) == 0 {
                        for blk in row_src.chunks_exact(*block_bytes) {
                            if !finite_packed(*kind, blk) {
                                return Err(Error::Invalid(
                                    "GGUF: non-finite weights in per_layer_token_embd.weight"
                                        .into(),
                                ));
                            }
                        }
                        if full {
                            word.fetch_or(bit, Ordering::Relaxed);
                        }
                    }
                    row_dst.copy_from_slice(row_src);
                }
                Ok(())
            }
            Self::F32 {
                values,
                ple_row,
                vocab,
            } => {
                let active_elems = active_rb / 4;
                for (row_dst, &tok) in dst.chunks_exact_mut(active_rb).zip(tokens) {
                    if tok < 0 || (tok as usize) >= *vocab {
                        return Err(invalid("token ID out of range in PLE lookup"));
                    }
                    let src =
                        &values[(tok as usize) * *ple_row..(tok as usize) * *ple_row + active_elems];
                    if src.iter().any(|v| !v.is_finite()) {
                        return Err(Error::Invalid(
                            "GGUF: non-finite weights in per_layer_token_embd.weight".into(),
                        ));
                    }
                    for (chunk, &val) in row_dst.chunks_exact_mut(4).zip(src) {
                        chunk.copy_from_slice(&val.to_le_bytes());
                    }
                }
                Ok(())
            }
        }
    }
}

enum DeviceMoeExperts {
    FusedGateUp(DeviceTensor),
    Split { gate: DeviceTensor, up: DeviceTensor },
}

struct DeviceMoe {
    router_proj: DeviceTensor,
    router_scale: DeviceTensor,
    pre_ffw_norm_2: DeviceTensor,
    post_ffw_norm_1: DeviceTensor,
    post_ffw_norm_2: DeviceTensor,
    experts: DeviceMoeExperts,
    down_exps: DeviceTensor,
    down_exps_scale: Option<CudaSlice<f32>>,
}

struct DeviceLayerPle {
    inp_gate: DeviceTensor,
    proj: DeviceTensor,
    post_norm: DeviceTensor,
}

struct DeviceKvWeights {
    wk: DeviceTensor,
    wv: Option<DeviceTensor>,
    k_norm: DeviceTensor,
}

struct DeviceLayer {
    attn_norm: DeviceTensor,
    wq: DeviceTensor,
    kv: Option<DeviceKvWeights>,
    q_norm: DeviceTensor,
    wo: DeviceTensor,
    post_attn_norm: DeviceTensor,
    ffn_norm: DeviceTensor,
    ffn_gate: DeviceTensor,
    ffn_up: DeviceTensor,
    ffn_down: DeviceTensor,
    post_ffw_norm: DeviceTensor,
    moe: Option<DeviceMoe>,
    ple: Option<DeviceLayerPle>,
    layer_output_scale: Option<f32>,
}

struct DeviceModelPle {
    tok_embd: Option<HostPleTokEmbd>,
    model_proj: DeviceTensor,
    proj_norm: DeviceTensor,
}

struct SlotKvCache {
    /// Indexed `0..first_shared_kv_layer` (empty for `gemma-embedding2`).
    keys: Vec<KvBuffer>,
    values: Vec<KvBuffer>,
    decode_graph: Option<CudaGraph>,
    logits: Vec<f32>,
    sampled_token: Option<i32>,
    state: State,
}

struct G4FastMmq {
    xds: CudaSlice<u64>,
    x_f16: CudaSlice<u16>,
    x_scales: CudaSlice<f32>,
    values: CudaSlice<i8>,
    scales: CudaSlice<f32>,
    sums: CudaSlice<i32>,
    status: CudaSlice<i32>,
    zero_ids: CudaSlice<i32>,
    shared: HashMap<&'static str, u32>,
    f16_gemm: bool,
}

impl G4FastMmq {
    fn new(
        context: &Arc<CudaContext>,
        module: &Arc<cudarc::driver::CudaModule>,
        stream: &Arc<CudaStream>,
        functions: &mut HashMap<&'static str, CudaFunction>,
        capacity: usize,
        max_inputs: usize,
        need_int8_mmq: bool,
    ) -> Result<Self> {
        for name in [
            "quantize32_q8_xds",
            "geglu_quantize32_q8_xds",
            "mmq_q4_fast64_v2",
            "mmq_q4_fast128_v2",
            "mmq_q6_fast64_v2",
            "mmq_q6_fast128_v2",
            "quantize_row_f16",
            "geglu_row_f16",
            "gemm_q4k_f16_bn128",
            "gemm_q4k_f16_bn64",
            "gemm_q4k_f16_bk64_bn64",
            "gemm_q4k_f16_bk64_bn128",
            "gemm_q6k_f16_bn128",
            "gemm_q6k_f16_bn64",
            "gemm_q6k_f16_bk64_bn64",
            "gemm_q6k_f16_bk64_bn128",
            "quantize32_q8",
            "geglu_quantize32_q8",
            "mmq_c1_pipe128",
            "mmq_c1_pipe32",
        ] {
            let f = module.load_function(name).map_err(failure)?;
            if name.ends_with("_bk64_bn128") {
                f.set_attribute(
                    sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    65536,
                )
                .map_err(failure)?;
            }
            functions.insert(name, f);
        }
        let shared = super::shared::configure(context, module, functions)?;
        let max_inputs = max_inputs.next_multiple_of(32);
        let f16_gemm = std::env::var_os("PALITO_G4_F16_GEMM").is_some();
        let i8_len = if !f16_gemm || need_int8_mmq {
            max_inputs
        } else {
            32
        };
        let xds_len = if !f16_gemm { max_inputs / 32 } else { 1 };
        let legacy_len = if need_int8_mmq { max_inputs / 32 } else { 1 };
        let f16_len = if f16_gemm { max_inputs } else { 32 };
        Ok(Self {
            xds: stream.alloc_zeros::<u64>(xds_len).map_err(failure)?,
            x_f16: stream.alloc_zeros::<u16>(f16_len).map_err(failure)?,
            x_scales: stream
                .alloc_zeros::<f32>(if f16_gemm { capacity.max(1) } else { 1 })
                .map_err(failure)?,
            values: stream.alloc_zeros::<i8>(i8_len).map_err(failure)?,
            scales: stream.alloc_zeros::<f32>(legacy_len).map_err(failure)?,
            sums: stream.alloc_zeros::<i32>(legacy_len).map_err(failure)?,
            status: stream.alloc_zeros::<i32>(1).map_err(failure)?,
            zero_ids: stream.alloc_zeros::<i32>(1).map_err(failure)?,
            shared,
            f16_gemm,
        })
    }

    #[inline]
    fn fits(&self, kind: i32, width: i32, rows: i32, tokens: usize) -> bool {
        if self.f16_gemm && matches!(kind, 12 | 14) {
            return width % 256 == 0
                && rows % 128 == 0
                && tokens * width as usize <= self.x_f16.len();
        }
        matches!(kind, 8 | 12 | 13 | 14)
            && width % 256 == 0
            && rows % 128 == 0
            && tokens * width as usize <= self.values.len()
    }

    #[inline]
    fn uses_f16_for(&self, kind: i32) -> bool {
        matches!(kind, 12 | 14)
    }

    fn quantize_f16(
        &mut self,
        stream: &Arc<CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        x: &CudaSlice<f32>,
        tokens: i32,
        width: i32,
    ) -> Result<()> {
        if !self.f16_gemm {
            let count = tokens * width;
            let mut args = stream.launch_builder(&functions["quantize32_q8_xds"]);
            args.arg(x);
            args.arg(&mut self.values);
            args.arg(&mut self.xds);
            args.arg(&count);
            let cfg = LaunchConfig {
                grid_dim: ((count as u32).div_ceil(1024), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(cfg) }.map_err(failure)?;
            return Ok(());
        }
        let mut args = stream.launch_builder(&functions["quantize_row_f16"]);
        args.arg(x);
        args.arg(&mut self.x_f16);
        args.arg(&mut self.x_scales);
        args.arg(&width);
        let cfg = LaunchConfig {
            grid_dim: (tokens as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    fn geglu_quantize_f16(
        &mut self,
        stream: &Arc<CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        tokens: i32,
        width: i32,
    ) -> Result<()> {
        if !self.f16_gemm {
            let count = tokens * width;
            let mut args = stream.launch_builder(&functions["geglu_quantize32_q8_xds"]);
            args.arg(gate);
            args.arg(up);
            args.arg(&mut self.values);
            args.arg(&mut self.xds);
            args.arg(&count);
            let cfg = LaunchConfig {
                grid_dim: ((count as u32).div_ceil(1024), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { args.launch(cfg) }.map_err(failure)?;
            return Ok(());
        }
        let mut args = stream.launch_builder(&functions["geglu_row_f16"]);
        args.arg(gate);
        args.arg(up);
        args.arg(&mut self.x_f16);
        args.arg(&mut self.x_scales);
        args.arg(&width);
        let cfg = LaunchConfig {
            grid_dim: (tokens as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    fn quantize_i8(
        &mut self,
        stream: &Arc<CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        x: &CudaSlice<f32>,
        count: i32,
    ) -> Result<()> {
        let mut args = stream.launch_builder(&functions["quantize32_q8"]);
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
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn project_f16(
        &mut self,
        stream: &Arc<CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        weights: &CudaSlice<u8>,
        kind: i32,
        width: i32,
        rows: i32,
        y: &mut CudaSlice<f32>,
        tokens: i32,
    ) -> Result<()> {
        let row_tiles = (rows as u32).div_ceil(128);
        if !self.f16_gemm {
            let use_128 = tokens >= 128 && row_tiles * (tokens as u32).div_ceil(128) >= 144;
            let (kernel, bn) = match (kind, use_128) {
                (12, true) => ("mmq_q4_fast128_v2", 128u32),
                (12, false) => ("mmq_q4_fast64_v2", 64u32),
                (_, true) => ("mmq_q6_fast128_v2", 128u32),
                (_, false) => ("mmq_q6_fast64_v2", 64u32),
            };
            let col_tiles = (tokens as u32).div_ceil(bn);
            let base_ctas = row_tiles * col_tiles;
            let sb = (width as u32) / 256;
            let k_splits = if std::env::var_os("PALITO_MMQ_SPLITK").is_none() || base_ctas >= 170 {
                1u32
            } else if base_ctas <= 64 && sb.is_multiple_of(4) {
                4u32
            } else if base_ctas <= 112 && sb.is_multiple_of(3) {
                3u32
            } else if sb.is_multiple_of(2) {
                2u32
            } else {
                1u32
            };
            if k_splits > 1 {
                let len = tokens as usize * rows as usize;
                let mut dst = y.slice_mut(0..len);
                stream.memset_zeros(&mut dst).map_err(failure)?;
            }
            let cfg = LaunchConfig {
                grid_dim: (row_tiles, col_tiles, k_splits),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = stream.launch_builder(&functions[kernel]);
            args.arg(weights);
            args.arg(&self.values);
            args.arg(&self.xds);
            args.arg(y);
            args.arg(&width);
            args.arg(&rows);
            args.arg(&tokens);
            unsafe { args.launch(cfg) }.map_err(failure)?;
            return Ok(());
        }
        let use_bk64 = std::env::var_os("PALITO_GEMM_BK32").is_none();
        let use_128 = tokens >= 128 && row_tiles * (tokens as u32).div_ceil(128) >= 170;
        let (kernel, bn, smem) = match (kind, use_128, use_bk64) {
            (12, true, true) => ("gemm_q4k_f16_bk64_bn128", 128u32, 65536u32),
            (12, true, false) => ("gemm_q4k_f16_bn128", 128u32, 0u32),
            (12, false, true) => ("gemm_q4k_f16_bk64_bn64", 64u32, 0u32),
            (12, false, false) => ("gemm_q4k_f16_bn64", 64u32, 0u32),
            (_, true, true) => ("gemm_q6k_f16_bk64_bn128", 128u32, 65536u32),
            (_, true, false) => ("gemm_q6k_f16_bn128", 128u32, 0u32),
            (_, false, true) => ("gemm_q6k_f16_bk64_bn64", 64u32, 0u32),
            (_, false, false) => ("gemm_q6k_f16_bn64", 64u32, 0u32),
        };
        let cfg = LaunchConfig {
            grid_dim: (row_tiles, (tokens as u32).div_ceil(bn), 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        let mut args = stream.launch_builder(&functions[kernel]);
        args.arg(weights);
        args.arg(&self.x_f16);
        args.arg(&self.x_scales);
        args.arg(y);
        args.arg(&width);
        args.arg(&rows);
        args.arg(&tokens);
        unsafe { args.launch(cfg) }.map_err(failure)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn project_i8(
        &mut self,
        stream: &Arc<CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        weights: &CudaSlice<u8>,
        kind: i32,
        width: i32,
        rows: i32,
        y: &mut CudaSlice<f32>,
        tokens: i32,
    ) -> Result<()> {
        let row_tiles = (rows as u32).div_ceil(128);
        let tiles = |bn: u32| (tokens as u32).div_ceil(bn);
        let (kernel, columns, shared_mem_bytes) = if row_tiles * tiles(64) >= 100 {
            (
                "mmq_c1_pipe128",
                tiles(128),
                self.shared.get("mmq_c1_pipe128").copied().unwrap_or(0),
            )
        } else {
            ("mmq_c1_pipe32", tiles(32), 0)
        };
        let cfg = LaunchConfig {
            grid_dim: (row_tiles, columns, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes,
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

    #[allow(clippy::too_many_arguments)]
    fn project(
        &mut self,
        stream: &Arc<CudaStream>,
        functions: &HashMap<&'static str, CudaFunction>,
        weights: &CudaSlice<u8>,
        kind: i32,
        width: i32,
        rows: i32,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        tokens: i32,
    ) -> Result<()> {
        if self.uses_f16_for(kind) {
            self.quantize_f16(stream, functions, x, tokens, width)?;
            self.project_f16(stream, functions, weights, kind, width, rows, y, tokens)
        } else {
            self.quantize_i8(stream, functions, x, tokens * width)?;
            self.project_i8(stream, functions, weights, kind, width, rows, y, tokens)
        }
    }
}

struct Work {
    tokens: CudaSlice<i32>,
    decode_control: CudaSlice<i32>,
    zero_ids: CudaSlice<i32>,
    ple_tok_rows: CudaSlice<u8>,
    ple_tok_one: CudaSlice<u8>,
    dummy_u8: CudaSlice<u8>,
    x: CudaSlice<f32>,
    normed: CudaSlice<f32>,
    ple_all: CudaSlice<f32>,
    ple_last: CudaSlice<f32>,
    ple_gated: CudaSlice<f32>,
    /// Attention queries, then the FFN `up` projection (sized for both phases).
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    embed_k: CudaSlice<f32>,
    embed_v: CudaSlice<f32>,
    /// Attention output, then the FFN `gate` projection / GEGLU activations.
    attended: CudaSlice<f32>,
    proj: CudaSlice<f32>,
    mlp_normed: CudaSlice<f32>,
    moe_in: CudaSlice<f32>,
    router_in: CudaSlice<f32>,
    router_logits: CudaSlice<f32>,
    selected_ids: CudaSlice<i32>,
    selected_weights: CudaSlice<f32>,
    moe_gate_up: CudaSlice<f32>,
    moe_acts: CudaSlice<f32>,
    moe_downs: CudaSlice<f32>,
    moe_out: CudaSlice<f32>,
    attn_partials: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    pooled: CudaSlice<f32>,
    /// Packed varlen embedding batch metadata: seg_start[cap], seg_len[cap], offsets[cap + 1].
    seg: CudaSlice<i32>,
    argmax_scores: CudaSlice<f32>,
    argmax_ids: CudaSlice<i32>,
    argmax_out: CudaSlice<i32>,
    dummy_f32: CudaSlice<f32>,
}

pub(in crate::cuda) struct Gemma4Cuda {
    stream: Arc<CudaStream>,
    functions: HashMap<&'static str, CudaFunction>,
    info: ModelInfo,
    memory: MemoryUsage,
    tokenizer: Result<Tokenizer>,
    eog: Vec<i32>,
    params: Gemma4Params,
    matmul: CudaMatmul,
    kv_format: KvFormat,
    /// Dynamic shared bytes of `gqa_attend_prefill_mma_d256_g8` / `_d512_g8` when loaded.
    attend_mma_shared: Option<[u32; 2]>,
    /// int8-fast causal prefill projections on zero-spill multi-block INT8 tensor cores.
    fast_mmq: Option<G4FastMmq>,
    /// S16 residual-pair prefill projections for embedding models (`mmq.cu`).
    mmq: Option<super::shared::MmqWork>,
    /// Fewest projection tokens routed to `mmq` (embeddings: F32 multi16 below).
    mmq_min_tokens: i32,
    kv_caps: Vec<usize>,
    embedding: DeviceTensor,
    output_norm: DeviceTensor,
    output: Option<DeviceTensor>,
    rope_freqs: Option<CudaSlice<f32>>,
    ple: Option<DeviceModelPle>,
    layers: Vec<DeviceLayer>,
    slots: Vec<SlotKvCache>,
    active_slot: usize,
    work: Work,
    pinned_control: PinnedHostSlice<i32>,
    pinned_ple_one: PinnedHostSlice<u8>,
    ple_host_stage: Vec<u8>,
    pinned_tok: PinnedHostSlice<i32>,
    capacity: usize,
    /// `forward_chunk` runs a packed varlen embedding batch described by `work.seg`.
    seg_active: bool,
}

impl Drop for Gemma4Cuda {
    fn drop(&mut self) {
        self.stream.context().record_err(self.stream.synchronize());
        for slot in &mut self.slots {
            slot.decode_graph = None;
        }
    }
}

macro_rules! g4_launch {
    ($self:ident, $name:expr, $grid:expr; $threads:expr, $($arg:expr),+ $(,)?) => {{
        let cfg = LaunchConfig {
            grid_dim: $grid,
            block_dim: ($threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = $self.stream.launch_builder(&$self.functions[$name]);
        $(args.arg($arg);)+
        unsafe { args.launch(cfg) }.map_err(failure)?;
    }};
    ($self:ident, $name:expr, $grid:expr, $($arg:expr),+ $(,)?) => {{
        g4_launch!($self, $name, $grid; 256, $($arg),+)
    }};
}

macro_rules! g4_project {
    ($self:ident, $t:expr, $x:expr, $y:expr, $n:expr) => {{
        let t_ref: &DeviceTensor = $t;
        let rows_v: i32 = t_ref.rows;
        g4_project!($self, t_ref, $x, $y, $n; rows = rows_v)
    }};
    ($self:ident, $t:expr, $x:expr, $y:expr, $n:expr; rows = $rows:expr) => {{
        let t: &DeviceTensor = $t;
        let rows_i32: i32 = $rows;
        let n_i32: i32 = $n;
        if n_i32 == 1 {
            if $self.matmul.f32_tiled() && g4_fast_row_supported(t.kind, t.width) {
                let grid = g4_matvec_grid(t.kind, rows_i32, 1, t.width);
                g4_launch!(
                    $self,
                    "g4_matvec_rows",
                    grid,
                    &t.bytes,
                    &t.kind,
                    $x,
                    $y,
                    &t.width,
                    &rows_i32,
                    &$self.work.zero_ids,
                    &0i32,
                    &0i32
                );
            } else {
                let kernel = if $self.matmul.f32_tiled() {
                    "matvec_packed_rows"
                } else {
                    "matvec"
                };
                let grid = matvec_grid($self.matmul, t.kind, rows_i32, 1, t.width);
                g4_launch!(
                    $self,
                    kernel,
                    grid,
                    &t.bytes,
                    &t.kind,
                    $x,
                    $y,
                    &t.width,
                    &rows_i32,
                    &$self.work.zero_ids,
                    &0i32,
                    &0i32
                );
            }
        } else if $self
            .fast_mmq
            .as_ref()
            .is_some_and(|m| m.fits(t.kind, t.width, rows_i32, n_i32 as usize))
            && n_i32 >= $self.mmq_min_tokens
        {
            let fm = $self.fast_mmq.as_mut().expect("checked above");
            fm.project(
                &$self.stream,
                &$self.functions,
                &t.bytes,
                t.kind,
                t.width,
                rows_i32,
                $x,
                $y,
                n_i32,
            )?;
        } else if $self
            .mmq
            .as_ref()
            .is_some_and(|m| m.fits(t.kind, t.width, rows_i32, n_i32 as usize))
            && n_i32 >= $self.mmq_min_tokens
        {
            // S16 pair activations x packed weights on INT8 tensor cores (mmq.cu).
            let mmq = $self.mmq.as_mut().expect("checked above");
            mmq.project(
                &$self.stream,
                &$self.functions,
                &t.bytes,
                t.kind,
                t.width,
                rows_i32,
                $x,
                $y,
                n_i32,
            )?;
        } else if t.kind == 30
            && n_i32 >= 16
            && t.width % 32 == 0
            && $self.functions.contains_key("gemm_f16")
            && std::env::var_os("PALITO_G4_NO_BF16_GEMM").is_none()
        {
            g4_launch!(
                $self,
                "gemm_f16",
                (
                    (rows_i32 as u32).div_ceil(128),
                    (n_i32 as u32).div_ceil(128),
                    1
                ),
                &t.bytes,
                &t.kind,
                $x,
                $y,
                &t.width,
                &rows_i32,
                &n_i32
            );
            if $self.functions.contains_key("gemm_bf16_lo") {
                g4_launch!(
                    $self,
                    "gemm_bf16_lo",
                    (
                        (rows_i32 as u32).div_ceil(128),
                        (n_i32 as u32).div_ceil(128),
                        1
                    ),
                    &t.bytes,
                    &t.kind,
                    $x,
                    $y,
                    &t.width,
                    &rows_i32,
                    &n_i32
                );
            }
        } else if $self.matmul.f32_tiled()
            && ((t.kind == 14 && t.width % 256 == 0)
                || (t.kind == 12 && t.width % 256 == 0)
                || (t.kind == 30 && t.width % 256 == 0)
                || (t.kind == 8 && t.width % 32 == 0))
        {
            let multi_kernel = match t.kind {
                14 => "matvec_q6k_multi16",
                12 => "g4_matvec_q4k_multi16",
                30 => "g4_matvec_bf16_multi16",
                _ => "g4_matvec_q8_0_multi16",
            };
            let total_n = n_i32 as usize;
            let w_u = t.width as usize;
            let r_u = rows_i32 as usize;
            let grid_x = (rows_i32 as u32).div_ceil(8);
            let mut base = 0usize;
            if t.kind == 8 {
                // Every 16-token tile in one launch (bitwise identical to the loop below).
                g4_launch!(
                    $self,
                    "g4_matvec_q8_0_multi16_grid",
                    (grid_x, (n_i32 as u32).div_ceil(16), 1),
                    &t.bytes,
                    $x,
                    $y,
                    &t.width,
                    &rows_i32,
                    &n_i32
                );
                base = total_n;
            }
            while base < total_n {
                let take = (total_n - base).min(16);
                let take_i32 = take as i32;
                let x_sub = ($x).slice(base * w_u..(base + take) * w_u);
                let mut y_sub = ($y).slice_mut(base * r_u..(base + take) * r_u);
                g4_launch!(
                    $self,
                    multi_kernel,
                    (grid_x, 1, 1),
                    &t.bytes,
                    &x_sub,
                    &mut y_sub,
                    &t.width,
                    &rows_i32,
                    &take_i32
                );
                base += take;
            }
        } else if n_i32 >= 8 {
            g4_launch!(
                $self,
                "prefill_matmul_8",
                (rows_i32 as u32, (n_i32 as u32).div_ceil(8), 1),
                &t.bytes,
                &t.kind,
                $x,
                $y,
                &t.width,
                &rows_i32,
                &n_i32
            );
        } else {
            g4_launch!(
                $self,
                "prefill_matmul",
                (rows_i32 as u32, (n_i32 as u32).div_ceil(4), 1),
                &t.bytes,
                &t.kind,
                $x,
                $y,
                &t.width,
                &rows_i32,
                &n_i32
            );
        }
    }};
}

/// Packed embedding projections of fewer tokens stay on the F32 multi16 kernels
/// (bitwise-identical single-input vectors; S16 MMQ tiles are latency-bound there).
const EMBED_MMQ_MIN_TOKENS: i32 = 128;

#[inline]
fn g4_fast_row_supported(kind: i32, width: i32) -> bool {
    match kind {
        12 | 13 | 14 | 1 | 30 => width % 256 == 0,
        8 => width % 32 == 0,
        42 => width % 64 == 0,
        0 => width % 128 == 0,
        _ => false,
    }
}

#[inline]
fn g4_warps_per_row(kind: i32, rows: i32, selections: u32, width: i32) -> u32 {
    let step = match kind {
        12 | 13 => 1024u32,
        14 | 1 | 30 => 512u32,
        _ => 128u32,
    };
    let steps = ((width as u32) / step).max(1);
    let rows_u = rows as u32;
    let mut warps = 1u32;
    while warps < 8 && warps < steps && rows_u * selections * warps < 2048 {
        warps *= 2;
    }
    warps
}

#[inline]
fn g4_matvec_grid(kind: i32, rows: i32, selections: u32, width: i32) -> (u32, u32, u32) {
    let warps = g4_warps_per_row(kind, rows, selections, width);
    (((rows as u32) * warps).div_ceil(8), selections, 1)
}

#[inline]
fn g4_geglu_grid(
    gate_kind: i32,
    up_kind: i32,
    rows: i32,
    selections: u32,
    width: i32,
) -> (u32, u32, u32) {
    let step = if gate_kind == 12 && up_kind == 12 {
        512u32
    } else if matches!(gate_kind, 12 | 13) {
        1024u32
    } else if matches!(gate_kind, 14 | 1 | 30) {
        512u32
    } else {
        128u32
    };
    let steps = ((width as u32) / step).max(1);
    let rows_u = rows as u32;
    let mut warps = 1u32;
    while warps < 8 && warps < steps && rows_u * selections * warps < 2048 {
        warps *= 2;
    }
    ((rows_u * warps).div_ceil(8), selections, 1)
}

pub(in crate::cuda) fn open(
    path: &Path,
    config: &Config,
    options: CudaOptions,
) -> Result<Box<dyn Backend>> {
    Ok(Box::new(Gemma4Cuda::open_impl(path, config, options)?))
}

pub(in crate::cuda) fn open_slots(
    path: &Path,
    config: &Config,
    options: CudaOptions,
) -> Result<Box<dyn SlotBackend>> {
    Ok(Box::new(Gemma4Cuda::open_impl(path, config, options)?))
}

/// First layer of the trailing run of layers that write no KV (`n_layers` when the
/// last layer writes KV, or for bidirectional embedding models, which need every row).
fn kv_free_tail_of(params: &Gemma4Params) -> usize {
    let n = params.layers;
    if params.is_embedding
        || !params.causal
        || std::env::var_os("PALITO_G4_FULL_TAIL").is_some()
    {
        return n;
    }
    (0..n)
        .rev()
        .take_while(|&il| !params.has_kv(il))
        .last()
        .unwrap_or(n)
}

/// Computes collision-free per-donor KV ring capacity `0..first_shared_kv_layer`.
/// For any consumer `u` with `kv_source[u] == donor`:
/// - SWA layer (`is_swa[u] && sliding_window > 0`): `min(context, sliding_window + capacity)`
///   guarantees `(start_pos + count - 1) - (start_pos - (W - 1)) = W + count - 2 < W + capacity`,
///   so zero live keys needed by earlier queries in the same prefill chunk are overwritten.
/// - Global layer (`!is_swa[u]`): `context`.
/// Taking `max` across all consumers `u` of `donor` makes `shared_kv_layers` safe in all configs.
fn donor_kv_caps(params: &Gemma4Params, context: usize, capacity: usize) -> Vec<usize> {
    if params.is_embedding {
        return Vec::new();
    }
    (0..params.first_shared_kv_layer)
        .map(|donor| {
            (0..params.layers)
                .filter(|&u| params.kv_source[u] == donor)
                .map(|u| {
                    if params.is_swa[u] && params.sliding_window > 0 {
                        context.min(params.sliding_window + capacity)
                    } else {
                        context
                    }
                })
                .max()
                .unwrap_or(context)
                .max(1)
        })
        .collect()
}

fn slot_kv_bytes_for(
    params: &Gemma4Params,
    context: usize,
    capacity: usize,
    fmt: KvFormat,
) -> u64 {
    donor_kv_caps(params, context, capacity)
        .into_iter()
        .enumerate()
        .map(|(donor, cap)| {
            let elems = (cap * params.kv_width(donor)) as u64;
            2 * fmt.bytes_for_elements(elems).expect("aligned KV elements")
        })
        .sum()
}

fn slot_kv_live_bytes(
    params: &Gemma4Params,
    kv_caps: &[usize],
    live_pos: usize,
    fmt: KvFormat,
) -> u64 {
    kv_caps
        .iter()
        .enumerate()
        .map(|(donor, &cap)| {
            let elems = (live_pos.min(cap) * params.kv_width(donor)) as u64;
            2 * fmt.bytes_for_elements(elems).unwrap_or(0)
        })
        .sum()
}

impl Gemma4Cuda {
    fn open_impl(path: &Path, config: &Config, options: CudaOptions) -> Result<Self> {
        config.validate()?;
        if options.sparse_kv_tokens.is_some() {
            return Err(invalid("--sparse-kv is not supported for gemma4 models"));
        }
        if options.slots == 0 || options.slots > crate::slots::MAX_SLOTS {
            return Err(invalid(format!(
                "slots must be between 1 and {}",
                crate::slots::MAX_SLOTS
            )));
        }
        if !cfg!(target_os = "linux") || config.context_tokens > 65535 {
            return Err(invalid(
                "Gemma 4 CUDA requires Linux and context <= 65535",
            ));
        }

        let gguf = Gguf::open_deferred(path)?;
        let mut model = Gemma4::load(gguf, config, false)?;

        let tensor_bytes = |t: &Tensor| -> u64 {
            match &t.storage {
                Storage::F32(v) => (v.len() * 4) as u64,
                Storage::Packed { bytes, .. } => bytes.len() as u64,
                Storage::DeferredPacked { length, .. } => *length as u64,
            }
        };
        let mut weight_bytes_gpu = tensor_bytes(&model.embedding)
            + tensor_bytes(&model.output_norm)
            + model.output.as_ref().map_or(0, tensor_bytes);
        if let Some(ple) = &model.ple {
            // `ple.tok_embd` stays off-GPU and is gathered lazily per active token row!
            weight_bytes_gpu += tensor_bytes(&ple.model_proj) + tensor_bytes(&ple.proj_norm);
        }
        for l in &model.layers {
            weight_bytes_gpu += tensor_bytes(&l.attn_norm)
                + tensor_bytes(&l.wq)
                + tensor_bytes(&l.q_norm)
                + tensor_bytes(&l.wo)
                + tensor_bytes(&l.post_attn_norm)
                + tensor_bytes(&l.ffn_norm)
                + tensor_bytes(&l.ffn_gate)
                + tensor_bytes(&l.ffn_up)
                + tensor_bytes(&l.ffn_down)
                + tensor_bytes(&l.post_ffw_norm);
            if let Some(kv) = &l.kv {
                weight_bytes_gpu += tensor_bytes(&kv.wk)
                    + kv.wv.as_ref().map_or(0, tensor_bytes)
                    + tensor_bytes(&kv.k_norm);
            }
            if let Some(m) = &l.moe {
                weight_bytes_gpu += tensor_bytes(&m.router_proj)
                    + tensor_bytes(&m.router_scale)
                    + tensor_bytes(&m.pre_ffw_norm_2)
                    + tensor_bytes(&m.post_ffw_norm_1)
                    + tensor_bytes(&m.post_ffw_norm_2)
                    + tensor_bytes(&m.down_exps);
                match &m.experts {
                    Gemma4MoeExperts::FusedGateUp(gu) => weight_bytes_gpu += tensor_bytes(gu),
                    Gemma4MoeExperts::Split { gate, up } => {
                        weight_bytes_gpu += tensor_bytes(gate) + tensor_bytes(up);
                    }
                }
            }
            if let Some(p) = &l.ple {
                weight_bytes_gpu +=
                    tensor_bytes(&p.inp_gate) + tensor_bytes(&p.proj) + tensor_bytes(&p.post_norm);
            }
        }

        crate::cuda::nvrtc::ensure_libraries().map_err(failure)?;
        let cuda = CudaContext::new(options.device).map_err(failure)?;
        let major = cuda
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(failure)?;
        let minor = cuda
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(failure)?;

        let free_budget = match cuda_result::mem_get_info() {
            Ok((free, _total)) => (free as u64).saturating_sub(256 << 20),
            Err(_) => u64::MAX,
        };
        let budget = options.memory_limit_bytes.min(free_budget);

        let p = &model.params;
        let max_qw = (0..p.layers).map(|il| p.q_width(il)).max().unwrap_or(p.width);
        let max_kvw = (0..p.layers).map(|il| p.kv_width(il)).max().unwrap_or(p.width);
        let max_ffn = p.ffn_hidden.iter().copied().max().unwrap_or(p.width);
        let max_ffn_exp = p.ffn_exp_hidden.iter().copied().max().unwrap_or(0);
        let tail_layers = kv_free_tail_of(p);
        let multi_ffn = p
            .ffn_hidden
            .iter()
            .take(tail_layers)
            .copied()
            .max()
            .unwrap_or(0);
        let ffn_floats = |cap: usize| (cap * multi_ffn).max(max_ffn);
        let phase_floats = |cap: usize| (cap * max_qw).max(ffn_floats(cap));
        let max_head_dim = p.key_length.max(p.key_length_swa);
        let max_heads = p.heads.iter().copied().max().unwrap_or(1);

        let mut context = config.context_tokens as usize;
        let capacity = if p.is_embedding {
            // Bidirectional embedding evaluates the entire sequence in one pass; cap default 262k
            // workspace to 8192 when fitting, or exact explicit context_tokens when smaller.
            if options.fit_context {
                context = context.min(8192);
            }
            context.max(1)
        } else {
            // 2048-token chunks saturate all 170 SMs with 64-token MMQ tiles while keeping
            // workspace + SWA KV ring well under llama.cpp's VRAM footprint.
            let cap = std::env::var("PALITO_G4_PREFILL_CAP")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(2048);
            (config.prefill_chunk.min(cap) as usize).max(1)
        };

        let ple_row = p.layers * p.d_ple;
        let multi_ple_layers = if tail_layers < p.layers && (tail_layers * p.d_ple).is_multiple_of(128) {
            tail_layers
        } else {
            p.layers
        };
        let multi_ple_row = multi_ple_layers * p.d_ple;
        let (ple_tok_row_bytes, multi_ple_tok_bytes): (usize, usize) =
            match model.ple.as_ref().and_then(|pm| pm.tok_embd.as_ref()) {
                Some(t) => match &t.storage {
                    Storage::F32(_) => (ple_row * 4, multi_ple_row * 4),
                    Storage::Packed { kind, .. } | Storage::DeferredPacked { kind, .. } => {
                        let (blk, blk_b, _) = layout(*kind)?;
                        let full_b = (ple_row / blk) * blk_b;
                        let multi_b = if multi_ple_row.is_multiple_of(blk) {
                            (multi_ple_row / blk) * blk_b
                        } else {
                            full_b
                        };
                        (full_b, multi_b)
                    }
                },
                None => (0, 0),
            };
        let ple_all_floats = |cap: usize| (cap * multi_ple_row).max(ple_row);
        let ple_tok_buf_bytes = |cap: usize| (cap * multi_ple_tok_bytes).max(ple_tok_row_bytes);
        let has_moe = p.n_expert > 0;
        let calc_work_bytes = |cap: usize| -> u64 {
            let mut floats = cap * (3 * p.width + 2 * max_kvw) + 2 * phase_floats(cap);
            if p.d_ple > 0 {
                floats += ple_all_floats(cap) + ple_row + cap * p.d_ple;
            }
            if p.is_embedding {
                floats += 2 * cap * max_kvw + cap * p.out_dim + p.out_dim;
            } else {
                floats += max_heads * ATTN_MAX_SPLITS * (max_head_dim + 4) + p.vocab;
            }
            if has_moe {
                floats += cap * (3 * p.width + p.n_expert + p.n_expert_used + p.width)
                    + p.n_expert_used * (3 * max_ffn_exp + p.width);
            }
            (floats * 4 + cap * 8 + ple_tok_buf_bytes(cap) + ple_tok_row_bytes + 4096) as u64
        };

        let can_block_kv = !p.is_embedding
            && p.first_shared_kv_layer > 0
            && (0..p.first_shared_kv_layer)
                .all(|il| p.head_dim(il) > 0 && p.head_dim(il).is_multiple_of(32));
        let block_kv_dim = if can_block_kv { 32 } else { 16 };
        let mut kv_format = if p.is_embedding {
            KvFormat::F32
        } else {
            options.kv_cache.resolve(options.matmul, block_kv_dim)
        };

        let mut work_bytes_gpu = calc_work_bytes(capacity);
        let mut slot_kv_bytes = slot_kv_bytes_for(p, context, capacity, kv_format);

        if !p.is_embedding
            && options.kv_cache == KvCacheType::Auto
            && kv_format == KvFormat::F16
            && can_block_kv
            && weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes > budget
        {
            let q8_kv = slot_kv_bytes_for(p, context, capacity, KvFormat::Q8);
            if weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * q8_kv <= budget {
                kv_format = KvFormat::Q8;
                slot_kv_bytes = q8_kv;
            } else {
                kv_format = KvFormat::Q4;
                slot_kv_bytes = slot_kv_bytes_for(p, context, capacity, KvFormat::Q4);
            }
        }

        if weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes > budget {
            if options.fit_context && !p.is_embedding {
                while context > 256
                    && weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes
                        > budget
                {
                    context = (context / 2).max(256);
                    slot_kv_bytes = slot_kv_bytes_for(p, context, capacity, kv_format);
                }
            }
            if weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes > budget {
                return Err(invalid(format!(
                    "Gemma 4 CUDA requires {} bytes (budget {} bytes)",
                    weight_bytes_gpu + work_bytes_gpu + (options.slots as u64) * slot_kv_bytes,
                    budget
                )));
            }
        }
        if p.is_embedding {
            work_bytes_gpu = calc_work_bytes(capacity);
        }
        let kv_caps = donor_kv_caps(p, context, capacity);

        model.info.context_tokens = context as u32;
        model.info.batch_tokens = model.info.batch_tokens.min(context as u32);
        model.info.backend = "rust-cuda".into();

        let kv_define = match kv_format {
            KvFormat::F32 => "",
            KvFormat::F16 => "#define CUDA_KV_F16 1\n",
            KvFormat::Q8 => "#define CUDA_KV_Q8 1\n",
            KvFormat::Q4 => "#define CUDA_KV_Q4 1\n",
        };
        // int8-fast: INT8 tensor-core prefill projections (mmq.cu) on sm_80+.
        let use_mmq = options.matmul == CudaMatmul::Int8Fast
            && (!p.is_embedding || std::env::var_os("PALITO_G4_EMBED_NO_MMQ").is_none())
            && major >= 8
            && std::env::var_os("PALITO_G4_NO_MMQ").is_none();
        let mmq_src = if use_mmq {
            format!(
                "{}\n{}",
                super::shared::mmq_projection_source(),
                include_str!("gemm_f16.cu")
            )
        } else {
            String::new()
        };
        let cu_src = format!(
            "{kv_define}#define CUDA_PACKED_DECODE\n#define CUDA_NATIVE_HALF 1\n{}\n{}\n{}\n{}\n{mmq_src}",
            include_str!("kernels.cu"),
            include_str!("prefill.cu"),
            include_str!("gemma4.cu"),
            concat!(
                include_str!("attention_gqa_mma_core.cu"),
                include_str!("attention_gqa_mma.cu")
            )
        );
        let ptx = cache::compile(
            options.kernel_cache_dir.as_deref(),
            &cu_src,
            CompileOptions {
                fmad: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )?;
        let module = cuda.load_module(ptx).map_err(failure)?;
        let mut functions = HashMap::new();
        for name in [
            "matvec",
            "matvec_packed_rows",
            "matvec_q6k_multi16",
            "prefill_matmul",
            "prefill_matmul_8",
            "g4_add_inplace",
            "g4_embedding_batch",
            "g4_embedding_decode",
            "g4_rms_norm",
            "g4_post_norm_add",
            "g4_post_norm_add_scale",
            "g4_post_norm_add_norm",
            "g4_post_norm_add_scale_norm",
            "g4_ple_prep_norm_combine",
            "g4_ple_geglu",
            "g4_geglu",
            "g4_fused_geglu",
            "g4_matvec_rows",
            "g4_matvec_qkv_rows",
            "g4_matvec_geglu_rows",
            "g4_matvec_ple_geglu",
            "g4_matvec_q4k_multi16",
            "g4_matvec_bf16_multi16",
            "g4_matvec_q8_0_multi16",
            "g4_q_norm_rope",
            "g4_q_norm_rope_decode",
            "g4_kv_norm_rope_cache",
            "g4_qkv_norm_rope_cache_decode",
            "g4_attend_batch",
            "g4_attend_split_decode",
            "g4_attend_split_decode_graph",
            "g4_attend_combine_decode",
            "g4_attend_combine_decode_graph",
            "g4_router_prep",
            "g4_router_topk_softmax",
            "g4_moe_combine_scale",
            "g4_softcap",
            "g4_mean_pool",
            "g4_mean_pool_seg",
            "g4_matvec_q8_0_multi16_grid",
            "g4_q_norm_rope_seg",
            "g4_kv_norm_rope_seg",
            "g4_attend_seg",
            "g4_argmax_stage1",
            "g4_argmax_stage2",
        ] {
            let entry = match (name, kv_format) {
                ("g4_kv_norm_rope_cache", KvFormat::F16) => "g4_kv_norm_rope_cache_f16",
                ("g4_kv_norm_rope_cache", KvFormat::Q8) => "g4_kv_norm_rope_cache_q8",
                ("g4_kv_norm_rope_cache", KvFormat::Q4) => "g4_kv_norm_rope_cache_q4",
                ("g4_qkv_norm_rope_cache_decode", KvFormat::F16) => {
                    "g4_qkv_norm_rope_cache_decode_f16"
                }
                ("g4_qkv_norm_rope_cache_decode", KvFormat::Q8) => {
                    "g4_qkv_norm_rope_cache_decode_q8"
                }
                ("g4_qkv_norm_rope_cache_decode", KvFormat::Q4) => {
                    "g4_qkv_norm_rope_cache_decode_q4"
                }
                ("g4_attend_batch", KvFormat::F16) => "g4_attend_batch_f16",
                ("g4_attend_batch", KvFormat::Q8) => "g4_attend_batch_q8",
                ("g4_attend_batch", KvFormat::Q4) => "g4_attend_batch_q4",
                ("g4_attend_split_decode", KvFormat::F16) => "g4_attend_split_decode_f16",
                ("g4_attend_split_decode", KvFormat::Q8) => "g4_attend_split_decode_q8",
                ("g4_attend_split_decode", KvFormat::Q4) => "g4_attend_split_decode_q4",
                ("g4_attend_split_decode_graph", KvFormat::F16) => {
                    "g4_attend_split_decode_graph_f16"
                }
                ("g4_attend_split_decode_graph", KvFormat::Q8) => {
                    "g4_attend_split_decode_graph_q8"
                }
                ("g4_attend_split_decode_graph", KvFormat::Q4) => {
                    "g4_attend_split_decode_graph_q4"
                }
                _ => name,
            };
            functions.insert(name, module.load_function(entry).map_err(failure)?);
        }
        if kv_format == KvFormat::F16 && major >= 8 {
            for name in [
                "g4_attend_split_gqa8_decode_f16",
                "g4_attend_split_gqa8_decode_graph_f16",
            ] {
                functions.insert(name, module.load_function(name).map_err(failure)?);
            }
        }
        // F16 KV: tensor-core prefill attention (PALITO_G4_SCALAR_ATTN=1 keeps the
        // per-query kernel, for A/B checks).
        let attend_mma = if kv_format == KvFormat::F16
            && major >= 8
            && std::env::var_os("PALITO_G4_SCALAR_ATTN").is_none()
        {
            Some(super::shared::load_gqa_prefill_attention(
                &cuda,
                &module,
                &mut functions,
                &[
                    ("gqa_attend_prefill_mma_d256_g8", 0),
                    ("gqa_attend_prefill_mma_d512_g8", 1),
                ],
            )?)
        } else {
            None
        };

        let stream = if !model.params.is_embedding {
            // Dedicated non-blocking stream with event tracking disabled enables CUDA Graph capture.
            unsafe {
                cuda.disable_event_tracking();
            }
            cuda.new_stream().map_err(failure)?
        } else {
            cuda.default_stream()
        };
        let mut staging = Vec::new();
        let mut upload = |t: Tensor| DeviceTensor::upload_with_staging(t, &stream, &mut staging);

        let vocab_sz = model.params.vocab;
        let embedding = upload(model.embedding)?;
        let output_norm = upload(model.output_norm)?;
        let output = model.output.map(&mut upload).transpose()?;
        let rope_freqs = model
            .rope_freqs
            .map(|vals| stream.clone_htod(&vals).map_err(failure))
            .transpose()?;
        let ple = match model.ple {
            Some(ple_m) => Some(DeviceModelPle {
                tok_embd: ple_m
                    .tok_embd
                    .map(|t| HostPleTokEmbd::from_tensor(t, ple_row, vocab_sz))
                    .transpose()?,
                model_proj: upload(ple_m.model_proj)?,
                proj_norm: upload(ple_m.proj_norm)?,
            }),
            None => None,
        };

        let mut layers = Vec::with_capacity(model.layers.len());
        for l in model.layers {
            let kv = match l.kv {
                Some(kv_w) => Some(DeviceKvWeights {
                    wk: upload(kv_w.wk)?,
                    wv: kv_w.wv.map(&mut upload).transpose()?,
                    k_norm: upload(kv_w.k_norm)?,
                }),
                None => None,
            };
            let moe = match l.moe {
                Some(m) => {
                    let experts = match m.experts {
                        Gemma4MoeExperts::FusedGateUp(gu) => {
                            DeviceMoeExperts::FusedGateUp(upload(gu)?)
                        }
                        Gemma4MoeExperts::Split { gate, up } => DeviceMoeExperts::Split {
                            gate: upload(gate)?,
                            up: upload(up)?,
                        },
                    };
                    let down_exps_scale = m
                        .down_exps_scale
                        .map(|s| stream.clone_htod(&s).map_err(failure))
                        .transpose()?;
                    Some(DeviceMoe {
                        router_proj: upload(m.router_proj)?,
                        router_scale: upload(m.router_scale)?,
                        pre_ffw_norm_2: upload(m.pre_ffw_norm_2)?,
                        post_ffw_norm_1: upload(m.post_ffw_norm_1)?,
                        post_ffw_norm_2: upload(m.post_ffw_norm_2)?,
                        experts,
                        down_exps: upload(m.down_exps)?,
                        down_exps_scale,
                    })
                }
                None => None,
            };
            let layer_ple = match l.ple {
                Some(pl) => Some(DeviceLayerPle {
                    inp_gate: upload(pl.inp_gate)?,
                    proj: upload(pl.proj)?,
                    post_norm: upload(pl.post_norm)?,
                }),
                None => None,
            };
            layers.push(DeviceLayer {
                attn_norm: upload(l.attn_norm)?,
                wq: upload(l.wq)?,
                kv,
                q_norm: upload(l.q_norm)?,
                wo: upload(l.wo)?,
                post_attn_norm: upload(l.post_attn_norm)?,
                ffn_norm: upload(l.ffn_norm)?,
                ffn_gate: upload(l.ffn_gate)?,
                ffn_up: upload(l.ffn_up)?,
                ffn_down: upload(l.ffn_down)?,
                post_ffw_norm: upload(l.post_ffw_norm)?,
                moe,
                ple: layer_ple,
                layer_output_scale: l.layer_output_scale,
            });
        }
        drop(staging);

        let alloc_f32 = |n: usize| stream.alloc_zeros::<f32>(n.max(1)).map_err(failure);
        let alloc_i32 = |n: usize| stream.alloc_zeros::<i32>(n.max(1)).map_err(failure);
        let alloc_u8 = |n: usize| stream.alloc_zeros::<u8>(n.max(4)).map_err(failure);

        let mut slots = Vec::with_capacity(options.slots as usize);
        for _ in 0..options.slots {
            let mut keys = Vec::new();
            let mut values = Vec::new();
            if !model.params.is_embedding {
                for (il, &cap) in kv_caps.iter().enumerate() {
                    let elems = cap * model.params.kv_width(il);
                    keys.push(KvBuffer::zeros(&stream, elems, kv_format)?);
                    values.push(KvBuffer::zeros(&stream, elems, kv_format)?);
                }
            }
            let logit_len = if model.params.is_embedding {
                1
            } else {
                model.params.vocab
            };
            slots.push(SlotKvCache {
                keys,
                values,
                decode_graph: None,
                logits: vec![0.0; logit_len],
                sampled_token: None,
                state: State::default(),
            });
        }

        let p = &model.params;
        let mmq_min_tokens = if p.is_embedding {
            std::env::var("PALITO_G4_EMBED_MMQ_MIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(EMBED_MMQ_MIN_TOKENS)
        } else {
            2
        };
        let logits_elems = if p.is_embedding {
            capacity * p.out_dim
        } else {
            p.vocab
        };
        let work = Work {
            tokens: alloc_i32(capacity)?,
            decode_control: alloc_i32(2)?,
            zero_ids: alloc_i32(1)?,
            ple_tok_rows: alloc_u8(ple_tok_buf_bytes(capacity))?,
            ple_tok_one: alloc_u8(ple_tok_row_bytes)?,
            dummy_u8: alloc_u8(4)?,
            x: alloc_f32(capacity * p.width)?,
            normed: alloc_f32(capacity * p.width)?,
            ple_all: alloc_f32(if p.d_ple > 0 {
                ple_all_floats(capacity)
            } else {
                1
            })?,
            ple_last: alloc_f32(if p.d_ple > 0 { ple_row } else { 1 })?,
            ple_gated: alloc_f32(if p.d_ple > 0 { capacity * p.d_ple } else { 1 })?,
            q: alloc_f32(phase_floats(capacity))?,
            k: alloc_f32(capacity * max_kvw)?,
            v: alloc_f32(capacity * max_kvw)?,
            embed_k: alloc_f32(if p.is_embedding {
                capacity * max_kvw
            } else {
                1
            })?,
            embed_v: alloc_f32(if p.is_embedding {
                capacity * max_kvw
            } else {
                1
            })?,
            attended: alloc_f32(phase_floats(capacity))?,
            proj: alloc_f32(capacity * p.width)?,
            mlp_normed: alloc_f32(if has_moe { capacity * p.width } else { 1 })?,
            moe_in: alloc_f32(if has_moe { capacity * p.width } else { 1 })?,
            router_in: alloc_f32(if has_moe { capacity * p.width } else { 1 })?,
            router_logits: alloc_f32(if has_moe { capacity * p.n_expert } else { 1 })?,
            selected_ids: alloc_i32(if has_moe {
                capacity * p.n_expert_used
            } else {
                1
            })?,
            selected_weights: alloc_f32(if has_moe {
                capacity * p.n_expert_used
            } else {
                1
            })?,
            moe_gate_up: alloc_f32(if has_moe {
                p.n_expert_used * 2 * max_ffn_exp
            } else {
                1
            })?,
            moe_acts: alloc_f32(if has_moe {
                p.n_expert_used * max_ffn_exp
            } else {
                1
            })?,
            moe_downs: alloc_f32(if has_moe {
                p.n_expert_used * p.width
            } else {
                1
            })?,
            moe_out: alloc_f32(if has_moe { capacity * p.width } else { 1 })?,
            attn_partials: alloc_f32(if p.is_embedding {
                1
            } else {
                max_heads * ATTN_MAX_SPLITS * (max_head_dim + 4)
            })?,
            logits: alloc_f32(logits_elems)?,
            pooled: alloc_f32(if p.is_embedding { capacity * p.out_dim } else { 1 })?,
            seg: alloc_i32(if p.is_embedding { 3 * capacity + 1 } else { 1 })?,
            argmax_scores: alloc_f32(ARGMAX_BLOCKS)?,
            argmax_ids: alloc_i32(ARGMAX_BLOCKS)?,
            argmax_out: alloc_i32(1)?,
            dummy_f32: alloc_f32(1)?,
        };

        // Largest projection input: width, multi-token FFN hidden (down) or heads * head_dim (wo).
        let (fast_mmq, mmq) = if use_mmq {
            let max_in = p
                .width
                .max(multi_ffn)
                .max(max_heads * max_head_dim);
            functions.insert("gemm_f16", module.load_function("gemm_f16").map_err(failure)?);
            if std::env::var_os("PALITO_G4_BF16_HI_ONLY").is_none() {
                functions.insert(
                    "gemm_bf16_lo",
                    module.load_function("gemm_bf16_lo").map_err(failure)?,
                );
            }
            // Embeddings keep ~15-bit activations (S16 pair): one q8_1 plane measured
            // cosine 0.9995 against the F32-activation vectors.
            if p.is_embedding && std::env::var_os("PALITO_G4_EMBED_MMQ_C1").is_none() {
                (
                    None,
                    Some(super::shared::MmqWork::new_pair(
                        &cuda,
                        &module,
                        &stream,
                        &mut functions,
                        capacity * max_in,
                    )?),
                )
            } else {
                let need_int8_mmq = layers.iter().any(|l| {
                    let chk = |t: &DeviceTensor| matches!(t.kind, 8 | 13);
                    chk(&l.wq)
                        || chk(&l.wo)
                        || chk(&l.ffn_gate)
                        || chk(&l.ffn_up)
                        || chk(&l.ffn_down)
                        || l.kv
                            .as_ref()
                            .is_some_and(|kv| chk(&kv.wk) || kv.wv.as_ref().is_some_and(chk))
                        || l.ple
                            .as_ref()
                            .is_some_and(|pl| chk(&pl.inp_gate) || chk(&pl.proj))
                });
                (
                    Some(G4FastMmq::new(
                        &cuda,
                        &module,
                        &stream,
                        &mut functions,
                        capacity,
                        capacity * max_in,
                        need_int8_mmq,
                    )?),
                    None,
                )
            }
        } else {
            (None, None)
        };

        let pinned_control = unsafe { cuda.alloc_pinned::<i32>(2) }.map_err(failure)?;
        let pinned_ple_one =
            unsafe { cuda.alloc_pinned::<u8>(ple_tok_row_bytes.max(4)) }.map_err(failure)?;
        let ple_host_stage = vec![0u8; ple_tok_buf_bytes(capacity)];
        let pinned_tok = unsafe { cuda.alloc_pinned::<i32>(1) }.map_err(failure)?;
        stream.synchronize().map_err(failure)?;

        let memory = MemoryUsage {
            allocation_domain: "device",
            weights_allocated_bytes: weight_bytes_gpu,
            kv_allocated_bytes: (options.slots as u64) * slot_kv_bytes,
            kv_live_bytes: 0,
            workspace_allocated_bytes: work_bytes_gpu,
            logits_allocated_bytes: (logits_elems * 4) as u64,
            token_state_allocated_bytes: 0,
            prefix_capacity_bytes: 0,
            prefix_allocated_bytes: 0,
            worker_scratch_bound_bytes: 0,
            numerical_reservation_bytes: 0,
        };

        Ok(Self {
            stream,
            functions,
            info: model.info,
            memory,
            tokenizer: model.tokenizer,
            eog: model.eog,
            params: model.params,
            matmul: options.matmul,
            kv_format,
            attend_mma_shared: attend_mma,
            fast_mmq,
            mmq,
            mmq_min_tokens,
            kv_caps,
            embedding,
            output_norm,
            output,
            rope_freqs,
            ple,
            layers,
            slots,
            active_slot: 0,
            work,
            pinned_control,
            pinned_ple_one,
            ple_host_stage,
            pinned_tok,
            capacity,
            seg_active: false,
        })
    }

    /// Records the complete 1-token causal forward pass (`decode_control = [token_id, pos]`
    /// and `work.ple_tok_rows[0..row_bytes]` already staged on device).
    /// When `include_argmax == true`, appends fused softcap + 2-stage device argmax into
    /// `work.argmax_out`, enabling a single static `CudaGraph` per slot across all positions!
    fn record_decode_step(&mut self, slot_idx: usize, include_argmax: bool) -> Result<()> {
        let w = self.params.width;
        let w_i32 = w as i32;
        let eps = self.params.epsilon;
        let fast = self.matmul.f32_tiled();
        let context = self.info.context_tokens as usize;
        let n_layers = self.params.layers;

        // 1. Fused embedding lookup + sqrt(width) scale (`tok = decode_control[0]`)
        let emb_scale = (w as f32).sqrt();
        g4_launch!(
            self,
            "g4_embedding_decode",
            ((w as u32).div_ceil(256), 1, 1),
            &self.embedding.bytes,
            &self.embedding.kind,
            &self.work.decode_control,
            &mut self.work.x,
            &w_i32,
            &emb_scale
        );

        // 2. Model-level PLE projection + fused scale + RMSNorm + lazy row combine
        if let Some(ple_m) = &self.ple {
            let d_ple = self.params.d_ple;
            let d_ple_i32 = d_ple as i32;
            let ple_row = n_layers * d_ple;
            let ple_row_i32 = ple_row as i32;
            g4_project!(
                self,
                &ple_m.model_proj,
                &self.work.x,
                &mut self.work.ple_all,
                1
            );
            let inv_sqrt_w = (w as f32).sqrt().recip();
            let (tok_rows_slice, tok_kind, has_tok) = match &ple_m.tok_embd {
                Some(ht) => (&self.work.ple_tok_rows, ht.kind_i32(), 1i32),
                None => (&self.work.dummy_u8, 0i32, 0i32),
            };
            g4_launch!(
                self,
                "g4_ple_prep_norm_combine",
                (n_layers as u32, 1, 1),
                &mut self.work.ple_all,
                &ple_m.proj_norm.bytes,
                tok_rows_slice,
                &tok_kind,
                &has_tok,
                &ple_row_i32,
                &d_ple_i32,
                &inv_sqrt_w,
                &eps
            );
        }

        // Layer-0 pre-attention RMSNorm (subsequent layers fuse this into the previous layer exit!)
        g4_launch!(
            self,
            "g4_rms_norm",
            (1, 1, 1),
            &self.work.x,
            &self.layers[0].attn_norm.bytes,
            &mut self.work.normed,
            &w_i32,
            &eps
        );

        let swa_win_i32 = self.params.sliding_window as i32;
        for il in 0..n_layers {
            let is_swa = self.params.is_swa[il];
            let is_swa_i32 = i32::from(is_swa);
            let head_dim = self.params.head_dim(il);
            let head_dim_i32 = head_dim as i32;
            let heads = self.params.heads[il];
            let heads_i32 = heads as i32;
            let kv_heads = self.params.kv_heads[il];
            let kv_heads_i32 = kv_heads as i32;
            let rope_base = if is_swa {
                self.params.rope_base_swa
            } else {
                self.params.rope_base
            };
            let (freqs_slice, has_freqs) = match (&self.rope_freqs, is_swa) {
                (Some(f), false) => (f, 1i32),
                _ => (&self.work.dummy_f32, 0i32),
            };

            if self.params.has_kv(il) {
                let kv_w = self.layers[il].kv.as_ref().expect("KV weights");
                let wq = &self.layers[il].wq;
                let wk = &kv_w.wk;
                let wv_opt = kv_w.wv.as_ref();
                if fast
                    && wq.width == wk.width
                    && g4_fast_row_supported(wq.kind, wq.width)
                    && g4_fast_row_supported(wk.kind, wk.width)
                    && wv_opt.is_none_or(|wv| {
                        wv.width == wq.width && g4_fast_row_supported(wv.kind, wv.width)
                    })
                {
                    let (wv_bytes, v_kind, v_rows) = match wv_opt {
                        Some(wv) => (&wv.bytes, wv.kind, wv.rows),
                        None => (&wk.bytes, wk.kind, 0i32),
                    };
                    let total_rows = wq.rows + wk.rows + v_rows;
                    let grid = g4_matvec_grid(wq.kind, total_rows, 1, wq.width);
                    g4_launch!(
                        self,
                        "g4_matvec_qkv_rows",
                        grid,
                        &wq.bytes,
                        &wq.kind,
                        &wq.rows,
                        &mut self.work.q,
                        &wk.bytes,
                        &wk.kind,
                        &wk.rows,
                        &mut self.work.k,
                        wv_bytes,
                        &v_kind,
                        &v_rows,
                        &mut self.work.v,
                        &self.work.normed,
                        &wq.width
                    );
                } else {
                    g4_project!(self, wq, &self.work.normed, &mut self.work.q, 1);
                    g4_project!(self, wk, &self.work.normed, &mut self.work.k, 1);
                    if let Some(wv) = wv_opt {
                        g4_project!(self, wv, &self.work.normed, &mut self.work.v, 1);
                    }
                }

                let k_eq_v = i32::from(wv_opt.is_none());
                let kv_cap_i32 = self.kv_caps[il] as i32;
                let slot = &mut self.slots[slot_idx];
                let k_cache = &mut slot.keys[il];
                let v_cache = &mut slot.values[il];
                g4_launch!(
                    self,
                    "g4_qkv_norm_rope_cache_decode",
                    ((heads + kv_heads) as u32, 1, 1),
                    &mut self.work.q,
                    &self.work.k,
                    &self.work.v,
                    &k_eq_v,
                    &self.layers[il].q_norm.bytes,
                    &kv_w.k_norm.bytes,
                    freqs_slice,
                    &has_freqs,
                    k_cache,
                    v_cache,
                    &self.work.decode_control,
                    &heads_i32,
                    &kv_heads_i32,
                    &head_dim_i32,
                    &kv_cap_i32,
                    &rope_base,
                    &eps
                );
            } else {
                g4_project!(
                    self,
                    &self.layers[il].wq,
                    &self.work.normed,
                    &mut self.work.q,
                    1
                );
                g4_launch!(
                    self,
                    "g4_q_norm_rope_decode",
                    (heads as u32, 1, 1),
                    &mut self.work.q,
                    &self.layers[il].q_norm.bytes,
                    freqs_slice,
                    &has_freqs,
                    &self.work.decode_control,
                    &head_dim_i32,
                    &rope_base,
                    &eps
                );
            }

            // Position-dynamic Split-K causal decode attention
            let donor = self.params.kv_source[il];
            let donor_cap_i32 = self.kv_caps[donor] as i32;
            let max_splits = if is_swa {
                self.params.sliding_window.div_ceil(16).clamp(1, ATTN_MAX_SPLITS)
            } else {
                context.div_ceil(16).clamp(1, ATTN_MAX_SPLITS)
            } as i32;
            {
                let k_cache = &self.slots[slot_idx].keys[donor];
                let v_cache = &self.slots[slot_idx].values[donor];
                let use_gqa8 = self
                    .functions
                    .contains_key("g4_attend_split_gqa8_decode_graph_f16")
                    && heads == kv_heads * 8
                    && matches!(head_dim, 256 | 512)
                    && std::env::var_os("PALITO_G4_NO_GQA8_DECODE").is_none();
                let (split_fn, gx) = if use_gqa8 {
                    ("g4_attend_split_gqa8_decode_graph_f16", kv_heads as u32)
                } else {
                    ("g4_attend_split_decode_graph", heads as u32)
                };
                g4_launch!(
                    self,
                    split_fn,
                    (gx, max_splits as u32, 1),
                    &self.work.q,
                    k_cache,
                    v_cache,
                    &mut self.work.attn_partials,
                    &mut self.work.attended,
                    &self.work.decode_control,
                    &heads_i32,
                    &kv_heads_i32,
                    &head_dim_i32,
                    &donor_cap_i32,
                    &is_swa_i32,
                    &swa_win_i32,
                    &max_splits
                );
            }
            g4_launch!(
                self,
                "g4_attend_combine_decode_graph",
                (heads as u32, 1, 1),
                &self.work.attn_partials,
                &mut self.work.attended,
                &self.work.decode_control,
                &head_dim_i32,
                &is_swa_i32,
                &swa_win_i32,
                &max_splits
            );

            // Attention output projection + fused post-attn norm + residual + pre-FFN norm
            g4_project!(
                self,
                &self.layers[il].wo,
                &self.work.attended,
                &mut self.work.proj,
                1
            );
            g4_launch!(
                self,
                "g4_post_norm_add_norm",
                (1, 1, 1),
                &mut self.work.x,
                &self.work.proj,
                &self.layers[il].post_attn_norm.bytes,
                &mut self.work.normed,
                &self.layers[il].ffn_norm.bytes,
                &w_i32,
                &eps
            );

            // Fused Dense FFN GeGLU (`ffn_gate + ffn_up + gelu_tanh * up`)
            let n_ff = self.params.ffn_hidden[il] as i32;
            let fg = &self.layers[il].ffn_gate;
            let fu = &self.layers[il].ffn_up;
            if fast
                && fg.width == fu.width
                && fg.rows == fu.rows
                && g4_fast_row_supported(fg.kind, fg.width)
                && g4_fast_row_supported(fu.kind, fu.width)
            {
                let grid = g4_geglu_grid(fg.kind, fu.kind, fg.rows, 1, fg.width);
                g4_launch!(
                    self,
                    "g4_matvec_geglu_rows",
                    grid,
                    &fg.bytes,
                    &fg.kind,
                    &fu.bytes,
                    &fu.kind,
                    &self.work.normed,
                    &mut self.work.attended,
                    &fg.width,
                    &fg.rows,
                    &self.work.zero_ids,
                    &0i32
                );
            } else {
                g4_project!(self, fg, &self.work.normed, &mut self.work.attended, 1);
                g4_project!(self, fu, &self.work.normed, &mut self.work.q, 1);
                g4_launch!(
                    self,
                    "g4_geglu",
                    ((n_ff as u32).div_ceil(256), 1, 1),
                    &mut self.work.attended,
                    &self.work.q,
                    &n_ff
                );
            }
            g4_project!(
                self,
                &self.layers[il].ffn_down,
                &self.work.attended,
                &mut self.work.proj,
                1
            );

            // Optional parallel MoE (`26B`)
            if let Some(moe) = &self.layers[il].moe {
                g4_launch!(
                    self,
                    "g4_rms_norm",
                    (1, 1, 1),
                    &self.work.proj,
                    &moe.post_ffw_norm_1.bytes,
                    &mut self.work.mlp_normed,
                    &w_i32,
                    &eps
                );
                g4_launch!(
                    self,
                    "g4_rms_norm",
                    (1, 1, 1),
                    &self.work.x,
                    &moe.pre_ffw_norm_2.bytes,
                    &mut self.work.moe_in,
                    &w_i32,
                    &eps
                );
                g4_launch!(
                    self,
                    "g4_router_prep",
                    (1, 1, 1),
                    &self.work.x,
                    &moe.router_scale.bytes,
                    &mut self.work.router_in,
                    &w_i32,
                    &eps
                );
                g4_project!(
                    self,
                    &moe.router_proj,
                    &self.work.router_in,
                    &mut self.work.router_logits,
                    1
                );

                let n_exp_i32 = self.params.n_expert as i32;
                let k_used = self.params.n_expert_used;
                let k_used_i32 = k_used as i32;
                let n_ff_exp = self.params.ffn_exp_hidden[il];
                let n_ff_exp_i32 = n_ff_exp as i32;
                g4_launch!(
                    self,
                    "g4_router_topk_softmax",
                    (1, 1, 1); 32,
                    &self.work.router_logits,
                    &mut self.work.selected_ids,
                    &mut self.work.selected_weights,
                    &n_exp_i32,
                    &k_used_i32
                );

                let moe_kernel = if fast { "matvec_packed_rows" } else { "matvec" };
                let in_t = self.work.moe_in.slice(0..w);
                let ids_t = self.work.selected_ids.slice(0..k_used);
                let w_t = self.work.selected_weights.slice(0..k_used);

                match &moe.experts {
                    DeviceMoeExperts::FusedGateUp(gu) => {
                        let grid =
                            matvec_grid(self.matmul, gu.kind, gu.rows, k_used as u32, gu.width);
                        g4_launch!(
                            self,
                            moe_kernel,
                            grid,
                            &gu.bytes,
                            &gu.kind,
                            &in_t,
                            &mut self.work.moe_gate_up,
                            &gu.width,
                            &gu.rows,
                            &ids_t,
                            &1i32,
                            &0i32
                        );
                        g4_launch!(
                            self,
                            "g4_fused_geglu",
                            ((n_ff_exp as u32).div_ceil(256), k_used as u32, 1),
                            &self.work.moe_gate_up,
                            &mut self.work.moe_acts,
                            &n_ff_exp_i32,
                            &k_used_i32
                        );
                    }
                    DeviceMoeExperts::Split { gate, up } => {
                        if fast
                            && gate.width == up.width
                            && gate.rows == up.rows
                            && g4_fast_row_supported(gate.kind, gate.width)
                            && g4_fast_row_supported(up.kind, up.width)
                        {
                            let grid = g4_geglu_grid(
                                gate.kind,
                                up.kind,
                                gate.rows,
                                k_used as u32,
                                gate.width,
                            );
                            g4_launch!(
                                self,
                                "g4_matvec_geglu_rows",
                                grid,
                                &gate.bytes,
                                &gate.kind,
                                &up.bytes,
                                &up.kind,
                                &in_t,
                                &mut self.work.moe_acts,
                                &gate.width,
                                &gate.rows,
                                &ids_t,
                                &1i32
                            );
                        } else {
                            let grid = matvec_grid(
                                self.matmul,
                                gate.kind,
                                gate.rows,
                                k_used as u32,
                                gate.width,
                            );
                            g4_launch!(
                                self,
                                moe_kernel,
                                grid,
                                &gate.bytes,
                                &gate.kind,
                                &in_t,
                                &mut self.work.moe_acts,
                                &gate.width,
                                &gate.rows,
                                &ids_t,
                                &1i32,
                                &0i32
                            );
                            let grid_u = matvec_grid(
                                self.matmul,
                                up.kind,
                                up.rows,
                                k_used as u32,
                                up.width,
                            );
                            g4_launch!(
                                self,
                                moe_kernel,
                                grid_u,
                                &up.bytes,
                                &up.kind,
                                &in_t,
                                &mut self.work.moe_gate_up,
                                &up.width,
                                &up.rows,
                                &ids_t,
                                &1i32,
                                &0i32
                            );
                            let total_exp = (k_used * n_ff_exp) as i32;
                            g4_launch!(
                                self,
                                "g4_geglu",
                                ((total_exp as u32).div_ceil(256), 1, 1),
                                &mut self.work.moe_acts,
                                &self.work.moe_gate_up,
                                &total_exp
                            );
                        }
                    }
                }

                let grid_d = matvec_grid(
                    self.matmul,
                    moe.down_exps.kind,
                    moe.down_exps.rows,
                    k_used as u32,
                    moe.down_exps.width,
                );
                g4_launch!(
                    self,
                    moe_kernel,
                    grid_d,
                    &moe.down_exps.bytes,
                    &moe.down_exps.kind,
                    &self.work.moe_acts,
                    &mut self.work.moe_downs,
                    &moe.down_exps.width,
                    &moe.down_exps.rows,
                    &ids_t,
                    &1i32,
                    &1i32
                );

                let (scale_buf, has_scale) = match &moe.down_exps_scale {
                    Some(s) => (s, 1i32),
                    None => (&self.work.dummy_f32, 0i32),
                };
                let mut out_t = self.work.moe_out.slice_mut(0..w);
                g4_launch!(
                    self,
                    "g4_moe_combine_scale",
                    ((w as u32).div_ceil(256), 1, 1),
                    &self.work.moe_downs,
                    &ids_t,
                    &w_t,
                    scale_buf,
                    &has_scale,
                    &mut out_t,
                    &w_i32,
                    &k_used_i32
                );

                g4_launch!(
                    self,
                    "g4_rms_norm",
                    (1, 1, 1),
                    &self.work.moe_out,
                    &moe.post_ffw_norm_2.bytes,
                    &mut self.work.proj,
                    &w_i32,
                    &eps
                );
                g4_launch!(
                    self,
                    "g4_add_inplace",
                    ((w as u32).div_ceil(256), 1, 1),
                    &mut self.work.proj,
                    &self.work.mlp_normed,
                    &w_i32
                );
            }

            let next_norm_bytes = if il + 1 < n_layers {
                &self.layers[il + 1].attn_norm.bytes
            } else {
                &self.output_norm.bytes
            };
            let (has_lscale, lscale) = match self.layers[il].layer_output_scale {
                Some(s) => (1i32, s),
                None => (0i32, 1.0f32),
            };

            if let Some(ple_l) = &self.layers[il].ple {
                g4_launch!(
                    self,
                    "g4_post_norm_add",
                    (1, 1, 1),
                    &mut self.work.x,
                    &self.work.proj,
                    &self.layers[il].post_ffw_norm.bytes,
                    &w_i32,
                    &eps
                );

                let d_ple = self.params.d_ple;
                if fast && g4_fast_row_supported(ple_l.inp_gate.kind, ple_l.inp_gate.width) {
                    let ple_slice = self.work.ple_all.slice(il * d_ple..(il + 1) * d_ple);
                    let grid = g4_matvec_grid(
                        ple_l.inp_gate.kind,
                        ple_l.inp_gate.rows,
                        1,
                        ple_l.inp_gate.width,
                    );
                    g4_launch!(
                        self,
                        "g4_matvec_ple_geglu",
                        grid,
                        &ple_l.inp_gate.bytes,
                        &ple_l.inp_gate.kind,
                        &self.work.x,
                        &ple_slice,
                        &mut self.work.ple_gated,
                        &ple_l.inp_gate.width,
                        &ple_l.inp_gate.rows
                    );
                } else {
                    let d_ple_i32 = d_ple as i32;
                    let ple_stride_i32 = (n_layers * d_ple) as i32;
                    let il_i32 = il as i32;
                    g4_project!(
                        self,
                        &ple_l.inp_gate,
                        &self.work.x,
                        &mut self.work.ple_gated,
                        1
                    );
                    g4_launch!(
                        self,
                        "g4_ple_geglu",
                        ((d_ple as u32).div_ceil(256), 1, 1),
                        &mut self.work.ple_gated,
                        &self.work.ple_all,
                        &d_ple_i32,
                        &ple_stride_i32,
                        &il_i32,
                        &1i32
                    );
                }

                g4_project!(
                    self,
                    &ple_l.proj,
                    &self.work.ple_gated,
                    &mut self.work.proj,
                    1
                );
                g4_launch!(
                    self,
                    "g4_post_norm_add_scale_norm",
                    (1, 1, 1),
                    &mut self.work.x,
                    &self.work.proj,
                    &ple_l.post_norm.bytes,
                    &mut self.work.normed,
                    next_norm_bytes,
                    &w_i32,
                    &eps,
                    &has_lscale,
                    &lscale
                );
            } else {
                g4_launch!(
                    self,
                    "g4_post_norm_add_scale_norm",
                    (1, 1, 1),
                    &mut self.work.x,
                    &self.work.proj,
                    &self.layers[il].post_ffw_norm.bytes,
                    &mut self.work.normed,
                    next_norm_bytes,
                    &w_i32,
                    &eps,
                    &has_lscale,
                    &lscale
                );
            }
        }

        // Final `output_norm` was already fused into `work.normed` at the exit of layer `n_layers - 1`!
        let out_t = self.output.as_ref().unwrap_or(&self.embedding);
        g4_project!(self, out_t, &self.work.normed, &mut self.work.logits, 1);

        if include_argmax {
            let vocab_i32 = self.params.vocab as i32;
            let n_parts = ARGMAX_BLOCKS as i32;
            g4_launch!(
                self,
                "g4_argmax_stage1",
                (ARGMAX_BLOCKS as u32, 1, 1),
                &self.work.logits,
                &vocab_i32,
                &self.params.final_softcap,
                &mut self.work.argmax_scores,
                &mut self.work.argmax_ids
            );
            g4_launch!(
                self,
                "g4_argmax_stage2",
                (1, 1, 1),
                &self.work.argmax_scores,
                &self.work.argmax_ids,
                &n_parts,
                &mut self.work.argmax_out
            );
        }

        Ok(())
    }

    fn capture_slot_decode_graph(&mut self, slot_idx: usize) -> Result<()> {
        self.stream.synchronize().map_err(failure)?;
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(failure)?;
        let submitted = self.record_decode_step(slot_idx, true);
        let captured = self.stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        submitted?;
        let graph = captured
            .map_err(failure)?
            .ok_or_else(|| failure("Gemma 4 decode graph capture was empty"))?;
        self.slots[slot_idx].decode_graph = Some(graph);
        Ok(())
    }

    fn run_decode_one(&mut self, tok_in: i32, pos: usize, copy_logits: bool) -> Result<()> {
        let slot_idx = self.active_slot;
        {
            let ctrl = self.pinned_control.as_mut_slice().map_err(failure)?;
            ctrl[0] = tok_in;
            ctrl[1] = pos as i32;
        }
        self.stream
            .memcpy_htod(&self.pinned_control, &mut self.work.decode_control)
            .map_err(failure)?;

        if let Some(ple_m) = &self.ple
            && let Some(host_tok) = &ple_m.tok_embd
        {
            let row_bytes = host_tok.row_bytes();
            {
                let stage = self.pinned_ple_one.as_mut_slice().map_err(failure)?;
                host_tok.gather_rows(&[tok_in], &mut stage[..row_bytes])?;
            }
            self.stream
                .memcpy_htod(
                    &self.pinned_ple_one,
                    &mut self.work.ple_tok_rows.slice_mut(0..row_bytes),
                )
                .map_err(failure)?;
        }

        if copy_logits {
            self.record_decode_step(slot_idx, false)?;
            let vocab_i32 = self.params.vocab as i32;
            if self.params.final_softcap > 0.0 {
                g4_launch!(
                    self,
                    "g4_softcap",
                    ((vocab_i32 as u32).div_ceil(256), 1, 1),
                    &mut self.work.logits,
                    &vocab_i32,
                    &self.params.final_softcap
                );
            }
            self.stream
                .memcpy_dtoh(
                    &self.work.logits.slice(0..self.params.vocab),
                    &mut self.slots[slot_idx].logits,
                )
                .map_err(failure)?;
            self.stream.synchronize().map_err(failure)?;
            if self.slots[slot_idx].logits.iter().any(|x| !x.is_finite()) {
                return Err(Error::Backend("nonfinite CUDA logits".into()));
            }
        } else {
            if self.slots[slot_idx].decode_graph.is_none() {
                self.capture_slot_decode_graph(slot_idx)?;
            }
            self.slots[slot_idx]
                .decode_graph
                .as_ref()
                .expect("captured decode graph")
                .launch()
                .map_err(failure)?;
            self.stream
                .memcpy_dtoh(&self.work.argmax_out, &mut self.pinned_tok)
                .map_err(failure)?;
            self.stream.synchronize().map_err(failure)?;
            let tok = self.pinned_tok.as_slice().map_err(failure)?[0];
            if tok < 0 || tok as usize >= self.params.vocab {
                return Err(Error::Backend("nonfinite CUDA logits during argmax".into()));
            }
            self.slots[slot_idx].sampled_token = Some(tok);
        }
        Ok(())
    }

    /// Runs `chunk` (positions `start_pos..`) through the model, writing every KV layer.
    /// Returns the row of `work.x` that holds the last token's final hidden state.
    ///
    /// Layers from [`Self::kv_free_tail`] on write no KV (they read a donor's cache), so
    /// their per-token outputs reach nothing but the last token's logits: a non-final
    /// chunk stops before them, and the final chunk runs them for its last token only.
    fn forward_chunk(&mut self, chunk: &[i32], start_pos: usize, final_chunk: bool) -> Result<usize> {
        let count = chunk.len();
        let w = self.params.width;
        let w_i32 = w as i32;

        self.stream
            .memcpy_htod(chunk, &mut self.work.tokens.slice_mut(0..count))
            .map_err(failure)?;

        let tail = self.kv_free_tail();
        let n_layers = self.params.layers;
        let slice_ple = count > 1
            && tail < n_layers
            && (tail * self.params.d_ple).is_multiple_of(128);
        let active_ple_layers = if slice_ple { tail } else { n_layers };
        let active_ple_row = active_ple_layers * self.params.d_ple;

        let mut has_ple_tok = false;
        if let Some(ple_m) = &self.ple
            && let Some(host_tok) = &ple_m.tok_embd
        {
            has_ple_tok = true;
            let row_b = host_tok.prefix_bytes(active_ple_row);
            let total_bytes = count * row_b;
            host_tok.gather_rows_prefix_bytes(
                chunk,
                row_b,
                &mut self.ple_host_stage[..total_bytes],
            )?;
            self.stream
                .memcpy_htod(
                    &self.ple_host_stage[..total_bytes],
                    &mut self.work.ple_tok_rows.slice_mut(0..total_bytes),
                )
                .map_err(failure)?;
            if slice_ple && final_chunk {
                let full_rb = host_tok.row_bytes();
                {
                    let stage = self.pinned_ple_one.as_mut_slice().map_err(failure)?;
                    host_tok.gather_rows(&chunk[count - 1..count], &mut stage[..full_rb])?;
                }
                self.stream
                    .memcpy_htod(
                        &self.pinned_ple_one,
                        &mut self.work.ple_tok_one.slice_mut(0..full_rb),
                    )
                    .map_err(failure)?;
            }
        }

        // 1. Fused embedding lookup + sqrt(width) scale
        let emb_scale = (w as f32).sqrt();
        g4_launch!(
            self,
            "g4_embedding_batch",
            ((w as u32).div_ceil(256), count as u32, 1),
            &self.embedding.bytes,
            &self.embedding.kind,
            &self.work.tokens,
            &mut self.work.x,
            &w_i32,
            &emb_scale
        );

        self.forward_chunk_with_x(count, start_pos, final_chunk, has_ple_tok)
    }

    fn forward_chunk_embeddings(
        &mut self,
        embeddings: &[f32],
        start_pos: usize,
        final_chunk: bool,
    ) -> Result<usize> {
        let w = self.params.width;
        let count = embeddings.len() / w;
        self.stream
            .memcpy_htod(embeddings, &mut self.work.x.slice_mut(0..count * w))
            .map_err(failure)?;
        self.forward_chunk_with_x(count, start_pos, final_chunk, false)
    }

    fn forward_chunk_with_x(
        &mut self,
        mut count: usize,
        mut start_pos: usize,
        final_chunk: bool,
        has_ple_tok: bool,
    ) -> Result<usize> {
        let mut count_i32 = count as i32;
        let tail = self.kv_free_tail();
        let w = self.params.width;
        let w_i32 = w as i32;
        let eps = self.params.epsilon;
        let n_layers = self.params.layers;
        let slice_ple = count > 1
            && tail < n_layers
            && (tail * self.params.d_ple).is_multiple_of(128);
        let active_ple_layers = if slice_ple { tail } else { n_layers };
        let active_ple_row = active_ple_layers * self.params.d_ple;
        let total_x = (count * w) as i32;

        // 2. Model-level PLE inputs (if d_ple > 0)
        let mut ple_stride_i32 = active_ple_row as i32;
        if let Some(ple_m) = &self.ple {
            let d_ple = self.params.d_ple;
            let d_ple_i32 = d_ple as i32;
            let active_ple_row_i32 = active_ple_row as i32;
            g4_project!(
                self,
                &ple_m.model_proj,
                &self.work.x,
                &mut self.work.ple_all,
                count_i32;
                rows = active_ple_row_i32
            );
            let inv_sqrt_w = (w as f32).sqrt().recip();
            let (tok_rows_slice, tok_kind, has_tok) = match (&ple_m.tok_embd, has_ple_tok) {
                (Some(ht), true) => (&self.work.ple_tok_rows, ht.kind_i32(), 1i32),
                _ => (&self.work.dummy_u8, 0i32, 0i32),
            };
            g4_launch!(
                self,
                "g4_ple_prep_norm_combine",
                (active_ple_layers as u32, count as u32, 1),
                &mut self.work.ple_all,
                &ple_m.proj_norm.bytes,
                tok_rows_slice,
                &tok_kind,
                &has_tok,
                &active_ple_row_i32,
                &d_ple_i32,
                &inv_sqrt_w,
                &eps
            );
            if slice_ple && final_chunk {
                let full_ple_row_i32 = (n_layers * d_ple) as i32;
                let last_x = self.work.x.slice((count - 1) * w..count * w);
                let mp = &ple_m.model_proj;
                if self.matmul.f32_tiled() && g4_fast_row_supported(mp.kind, mp.width) {
                    let grid = g4_matvec_grid(mp.kind, mp.rows, 1, mp.width);
                    g4_launch!(
                        self,
                        "g4_matvec_rows",
                        grid,
                        &mp.bytes,
                        &mp.kind,
                        &last_x,
                        &mut self.work.ple_last,
                        &mp.width,
                        &mp.rows,
                        &self.work.zero_ids,
                        &0i32,
                        &0i32
                    );
                } else {
                    let kernel = if self.matmul.f32_tiled() {
                        "matvec_packed_rows"
                    } else {
                        "matvec"
                    };
                    let grid = matvec_grid(self.matmul, mp.kind, mp.rows, 1, mp.width);
                    g4_launch!(
                        self,
                        kernel,
                        grid,
                        &mp.bytes,
                        &mp.kind,
                        &last_x,
                        &mut self.work.ple_last,
                        &mp.width,
                        &mp.rows,
                        &self.work.zero_ids,
                        &0i32,
                        &0i32
                    );
                }
                let (one_slice, one_kind, one_has) = match &ple_m.tok_embd {
                    Some(ht) => (&self.work.ple_tok_one, ht.kind_i32(), 1i32),
                    None => (&self.work.dummy_u8, 0i32, 0i32),
                };
                g4_launch!(
                    self,
                    "g4_ple_prep_norm_combine",
                    (n_layers as u32, 1, 1),
                    &mut self.work.ple_last,
                    &ple_m.proj_norm.bytes,
                    one_slice,
                    &one_kind,
                    &one_has,
                    &full_ple_row_i32,
                    &d_ple_i32,
                    &inv_sqrt_w,
                    &eps
                );
            }
        }

        // 3. Layer loop (layer 0 pre-norm + inter-layer exit fusion)
        g4_launch!(
            self,
            "g4_rms_norm",
            (count as u32, 1, 1),
            &self.work.x,
            &self.layers[0].attn_norm.bytes,
            &mut self.work.normed,
            &w_i32,
            &eps
        );

        let slot_idx = self.active_slot;
        let is_emb = self.params.is_embedding;
        let causal_i32 = i32::from(self.params.causal);
        let swa_win_i32 = self.params.sliding_window as i32;
        let mut start_pos_i32 = start_pos as i32;

        for il in 0..n_layers {
            if il == tail {
                if !final_chunk {
                    return Ok(count - 1);
                }
                if count > 1 {
                    // Continue with the last token alone: its x / normed / PLE rows to row 0.
                    self.move_row_to_front(count - 1, slice_ple)?;
                    ple_stride_i32 = (n_layers * self.params.d_ple) as i32;
                    start_pos += count - 1;
                    start_pos_i32 = start_pos as i32;
                    count = 1;
                    count_i32 = 1;
                }
            }
            let is_swa = self.params.is_swa[il];
            let is_swa_i32 = i32::from(is_swa);
            let head_dim = self.params.head_dim(il);
            let head_dim_i32 = head_dim as i32;
            let heads = self.params.heads[il];
            let heads_i32 = heads as i32;
            let kv_heads = self.params.kv_heads[il];
            let kv_heads_i32 = kv_heads as i32;
            let rope_base = if is_swa {
                self.params.rope_base_swa
            } else {
                self.params.rope_base
            };
            let (freqs_slice, has_freqs) = match (&self.rope_freqs, is_swa) {
                (Some(f), false) => (f, 1i32),
                _ => (&self.work.dummy_f32, 0i32),
            };

            let qkv_mmq_shared = !is_emb
                && count_i32 >= self.mmq_min_tokens
                && self.params.has_kv(il)
                && self.fast_mmq.as_ref().is_some_and(|fm| {
                    let wq = &self.layers[il].wq;
                    let kv_w = self.layers[il].kv.as_ref().expect("KV weights");
                    fm.uses_f16_for(wq.kind)
                        && fm.uses_f16_for(kv_w.wk.kind)
                        && kv_w.wv.as_ref().is_none_or(|wv| fm.uses_f16_for(wv.kind))
                        && fm.fits(wq.kind, wq.width, wq.rows, count)
                        && fm.fits(kv_w.wk.kind, kv_w.wk.width, kv_w.wk.rows, count)
                        && kv_w
                            .wv
                            .as_ref()
                            .is_none_or(|wv| fm.fits(wv.kind, wv.width, wv.rows, count))
                });
            if qkv_mmq_shared {
                let wq = &self.layers[il].wq;
                let fm = self.fast_mmq.as_mut().expect("checked above");
                fm.quantize_f16(
                    &self.stream,
                    &self.functions,
                    &self.work.normed,
                    count_i32,
                    wq.width,
                )?;
                fm.project_f16(
                    &self.stream,
                    &self.functions,
                    &wq.bytes,
                    wq.kind,
                    wq.width,
                    wq.rows,
                    &mut self.work.q,
                    count_i32,
                )?;
            } else {
                g4_project!(
                    self,
                    &self.layers[il].wq,
                    &self.work.normed,
                    &mut self.work.q,
                    count_i32
                );
            }
            if self.seg_active {
                g4_launch!(
                    self,
                    "g4_q_norm_rope_seg",
                    (heads as u32, count as u32, 1),
                    &mut self.work.q,
                    &self.layers[il].q_norm.bytes,
                    freqs_slice,
                    &has_freqs,
                    &heads_i32,
                    &head_dim_i32,
                    &self.work.seg,
                    &rope_base,
                    &eps
                );
            } else {
                g4_launch!(
                    self,
                    "g4_q_norm_rope",
                    (heads as u32, count as u32, 1),
                    &mut self.work.q,
                    &self.layers[il].q_norm.bytes,
                    freqs_slice,
                    &has_freqs,
                    &heads_i32,
                    &head_dim_i32,
                    &start_pos_i32,
                    &rope_base,
                    &eps
                );
            }

            if is_emb && self.seg_active {
                let kv_w = self.layers[il].kv.as_ref().expect("KV weights");
                g4_project!(self, &kv_w.wk, &self.work.normed, &mut self.work.k, count_i32);
                let k_eq_v = if let Some(wv) = &kv_w.wv {
                    g4_project!(self, wv, &self.work.normed, &mut self.work.v, count_i32);
                    0i32
                } else {
                    1i32
                };
                g4_launch!(
                    self,
                    "g4_kv_norm_rope_seg",
                    (kv_heads as u32, count as u32, 1),
                    &self.work.k,
                    &self.work.v,
                    &k_eq_v,
                    &kv_w.k_norm.bytes,
                    freqs_slice,
                    &has_freqs,
                    &mut self.work.embed_k,
                    &mut self.work.embed_v,
                    &kv_heads_i32,
                    &head_dim_i32,
                    &self.work.seg,
                    &rope_base,
                    &eps
                );
                g4_launch!(
                    self,
                    "g4_attend_seg",
                    (heads as u32, (count as u32).div_ceil(8), 1),
                    &self.work.q,
                    &self.work.embed_k,
                    &self.work.embed_v,
                    &mut self.work.attended,
                    &heads_i32,
                    &kv_heads_i32,
                    &head_dim_i32,
                    &self.work.seg,
                    &count_i32,
                    &is_swa_i32,
                    &swa_win_i32
                );
            } else if is_emb {
                let kv_w = self.layers[il].kv.as_ref().expect("KV weights");
                g4_project!(self, &kv_w.wk, &self.work.normed, &mut self.work.k, count_i32);
                let k_eq_v = if let Some(wv) = &kv_w.wv {
                    g4_project!(self, wv, &self.work.normed, &mut self.work.v, count_i32);
                    0i32
                } else {
                    1i32
                };
                g4_launch!(
                    self,
                    "g4_kv_norm_rope_cache",
                    (kv_heads as u32, count as u32, 1),
                    &self.work.k,
                    &self.work.v,
                    &k_eq_v,
                    &kv_w.k_norm.bytes,
                    freqs_slice,
                    &has_freqs,
                    &mut self.work.embed_k,
                    &mut self.work.embed_v,
                    &kv_heads_i32,
                    &head_dim_i32,
                    &0i32,
                    &count_i32,
                    &rope_base,
                    &eps
                );
                g4_launch!(
                    self,
                    "g4_attend_batch",
                    (heads as u32, count as u32, 1),
                    &self.work.q,
                    &self.work.embed_k,
                    &self.work.embed_v,
                    &mut self.work.attended,
                    &heads_i32,
                    &kv_heads_i32,
                    &head_dim_i32,
                    &0i32,
                    &count_i32,
                    &count_i32,
                    &is_swa_i32,
                    &swa_win_i32,
                    &0i32
                );
            } else {
                if self.params.has_kv(il) {
                    let kv_w = self.layers[il].kv.as_ref().expect("KV weights");
                    let k_eq_v = if qkv_mmq_shared {
                        let fm = self.fast_mmq.as_mut().expect("checked above");
                        fm.project_f16(
                            &self.stream,
                            &self.functions,
                            &kv_w.wk.bytes,
                            kv_w.wk.kind,
                            kv_w.wk.width,
                            kv_w.wk.rows,
                            &mut self.work.k,
                            count_i32,
                        )?;
                        if let Some(wv) = &kv_w.wv {
                            fm.project_f16(
                                &self.stream,
                                &self.functions,
                                &wv.bytes,
                                wv.kind,
                                wv.width,
                                wv.rows,
                                &mut self.work.v,
                                count_i32,
                            )?;
                            0i32
                        } else {
                            1i32
                        }
                    } else {
                        g4_project!(self, &kv_w.wk, &self.work.normed, &mut self.work.k, count_i32);
                        if let Some(wv) = &kv_w.wv {
                            g4_project!(self, wv, &self.work.normed, &mut self.work.v, count_i32);
                            0i32
                        } else {
                            1i32
                        }
                    };
                    let kv_cap_i32 = self.kv_caps[il] as i32;
                    let slot = &mut self.slots[slot_idx];
                    let k_cache = &mut slot.keys[il];
                    let v_cache = &mut slot.values[il];
                    let cfg = LaunchConfig {
                        grid_dim: (kv_heads as u32, count as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut args = self
                        .stream
                        .launch_builder(&self.functions["g4_kv_norm_rope_cache"]);
                    let k_eq_v_arg = k_eq_v;
                    args.arg(&self.work.k);
                    args.arg(&self.work.v);
                    args.arg(&k_eq_v_arg);
                    args.arg(&kv_w.k_norm.bytes);
                    args.arg(freqs_slice);
                    args.arg(&has_freqs);
                    args.arg(k_cache);
                    args.arg(v_cache);
                    args.arg(&kv_heads_i32);
                    args.arg(&head_dim_i32);
                    args.arg(&start_pos_i32);
                    args.arg(&kv_cap_i32);
                    args.arg(&rope_base);
                    args.arg(&eps);
                    unsafe { args.launch(cfg) }.map_err(failure)?;
                }

                let donor = self.params.kv_source[il];
                let donor_cap_i32 = self.kv_caps[donor] as i32;
                let total_kv = (start_pos + count) as i32;
                let span = if is_swa {
                    (start_pos + 1).min(self.params.sliding_window)
                } else {
                    start_pos + 1
                };
                if count == 1 && span >= 128 {
                    let num_splits = span.div_ceil(16).min(ATTN_MAX_SPLITS) as i32;
                    {
                        let k_cache = &self.slots[slot_idx].keys[donor];
                        let v_cache = &self.slots[slot_idx].values[donor];
                        let use_gqa8 = self
                            .functions
                            .contains_key("g4_attend_split_gqa8_decode_f16")
                            && heads == kv_heads * 8
                            && matches!(head_dim, 256 | 512)
                            && std::env::var_os("PALITO_G4_NO_GQA8_DECODE").is_none();
                        let (split_fn, gx) = if use_gqa8 {
                            ("g4_attend_split_gqa8_decode_f16", kv_heads as u32)
                        } else {
                            ("g4_attend_split_decode", heads as u32)
                        };
                        let cfg = LaunchConfig {
                            grid_dim: (gx, num_splits as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut args = self
                            .stream
                            .launch_builder(&self.functions[split_fn]);
                        args.arg(&self.work.q);
                        args.arg(k_cache);
                        args.arg(v_cache);
                        args.arg(&mut self.work.attn_partials);
                        args.arg(&heads_i32);
                        args.arg(&kv_heads_i32);
                        args.arg(&head_dim_i32);
                        args.arg(&start_pos_i32);
                        args.arg(&donor_cap_i32);
                        args.arg(&is_swa_i32);
                        args.arg(&swa_win_i32);
                        args.arg(&num_splits);
                        unsafe { args.launch(cfg) }.map_err(failure)?;
                    }
                    g4_launch!(
                        self,
                        "g4_attend_combine_decode",
                        (heads as u32, 1, 1),
                        &self.work.attn_partials,
                        &mut self.work.attended,
                        &head_dim_i32,
                        &num_splits
                    );
                } else if let Some((kernel, shared_bytes, rows)) = self
                    .attend_mma_shared
                    .filter(|_| count > 1 && causal_i32 == 1 && heads == kv_heads * 8)
                    .and_then(|sh| match head_dim {
                        256 => Some(("gqa_attend_prefill_mma_d256_g8", sh[0], 64u32)),
                        512 => Some(("gqa_attend_prefill_mma_d512_g8", sh[1], 64u32)),
                        _ => None,
                    })
                {
                    let k_cache = &self.slots[slot_idx].keys[donor];
                    let v_cache = &self.slots[slot_idx].values[donor];
                    let cfg = LaunchConfig {
                        grid_dim: ((count as u32).div_ceil(rows / 8), kv_heads as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: shared_bytes,
                    };
                    let mut args = self.stream.launch_builder(&self.functions[kernel]);
                    args.arg(&self.work.q);
                    args.arg(k_cache);
                    args.arg(v_cache);
                    args.arg(&mut self.work.attended);
                    args.arg(&heads_i32);
                    args.arg(&kv_heads_i32);
                    args.arg(&start_pos_i32);
                    args.arg(&count_i32);
                    args.arg(&donor_cap_i32);
                    args.arg(&is_swa_i32);
                    args.arg(&swa_win_i32);
                    args.arg(&1.0f32);
                    unsafe { args.launch(cfg) }.map_err(failure)?;
                } else {
                    let k_cache = &self.slots[slot_idx].keys[donor];
                    let v_cache = &self.slots[slot_idx].values[donor];
                    let cfg = LaunchConfig {
                        grid_dim: (heads as u32, count as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut args =
                        self.stream.launch_builder(&self.functions["g4_attend_batch"]);
                    args.arg(&self.work.q);
                    args.arg(k_cache);
                    args.arg(v_cache);
                    args.arg(&mut self.work.attended);
                    args.arg(&heads_i32);
                    args.arg(&kv_heads_i32);
                    args.arg(&head_dim_i32);
                    args.arg(&start_pos_i32);
                    args.arg(&total_kv);
                    args.arg(&donor_cap_i32);
                    args.arg(&is_swa_i32);
                    args.arg(&swa_win_i32);
                    args.arg(&causal_i32);
                    unsafe { args.launch(cfg) }.map_err(failure)?;
                }
            }

            // Attention output projection + fused post-attn norm + residual + pre-FFN norm
            g4_project!(
                self,
                &self.layers[il].wo,
                &self.work.attended,
                &mut self.work.proj,
                count_i32
            );
            g4_launch!(
                self,
                "g4_post_norm_add_norm",
                (count as u32, 1, 1),
                &mut self.work.x,
                &self.work.proj,
                &self.layers[il].post_attn_norm.bytes,
                &mut self.work.normed,
                &self.layers[il].ffn_norm.bytes,
                &w_i32,
                &eps
            );

            // Dense FFN (shared expert when MoE is present): `attended` holds gate, `q` holds up.
            let n_ff = self.params.ffn_hidden[il];
            let total_ff = (count * n_ff) as i32;
            let ffn_mmq_fused = !is_emb
                && count_i32 >= self.mmq_min_tokens
                && self.layers[il].moe.is_none()
                && self.fast_mmq.as_ref().is_some_and(|fm| {
                    let fg = &self.layers[il].ffn_gate;
                    let fu = &self.layers[il].ffn_up;
                    let fd = &self.layers[il].ffn_down;
                    fm.uses_f16_for(fg.kind)
                        && fm.uses_f16_for(fu.kind)
                        && fm.uses_f16_for(fd.kind)
                        && fm.fits(fg.kind, fg.width, fg.rows, count)
                        && fm.fits(fu.kind, fu.width, fu.rows, count)
                        && fm.fits(fd.kind, fd.width, fd.rows, count)
                });
            if ffn_mmq_fused {
                let fg = &self.layers[il].ffn_gate;
                let fu = &self.layers[il].ffn_up;
                let fd = &self.layers[il].ffn_down;
                let fm = self.fast_mmq.as_mut().expect("checked above");
                fm.quantize_f16(
                    &self.stream,
                    &self.functions,
                    &self.work.normed,
                    count_i32,
                    fg.width,
                )?;
                fm.project_f16(
                    &self.stream,
                    &self.functions,
                    &fg.bytes,
                    fg.kind,
                    fg.width,
                    fg.rows,
                    &mut self.work.attended,
                    count_i32,
                )?;
                fm.project_f16(
                    &self.stream,
                    &self.functions,
                    &fu.bytes,
                    fu.kind,
                    fu.width,
                    fu.rows,
                    &mut self.work.q,
                    count_i32,
                )?;
                fm.geglu_quantize_f16(
                    &self.stream,
                    &self.functions,
                    &self.work.attended,
                    &self.work.q,
                    count_i32,
                    n_ff as i32,
                )?;
                fm.project_f16(
                    &self.stream,
                    &self.functions,
                    &fd.bytes,
                    fd.kind,
                    fd.width,
                    fd.rows,
                    &mut self.work.proj,
                    count_i32,
                )?;
            } else {
                g4_project!(
                    self,
                    &self.layers[il].ffn_gate,
                    &self.work.normed,
                    &mut self.work.attended,
                    count_i32
                );
                g4_project!(
                    self,
                    &self.layers[il].ffn_up,
                    &self.work.normed,
                    &mut self.work.q,
                    count_i32
                );
                g4_launch!(
                    self,
                    "g4_geglu",
                    ((total_ff as u32).div_ceil(256), 1, 1),
                    &mut self.work.attended,
                    &self.work.q,
                    &total_ff
                );
                g4_project!(
                    self,
                    &self.layers[il].ffn_down,
                    &self.work.attended,
                    &mut self.work.proj,
                    count_i32
                );
            }

            if let Some(moe) = &self.layers[il].moe {
                // Path 1 post-norm
                g4_launch!(
                    self,
                    "g4_rms_norm",
                    (count as u32, 1, 1),
                    &self.work.proj,
                    &moe.post_ffw_norm_1.bytes,
                    &mut self.work.mlp_normed,
                    &w_i32,
                    &eps
                );

                // Path 2 pre-norm + router logits + top-k
                g4_launch!(
                    self,
                    "g4_rms_norm",
                    (count as u32, 1, 1),
                    &self.work.x,
                    &moe.pre_ffw_norm_2.bytes,
                    &mut self.work.moe_in,
                    &w_i32,
                    &eps
                );
                g4_launch!(
                    self,
                    "g4_router_prep",
                    (count as u32, 1, 1),
                    &self.work.x,
                    &moe.router_scale.bytes,
                    &mut self.work.router_in,
                    &w_i32,
                    &eps
                );
                g4_project!(
                    self,
                    &moe.router_proj,
                    &self.work.router_in,
                    &mut self.work.router_logits,
                    count_i32
                );

                let n_exp_i32 = self.params.n_expert as i32;
                let k_used = self.params.n_expert_used;
                let k_used_i32 = k_used as i32;
                let n_ff_exp = self.params.ffn_exp_hidden[il];
                let n_ff_exp_i32 = n_ff_exp as i32;
                g4_launch!(
                    self,
                    "g4_router_topk_softmax",
                    (count as u32, 1, 1); 32,
                    &self.work.router_logits,
                    &mut self.work.selected_ids,
                    &mut self.work.selected_weights,
                    &n_exp_i32,
                    &k_used_i32
                );

                let moe_kernel = if self.matmul.f32_tiled() {
                    "matvec_packed_rows"
                } else {
                    "matvec"
                };

                for t in 0..count {
                    let in_t = self.work.moe_in.slice(t * w..(t + 1) * w);
                    let ids_t = self.work.selected_ids.slice(t * k_used..(t + 1) * k_used);
                    let w_t = self
                        .work
                        .selected_weights
                        .slice(t * k_used..(t + 1) * k_used);

                    match &moe.experts {
                        DeviceMoeExperts::FusedGateUp(gu) => {
                            let grid = matvec_grid(
                                self.matmul,
                                gu.kind,
                                gu.rows,
                                k_used as u32,
                                gu.width,
                            );
                            g4_launch!(
                                self,
                                moe_kernel,
                                grid,
                                &gu.bytes,
                                &gu.kind,
                                &in_t,
                                &mut self.work.moe_gate_up,
                                &gu.width,
                                &gu.rows,
                                &ids_t,
                                &1i32,
                                &0i32
                            );
                            g4_launch!(
                                self,
                                "g4_fused_geglu",
                                ((n_ff_exp as u32).div_ceil(256), k_used as u32, 1),
                                &self.work.moe_gate_up,
                                &mut self.work.moe_acts,
                                &n_ff_exp_i32,
                                &k_used_i32
                            );
                        }
                        DeviceMoeExperts::Split { gate, up } => {
                            if self.matmul.f32_tiled()
                                && gate.width == up.width
                                && gate.rows == up.rows
                                && g4_fast_row_supported(gate.kind, gate.width)
                                && g4_fast_row_supported(up.kind, up.width)
                            {
                                let grid = g4_geglu_grid(
                                    gate.kind,
                                    up.kind,
                                    gate.rows,
                                    k_used as u32,
                                    gate.width,
                                );
                                g4_launch!(
                                    self,
                                    "g4_matvec_geglu_rows",
                                    grid,
                                    &gate.bytes,
                                    &gate.kind,
                                    &up.bytes,
                                    &up.kind,
                                    &in_t,
                                    &mut self.work.moe_acts,
                                    &gate.width,
                                    &gate.rows,
                                    &ids_t,
                                    &1i32
                                );
                            } else {
                                let grid = matvec_grid(
                                    self.matmul,
                                    gate.kind,
                                    gate.rows,
                                    k_used as u32,
                                    gate.width,
                                );
                                g4_launch!(
                                    self,
                                    moe_kernel,
                                    grid,
                                    &gate.bytes,
                                    &gate.kind,
                                    &in_t,
                                    &mut self.work.moe_acts,
                                    &gate.width,
                                    &gate.rows,
                                    &ids_t,
                                    &1i32,
                                    &0i32
                                );
                                let grid_u = matvec_grid(
                                    self.matmul,
                                    up.kind,
                                    up.rows,
                                    k_used as u32,
                                    up.width,
                                );
                                g4_launch!(
                                    self,
                                    moe_kernel,
                                    grid_u,
                                    &up.bytes,
                                    &up.kind,
                                    &in_t,
                                    &mut self.work.moe_gate_up,
                                    &up.width,
                                    &up.rows,
                                    &ids_t,
                                    &1i32,
                                    &0i32
                                );
                                let total_exp = (k_used * n_ff_exp) as i32;
                                g4_launch!(
                                    self,
                                    "g4_geglu",
                                    ((total_exp as u32).div_ceil(256), 1, 1),
                                    &mut self.work.moe_acts,
                                    &self.work.moe_gate_up,
                                    &total_exp
                                );
                            }
                        }
                    }

                    let grid_d = matvec_grid(
                        self.matmul,
                        moe.down_exps.kind,
                        moe.down_exps.rows,
                        k_used as u32,
                        moe.down_exps.width,
                    );
                    g4_launch!(
                        self,
                        moe_kernel,
                        grid_d,
                        &moe.down_exps.bytes,
                        &moe.down_exps.kind,
                        &self.work.moe_acts,
                        &mut self.work.moe_downs,
                        &moe.down_exps.width,
                        &moe.down_exps.rows,
                        &ids_t,
                        &1i32,
                        &1i32
                    );

                    let (scale_buf, has_scale) = match &moe.down_exps_scale {
                        Some(s) => (s, 1i32),
                        None => (&self.work.dummy_f32, 0i32),
                    };
                    let mut out_t = self.work.moe_out.slice_mut(t * w..(t + 1) * w);
                    g4_launch!(
                        self,
                        "g4_moe_combine_scale",
                        ((w as u32).div_ceil(256), 1, 1),
                        &self.work.moe_downs,
                        &ids_t,
                        &w_t,
                        scale_buf,
                        &has_scale,
                        &mut out_t,
                        &w_i32,
                        &k_used_i32
                    );
                }

                // Path 2 post-norm + combine + outer post-norm + residual
                g4_launch!(
                    self,
                    "g4_rms_norm",
                    (count as u32, 1, 1),
                    &self.work.moe_out,
                    &moe.post_ffw_norm_2.bytes,
                    &mut self.work.proj,
                    &w_i32,
                    &eps
                );
                g4_launch!(
                    self,
                    "g4_add_inplace",
                    ((total_x as u32).div_ceil(256), 1, 1),
                    &mut self.work.proj,
                    &self.work.mlp_normed,
                    &total_x
                );
            }

            let (has_lscale, lscale) = match self.layers[il].layer_output_scale {
                Some(s) => (1i32, s),
                None => (0i32, 1.0f32),
            };

            // Per-layer PLE injection + fused post-norm + optional layer_output_scale (+ next attn_norm)
            if let Some(ple_l) = &self.layers[il].ple {
                g4_launch!(
                    self,
                    "g4_post_norm_add",
                    (count as u32, 1, 1),
                    &mut self.work.x,
                    &self.work.proj,
                    &self.layers[il].post_ffw_norm.bytes,
                    &w_i32,
                    &eps
                );
                let d_ple = self.params.d_ple;
                let d_ple_i32 = d_ple as i32;
                let il_i32 = il as i32;
                g4_project!(
                    self,
                    &ple_l.inp_gate,
                    &self.work.x,
                    &mut self.work.ple_gated,
                    count_i32
                );
                g4_launch!(
                    self,
                    "g4_ple_geglu",
                    ((d_ple as u32).div_ceil(256), count as u32, 1),
                    &mut self.work.ple_gated,
                    &self.work.ple_all,
                    &d_ple_i32,
                    &ple_stride_i32,
                    &il_i32,
                    &count_i32
                );
                g4_project!(
                    self,
                    &ple_l.proj,
                    &self.work.ple_gated,
                    &mut self.work.proj,
                    count_i32
                );
                if il + 1 < n_layers {
                    g4_launch!(
                        self,
                        "g4_post_norm_add_scale_norm",
                        (count as u32, 1, 1),
                        &mut self.work.x,
                        &self.work.proj,
                        &ple_l.post_norm.bytes,
                        &mut self.work.normed,
                        &self.layers[il + 1].attn_norm.bytes,
                        &w_i32,
                        &eps,
                        &has_lscale,
                        &lscale
                    );
                } else {
                    g4_launch!(
                        self,
                        "g4_post_norm_add_scale",
                        (count as u32, 1, 1),
                        &mut self.work.x,
                        &self.work.proj,
                        &ple_l.post_norm.bytes,
                        &w_i32,
                        &eps,
                        &has_lscale,
                        &lscale
                    );
                }
            } else if il + 1 < n_layers {
                g4_launch!(
                    self,
                    "g4_post_norm_add_scale_norm",
                    (count as u32, 1, 1),
                    &mut self.work.x,
                    &self.work.proj,
                    &self.layers[il].post_ffw_norm.bytes,
                    &mut self.work.normed,
                    &self.layers[il + 1].attn_norm.bytes,
                    &w_i32,
                    &eps,
                    &has_lscale,
                    &lscale
                );
            } else {
                g4_launch!(
                    self,
                    "g4_post_norm_add_scale",
                    (count as u32, 1, 1),
                    &mut self.work.x,
                    &self.work.proj,
                    &self.layers[il].post_ffw_norm.bytes,
                    &w_i32,
                    &eps,
                    &has_lscale,
                    &lscale
                );
            }
        }

        Ok(count - 1)
    }

    /// First layer of the trailing run of layers that write no KV (`n_layers` when the
    /// last layer writes KV, or for bidirectional embedding models, which need every row).
    fn kv_free_tail(&self) -> usize {
        kv_free_tail_of(&self.params)
    }

    /// Copies token row `row` of the per-token prefill state (x, normed, PLE inputs) to row 0.
    fn move_row_to_front(&mut self, row: usize, use_ple_last: bool) -> Result<()> {
        let w = self.params.width;
        let ple_row = self.params.layers * self.params.d_ple;
        let stream = self.stream.clone();
        let copy = |buf: &mut CudaSlice<f32>, len: usize| -> Result<()> {
            if len == 0 {
                return Ok(());
            }
            let (mut head, tail) = buf.split_at_mut(row * len);
            let src = tail.slice(0..len);
            let mut dst = head.slice_mut(0..len);
            stream.memcpy_dtod(&src, &mut dst).map_err(failure)
        };
        copy(&mut self.work.x, w)?;
        copy(&mut self.work.normed, w)?;
        if self.ple.is_some() {
            if use_ple_last {
                let mut dst = self.work.ple_all.slice_mut(0..ple_row);
                stream.memcpy_dtod(&self.work.ple_last, &mut dst).map_err(failure)?;
            } else {
                copy(&mut self.work.ple_all, ple_row)?;
            }
        }
        Ok(())
    }

    fn run_causal(&mut self, tokens: &[i32], position: u32, copy_logits: bool) -> Result<()> {
        if self.params.is_embedding {
            return Err(Error::Invalid(
                "gemma-embedding2 is an embedding model; use embed() or POST /v1/embeddings".into(),
            ));
        }
        {
            let slot = &mut self.slots[self.active_slot];
            slot.state.begin(tokens, position, &self.info)?;
            slot.sampled_token = None;
        }

        if tokens.len() == 1 {
            if let Err(err) = self.run_decode_one(tokens[0], position as usize, copy_logits) {
                self.slots[self.active_slot].state.failed = true;
                return Err(err);
            }
            let new_pos = position as usize + 1;
            self.memory.kv_live_bytes =
                slot_kv_live_bytes(&self.params, &self.kv_caps, new_pos, self.kv_format);
            self.slots[self.active_slot].state.finish(1);
            return Ok(());
        }

        let mut offset = 0usize;
        let mut last_row = 0usize;
        while offset < tokens.len() {
            let take = (tokens.len() - offset).min(self.capacity);
            let final_chunk = offset + take == tokens.len();
            match self.forward_chunk(
                &tokens[offset..offset + take],
                position as usize + offset,
                final_chunk,
            ) {
                Ok(row) => last_row = row,
                Err(err) => {
                    self.slots[self.active_slot].state.failed = true;
                    return Err(err);
                }
            }
            offset += take;
        }

        self.finish_causal_logits(last_row, tokens.len(), position, copy_logits)
    }

    fn run_causal_embeddings(
        &mut self,
        embeddings: &[f32],
        position: u32,
        copy_logits: bool,
    ) -> Result<()> {
        if self.params.is_embedding {
            return Err(Error::Invalid(
                "gemma-embedding2 is an embedding model; use embed() or POST /v1/embeddings".into(),
            ));
        }
        let w = self.params.width;
        if embeddings.is_empty() || !embeddings.len().is_multiple_of(w) {
            return Err(Error::Invalid(
                "gemma4 embedding input length must be a positive multiple of hidden width".into(),
            ));
        }
        let total = embeddings.len() / w;
        {
            let slot = &mut self.slots[self.active_slot];
            slot.state.begin_embeddings(total, position, &self.info)?;
            slot.sampled_token = None;
        }
        let mut offset = 0usize;
        let mut last_row = 0usize;
        while offset < total {
            let take = (total - offset).min(self.capacity);
            let final_chunk = offset + take == total;
            let slice = &embeddings[offset * w..(offset + take) * w];
            match self.forward_chunk_embeddings(slice, position as usize + offset, final_chunk) {
                Ok(row) => last_row = row,
                Err(err) => {
                    self.slots[self.active_slot].state.failed = true;
                    return Err(err);
                }
            }
            offset += take;
        }
        self.finish_causal_logits(last_row, total, position, copy_logits)
    }

    fn finish_causal_logits(
        &mut self,
        last_row: usize,
        count: usize,
        position: u32,
        copy_logits: bool,
    ) -> Result<()> {
        let w = self.params.width;
        let w_i32 = w as i32;
        let eps = self.params.epsilon;
        let last_slice = self.work.x.slice(last_row * w..(last_row + 1) * w);
        g4_launch!(
            self,
            "g4_rms_norm",
            (1, 1, 1),
            &last_slice,
            &self.output_norm.bytes,
            &mut self.work.normed,
            &w_i32,
            &eps
        );

        let out_t = self.output.as_ref().unwrap_or(&self.embedding);
        g4_project!(self, out_t, &self.work.normed, &mut self.work.logits, 1);

        let vocab_i32 = self.params.vocab as i32;
        if copy_logits {
            if self.params.final_softcap > 0.0 {
                g4_launch!(
                    self,
                    "g4_softcap",
                    ((vocab_i32 as u32).div_ceil(256), 1, 1),
                    &mut self.work.logits,
                    &vocab_i32,
                    &self.params.final_softcap
                );
            }
            self.stream
                .memcpy_dtoh(
                    &self.work.logits.slice(0..self.params.vocab),
                    &mut self.slots[self.active_slot].logits,
                )
                .map_err(failure)?;
            self.stream.synchronize().map_err(failure)?;
            if self.slots[self.active_slot]
                .logits
                .iter()
                .any(|x| !x.is_finite())
            {
                self.slots[self.active_slot].state.failed = true;
                return Err(Error::Backend("nonfinite CUDA logits".into()));
            }
        } else {
            let n_parts = ARGMAX_BLOCKS as i32;
            g4_launch!(
                self,
                "g4_argmax_stage1",
                (ARGMAX_BLOCKS as u32, 1, 1),
                &self.work.logits,
                &vocab_i32,
                &self.params.final_softcap,
                &mut self.work.argmax_scores,
                &mut self.work.argmax_ids
            );
            g4_launch!(
                self,
                "g4_argmax_stage2",
                (1, 1, 1),
                &self.work.argmax_scores,
                &self.work.argmax_ids,
                &n_parts,
                &mut self.work.argmax_out
            );
            self.stream
                .memcpy_dtoh(&self.work.argmax_out, &mut self.pinned_tok)
                .map_err(failure)?;
            self.stream.synchronize().map_err(failure)?;
            let tok = self.pinned_tok.as_slice().map_err(failure)?[0];
            if tok < 0 || tok as usize >= self.params.vocab {
                self.slots[self.active_slot].state.failed = true;
                return Err(Error::Backend("nonfinite CUDA logits during argmax".into()));
            }
            self.slots[self.active_slot].sampled_token = Some(tok);
        }

        let new_pos = position as usize + count;
        self.memory.kv_live_bytes =
            slot_kv_live_bytes(&self.params, &self.kv_caps, new_pos, self.kv_format);
        self.slots[self.active_slot].state.finish(count);
        Ok(())
    }
}

impl Backend for Gemma4Cuda {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn logits(&self) -> Result<&[f32]> {
        let slot = &self.slots[self.active_slot];
        if slot.sampled_token.is_some() {
            return Err(Error::Invalid(
                "logits were not copied during evaluate_for_sampling; call evaluate()".into(),
            ));
        }
        slot.state.logits(&slot.logits)
    }

    fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        self.tokenizer
            .as_ref()
            .map_err(|e| Error::Backend(e.to_string()))?
            .tokenize(text)
    }

    fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        self.tokenizer
            .as_ref()
            .map_err(|e| Error::Backend(e.to_string()))?
            .detokenize(tokens)
    }

    fn reset(&mut self) -> Result<()> {
        let slot = &mut self.slots[self.active_slot];
        slot.state = State::default();
        slot.sampled_token = None;
        self.memory.kv_live_bytes = 0;
        Ok(())
    }

    fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.run_causal(tokens, position, true)
    }

    fn evaluate_for_sampling(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.run_causal(tokens, position, false)
    }

    fn embedding_dim(&self) -> Option<usize> {
        Some(self.params.width)
    }

    fn evaluate_embeddings(&mut self, embeddings: &[f32], position: u32) -> Result<()> {
        self.run_causal_embeddings(embeddings, position, true)
    }

    fn evaluate_embeddings_for_sampling(
        &mut self,
        embeddings: &[f32],
        position: u32,
    ) -> Result<()> {
        self.run_causal_embeddings(embeddings, position, false)
    }

    fn sample_greedy(&mut self) -> Result<i32> {
        let slot = &self.slots[self.active_slot];
        if slot.state.failed || slot.state.position == 0 {
            return Err(Error::Invalid("no valid evaluation to sample from".into()));
        }
        if let Some(tok) = slot.sampled_token {
            return Ok(tok);
        }
        greedy(&slot.logits)
    }

    fn is_eog(&self, token: i32) -> bool {
        self.eog.contains(&token)
    }

    fn memory_usage(&self) -> Option<MemoryUsage> {
        Some(self.memory.clone())
    }

    fn kv_precision(&self) -> Option<&'static str> {
        Some(self.kv_format.name())
    }

    fn embed(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        if tokens.is_empty()
            || tokens.len() > self.info.context_tokens as usize
            || tokens
                .iter()
                .any(|&t| t < 0 || t as u32 >= self.info.vocab_tokens)
        {
            return Err(Error::Invalid(
                "empty tokens, invalid token ID, or input exceeds context".into(),
            ));
        }

        if !self.params.is_embedding {
            self.reset()?;
            let mut offset = 0usize;
            let mut last_row = 0usize;
            while offset < tokens.len() {
                let take = (tokens.len() - offset).min(self.capacity);
                let final_chunk = offset + take == tokens.len();
                last_row = self.forward_chunk(&tokens[offset..offset + take], offset, final_chunk)?;
                offset += take;
            }
            let w = self.params.width;
            let w_i32 = w as i32;
            let eps = self.params.epsilon;
            let last_slice = self.work.x.slice(last_row * w..(last_row + 1) * w);
            g4_launch!(
                self,
                "g4_rms_norm",
                (1, 1, 1),
                &last_slice,
                &self.output_norm.bytes,
                &mut self.work.normed,
                &w_i32,
                &eps
            );
            let mut out = vec![0.0f32; w];
            self.stream
                .memcpy_dtoh(&self.work.normed.slice(0..w), &mut out)
                .map_err(failure)?;
            self.stream.synchronize().map_err(failure)?;
            if out.iter().any(|x| !x.is_finite()) {
                return Err(Error::Backend("nonfinite CUDA embedding".into()));
            }
            l2_normalize(&mut out);
            self.reset()?;
            return Ok(out);
        }

        let count = tokens.len();
        if count > self.capacity {
            return Err(Error::Invalid(format!(
                "input of {count} tokens exceeds bidirectional workspace capacity {}",
                self.capacity
            )));
        }
        self.forward_chunk(tokens, 0, true)?;

        let w = self.params.width;
        let w_i32 = w as i32;
        let count_i32 = count as i32;
        let out_dim = self.params.out_dim;
        let out_dim_i32 = out_dim as i32;
        let eps = self.params.epsilon;

        g4_launch!(
            self,
            "g4_rms_norm",
            (count as u32, 1, 1),
            &self.work.x,
            &self.output_norm.bytes,
            &mut self.work.normed,
            &w_i32,
            &eps
        );
        let out_w = self.output.as_ref().expect("gemma-embedding2 output.weight");
        g4_project!(
            self,
            out_w,
            &self.work.normed,
            &mut self.work.logits,
            count_i32
        );
        g4_launch!(
            self,
            "g4_mean_pool",
            ((out_dim as u32).div_ceil(256), 1, 1),
            &self.work.logits,
            &mut self.work.pooled,
            &count_i32,
            &out_dim_i32
        );

        let mut vec_out = vec![0.0f32; out_dim];
        self.stream
            .memcpy_dtoh(&self.work.pooled.slice(0..out_dim), &mut vec_out)
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if vec_out.iter().any(|x| !x.is_finite()) {
            return Err(Error::Backend("nonfinite CUDA embedding".into()));
        }
        l2_normalize(&mut vec_out);
        Ok(vec_out)
    }

    fn embed_batch(&mut self, inputs: &[Vec<i32>]) -> Result<Vec<Vec<f32>>> {
        // g4_attend_seg covers head dims 128 / 256 / 512.
        let packable = (0..self.params.layers)
            .all(|il| matches!(self.params.head_dim(il), 128 | 256 | 512));
        if !self.params.is_embedding || !packable || inputs.len() < 2 {
            return inputs.iter().map(|tokens| self.embed(tokens)).collect();
        }
        let mut out = Vec::with_capacity(inputs.len());
        let mut begin = 0usize;
        while begin < inputs.len() {
            let mut end = begin;
            let mut total = 0usize;
            while end < inputs.len() && total + inputs[end].len() <= self.capacity {
                total += inputs[end].len();
                end += 1;
            }
            if end - begin < 2 {
                // One sequence fills the workspace (or exceeds it): the single path validates.
                out.push(self.embed(&inputs[begin])?);
                begin += 1.max(end - begin);
                continue;
            }
            out.extend(self.embed_packed(&inputs[begin..end])?);
            begin = end;
        }
        Ok(out)
    }
}

impl Gemma4Cuda {
    /// Bidirectional embeddings of several sequences packed into one varlen forward:
    /// attention stays within each sequence and RoPE uses local positions.
    fn embed_packed(&mut self, seqs: &[Vec<i32>]) -> Result<Vec<Vec<f32>>> {
        let vocab = self.info.vocab_tokens;
        if seqs
            .iter()
            .any(|s| s.is_empty() || s.iter().any(|&t| t < 0 || t as u32 >= vocab))
        {
            return Err(Error::Invalid("empty tokens or invalid token ID".into()));
        }
        let count: usize = seqs.iter().map(Vec::len).sum();
        let n = seqs.len();
        let mut tokens = Vec::with_capacity(count);
        let mut seg = vec![0i32; 2 * count + n + 1];
        let mut start = 0usize;
        for (i, s) in seqs.iter().enumerate() {
            seg[2 * count + i] = start as i32;
            for t in start..start + s.len() {
                seg[t] = start as i32;
                seg[count + t] = s.len() as i32;
            }
            tokens.extend_from_slice(s);
            start += s.len();
        }
        seg[2 * count + n] = count as i32;
        self.stream
            .memcpy_htod(&seg, &mut self.work.seg.slice_mut(0..seg.len()))
            .map_err(failure)?;

        self.seg_active = true;
        let forward = self.forward_chunk(&tokens, 0, true);
        self.seg_active = false;
        forward?;

        let w_i32 = self.params.width as i32;
        let count_i32 = count as i32;
        let out_dim = self.params.out_dim;
        let out_dim_i32 = out_dim as i32;
        let eps = self.params.epsilon;
        g4_launch!(
            self,
            "g4_rms_norm",
            (count as u32, 1, 1),
            &self.work.x,
            &self.output_norm.bytes,
            &mut self.work.normed,
            &w_i32,
            &eps
        );
        let out_w = self.output.as_ref().expect("gemma-embedding2 output.weight");
        g4_project!(self, out_w, &self.work.normed, &mut self.work.logits, count_i32);
        let offsets = self.work.seg.slice(2 * count..2 * count + n + 1);
        g4_launch!(
            self,
            "g4_mean_pool_seg",
            ((out_dim as u32).div_ceil(256), n as u32, 1),
            &self.work.logits,
            &mut self.work.pooled,
            &offsets,
            &out_dim_i32
        );
        let mut flat = vec![0.0f32; n * out_dim];
        self.stream
            .memcpy_dtoh(&self.work.pooled.slice(0..n * out_dim), &mut flat)
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if flat.iter().any(|x| !x.is_finite()) {
            return Err(Error::Backend("nonfinite CUDA embedding".into()));
        }
        Ok(flat
            .chunks_exact(out_dim)
            .map(|row| {
                let mut v = row.to_vec();
                l2_normalize(&mut v);
                v
            })
            .collect())
    }
}

impl SlotBackend for Gemma4Cuda {
    fn slot_count(&self) -> usize {
        self.slots.len()
    }

    fn select_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.slots.len() {
            return Err(Error::Invalid(format!("slot {slot} out of range")));
        }
        self.stream.synchronize().map_err(failure)?;
        self.active_slot = slot;
        Ok(())
    }

    fn restorable(&self, _slot: usize, _prompt: &[i32]) -> usize {
        0
    }

    fn abandon_slot(&mut self, slot: usize) -> Result<()> {
        if slot >= self.slots.len() {
            return Err(Error::Invalid(format!("slot {slot} out of range")));
        }
        self.stream.synchronize().map_err(failure)?;
        self.slots[slot].state = State::default();
        self.slots[slot].sampled_token = None;
        Ok(())
    }

    fn device_alive(&mut self) -> Result<()> {
        self.stream.synchronize().map_err(failure)
    }
}
