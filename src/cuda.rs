//! Independent CUDA kernels over packed GGUF weights. No GGML or native inference engine.
pub mod autotune;
pub mod diagnostics;

use crate::{
    Config, Error, Result,
    backend::{Backend, MemoryUsage, ModelInfo},
    gguf::{Storage, Tensor},
    transformer::{Spec, Weights, invalid},
};
use cudarc::{
    driver::{
        CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, result, sys,
    },
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use serde::Serialize;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use crate::reference::state::{State, greedy};

fn failure(error: impl std::fmt::Display) -> Error {
    Error::Backend(format!("CUDA: {error}"))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum CudaMatmul {
    #[default]
    F32,
    /// Experimental reduced-precision projections; failed long-MoE quality gates.
    #[value(hide = true)]
    Tf32,
    /// Experimental three-product TF32; tested for long MoE, slower on small/dense prompts.
    #[value(hide = true)]
    Tf32x3,
    /// Experimental staged/register F32 experts and packed decode; no activation quantization.
    #[serde(rename = "f32-tiled")]
    F32Tiled,
    /// Experimental staged three-product TF32 experts; failed strict MoE quality gates.
    #[value(hide = true)]
    #[serde(rename = "tf32x3-tiled")]
    Tf32x3Tiled,
    /// Research-only residual INT8 prefill; full-model quality is not admitted.
    #[value(hide = true)]
    #[serde(rename = "residual-int8-research")]
    ResidualInt8Research,
    /// Research-only three-component integer MMA prefill; no production promotion.
    #[value(hide = true)]
    #[serde(rename = "residual-mma3-research")]
    ResidualMma3Research,
    /// f32-tiled decode with approximate tensor-core prefill: INT8 MMA projections on
    /// three-component residual activations and FP16 hi/lo attention. Relaxed gate:
    /// same argmax, cos >= 0.99999, max_abs <= 0.15 against F32 logits.
    #[serde(rename = "int8-prefill")]
    Int8Prefill,
    /// int8-prefill at llama.cpp precision: one s8 plane per 32 activations (q8_1-like)
    /// for every projection and single FP16 attention. Faster, further from F32.
    #[serde(rename = "int8-fast")]
    Int8Fast,
}

impl CudaMatmul {
    fn f32_tiled(self) -> bool {
        matches!(
            self,
            Self::F32Tiled
                | Self::ResidualInt8Research
                | Self::ResidualMma3Research
                | Self::Int8Prefill
                | Self::Int8Fast
        )
    }

    /// Prefill through residual INT8 activations and integer MMA.
    fn integer_mma(self) -> bool {
        matches!(
            self,
            Self::ResidualMma3Research | Self::Int8Prefill | Self::Int8Fast
        )
    }

    /// Production tensor-core prefill (mmq.cu projections, attention_mma.cu).
    fn tensor_prefill(self) -> bool {
        matches!(self, Self::Int8Prefill | Self::Int8Fast)
    }

    fn residual_components(self) -> usize {
        match self {
            Self::Int8Fast => 1,
            Self::ResidualInt8Research => 2,
            Self::ResidualMma3Research | Self::Int8Prefill => 3,
            _ => 0,
        }
    }

    fn residual_min_tokens(self) -> usize {
        if self == Self::Int8Fast {
            // F32 below 32 tokens: Qwen3-30B 12-token prompt 64 ms, INT8 25 -> 14 ms
            // with split-K MMQ (fast_splits) and the F32 router.
            2
        } else if self.integer_mma() {
            32
        } else {
            256
        }
    }

    fn tensor_cores(self) -> bool {
        matches!(self, Self::Tf32 | Self::Tf32x3 | Self::Tf32x3Tiled)
    }

    fn group_tile(self) -> usize {
        if self.f32_tiled() || self == Self::Tf32x3Tiled {
            8
        } else {
            4
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum KvCacheType {
    /// Automatic: F32 on strict profiles; F16 on `int8-fast`, cascading `F16 -> Q8_0 -> Q4_0`
    /// when a tighter KV format avoids shrinking context to fit device memory.
    #[default]
    Auto,
    /// FP16 (`2` bytes/element).
    F16,
    /// 4-byte-aligned Q8_0 (`36` bytes per `32` elements = `1.125` bytes/element, `-43.75%` vs FP16).
    #[serde(rename = "q8_0")]
    #[value(name = "q8_0", alias = "q8")]
    Q8_0,
    /// Walsh-Hadamard 4-bit Q4_0 (`20` bytes per `32` elements = `0.625` bytes/element, `-68.75%` vs FP16).
    #[serde(rename = "q4_0")]
    #[value(name = "q4_0", alias = "q4")]
    Q4_0,
    /// Uncompressed FP32 (`4` bytes/element).
    F32,
}

/// Which drafter proposes tokens for greedy speculative decoding. Output is the
/// same as plain greedy decoding; only speed changes. Models without a drafter
/// (all but qwen4exp today) decode plainly whatever the mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, clap::ValueEnum)]
pub enum DraftMode {
    /// Every drafter the model has (as `mtp+lookup`, or `lookup` without an MTP
    /// block), used only while drafting measures faster than plain decoding.
    #[default]
    Auto,
    /// Plain decoding.
    None,
    /// The model's MTP (`nextn`) block.
    Mtp,
    /// Continue a sequence already seen in the prompt or the output (no weights).
    Lookup,
    /// Lookup when the context has a match, else MTP.
    #[value(name = "mtp+lookup")]
    MtpLookup,
}

impl DraftMode {
    pub fn uses_mtp(self) -> bool {
        matches!(self, Self::Auto | Self::Mtp | Self::MtpLookup)
    }

    pub fn uses_lookup(self) -> bool {
        matches!(self, Self::Auto | Self::Lookup | Self::MtpLookup)
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct DraftOptions {
    pub mode: DraftMode,
    /// Most draft tokens per verification batch; None: the backend's default.
    pub tokens: Option<u32>,
    /// Draft only while it measures faster than plain decoding.
    pub adaptive: bool,
}

impl Default for DraftOptions {
    fn default() -> Self {
        Self {
            mode: DraftMode::Auto,
            tokens: None,
            adaptive: true,
        }
    }
}

/// Backing span loader for tiered SSD expert slots. The default implementation
/// delegates directly to [`crate::expert_io::ExpertReader`].
#[doc(hidden)]
pub trait ExpertSpanLoader: Send + Sync + 'static {
    fn read_many(&self, jobs: &mut [(crate::expert_io::ReadSpan, &mut [u8])]) -> Result<()>;
}

impl ExpertSpanLoader for crate::expert_io::ExpertReader {
    fn read_many(&self, jobs: &mut [(crate::expert_io::ReadSpan, &mut [u8])]) -> Result<()> {
        crate::expert_io::ExpertReader::read_many(self, jobs)
    }
}

/// Injectable factory constructing an [`ExpertSpanLoader`] for a set of GGUF shard paths.
#[doc(hidden)]
#[derive(Clone)]
pub struct ExpertLoaderFactory(
    pub Arc<dyn Fn(&[PathBuf]) -> Result<Arc<dyn ExpertSpanLoader>> + Send + Sync>,
);

impl std::fmt::Debug for ExpertLoaderFactory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ExpertLoaderFactory(..)")
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct CudaOptions {
    pub device: usize,
    /// Owned device buffers only, excluding driver/JIT overhead and host model loading.
    /// Default: no limit beyond free device memory minus the 2 GiB headroom.
    pub memory_limit_bytes: u64,
    /// Opt-in private directory for persistent, checksummed NVRTC output.
    pub kernel_cache_dir: Option<PathBuf>,
    pub matmul: CudaMatmul,
    /// KV cache storage precision (`Auto`, `F16`, `Q8_0`, `Q4_0`, `F32`).
    pub kv_cache: KvCacheType,
    /// Optional Quest 64-token page-sparse KV token budget (`>= 256`, rounded up to a
    /// multiple of 64; `None` = 100% dense attention).
    pub sparse_kv_tokens: Option<u32>,
    /// Opt-in bounded decode graph and token-only greedy generation.
    pub decode_graph: bool,
    /// Shrink the requested context to the largest one whose device buffers fit
    /// (ModelInfo::context_tokens reports it) instead of refusing to open.
    pub fit_context: bool,
    /// Opt-in: keep the last prompt's K/V on the device and resume the next
    /// prompt sharing its start at the latest prefill-chunk boundary before the
    /// divergence (greedy output unchanged; see `prefix`).
    pub prefix_cache: bool,
    /// Sequences held at once, each with the full context (see `slots`).
    pub slots: u32,
    /// Speculative drafting (see `DraftOptions`).
    pub draft: DraftOptions,
    /// Enable shared 16-token paged FP16 KV arena + zero-copy radix prefix sharing
    /// across `slots > 1` (`PALITO_NO_PAGED_KV=1` disables).
    pub paged_kv: bool,
    /// Optional VRAM fraction (`0.1..=0.9`) dedicated to the shared paged KV pool
    /// (implicitly enables `paged_kv`; default sizes the pool from `--context`).
    pub kv_pool_fraction: Option<f32>,
    /// Optional forced number of resident GPU layers (`None` = auto-fit all layers
    /// or auto-offload overflow layers across RAM/SSD via double-buffered PCIe streaming).
    pub gpu_layers: Option<usize>,
    /// Optional Living Model auto-tuning configuration (live telemetry, idle 1-bit
    /// quantization, zero-peak VRAM overlay loading, and surgical Vault auto-healing).
    pub auto_tune: Option<crate::autotune::AutoTuneConfig>,
    /// Internal RAM budget in bytes for tiered SSD MoE expert offloading (Task 6 adds `--ram-limit`).
    /// `None` keeps the all-in-RAM offload path unchanged.
    #[doc(hidden)]
    pub ram_limit_bytes: Option<u64>,
    /// Internal injectable span loader factory for testing SSD read error handling.
    #[doc(hidden)]
    #[serde(skip)]
    pub expert_loader: Option<ExpertLoaderFactory>,
}

impl Default for CudaOptions {
    fn default() -> Self {
        Self {
            device: 0,
            memory_limit_bytes: u64::MAX,
            kernel_cache_dir: None,
            matmul: CudaMatmul::F32,
            kv_cache: KvCacheType::Auto,
            sparse_kv_tokens: None,
            decode_graph: false,
            fit_context: false,
            prefix_cache: false,
            slots: 1,
            draft: DraftOptions::default(),
            paged_kv: false,
            kv_pool_fraction: None,
            gpu_layers: None,
            auto_tune: None,
            ram_limit_bytes: None,
            expert_loader: None,
        }
    }
}

const PINNED_STAGE_BYTES: usize = 16 << 20;

struct PinnedStageSlot {
    ptr: *mut u8,
    done: cudarc::driver::CudaEvent,
}

unsafe impl Send for PinnedStageSlot {}
unsafe impl Sync for PinnedStageSlot {}

impl Drop for PinnedStageSlot {
    fn drop(&mut self) {
        let _ = self.done.synchronize();
        if !self.ptr.is_null() {
            let _ = unsafe { sys::cuMemFreeHost(self.ptr.cast()) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Double-buffered 32 MiB pinned-host staging uploader that overlaps 8-thread parallel
/// `pread` + SWAR finite validation on CPU with asynchronous PCIe 5.0 HtoD DMA on GPU.
pub(super) struct DoublePinnedStaging {
    slots: Option<[PinnedStageSlot; 2]>,
    turn: usize,
    fallback: Vec<u8>,
}

impl DoublePinnedStaging {
    pub(super) fn new(stream: &Arc<CudaStream>) -> Self {
        let ctx = stream.context();
        let alloc_slot = || -> Option<PinnedStageSlot> {
            ctx.bind_to_thread().ok()?;
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            if unsafe { sys::cuMemAllocHost_v2(&mut ptr, PINNED_STAGE_BYTES) }
                != sys::CUresult::CUDA_SUCCESS
                || ptr.is_null()
            {
                return None;
            }
            let done = match ctx.new_event(Some(
                sys::CUevent_flags::CU_EVENT_DISABLE_TIMING,
            )) {
                Ok(ev) => ev,
                Err(_) => {
                    let _ = unsafe { sys::cuMemFreeHost(ptr) };
                    return None;
                }
            };
            Some(PinnedStageSlot {
                ptr: ptr.cast::<u8>(),
                done,
            })
        };
        let slots = alloc_slot().and_then(|s0| alloc_slot().map(|s1| [s0, s1]));
        Self {
            slots,
            turn: 0,
            fallback: Vec::new(),
        }
    }

    #[cfg(feature = "qtip-research")]
    pub(super) fn upload_host_slice<T: Copy + cudarc::driver::DeviceRepr>(
        &mut self,
        stream: &Arc<CudaStream>,
        src: &[T],
    ) -> Result<CudaSlice<T>> {
        let mut dev = unsafe { stream.alloc::<T>(src.len()) }.map_err(failure)?;
        let byte_len = std::mem::size_of_val(src);
        if byte_len == 0 {
            return Ok(dev);
        }
        if let Some(slots) = &mut self.slots
            && byte_len <= PINNED_STAGE_BYTES
        {
            let slot = &mut slots[self.turn & 1];
            self.turn += 1;
            slot.done.synchronize().map_err(failure)?;
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), slot.ptr, byte_len);
            }
            let staged = unsafe { std::slice::from_raw_parts(slot.ptr.cast::<T>(), src.len()) };
            {
                use cudarc::driver::DevicePtrMut;
                let (dst_ptr, _record_dst) = dev.device_ptr_mut(stream);
                stream.context().bind_to_thread().map_err(failure)?;
                unsafe { result::memcpy_htod_async(dst_ptr, staged, stream.cu_stream()) }
                    .map_err(failure)?;
            }
            slot.done.record(stream).map_err(failure)?;
            return Ok(dev);
        }
        stream.memcpy_htod(src, &mut dev).map_err(failure)?;
        Ok(dev)
    }

    pub(super) fn upload_bytes_async(
        &mut self,
        stream: &Arc<CudaStream>,
        src: &[u8],
    ) -> Result<CudaSlice<u8>> {
        #[cfg(feature = "qtip-research")]
        {
            self.upload_host_slice(stream, src)
        }
        #[cfg(not(feature = "qtip-research"))]
        {
            let mut dev = unsafe { stream.alloc::<u8>(src.len()) }.map_err(failure)?;
            if src.is_empty() {
                return Ok(dev);
            }
            if let Some(slots) = &mut self.slots
                && src.len() <= PINNED_STAGE_BYTES
            {
                let slot = &mut slots[self.turn & 1];
                self.turn += 1;
                slot.done.synchronize().map_err(failure)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), slot.ptr, src.len());
                }
                let staged = unsafe { std::slice::from_raw_parts(slot.ptr, src.len()) };
                {
                    use cudarc::driver::DevicePtrMut;
                    let (dst_ptr, _record_dst) = dev.device_ptr_mut(stream);
                    stream.context().bind_to_thread().map_err(failure)?;
                    unsafe { result::memcpy_htod_async(dst_ptr, staged, stream.cu_stream()) }
                        .map_err(failure)?;
                }
                slot.done.record(stream).map_err(failure)?;
                return Ok(dev);
            }
            stream.memcpy_htod(src, &mut dev).map_err(failure)?;
            Ok(dev)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn upload_file_slice_q6k_soa(
        &mut self,
        stream: &Arc<CudaStream>,
        file: &std::fs::File,
        offset: u64,
        length: usize,
        width: usize,
        rows: usize,
        name: &str,
        repack_fn: &CudaFunction,
        d_scratch: &mut CudaSlice<f32>,
    ) -> Result<CudaSlice<u8>> {
        const BLOCK_BYTES: usize = 210;
        let num_sb = (width / 256) as u64;
        let rows_u64 = rows as u64;
        let mut dev_bytes = unsafe { stream.alloc::<u8>(length) }.map_err(failure)?;
        if length == 0 {
            return Ok(dev_bytes);
        }
        let max_stage_bytes = (d_scratch.len() * 4).min(PINNED_STAGE_BYTES);
        let sb_per_chunk = (max_stage_bytes / BLOCK_BYTES).max(1);
        let chunk_max = sb_per_chunk * BLOCK_BYTES;
        let read_and_validate = |buf: &mut [u8], file_off: u64| -> Result<()> {
            #[cfg(unix)]
            {
                use rayon::prelude::*;
                use std::os::unix::fs::FileExt;
                let workers = rayon::current_num_threads().clamp(1, 16);
                let total_blocks = buf.len() / BLOCK_BYTES;
                if workers > 1 && buf.len() >= (512 << 10) && total_blocks >= workers * 16 {
                    let blocks_per_worker = total_blocks.div_ceil(workers);
                    let worker_bytes = blocks_per_worker * BLOCK_BYTES;
                    buf.par_chunks_mut(worker_bytes)
                        .enumerate()
                        .try_for_each(|(w_idx, sub)| -> Result<()> {
                            file.read_exact_at(sub, file_off + (w_idx * worker_bytes) as u64)?;
                            if !crate::gguf::all_finite_packed(14, sub, BLOCK_BYTES) {
                                return Err(Error::Invalid(format!(
                                    "GGUF: non-finite weights in {name}"
                                )));
                            }
                            Ok(())
                        })
                } else {
                    file.read_exact_at(buf, file_off)?;
                    if !crate::gguf::all_finite_packed(14, buf, BLOCK_BYTES) {
                        return Err(Error::Invalid(format!("GGUF: non-finite weights in {name}")));
                    }
                    Ok(())
                }
            }
            #[cfg(not(unix))]
            {
                use std::io::{Read, Seek, SeekFrom};
                let mut dup = file.try_clone()?;
                dup.seek(SeekFrom::Start(file_off))?;
                dup.read_exact(buf)?;
                if !crate::gguf::all_finite_packed(14, buf, BLOCK_BYTES) {
                    return Err(Error::Invalid(format!("GGUF: non-finite weights in {name}")));
                }
                Ok(())
            }
        };

        let mut copied = 0usize;
        while copied < length {
            let chunk_len = (length - copied).min(chunk_max);
            let chunk_sb = (chunk_len / BLOCK_BYTES) as i32;
            let sb_base = (copied / BLOCK_BYTES) as u64;
            if let Some(slots) = &mut self.slots {
                let slot = &mut slots[self.turn & 1];
                self.turn += 1;
                slot.done.synchronize().map_err(failure)?;
                let buf = unsafe { std::slice::from_raw_parts_mut(slot.ptr, chunk_len) };
                read_and_validate(buf, offset + copied as u64)?;
                {
                    use cudarc::driver::DevicePtrMut;
                    let (dst_ptr, _record_dst) = d_scratch.device_ptr_mut(stream);
                    stream.context().bind_to_thread().map_err(failure)?;
                    unsafe { result::memcpy_htod_async(dst_ptr, buf, stream.cu_stream()) }
                        .map_err(failure)?;
                }
                slot.done.record(stream).map_err(failure)?;
            } else {
                if self.fallback.len() < chunk_len {
                    self.fallback.resize(chunk_len, 0u8);
                }
                let buf = &mut self.fallback[..chunk_len];
                read_and_validate(buf, offset + copied as u64)?;
                {
                    use cudarc::driver::DevicePtrMut;
                    let (dst_ptr, _record_dst) = d_scratch.device_ptr_mut(stream);
                    stream.context().bind_to_thread().map_err(failure)?;
                    unsafe { result::memcpy_htod_async(dst_ptr, buf, stream.cu_stream()) }
                        .map_err(failure)?;
                }
                stream.synchronize().map_err(failure)?;
            }
            let d_src: &CudaSlice<f32> = &*d_scratch;
            let threads = 256u32;
            let blocks = ((chunk_sb as u32) * 8).div_ceil(threads);
            let cfg = LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = stream.launch_builder(repack_fn);
            args.arg(d_src);
            args.arg(&mut dev_bytes);
            args.arg(&num_sb);
            args.arg(&rows_u64);
            args.arg(&sb_base);
            args.arg(&chunk_sb);
            unsafe { args.launch(cfg) }.map_err(failure)?;
            copied += chunk_len;
        }
        Ok(dev_bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn upload_file_slice(
        &mut self,
        stream: &Arc<CudaStream>,
        file: &std::fs::File,
        offset: u64,
        length: usize,
        kind: Option<u32>,
        block_bytes: usize,
        name: &str,
    ) -> Result<CudaSlice<u8>> {
        // Pad large Q6_K tensors by 16 bytes so 16B-aligned `cp.async` loads on the final
        // 210-byte superblock never touch unmapped memory past the allocation end.
        let alloc_len = if kind == Some(14) && length >= (1 << 20) {
            length + 16
        } else {
            length
        };
        let mut dev_bytes = unsafe { stream.alloc::<u8>(alloc_len) }.map_err(failure)?;
        if length == 0 {
            return Ok(dev_bytes);
        }
        let block_bytes = block_bytes.max(1);
        let blocks_per_chunk = (PINNED_STAGE_BYTES / block_bytes).max(1);
        let chunk_max = blocks_per_chunk * block_bytes;

        let read_and_validate = |buf: &mut [u8], file_off: u64| -> Result<()> {
            #[cfg(unix)]
            {
                use rayon::prelude::*;
                use std::os::unix::fs::FileExt;
                if buf.len() >= (2 << 20) && (buf.len() / block_bytes) >= 8 {
                    let total_blocks = buf.len() / block_bytes;
                    let workers = 8usize;
                    let blocks_per_worker = total_blocks.div_ceil(workers);
                    let worker_bytes = blocks_per_worker * block_bytes;
                    buf.par_chunks_mut(worker_bytes)
                        .enumerate()
                        .try_for_each(|(w_idx, sub)| -> Result<()> {
                            let sub_off = file_off + (w_idx * worker_bytes) as u64;
                            file.read_exact_at(sub, sub_off)?;
                            if let Some(k) = kind
                                && !crate::gguf::all_finite_packed(k, sub, block_bytes)
                            {
                                return Err(Error::Invalid(format!(
                                    "GGUF: non-finite weights in {name}"
                                )));
                            }
                            Ok(())
                        })
                } else {
                    file.read_exact_at(buf, file_off)?;
                    if let Some(k) = kind
                        && !crate::gguf::all_finite_packed(k, buf, block_bytes)
                    {
                        return Err(Error::Invalid(format!("GGUF: non-finite weights in {name}")));
                    }
                    Ok(())
                }
            }
            #[cfg(not(unix))]
            {
                use std::io::{Read, Seek, SeekFrom};
                let mut dup = file.try_clone()?;
                dup.seek(SeekFrom::Start(file_off))?;
                dup.read_exact(buf)?;
                if let Some(k) = kind
                    && !crate::gguf::all_finite_packed(k, buf, block_bytes)
                {
                    return Err(Error::Invalid(format!("GGUF: non-finite weights in {name}")));
                }
                Ok(())
            }
        };

        if let Some(slots) = &mut self.slots {
            let mut copied = 0usize;
            while copied < length {
                let chunk_len = (length - copied).min(chunk_max);
                let slot = &mut slots[self.turn & 1];
                self.turn += 1;
                slot.done.synchronize().map_err(failure)?;
                let buf = unsafe { std::slice::from_raw_parts_mut(slot.ptr, chunk_len) };
                read_and_validate(buf, offset + copied as u64)?;
                {
                    use cudarc::driver::DevicePtrMut;
                    let mut view = dev_bytes.slice_mut(copied..copied + chunk_len);
                    let (dst_ptr, _record_dst) = view.device_ptr_mut(stream);
                    stream.context().bind_to_thread().map_err(failure)?;
                    unsafe { result::memcpy_htod_async(dst_ptr, buf, stream.cu_stream()) }
                        .map_err(failure)?;
                }
                slot.done.record(stream).map_err(failure)?;
                copied += chunk_len;
            }
            Ok(dev_bytes)
        } else {
            let cap = chunk_max.min(length.max(1));
            if self.fallback.len() < cap {
                self.fallback.resize(cap, 0u8);
            }
            let mut copied = 0usize;
            while copied < length {
                let chunk_len = (length - copied).min(chunk_max);
                let buf = &mut self.fallback[..chunk_len];
                read_and_validate(buf, offset + copied as u64)?;
                stream
                    .memcpy_htod(buf, &mut dev_bytes.slice_mut(copied..copied + chunk_len))
                    .map_err(failure)?;
                copied += chunk_len;
            }
            Ok(dev_bytes)
        }
    }

    #[cfg(feature = "qtip-research")]
    pub(super) fn upload_u32_slice(
        &mut self,
        stream: &Arc<CudaStream>,
        file: &std::fs::File,
        offset: u64,
        n_words: usize,
    ) -> Result<CudaSlice<u32>> {
        let mut dev_words = unsafe { stream.alloc::<u32>(n_words) }.map_err(failure)?;
        if n_words == 0 {
            return Ok(dev_words);
        }
        let max_words = (PINNED_STAGE_BYTES / 4).max(1);
        let read_words = |buf_u8: &mut [u8], file_off: u64| -> Result<()> {
            #[cfg(unix)]
            {
                use rayon::prelude::*;
                use std::os::unix::fs::FileExt;
                if buf_u8.len() >= (2 << 20) {
                    let sub_cap = (buf_u8.len().div_ceil(8) + 3) & !3;
                    buf_u8
                        .par_chunks_mut(sub_cap)
                        .enumerate()
                        .try_for_each(|(i, sub)| -> Result<()> {
                            let sub_off = file_off + (i * sub_cap) as u64;
                            file.read_exact_at(sub, sub_off)?;
                            Ok(())
                        })
                } else {
                    file.read_exact_at(buf_u8, file_off)?;
                    Ok(())
                }
            }
            #[cfg(not(unix))]
            {
                use std::io::{Read, Seek, SeekFrom};
                let mut dup = file.try_clone()?;
                dup.seek(SeekFrom::Start(file_off))?;
                dup.read_exact(buf_u8)?;
                Ok(())
            }
        };
        if let Some(slots) = &mut self.slots {
            let mut uploaded = 0usize;
            while uploaded < n_words {
                let chunk_words = (n_words - uploaded).min(max_words);
                let slot = &mut slots[self.turn & 1];
                self.turn += 1;
                slot.done.synchronize().map_err(failure)?;
                let buf_u8 = unsafe { std::slice::from_raw_parts_mut(slot.ptr, chunk_words * 4) };
                read_words(buf_u8, offset + (uploaded * 4) as u64)?;
                #[cfg(target_endian = "big")]
                for c in buf_u8.chunks_exact_mut(4) {
                    c.reverse();
                }
                let buf_u32 = unsafe {
                    std::slice::from_raw_parts(slot.ptr.cast::<u32>(), chunk_words)
                };
                {
                    use cudarc::driver::DevicePtrMut;
                    let mut view = dev_words.slice_mut(uploaded..uploaded + chunk_words);
                    let (dst_ptr, _record_dst) = view.device_ptr_mut(stream);
                    stream.context().bind_to_thread().map_err(failure)?;
                    unsafe { result::memcpy_htod_async(dst_ptr, buf_u32, stream.cu_stream()) }
                        .map_err(failure)?;
                }
                slot.done.record(stream).map_err(failure)?;
                uploaded += chunk_words;
            }
            Ok(dev_words)
        } else {
            let cap = (max_words.min(n_words)) * 4;
            if self.fallback.len() < cap {
                self.fallback.resize(cap, 0u8);
            }
            let mut uploaded = 0usize;
            while uploaded < n_words {
                let chunk_words = (n_words - uploaded).min(max_words);
                let buf_u8 = &mut self.fallback[..chunk_words * 4];
                read_words(buf_u8, offset + (uploaded * 4) as u64)?;
                let words: Vec<u32> = buf_u8
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                stream
                    .memcpy_htod(&words, &mut dev_words.slice_mut(uploaded..uploaded + chunk_words))
                    .map_err(failure)?;
                uploaded += chunk_words;
            }
            Ok(dev_words)
        }
    }
}

/// Returns unused stream-ordered memory pool tail capacity to the CUDA driver so
/// `nvidia-smi` reflects exact live device allocations rather than rounded pool slabs.
pub(super) fn trim_default_mempool(device: usize) {
    let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
    if unsafe { sys::cuDeviceGetDefaultMemPool(&mut pool, device as i32) }
        == sys::CUresult::CUDA_SUCCESS
        && !pool.is_null()
    {
        let _ = unsafe { sys::cuMemPoolTrimTo(pool, 0) };
    }
}

/// Zero-VRAM, zero-RSS host-deferred `token_embd.weight` gatherer for untied models
/// (`weights.output.is_some()`). Keeps a single 16 KiB (`width * 4` B) device-mapped
/// pinned row for zero-copy CUDA Graph decode and `pread`s rows on demand from page cache.
pub(super) struct DeferredEmbedding {
    file: std::fs::File,
    shared_file: Arc<std::sync::Mutex<std::fs::File>>,
    shared_path: Arc<PathBuf>,
    kind: u32,
    offset: u64,
    length: usize,
    width: usize,
    rows: usize,
    block_elems: usize,
    block_bytes: usize,
    row_bytes: usize,
    name: String,
    mapped_host_ptr: *mut f32,
    pub(super) mapped_dev_ptr: u64,
    raw_row: Vec<u8>,
    batch_f32: Vec<f32>,
}

unsafe impl Send for DeferredEmbedding {}
unsafe impl Sync for DeferredEmbedding {}

impl Drop for DeferredEmbedding {
    fn drop(&mut self) {
        if !self.mapped_host_ptr.is_null() {
            let _ = unsafe { sys::cuMemFreeHost(self.mapped_host_ptr.cast()) };
            self.mapped_host_ptr = std::ptr::null_mut();
        }
    }
}

impl DeferredEmbedding {
    fn try_from_tensor(tensor: &mut Tensor, ctx: &Arc<CudaContext>) -> Result<Option<Self>> {
        let Storage::DeferredPacked {
            file,
            path,
            kind,
            offset,
            length,
            name,
        } = &tensor.storage
        else {
            return Ok(None);
        };
        let width = tensor.dims[0];
        let rows = tensor.dims.get(1).copied().unwrap_or(1);
        let (block_elems, block_bytes, _) = crate::gguf::layout(*kind)?;
        if width == 0 || !width.is_multiple_of(block_elems) || rows == 0 {
            return Ok(None);
        }
        let row_bytes = (width / block_elems) * block_bytes;
        if row_bytes.saturating_mul(rows) != *length {
            return Ok(None);
        }
        let cloned = file
            .lock()
            .map_err(|_| failure("poisoned GGUF stream file lock"))?
            .try_clone()?;
        ctx.bind_to_thread().map_err(failure)?;
        let mut raw_ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let alloc_res = unsafe {
            sys::cuMemHostAlloc(
                &mut raw_ptr,
                width * std::mem::size_of::<f32>(),
                sys::CU_MEMHOSTALLOC_DEVICEMAP,
            )
        };
        if alloc_res != sys::CUresult::CUDA_SUCCESS || raw_ptr.is_null() {
            return Ok(None);
        }
        let mut dev_ptr: sys::CUdeviceptr = 0;
        let map_res = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev_ptr, raw_ptr, 0) };
        if map_res != sys::CUresult::CUDA_SUCCESS || dev_ptr == 0 {
            let _ = unsafe { sys::cuMemFreeHost(raw_ptr) };
            return Ok(None);
        }
        let out = Self {
            file: cloned,
            shared_file: Arc::clone(file),
            shared_path: Arc::clone(path),
            kind: *kind,
            offset: *offset,
            length: *length,
            width,
            rows,
            block_elems,
            block_bytes,
            row_bytes,
            name: name.clone(),
            mapped_host_ptr: raw_ptr.cast::<f32>(),
            mapped_dev_ptr: dev_ptr as u64,
            raw_row: vec![0u8; row_bytes],
            batch_f32: Vec::new(),
        };
        let dims = tensor.dims.clone();
        *tensor = Tensor::plt1_placeholder(&dims);
        Ok(Some(out))
    }

    pub(super) fn into_tensor(self) -> Tensor {
        Tensor {
            dims: vec![self.width, self.rows],
            storage: Storage::DeferredPacked {
                file: Arc::clone(&self.shared_file),
                path: Arc::clone(&self.shared_path),
                kind: self.kind,
                offset: self.offset,
                length: self.length,
                name: self.name.clone(),
            },
            accelerated: crate::kernels::avx2_available(),
            int8_kernels: false,
            block_elements: if self.kind == 0 {
                self.width * self.rows
            } else {
                self.block_elems
            },
        }
    }

    fn decode_row_bytes(
        kind: u32,
        block_elems: usize,
        block_bytes: usize,
        raw: &[u8],
        out: &mut [f32],
    ) {
        match kind {
            1 => {
                for (dst, b) in out.iter_mut().zip(raw.chunks_exact(2)) {
                    *dst = half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
                }
            }
            30 => {
                for (dst, b) in out.iter_mut().zip(raw.chunks_exact(2)) {
                    *dst = f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16);
                }
            }
            0 => {
                for (dst, b) in out.iter_mut().zip(raw.chunks_exact(4)) {
                    *dst = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            }
            _ => {
                for (inp, dst) in raw
                    .chunks_exact(block_bytes)
                    .zip(out.chunks_exact_mut(block_elems))
                {
                    crate::gguf::decode(kind, inp, dst);
                }
            }
        }
    }

    pub(super) fn stage_decode_token(&mut self, token: i32) -> Result<()> {
        if token < 0 || (token as usize) >= self.rows {
            return Err(invalid("token id out of embedding vocabulary range"));
        }
        let file_off = self.offset + (token as u64) * (self.row_bytes as u64);
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(&mut self.raw_row, file_off)?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            self.file.seek(SeekFrom::Start(file_off))?;
            self.file.read_exact(&mut self.raw_row)?;
        }
        let dst = unsafe { std::slice::from_raw_parts_mut(self.mapped_host_ptr, self.width) };
        Self::decode_row_bytes(self.kind, self.block_elems, self.block_bytes, &self.raw_row, dst);
        if dst.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid(format!(
                "GGUF: non-finite weights in {}",
                self.name
            )));
        }
        Ok(())
    }

    pub(super) fn upload_batch(
        &mut self,
        stream: &Arc<CudaStream>,
        tokens: &[i32],
        dst_x: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let total = tokens.len() * self.width;
        if total == 0 {
            return Ok(());
        }
        for &tok in tokens {
            if tok < 0 || (tok as usize) >= self.rows {
                return Err(invalid("token id out of embedding vocabulary range"));
            }
        }
        if self.batch_f32.len() < total {
            self.batch_f32.resize(total, 0.0f32);
        }
        let width = self.width;
        let row_bytes = self.row_bytes;
        let base_off = self.offset;
        let kind = self.kind;
        let block_elems = self.block_elems;
        let block_bytes = self.block_bytes;
        let file = &self.file;
        let name = &self.name;
        let out_all = &mut self.batch_f32[..total];

        #[cfg(unix)]
        if tokens.len() >= 64 {
            use rayon::prelude::*;
            use std::os::unix::fs::FileExt;
            let chunk_toks = tokens.len().div_ceil(8).max(1);
            tokens
                .par_chunks(chunk_toks)
                .zip(out_all.par_chunks_mut(chunk_toks * width))
                .try_for_each(|(tok_sub, out_sub)| -> Result<()> {
                    let mut raw = vec![0u8; row_bytes];
                    for (&tok, dst) in tok_sub.iter().zip(out_sub.chunks_exact_mut(width)) {
                        let off = base_off + (tok as u64) * (row_bytes as u64);
                        file.read_exact_at(&mut raw, off)?;
                        Self::decode_row_bytes(kind, block_elems, block_bytes, &raw, dst);
                        if dst.iter().any(|v| !v.is_finite()) {
                            return Err(Error::Invalid(format!(
                                "GGUF: non-finite weights in {name}"
                            )));
                        }
                    }
                    Ok(())
                })?;
        } else {
            use std::os::unix::fs::FileExt;
            for (&tok, dst) in tokens.iter().zip(out_all.chunks_exact_mut(width)) {
                let off = base_off + (tok as u64) * (row_bytes as u64);
                file.read_exact_at(&mut self.raw_row, off)?;
                Self::decode_row_bytes(kind, block_elems, block_bytes, &self.raw_row, dst);
                if dst.iter().any(|v| !v.is_finite()) {
                    return Err(Error::Invalid(format!(
                        "GGUF: non-finite weights in {name}"
                    )));
                }
            }
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            for (&tok, dst) in tokens.iter().zip(out_all.chunks_exact_mut(width)) {
                let off = base_off + (tok as u64) * (row_bytes as u64);
                self.file.seek(SeekFrom::Start(off))?;
                self.file.read_exact(&mut self.raw_row)?;
                Self::decode_row_bytes(kind, block_elems, block_bytes, &self.raw_row, dst);
                if dst.iter().any(|v| !v.is_finite()) {
                    return Err(Error::Invalid(format!(
                        "GGUF: non-finite weights in {name}"
                    )));
                }
            }
        }
        stream
            .memcpy_htod(&self.batch_f32[..total], &mut dst_x.slice_mut(0..total))
            .map_err(failure)?;
        if self.batch_f32.capacity() > (1 << 20) {
            self.batch_f32 = Vec::new();
        }
        Ok(())
    }
}

pub(super) struct DeviceTensor {
    pub(super) bytes: CudaSlice<u8>,
    pub(super) kind: i32,
    pub(super) width: i32,
    pub(super) rows: i32,
    #[cfg(feature = "qtip-research")]
    qtip: Option<qtip::QtipTensor>,
}

impl DeviceTensor {
    pub(super) fn upload(tensor: Tensor, stream: &Arc<CudaStream>) -> Result<Self> {
        let mut uploader = DoublePinnedStaging::new(stream);
        Self::upload_with_pinned(tensor, stream, &mut uploader, None)
    }

    pub(super) fn placeholder(stream: &Arc<CudaStream>) -> Result<Self> {
        Ok(Self {
            bytes: stream.alloc_zeros::<u8>(4).map_err(failure)?,
            kind: 0,
            width: 0,
            rows: 0,
            #[cfg(feature = "qtip-research")]
            qtip: None,
        })
    }

    fn upload_with_staging(
        tensor: Tensor,
        stream: &Arc<CudaStream>,
        staging: &mut Vec<u8>,
    ) -> Result<Self> {
        use std::io::{Read, Seek, SeekFrom};
        let width = tensor.dims[0];
        let rows = tensor.dims.get(1).copied().unwrap_or(1);
        match tensor.storage {
            Storage::DeferredPacked {
                file,
                kind,
                offset,
                length,
                name,
                ..
            } => {
                if kind == crate::gguf::NVFP4_KIND || kind == crate::gguf::FP8_BLOCK128_KIND {
                    let mut raw = vec![0u8; length];
                    let mut f = file
                        .lock()
                        .map_err(|_| failure("poisoned GGUF stream file lock"))?;
                    f.seek(SeekFrom::Start(offset))?;
                    f.read_exact(&mut raw)?;
                    drop(f);
                    return Self::upload_in_memory(
                        Storage::Packed { kind, bytes: raw },
                        width,
                        rows,
                        stream,
                    );
                }
                let (_, block_bytes, _) = crate::gguf::layout(kind)?;
                let blocks_per_chunk = ((8usize << 20) / block_bytes).max(1);
                let chunk_cap = (blocks_per_chunk * block_bytes).min(length.max(1));
                if staging.len() < chunk_cap {
                    staging.resize(chunk_cap, 0u8);
                }
                let mut dev_bytes = unsafe { stream.alloc::<u8>(length) }.map_err(failure)?;
                let mut f = file
                    .lock()
                    .map_err(|_| failure("poisoned GGUF stream file lock"))?;
                f.seek(SeekFrom::Start(offset))?;
                let mut copied = 0usize;
                while copied < length {
                    let chunk_len = (length - copied).min(blocks_per_chunk * block_bytes);
                    let buf = &mut staging[..chunk_len];
                    f.read_exact(buf)?;
                    if !crate::gguf::all_finite_packed(kind, buf, block_bytes) {
                        return Err(Error::Invalid(format!("GGUF: non-finite weights in {name}")));
                    }
                    stream
                        .memcpy_htod(buf, &mut dev_bytes.slice_mut(copied..copied + chunk_len))
                        .map_err(failure)?;
                    copied += chunk_len;
                }
                Ok(Self {
                    bytes: dev_bytes,
                    kind: kind as i32,
                    width: width as i32,
                    rows: rows as i32,
                    #[cfg(feature = "qtip-research")]
                    qtip: None,
                })
            }
            other => Self::upload_in_memory(other, width, rows, stream),
        }
    }

    fn upload_with_pinned(
        tensor: Tensor,
        stream: &Arc<CudaStream>,
        staging: &mut DoublePinnedStaging,
        repack_q6k: Option<(&CudaFunction, &mut CudaSlice<f32>)>,
    ) -> Result<Self> {
        let width = tensor.dims[0];
        let rows = tensor.dims.get(1).copied().unwrap_or(1);
        let is_2d_proj = tensor.dims.len() == 2 && rows > 1;
        match tensor.storage {
            Storage::DeferredPacked {
                file,
                kind,
                offset,
                length,
                name,
                ..
            } => {
                let (_, block_bytes, _) = crate::gguf::layout(kind)?;
                let f = file
                    .lock()
                    .map_err(|_| failure("poisoned GGUF stream file lock"))?;
                if kind == 14
                    && is_2d_proj
                    && width >= 256
                    && width % 256 == 0
                    && name != "token_embd.weight"
                    && name != "position_embd.weight"
                    && length == rows * (width / 256) * 210
                    && let Some((repack_fn, d_scratch)) = repack_q6k
                {
                    let dev_bytes = staging.upload_file_slice_q6k_soa(
                        stream, &f, offset, length, width, rows, &name, repack_fn, d_scratch,
                    )?;
                    drop(f);
                    return Ok(Self {
                        bytes: dev_bytes,
                        kind: 140,
                        width: width as i32,
                        rows: rows as i32,
                        #[cfg(feature = "qtip-research")]
                        qtip: None,
                    });
                }
                if kind == crate::gguf::NVFP4_KIND || kind == crate::gguf::FP8_BLOCK128_KIND {
                    use std::io::{Read, Seek, SeekFrom};
                    let mut raw = vec![0u8; length];
                    let mut reader = &*f;
                    reader.seek(SeekFrom::Start(offset))?;
                    reader.read_exact(&mut raw)?;
                    drop(f);
                    let storage = Storage::Packed { kind, bytes: raw };
                    return Self::upload_in_memory(storage, width, rows, stream);
                }
                let dev_bytes = staging.upload_file_slice(
                    stream,
                    &f,
                    offset,
                    length,
                    Some(kind),
                    block_bytes,
                    &name,
                )?;
                drop(f);
                Ok(Self {
                    bytes: dev_bytes,
                    kind: kind as i32,
                    width: width as i32,
                    rows: rows as i32,
                    #[cfg(feature = "qtip-research")]
                    qtip: None,
                })
            }
            Storage::F32(values) => {
                #[cfg(target_endian = "little")]
                let dev_bytes = {
                    // SAFETY: f32 is 4 bytes with no padding; `upload_bytes_async` copies into
                    // pinned staging before returning so `values` need not outlive DMA.
                    let raw = unsafe {
                        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4)
                    };
                    staging.upload_bytes_async(stream, raw)?
                };
                #[cfg(target_endian = "big")]
                let dev_bytes = {
                    let raw: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
                    staging.upload_bytes_async(stream, &raw)?
                };
                Ok(Self {
                    bytes: dev_bytes,
                    kind: 0,
                    width: width as i32,
                    rows: rows as i32,
                    #[cfg(feature = "qtip-research")]
                    qtip: None,
                })
            }
            other => Self::upload_in_memory(other, width, rows, stream),
        }
    }

    fn upload_in_memory(
        storage: Storage,
        width: usize,
        rows: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        match storage {
            Storage::DeferredPacked { .. } => unreachable!(),
            Storage::F32(values) => {
                #[cfg(target_endian = "little")]
                let dev_bytes = {
                    // SAFETY: f32 is 4 bytes with no padding; `values` lives across `clone_htod`.
                    let raw = unsafe {
                        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4)
                    };
                    stream.clone_htod(raw).map_err(failure)?
                };
                #[cfg(target_endian = "big")]
                let dev_bytes = {
                    let raw: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
                    stream.clone_htod(&raw).map_err(failure)?
                };
                Ok(Self {
                    bytes: dev_bytes,
                    kind: 0,
                    width: width as i32,
                    rows: rows as i32,
                    #[cfg(feature = "qtip-research")]
                    qtip: None,
                })
            }
            Storage::Packed { kind, bytes } => {
                let bytes = if kind == crate::gguf::NVFP4_KIND {
                    crate::nvfp4::superblocks_to_planes(&bytes, width, rows)?
                } else if kind == crate::gguf::FP8_BLOCK128_KIND {
                    crate::fp8::superblocks_to_planes(&bytes, width, rows)?
                } else {
                    bytes
                };
                #[cfg(feature = "qtip-research")]
                let mut bytes = bytes;
                #[cfg(feature = "qtip-research")]
                let qtip = crate::gguf::qtip_symbol_bits(kind)
                    .map(|_| qtip::QtipTensor::upload(&mut bytes, kind, width, rows, stream))
                    .transpose()?;
                Ok(Self {
                    bytes: stream.clone_htod(&bytes).map_err(failure)?,
                    kind: kind as i32,
                    width: width as i32,
                    rows: rows as i32,
                    #[cfg(feature = "qtip-research")]
                    qtip,
                })
            }
        }
    }

    /// Whether this projection is QTIP3 or QTIP2 (always false without the feature).
    fn is_qtip(&self) -> bool {
        cfg!(feature = "qtip-research") && matches!(self.kind, 200 | 201)
    }
}

fn tensor_packed_bytes(t: &Tensor) -> u64 {
    match &t.storage {
        Storage::F32(v) => (v.len() * 4) as u64,
        Storage::Packed { bytes, .. } => bytes.len() as u64,
        Storage::DeferredPacked { length, .. } => *length as u64,
    }
}

fn layer_matrix_bytes(layer: &crate::transformer::Layer<Tensor>) -> u64 {
    tensor_packed_bytes(&layer.q)
        + tensor_packed_bytes(&layer.k)
        + tensor_packed_bytes(&layer.v)
        + tensor_packed_bytes(&layer.output)
        + layer.gate.as_ref().map_or(0, tensor_packed_bytes)
        + tensor_packed_bytes(&layer.up)
        + tensor_packed_bytes(&layer.down)
}

fn extract_tensor_bytes(t: &Tensor) -> Result<(u32, Vec<u8>)> {
    use std::io::{Read, Seek, SeekFrom};
    match &t.storage {
        Storage::F32(v) => {
            let mut out = Vec::with_capacity(v.len() * 4);
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            Ok((0, out))
        }
        Storage::Packed { kind, bytes } => Ok((*kind, bytes.clone())),
        Storage::DeferredPacked {
            file,
            kind,
            offset,
            length,
            ..
        } => {
            let mut out = vec![0u8; *length];
            let mut f = file
                .lock()
                .map_err(|_| failure("poisoned GGUF stream file lock"))?;
            f.seek(SeekFrom::Start(*offset))?;
            f.read_exact(&mut out)?;
            Ok((*kind, out))
        }
    }
}

struct OffloadedLayerNorms {
    norm: Option<DeviceTensor>,
    qkv_bias: Option<[DeviceTensor; 3]>,
    q_norm: Option<DeviceTensor>,
    k_norm: Option<DeviceTensor>,
    ffn_norm: Option<DeviceTensor>,
    post_norms: Option<[DeviceTensor; 2]>,
    affine: Option<crate::transformer::AffineLayer<DeviceTensor>>,
}

/// Double-buffered PCIe dense layer streamer (VRAM resident `0..gpu_layers`,
/// Pinned/Pageable RAM or SSD for `gpu_layers..total_layers`).
struct DenseLayerOffload {
    gpu_layers: usize,
    total_layers: usize,
    staging: [crate::transformer::Layer<DeviceTensor>; 2],
    slabs: Vec<layer_offload::OffloadedLayerSlab>,
    norms: Vec<Option<OffloadedLayerNorms>>,
    bound_rel: [Option<usize>; 2],
    dma_stream: Arc<CudaStream>,
    dma_done: [cudarc::driver::CudaEvent; 2],
    compute_done: [cudarc::driver::CudaEvent; 2],
    slot_used: [bool; 2],
    bounce_host: [layer_offload::HostSlabBacking; 2],
}

impl DenseLayerOffload {
    fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        gpu_layers: usize,
        ram_layers: usize,
        offloaded: Vec<crate::transformer::Layer<Tensor>>,
    ) -> Result<Self> {
        let total_layers = gpu_layers + offloaded.len();
        let first = offloaded
            .first()
            .ok_or_else(|| invalid("DenseLayerOffload requires at least one offloaded layer"))?;

        let max_mat_bytes = |f: fn(&crate::transformer::Layer<Tensor>) -> &Tensor| -> usize {
            offloaded
                .iter()
                .map(|l| tensor_packed_bytes(f(l)) as usize)
                .max()
                .unwrap_or(1)
        };
        let alloc_max = |t: &Tensor, max_len: usize| -> Result<DeviceTensor> {
            let width = t.dims[0];
            let rows = t.dims.get(1).copied().unwrap_or(1);
            let kind = match &t.storage {
                Storage::F32(_) => 0i32,
                Storage::Packed { kind, .. } | Storage::DeferredPacked { kind, .. } => *kind as i32,
            };
            Ok(DeviceTensor {
                bytes: stream.alloc_zeros::<u8>(max_len.max(1)).map_err(failure)?,
                kind,
                width: width as i32,
                rows: rows as i32,
                #[cfg(feature = "qtip-research")]
                qtip: None,
            })
        };
        let max_q = max_mat_bytes(|l| &l.q);
        let max_k = max_mat_bytes(|l| &l.k);
        let max_v = max_mat_bytes(|l| &l.v);
        let max_o = max_mat_bytes(|l| &l.output);
        let max_g = offloaded
            .iter()
            .filter_map(|l| l.gate.as_ref().map(|g| tensor_packed_bytes(g) as usize))
            .max()
            .unwrap_or(1);
        let max_u = max_mat_bytes(|l| &l.up);
        let max_d = max_mat_bytes(|l| &l.down);

        let alloc_layer_slot = || -> Result<crate::transformer::Layer<DeviceTensor>> {
            Ok(crate::transformer::Layer {
                norm: None,
                q: alloc_max(&first.q, max_q)?,
                k: alloc_max(&first.k, max_k)?,
                v: alloc_max(&first.v, max_v)?,
                qkv_bias: None,
                output: alloc_max(&first.output, max_o)?,
                q_norm: None,
                k_norm: None,
                ffn_norm: None,
                router: None,
                gate: first
                    .gate
                    .as_ref()
                    .map(|g| alloc_max(g, max_g))
                    .transpose()?,
                up: alloc_max(&first.up, max_u)?,
                down: alloc_max(&first.down, max_d)?,
                post_norms: None,
                affine: None,
            })
        };
        let staging = [alloc_layer_slot()?, alloc_layer_slot()?];

        let mut slabs = Vec::with_capacity(offloaded.len());
        let mut norms = Vec::with_capacity(offloaded.len());
        let mut max_slab_bytes = 0usize;

        for (i, layer) in offloaded.into_iter().enumerate() {
            let up_small = |t: Tensor| DeviceTensor::upload(t, stream);
            let small = OffloadedLayerNorms {
                norm: layer.norm.map(&up_small).transpose()?,
                qkv_bias: match layer.qkv_bias {
                    Some([a, b, c]) => Some([up_small(a)?, up_small(b)?, up_small(c)?]),
                    None => None,
                },
                q_norm: layer.q_norm.map(&up_small).transpose()?,
                k_norm: layer.k_norm.map(&up_small).transpose()?,
                ffn_norm: layer.ffn_norm.map(&up_small).transpose()?,
                post_norms: match layer.post_norms {
                    Some([a, b]) => Some([up_small(a)?, up_small(b)?]),
                    None => None,
                },
                affine: match layer.affine {
                    Some(a) => Some(crate::transformer::AffineLayer {
                        norm: up_small(a.norm)?,
                        attention: up_small(a.attention)?,
                        ffn_norm: up_small(a.ffn_norm)?,
                        up: up_small(a.up)?,
                        down: up_small(a.down)?,
                    }),
                    None => None,
                },
            };
            norms.push(Some(small));

            let mut mats: Vec<Tensor> = Vec::with_capacity(7);
            mats.push(layer.q);
            mats.push(layer.k);
            mats.push(layer.v);
            mats.push(layer.output);
            if let Some(g) = layer.gate {
                mats.push(g);
            }
            mats.push(layer.up);
            mats.push(layer.down);

            let dims_kinds: Vec<(usize, u32)> = mats
                .iter()
                .map(|t| {
                    let kind = match &t.storage {
                        Storage::F32(_) => 0,
                        Storage::Packed { kind, .. } | Storage::DeferredPacked { kind, .. } => {
                            *kind
                        }
                    };
                    (tensor_packed_bytes(t) as usize, kind)
                })
                .collect();
            let layout = layer_offload::build_layer_slab_layout(&dims_kinds, 256);
            max_slab_bytes = max_slab_bytes.max(layout.total_bytes);

            let all_deferred = mats
                .iter()
                .all(|t| matches!(t.storage, Storage::DeferredPacked { .. }));
            let slab = if i >= ram_layers && all_deferred {
                let sources = mats
                    .into_iter()
                    .map(|t| match t.storage {
                        Storage::DeferredPacked {
                            file,
                            offset,
                            length,
                            ..
                        } => layer_offload::SsdMatrixSource {
                            file,
                            file_offset: offset,
                            len: length,
                        },
                        _ => unreachable!(),
                    })
                    .collect();
                layer_offload::OffloadedLayerSlab::from_ssd(layout, sources)
            } else {
                let mut buf = vec![0u8; layout.total_bytes];
                for (span, t) in layout.spans.iter().zip(mats.into_iter()) {
                    let (_, bytes) = extract_tensor_bytes(&t)?;
                    buf[span.offset..span.offset + span.len].copy_from_slice(&bytes);
                }
                layer_offload::OffloadedLayerSlab::from_ram_bytes(layout, buf, i < ram_layers)
            };
            slabs.push(slab);
        }

        let dma_stream = ctx
            .new_stream()
            .map_err(|e| Error::Backend(format!("layer_offload dma_stream: {e}")))?;
        let flags = Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING);
        let mk_ev = || -> Result<cudarc::driver::CudaEvent> {
            ctx.new_event(flags)
                .map_err(|e| Error::Backend(format!("layer_offload event: {e}")))
        };
        let dma_done = [mk_ev()?, mk_ev()?];
        let compute_done = [mk_ev()?, mk_ev()?];
        let needs_bounce = slabs
            .iter()
            .any(|s| matches!(s.backing, layer_offload::HostSlabBacking::Ssd { .. }));
        let bounce_len = if needs_bounce { max_slab_bytes } else { 0 };
        let bounce_host = [
            layer_offload::HostSlabBacking::alloc_host(bounce_len, true),
            layer_offload::HostSlabBacking::alloc_host(bounce_len, true),
        ];

        Ok(Self {
            gpu_layers,
            total_layers,
            staging,
            slabs,
            norms,
            bound_rel: [None, None],
            dma_stream,
            dma_done,
            compute_done,
            slot_used: [false, false],
            bounce_host,
        })
    }

    fn prefetch_layer(&mut self, layer_idx: usize) -> Result<()> {
        let rel = layer_idx
            .checked_sub(self.gpu_layers)
            .ok_or_else(|| invalid("prefetch_layer called for resident layer"))?;
        let slab = &self.slabs[rel];
        let slot = rel % 2;

        if self.slot_used[slot] {
            self.dma_stream
                .wait(&self.compute_done[slot])
                .map_err(failure)?;
        }

        let base_ptr: *const u8 = match &slab.backing {
            layer_offload::HostSlabBacking::Pinned { ptr, .. } => *ptr,
            layer_offload::HostSlabBacking::Pageable(v) => v.as_ptr(),
            layer_offload::HostSlabBacking::Ssd { .. } => {
                if self.slot_used[slot] {
                    self.dma_done[slot].synchronize().map_err(failure)?;
                }
                let dst = self.bounce_host[slot]
                    .as_mut_slice()
                    .ok_or_else(|| invalid("bounce buffer missing"))?;
                slab.copy_into_host_buf(dst)?;
                dst.as_ptr()
            }
        };

        let st = &self.staging[slot];
        let mut dsts: Vec<&CudaSlice<u8>> = Vec::with_capacity(7);
        dsts.push(&st.q.bytes);
        dsts.push(&st.k.bytes);
        dsts.push(&st.v.bytes);
        dsts.push(&st.output.bytes);
        if let Some(g) = &st.gate {
            dsts.push(&g.bytes);
        }
        dsts.push(&st.up.bytes);
        dsts.push(&st.down.bytes);

        use cudarc::driver::DevicePtr;
        for (span, dst_slice) in slab.layout.spans.iter().zip(dsts.into_iter()) {
            let (dst_ptr, _g) = dst_slice.device_ptr(&self.dma_stream);
            let src_ptr = unsafe { base_ptr.add(span.offset) }.cast::<std::ffi::c_void>();
            let status = unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    dst_ptr,
                    src_ptr,
                    span.len,
                    self.dma_stream.cu_stream(),
                )
            };
            if status != sys::cudaError_enum::CUDA_SUCCESS {
                return Err(Error::Backend(format!(
                    "layer_offload H2D failed: {status:?}"
                )));
            }
        }
        self.dma_done[slot].record(&self.dma_stream).map_err(failure)?;
        Ok(())
    }

    fn bind_layer(&mut self, layer_idx: usize, compute_stream: &CudaStream) -> Result<()> {
        let rel = layer_idx - self.gpu_layers;
        let slot = rel % 2;
        compute_stream.wait(&self.dma_done[slot]).map_err(failure)?;
        if self.bound_rel[slot] != Some(rel) {
            if let Some(prev) = self.bound_rel[slot].take() {
                let st = &mut self.staging[slot];
                self.norms[prev] = Some(OffloadedLayerNorms {
                    norm: st.norm.take(),
                    qkv_bias: st.qkv_bias.take(),
                    q_norm: st.q_norm.take(),
                    k_norm: st.k_norm.take(),
                    ffn_norm: st.ffn_norm.take(),
                    post_norms: st.post_norms.take(),
                    affine: st.affine.take(),
                });
            }
            if let Some(small) = self.norms[rel].take() {
                let st = &mut self.staging[slot];
                st.norm = small.norm;
                st.qkv_bias = small.qkv_bias;
                st.q_norm = small.q_norm;
                st.k_norm = small.k_norm;
                st.ffn_norm = small.ffn_norm;
                st.post_norms = small.post_norms;
                st.affine = small.affine;
            }
            // Update per-matrix quant kind for layers with mixed quants (e.g. Q4_K + Q6_K).
            let spans = &self.slabs[rel].layout.spans;
            let st = &mut self.staging[slot];
            let mut si = 0usize;
            st.q.kind = spans[si].kind as i32; si += 1;
            st.k.kind = spans[si].kind as i32; si += 1;
            st.v.kind = spans[si].kind as i32; si += 1;
            st.output.kind = spans[si].kind as i32; si += 1;
            if let Some(g) = &mut st.gate {
                g.kind = spans[si].kind as i32; si += 1;
            }
            st.up.kind = spans[si].kind as i32; si += 1;
            st.down.kind = spans[si].kind as i32;
            self.bound_rel[slot] = Some(rel);
        }
        Ok(())
    }

    fn bound_layer(&self, layer_idx: usize) -> &crate::transformer::Layer<DeviceTensor> {
        let slot = (layer_idx - self.gpu_layers) % 2;
        &self.staging[slot]
    }

    fn mark_layer_done(&mut self, layer_idx: usize, compute_stream: &CudaStream) -> Result<()> {
        let slot = (layer_idx - self.gpu_layers) % 2;
        self.compute_done[slot]
            .record(compute_stream)
            .map_err(failure)?;
        self.slot_used[slot] = true;
        Ok(())
    }
}

struct Workspace {
    x: CudaSlice<f32>,
    normalized: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    attended: CudaSlice<f32>,
    projected: CudaSlice<f32>,
    gate: CudaSlice<f32>,
    up: CudaSlice<f32>,
    down: CudaSlice<f32>,
    scores: CudaSlice<f32>,
    router: CudaSlice<f32>,
    ids: CudaSlice<i32>,
    probabilities: CudaSlice<f32>,
    status: CudaSlice<i32>,
    logits: CudaSlice<f32>,
    batch_logits: Option<CudaSlice<f32>>,
    batch_tokens: Option<CudaSlice<i32>>,
    tree_pos: Option<CudaSlice<i32>>,
    tree_mask: Option<CudaSlice<u64>>,
    tokens: Option<CudaSlice<i32>>,
    groups: Option<CudaSlice<i32>>,
    /// int8-fast mixed expert tiles: (slots, element offset) of the 128-, 64- and
    /// 32-assignment descriptor regions in `groups` (group_experts_mixed).
    group_mix: Option<[(u32, usize); 3]>,
    group_counts: Option<CudaSlice<i32>>,
    residual_int8: Option<ResidualWorkspace>,
    residual_mma3: Option<PreciseWorkspace>,
    attention_partials: Option<CudaSlice<f32>>,
    /// FP16 hi/lo K/V planes for attention_prefill_mma_half (int8-prefill).
    attention_half: Option<CudaSlice<u16>>,
    /// Selected 64-token page indices `[kv_heads][budget_pages]` for Quest sparse attention.
    quest_pages: Option<CudaSlice<i32>>,
    /// Per-page GQA upper-bound scores `[kv_heads][1024]` for multi-CTA Quest scoring.
    quest_scores: Option<CudaSlice<f32>>,
    /// 40-byte-per-32-element Q8_1 activation buffer for Int8Fast dp4a Q8_0/Q2_0 decode.
    decode_q8: Option<CudaSlice<u8>>,
    /// Native FP8 E4M3FN online 1x128 activation codes `[batch * max_in_width]` (allocated only when `has_fp8`).
    fp8_q: Option<CudaSlice<u8>>,
    /// Native FP8 E4M3FN online 1x128 activation scales `[batch * max_in_width / 128]` (allocated only when `has_fp8`).
    fp8_scales: Option<CudaSlice<f32>>,
    /// 4-way Split-K partials `[4 * MAX_ROWS * max_splitk_rows]` for multi-slot FP8 decode (allocated only when `has_fp8`).
    fp8_splitk_partials: Option<CudaSlice<f32>>,
}

const QUEST_PAGE_TOKENS: u32 = 64;
const QUEST_SCORE_SPLITS: u32 = 16;

fn normalize_sparse_kv_tokens(budget: Option<u32>) -> Result<Option<u32>> {
    match budget {
        None => Ok(None),
        Some(n) => {
            if !(256..=65536).contains(&n) {
                return Err(invalid("--sparse-kv must be between 256 and 65536 tokens"));
            }
            Ok(Some(n.div_ceil(QUEST_PAGE_TOKENS) * QUEST_PAGE_TOKENS))
        }
    }
}

struct ResidualWorkspace {
    q0: CudaSlice<i8>,
    q1: CudaSlice<i8>,
    scales: CudaSlice<f32>,
    sums: CudaSlice<i32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResidualFormat {
    /// residual_quantize32_precise3: three s8 planes.
    Three,
    /// quantize32_residual_pair: S16 pair with an integer factor.
    Pair,
    /// quantize32_q8: one s8 plane (int8-fast).
    Single,
}

struct PreciseWorkspace {
    values: CudaSlice<i8>,
    scales: CudaSlice<f32>,
    sums: CudaSlice<i32>,
    /// Activation format of the current contents; set by prepare_residual, read by
    /// the MMQ launch.
    format: ResidualFormat,
}

fn residual_workspace_elements(spec: &Spec, matmul: CudaMatmul) -> Result<usize> {
    if matmul.residual_components() == 0 || prefill_capacity(spec) < matmul.residual_min_tokens() {
        return Ok(0);
    }
    if !spec.info.tensor_types.is_empty()
        && !spec
            .info
            .tensor_types
            .iter()
            .any(|k| matches!(k.as_str(), "Q4_K" | "Q5_K" | "Q6_K" | "Q8_0"))
    {
        return Ok(0);
    }
    let sizes = workspace_sizes(spec, matmul)?;
    let largest = sizes[0].max(sizes[2]).max(sizes[7]);
    let planes = if matmul.integer_mma() {
        matmul.residual_components().max(1)
    } else {
        1
    };
    largest
        .checked_add(31)
        .map(|n| n / 32 * 32)
        .filter(|&n| n <= i32::MAX as usize / planes)
        .ok_or_else(|| invalid("residual INT8 workspace exceeds CUDA indexing"))
}

fn residual_workspace_bytes(spec: &Spec, matmul: CudaMatmul) -> Result<u64> {
    let count = residual_workspace_elements(spec, matmul)? as u64;
    let components = matmul.residual_components() as u64;
    count
        .checked_mul(components)
        .and_then(|n| n.checked_add(count / 32 * components * 8))
        .ok_or_else(|| invalid("residual INT8 workspace byte overflow"))
}

fn decode_q8_bytes(spec: &Spec, matmul: CudaMatmul) -> Result<u64> {
    if matmul != CudaMatmul::Int8Fast {
        return Ok(0);
    }
    let attn_elems = spec
        .heads
        .checked_mul(spec.dim)
        .ok_or_else(|| invalid("decode Q8 workspace overflow"))?;
    let ffn_elems = spec
        .used
        .checked_mul(spec.hidden)
        .ok_or_else(|| invalid("decode Q8 workspace overflow"))?;
    let max_elems = spec.width.max(attn_elems).max(ffn_elems).max(32);
    (max_elems.div_ceil(32) as u64)
        .checked_mul(40)
        .ok_or_else(|| invalid("decode Q8 workspace byte overflow"))
}

fn spec_has_fp8(spec: &Spec) -> bool {
    spec.info.tensor_types.iter().any(|kind| kind == "FP8_B128")
}

/// Returns `(q_elems, scale_elems, splitk_partial_elems)` for native `FP8_B128` scratch buffers,
/// or `(0, 0, 0)` when the model has no `FP8_B128` tensors (zero extra VRAM for non-FP8 models).
fn fp8_workspace_dims(spec: &Spec) -> Result<(usize, usize, usize)> {
    if !spec_has_fp8(spec) {
        return Ok((0, 0, 0));
    }
    let attn_elems = spec
        .heads
        .checked_mul(spec.dim)
        .ok_or_else(|| invalid("FP8 workspace attention overflow"))?;
    let kv_elems = spec
        .kv_heads
        .checked_mul(spec.dim)
        .ok_or_else(|| invalid("FP8 workspace KV overflow"))?;
    let max_in_width = spec
        .width
        .max(attn_elems)
        .max(spec.hidden)
        .next_multiple_of(fp8::FP8_BLOCK_SIZE);
    let batch = prefill_capacity(spec).max(slot_batch::MAX_ROWS);
    let q_elems = batch
        .checked_mul(max_in_width)
        .ok_or_else(|| invalid("FP8 activation workspace overflow"))?;
    let scale_elems = (q_elems / fp8::FP8_BLOCK_SIZE).max(1);
    let qkv_rows = attn_elems
        .checked_add(kv_elems.saturating_mul(2))
        .ok_or_else(|| invalid("FP8 Split-K QKV rows overflow"))?;
    let gate_up_rows = spec
        .hidden
        .checked_mul(2)
        .ok_or_else(|| invalid("FP8 Split-K Gate+Up rows overflow"))?;
    let max_splitk_rows = qkv_rows.max(spec.width).max(gate_up_rows).max(1);
    let splitk_elems = fp8::FP8_SPLITK_SPLITS
        .checked_mul(slot_batch::MAX_ROWS)
        .and_then(|n| n.checked_mul(max_splitk_rows))
        .ok_or_else(|| invalid("FP8 Split-K partials workspace overflow"))?;
    Ok((q_elems, scale_elems, splitk_elems))
}

fn fp8_workspace_bytes(spec: &Spec) -> Result<u64> {
    let (q_elems, scale_elems, splitk_elems) = fp8_workspace_dims(spec)?;
    if q_elems == 0 {
        return Ok(0);
    }
    (q_elems as u64)
        .checked_add((scale_elems as u64).saturating_mul(4))
        .and_then(|n| n.checked_add((splitk_elems as u64).saturating_mul(4)))
        .ok_or_else(|| invalid("FP8 workspace byte overflow"))
}

/// Largest prefill batch the CUDA workspaces are sized for. Above 512 tokens only
/// pays off with flash prefill attention (no per-token score rows): Qwen3-30B 2.9k
/// prompt, int8-prefill TTFT 0.40 s at 512 -> 0.30 s in one 3k chunk.
const PREFILL_CAPACITY_MAX: usize = 4096;

fn prefill_capacity(spec: &Spec) -> usize {
    let cap = if spec.multi_slot || spec.info.tensor_types.is_empty() {
        PREFILL_CAPACITY_MAX
    } else if spec.experts == 0 {
        if spec.info.context_tokens <= 4096 {
            256
        } else if spec.info.context_tokens <= 8192 {
            576
        } else {
            // 1008 = 16 * 63 -> 8 kv_heads * 63 = 504 <= 510 (avoids 512 vs 510 wave cliff on 170 SMs).
            1008
        }
    } else if spec.info.context_tokens > 40960 {
        // 1008 = 8 * 126 -> 4 kv_heads * 126 = 504 <= 510 (1 full wave on 170 SMs).
        1008
    } else {
        // 2032 = 8 * 254 -> 4 kv_heads * 254 = 1016 <= 1020 (2 full waves on 170 SMs)
        // and ~127 avg assignments/expert on 128-expert top-8 MoE (enables BN=128 tiles).
        2032
    };
    (spec.info.batch_tokens as usize).min(cap)
}

pub(super) fn can_alias_attn_into_ffn(spec: &Spec) -> bool {
    let qw = spec.heads.saturating_mul(spec.dim);
    let gates = spec.used.saturating_mul(spec.hidden);
    !spec.multi_slot
        && !spec.info.tensor_types.is_empty()
        && !spec.parallel_residual
        && !spec
            .info
            .tensor_types
            .iter()
            .any(|k| k == "QTIP3" || k == "QTIP2")
        && !matches!(
            spec.info.architecture.as_str(),
            "gpt2" | "starcoder2" | "bloom" | "gptneox" | "bert" | "nomic-bert"
        )
        && gates >= qw.max(spec.width)
        && qw > 0
}

/// Batched prefill attention is the flash kernel (attention_prefill_flash4 or
/// attention_prefill_mma_half) and needs no heads x context score row per token.
/// Must match the branch order in batched_prefill (ALiBi/BLOOM and Gemma first).
fn flash_prefill_attention(spec: &Spec, matmul: CudaMatmul) -> bool {
    matmul.f32_tiled()
        && spec.dim <= 128
        && spec.dim % 4 == 0
        && spec.kv_heads > 0
        && spec.heads % spec.kv_heads == 0
        && spec.heads / spec.kv_heads <= 8
        && !matches!(
            spec.info.architecture.as_str(),
            "bloom" | "gemma2" | "gemma3"
        )
}

fn fused_attention_supported(spec: &Spec) -> bool {
    spec.dim <= 256
        && spec.info.context_tokens <= 1024
        && !matches!(spec.info.architecture.as_str(), "gemma2" | "gemma3")
}

/// Keys per split in `attention_split` (ATTENTION_SPLIT in attention.cu).
const ATTENTION_SPLIT: usize = 16;

/// Split-K decode attention: `f32-tiled` profile, any context, head dim <= 256.
fn split_attention_supported(spec: &Spec, matmul: CudaMatmul) -> bool {
    matmul.f32_tiled() && spec.dim <= 256
}

/// Grid height of the chunked split passes (capped by the 16-key split count, which
/// sizes the partial buffer): 128 chunks measured best on Qwen3-30B at 0.1k-3k keys,
/// and never fewer than keep a full-context chunk within ATTENTION_TILE_MAX (128)
/// keys for the one-head-per-block pass.
fn attention_chunks(spec: &Spec) -> usize {
    let min_chunks = if spec.kv_heads == spec.heads && spec.heads >= 16 {
        // MHA with many heads already fills the GPU with 32 chunks per head
        // (512-1024 blocks), avoiding 4x excess partial-buffer traffic.
        32
    } else {
        128
    };
    (spec.info.context_tokens as usize)
        .div_ceil(128)
        .max(min_chunks)
}

/// Warp chunks of `attention_decode_mma` (FP16 KV): at most the 16-key split count
/// (partial buffer) and the combine's 1024 weights. Chunks hold a multiple of
/// ATTENTION_ROW_BATCH (32) keys.
const ATTENTION_ROW_CHUNKS: i32 = 64;

/// Split count for 4-warp `attention_decode_mma_v2_f16`: targets one full wave of
/// 3 CTAs/SM x 170 SMs = 510 CTAs (504 CTAs: 126 splits for 4 KV heads, 63 for 8),
/// avoiding the 684-CTA wave cliff and halving partial-buffer combine traffic.
fn decode_v2_row_chunks(kv_heads: usize) -> usize {
    (504 / kv_heads.max(1)).clamp(32, 126)
}

fn attention_splits(spec: &Spec) -> usize {
    (spec.info.context_tokens as usize).div_ceil(ATTENTION_SPLIT)
}

/// Widths the single-block fused residual/combine + RMSNorm kernels accept
/// (1024 threads, NORM_ITEMS = 4 values each).
const FUSED_NORM_MAX_WIDTH: usize = 4 * 1024;

/// F32 elements of the split-K partials: per head and split, o[dim], max and sum.
/// Positions per plane of the int8-prefill FP16 K/V buffer (multiple of 64).
fn attention_half_stride(spec: &Spec) -> usize {
    (spec.info.context_tokens as usize).div_ceil(64) * 64
}

/// u16 elements of the int8-prefill FP16 hi/lo K/V buffer (4 planes), or 0
/// (int8-fast and sub-F32 KV caches read their K/V cache directly).
fn attention_half_elements(spec: &Spec, matmul: CudaMatmul, kv_format: kv::KvFormat) -> usize {
    if matmul == CudaMatmul::Int8Prefill
        && kv_format == kv::KvFormat::F32
        && spec.dim == 128
        && spec.kv_heads > 0
        && spec.heads == 8 * spec.kv_heads
        && prefill_capacity(spec) > 1
    {
        4 * attention_half_stride(spec) * spec.kv_heads * spec.dim
    } else {
        0
    }
}

fn attention_partial_elements(spec: &Spec, matmul: CudaMatmul) -> usize {
    if split_attention_supported(spec, matmul) {
        let chunks = attention_chunks(spec);
        let vector = spec.dim <= 128 && spec.dim.is_multiple_of(4) && chunks <= 1024;
        let gqa_div = spec.dim > 0 && spec.dim <= 256 && 256 % spec.dim == 0;
        let max_blocks = if vector || gqa_div {
            attention_splits(spec).min(chunks)
        } else {
            attention_splits(spec)
        };
        spec.heads * max_blocks * (spec.dim + 2)
    } else {
        0
    }
}

fn routing_elements(spec: &Spec) -> Result<usize> {
    spec.used
        .checked_mul(prefill_capacity(spec))
        .ok_or_else(|| invalid("routing workspace overflow"))
}

fn group_elements(spec: &Spec) -> Result<usize> {
    group_elements_with(spec, 4)
}

fn group_elements_with(spec: &Spec, tile: usize) -> Result<usize> {
    if spec.experts == 0 || prefill_capacity(spec) == 1 {
        return Ok(0);
    }
    let assignments = routing_elements(spec)?;
    // At most tile-1 padding slots per nonempty expert; a descriptor holds
    // one expert ID followed by tile original assignment IDs.
    assignments
        .div_ceil(tile)
        .checked_add(spec.experts - 1)
        .map(|n| n.min(assignments))
        .and_then(|n| n.checked_mul(tile + 1))
        .ok_or_else(|| invalid("group workspace overflow"))
}

/// Slot bounds of group_experts_mixed for `assignments` routed to `experts`: a
/// 128-tile holds more than `large` assignments, a 64-tile more than `small`, and an
/// expert has at most one 64- and one 32-tile. Returns ([(slots, offset); 3], elements).
pub(super) fn mixed_group_regions(
    assignments: usize,
    experts: usize,
    small: usize,
    large: usize,
) -> ([(u32, usize); 3], usize) {
    let slots128 = assignments / (large + 1);
    let slots64 = experts.min(assignments / (small + 1));
    let slots32 = experts.min(assignments);
    let offset64 = slots128 * 129;
    let offset32 = offset64 + slots64 * 65;
    let elements = offset32 + slots32 * 33;
    (
        [
            (slots128 as u32, 0),
            (slots64 as u32, offset64),
            (slots32 as u32, offset32),
        ],
        elements,
    )
}

fn register_group_shape(spec: &Spec, matmul: CudaMatmul, tokens: usize) -> bool {
    matmul.f32_tiled()
        && tokens >= 256
        && spec.width == 2048
        && spec.hidden == 768
        && spec.experts == 128
        && spec.used == 8
}

fn group_workspace_elements(spec: &Spec, matmul: CudaMatmul) -> Result<usize> {
    let base = if matmul.group_tile() == 4 {
        group_elements(spec)?
    } else {
        group_elements_with(spec, matmul.group_tile())?
    };
    if register_group_shape(spec, matmul, prefill_capacity(spec))
        || (matmul.residual_components() > 0
            && prefill_capacity(spec) >= matmul.residual_min_tokens())
    {
        let base = base.max(group_elements_with(spec, 32)?);
        if matmul == CudaMatmul::Int8Fast && base > 0 {
            let assignments = routing_elements(spec)?;
            let mixed = mixed_group_regions(assignments, spec.experts, 0, 64).1;
            Ok(base.max(mixed))
        } else {
            Ok(base)
        }
    } else {
        Ok(base)
    }
}

fn workspace_sizes(spec: &Spec, matmul: CudaMatmul) -> Result<[usize; 12]> {
    let product = |a: usize, b: usize| {
        a.checked_mul(b)
            .ok_or_else(|| invalid("workspace overflow"))
    };
    let mut sizes = [
        spec.width,
        spec.width,
        product(spec.heads, spec.dim)?,
        product(spec.kv_heads, spec.dim)?,
        product(spec.kv_heads, spec.dim)?,
        product(spec.heads, spec.dim)?,
        spec.width,
        product(spec.used, spec.hidden)?,
        product(spec.used, spec.hidden)?,
        product(spec.used, spec.width)?,
        product(spec.heads, spec.info.context_tokens as usize)?,
        spec.experts.max(1),
    ];
    let cap = prefill_capacity(spec);
    let alias_attn = can_alias_attn_into_ffn(spec);
    for (idx, size) in sizes[..10].iter_mut().enumerate() {
        let mult = if alias_attn && matches!(idx, 2 | 5 | 6) {
            cap.min(16)
        } else {
            cap
        };
        *size = product(*size, mult)?;
    }
    if flash_prefill_attention(spec, matmul)
        && split_attention_supported(spec, matmul)
        && !matches!(
            spec.info.architecture.as_str(),
            "bert" | "nomic-bert" | "gpt2" | "starcoder2" | "gptneox" | "bloom" | "gemma2" | "gemma3"
        )
    {
        sizes[10] = 1;
    } else if !fused_attention_supported(spec) && !flash_prefill_attention(spec, matmul) {
        sizes[10] = product(sizes[10], prefill_capacity(spec))?;
    }
    if spec.experts > 0 {
        sizes[11] = product(sizes[11], prefill_capacity(spec))?;
    }
    if sizes[..10].iter().any(|&n| n > i32::MAX as usize) {
        return Err(invalid("batched vectors exceed CUDA indexing"));
    }
    Ok(sizes)
}

fn parallel_group_count_elements(spec: &Spec, matmul: CudaMatmul) -> usize {
    if cfg!(feature = "cuda-parallel-grouping-research")
        && matmul == CudaMatmul::ResidualMma3Research
        && prefill_capacity(spec) >= matmul.residual_min_tokens()
    {
        spec.experts
    } else {
        0
    }
}

impl Workspace {
    fn new(
        spec: &Spec,
        stream: &Arc<CudaStream>,
        matmul: CudaMatmul,
        kv_format: kv::KvFormat,
        sparse_kv_tokens: Option<u32>,
        is_plt1: bool,
    ) -> Result<Self> {
        let [w, _, qw, kw, _, attended_w, projected_w, gates, _, down, scores, router] =
            workspace_sizes(spec, matmul)?;
        let down_w = if !is_plt1
            && can_alias_attn_into_ffn(spec)
            && spec.experts == 0
            && spec.hidden >= spec.width
        {
            down.min(16usize.saturating_mul(spec.used).saturating_mul(spec.width).max(1))
        } else {
            down
        };
        let alloc = |n| stream.alloc_zeros::<f32>(n).map_err(failure);
        Ok(Self {
            x: alloc(w)?,
            normalized: alloc(w)?,
            q: alloc(qw)?,
            k: alloc(kw)?,
            v: alloc(kw)?,
            attended: alloc(attended_w)?,
            projected: alloc(projected_w)?,
            gate: alloc(gates)?,
            up: alloc(gates)?,
            down: alloc(down_w)?,
            scores: alloc(scores)?,
            router: alloc(router)?,
            ids: stream
                .alloc_zeros(routing_elements(spec)?)
                .map_err(failure)?,
            probabilities: stream
                .clone_htod(&vec![1.0; routing_elements(spec)?])
                .map_err(failure)?,
            status: stream.alloc_zeros(1).map_err(failure)?,
            logits: alloc(spec.info.vocab_tokens as usize)?,
            batch_logits: None,
            batch_tokens: None,
            tree_pos: None,
            tree_mask: None,
            tokens: if prefill_capacity(spec) > 1 {
                Some(
                    stream
                        .alloc_zeros(prefill_capacity(spec))
                        .map_err(failure)?,
                )
            } else {
                None
            },
            group_mix: None,
            groups: if group_workspace_elements(spec, matmul)? > 0 {
                Some(
                    stream
                        .alloc_zeros(group_workspace_elements(spec, matmul)?)
                        .map_err(failure)?,
                )
            } else {
                None
            },
            group_counts: match parallel_group_count_elements(spec, matmul) {
                0 => None,
                n => Some(stream.alloc_zeros(n).map_err(failure)?),
            },
            residual_int8: {
                let count = residual_workspace_elements(spec, matmul)?;
                if count == 0 || matmul != CudaMatmul::ResidualInt8Research {
                    None
                } else {
                    Some(ResidualWorkspace {
                        q0: stream.alloc_zeros(count).map_err(failure)?,
                        q1: stream.alloc_zeros(count).map_err(failure)?,
                        scales: alloc(count / 32 * 2)?,
                        sums: stream.alloc_zeros(count / 32 * 2).map_err(failure)?,
                    })
                }
            },
            residual_mma3: {
                let count = residual_workspace_elements(spec, matmul)?;
                if count == 0 || !matmul.integer_mma() {
                    None
                } else {
                    let components = matmul.residual_components();
                    Some(PreciseWorkspace {
                        values: stream.alloc_zeros(count * components).map_err(failure)?,
                        scales: alloc(count / 32 * components)?,
                        sums: stream.alloc_zeros(count / 32 * components).map_err(failure)?,
                        format: if components == 1 {
                            ResidualFormat::Single
                        } else {
                            ResidualFormat::Three
                        },
                    })
                }
            },
            attention_partials: match attention_partial_elements(spec, matmul) {
                0 => None,
                n => Some(alloc(n)?),
            },
            // Zeroed: tiles may read finite V rows past the converted positions.
            attention_half: match attention_half_elements(spec, matmul, kv_format) {
                0 => None,
                n => Some(stream.alloc_zeros(n).map_err(failure)?),
            },
            quest_pages: match sparse_kv_tokens {
                Some(budget) if spec.kv_heads > 0 => {
                    let elems = (spec.kv_heads * (budget as usize / 64)).max(1);
                    Some(stream.alloc_zeros(elems).map_err(failure)?)
                }
                _ => None,
            },
            quest_scores: match sparse_kv_tokens {
                Some(_) if spec.kv_heads > 0 => {
                    Some(stream.alloc_zeros(spec.kv_heads * 1024).map_err(failure)?)
                }
                _ => None,
            },
            decode_q8: match decode_q8_bytes(spec, matmul)? {
                0 => None,
                bytes => Some(stream.alloc_zeros(bytes as usize).map_err(failure)?),
            },
            fp8_q: match fp8_workspace_dims(spec)? {
                (0, _, _) => None,
                (q, _, _) => Some(stream.alloc_zeros(q).map_err(failure)?),
            },
            fp8_scales: match fp8_workspace_dims(spec)? {
                (_, 0, _) => None,
                (_, s, _) => Some(alloc(s)?),
            },
            fp8_splitk_partials: match fp8_workspace_dims(spec)? {
                (_, _, 0) => None,
                (_, _, p) => Some(alloc(p)?),
            },
        })
    }
}

macro_rules! launch {
    ($backend:ident, $name:expr, $grid:expr; $threads:expr, $($arg:expr),+ $(,)?) => {{
        let cfg = LaunchConfig { grid_dim: $grid, block_dim: ($threads, 1, 1), shared_mem_bytes: 0 };
        let mut args = $backend.stream.launch_builder(&$backend.functions[$name]);
        $(args.arg($arg);)+
        // Kernel signatures, validated shapes, and per-kernel thread counts agree.
        unsafe { args.launch(cfg) }.map_err(failure)?;
    }};
    ($backend:ident, $name:expr, $grid:expr, $($arg:expr),+ $(,)?) => {{
        launch!($backend, $name, $grid; 256, $($arg),+)
    }};
}

/// A QTIP3 projection `y = W x` (feature `qtip-research`; callers check
/// `DeviceTensor::is_qtip`, which is false without it).
macro_rules! qtip_matvec {
    ($backend:ident, $tensor:expr, $x:expr, $y:expr) => {{
        #[cfg(feature = "qtip-research")]
        $backend
            .qtip
            .as_ref()
            .ok_or_else(|| invalid("QTIP3 kernel not loaded"))?
            .matvec(&$backend.stream, $tensor, $x, $y)?;
        #[cfg(not(feature = "qtip-research"))]
        let _ = ($tensor, $x, $y);
    }};
}

/// Up to three QTIP3 projections of one input in a single launch (see
/// `qtip::QtipKernel::multi`); only reached when `qtip_chain` is set.
macro_rules! qtip_multi {
    ($backend:ident, [$($t:expr),+], [$($y:expr),+], $x:expr, $up:expr, [$($z:expr),*],
     $memset:expr) => {{
        #[cfg(feature = "qtip-research")]
        $backend
            .qtip
            .as_ref()
            .ok_or_else(|| invalid("QTIP3 kernel not loaded"))?
            .multi(&$backend.stream, &[$($t),+], &mut [$($y),+], $x, $up, &mut [$($z),*], $memset)?;
        #[cfg(not(feature = "qtip-research"))]
        {
            let _ = ($($t,)+ $($y,)+ $x, $($z,)* $memset);
            let _: Option<&CudaSlice<f32>> = $up;
            unreachable!("QTIP3 chain needs the qtip-research feature");
        }
    }};
}

/// launch! with the kernel's dynamic shared memory (shared::configure), if any.
macro_rules! launch_shared {
    ($backend:ident, $name:expr, $grid:expr; $threads:expr, $($arg:expr),+ $(,)?) => {{
        let name: &str = $name;
        let shared_mem_bytes = $backend.dynamic_shared.get(name).copied().unwrap_or(0);
        let cfg = LaunchConfig { grid_dim: $grid, block_dim: ($threads, 1, 1), shared_mem_bytes };
        let mut args = $backend.stream.launch_builder(&$backend.functions[name]);
        $(args.arg($arg);)+
        // As launch!; the size is the kernel's opted-in dynamic shared memory.
        unsafe { args.launch(cfg) }.map_err(failure)?;
    }};
}

macro_rules! launch_position {
    ($backend:ident, $device:expr, $name:literal, $dynamic:literal, $grid:expr,
     [$($before:expr),*], $value:expr, [$($after:expr),*]) => {{
        if $device {
            let control = &$backend.decode.as_ref()
                .ok_or_else(|| failure("decode control missing"))?.control;
            launch!($backend, $dynamic, $grid, $($before,)* control $(, $after)*);
        } else {
            launch!($backend, $name, $grid, $($before,)* $value $(, $after)*);
        }
    }};
}

macro_rules! alibi_attention {
    ($backend:ident, $layer:expr, $heads:expr, $kv_heads:expr, $dim:expr, $context:expr,
     $count:expr, $tokens:expr) => {{
        let tokens = $tokens;
        launch!(
            $backend,
            "alibi_attention_scores",
            ($heads as u32, ($count + tokens - 1) as u32, tokens as u32),
            &$backend.work.q,
            &$backend.keys[$layer],
            &mut $backend.work.scores,
            &$dim,
            &$heads,
            &$kv_heads,
            &$context,
            &$count,
            &crate::transformer::BLOOM_ALIBI_MAX
        );
        launch!(
            $backend,
            "attention_values",
            ($heads as u32, tokens as u32, 1),
            &mut $backend.work.scores,
            &$backend.values[$layer],
            &mut $backend.work.attended,
            &$dim,
            &$heads,
            &$kv_heads,
            &$context,
            &$count
        );
    }};
}

macro_rules! gemma_attention {
    ($backend:ident, $layer:expr, $heads:expr, $kv_heads:expr, $dim:expr, $context:expr,
     $count:expr, $tokens:expr, $window:expr, $scale:expr, $softcap:expr) => {{
        let tokens = $tokens;
        launch!(
            $backend,
            "gemma_attention_scores",
            ($heads as u32, ($count + tokens - 1) as u32, tokens as u32),
            &$backend.work.q,
            &$backend.keys[$layer],
            &mut $backend.work.scores,
            &$dim,
            &$heads,
            &$kv_heads,
            &$context,
            &$count,
            &$window,
            &$scale,
            &$softcap
        );
        launch!(
            $backend,
            "gemma_attention_values",
            ($heads as u32, tokens as u32, 1),
            &mut $backend.work.scores,
            &$backend.values[$layer],
            &mut $backend.work.attended,
            &$dim,
            &$heads,
            &$kv_heads,
            &$context,
            &$count,
            &$window
        );
    }};
}

macro_rules! gemma_post_norm {
    ($backend:ident, $input:ident, $norm:expr, $tokens:expr, $width:expr, $epsilon:expr) => {{
        let elements = $tokens * $width;
        launch!(
            $backend,
            "normalize",
            ($tokens as u32, 1, 1),
            &$backend.work.$input,
            &$norm.bytes,
            &mut $backend.work.normalized,
            &$width,
            &$epsilon
        );
        launch!(
            $backend,
            "residual",
            ((elements as u32).div_ceil(256), 1, 1),
            &mut $backend.work.x,
            &$backend.work.normalized,
            &elements
        );
    }};
}

macro_rules! transformer_norm {
    ($backend:ident, $input:expr, $weight:expr, $bias:expr, $n:expr, $width:expr, $eps:expr) => {{
        let grid = ($n as u32, 1, 1);
        if let (Some(weight), Some(bias)) = ($weight, $bias) {
            launch!(
                $backend,
                "layer_norm_affine",
                grid,
                $input,
                &weight.bytes,
                &bias.bytes,
                &mut $backend.work.normalized,
                &$width,
                &$eps
            );
        } else if let Some(weight) = $weight {
            // normalize_warp (f32-tiled) accepts any multiple of 32 threads up to 1024.
            let threads = if $backend.matmul.f32_tiled() { 1024 } else { 256 };
            launch!(
                $backend,
                "normalize",
                grid; threads,
                $input,
                &weight.bytes,
                &mut $backend.work.normalized,
                &$width,
                &$eps
            );
        } else {
            launch!(
                $backend,
                "layer_norm_plain",
                grid,
                $input,
                &mut $backend.work.normalized,
                &$width,
                &$eps
            );
        }
    }};
}

macro_rules! affine_ffn {
    ($backend:ident, $layer:expr, $bias:expr, $n:expr, $width:expr, $parallel:expr) => {{
        let (layer, bias, n) = ($layer, $bias, $n);
        let up = &layer.up;
        let down = &layer.down;
        let tiles = (n as u32).div_ceil(4);
        launch!(
            $backend,
            "prefill_matmul",
            (up.rows as u32, tiles, 1),
            &up.bytes,
            &up.kind,
            &$backend.work.normalized,
            &mut $backend.work.up,
            &up.width,
            &up.rows,
            &n
        );
        launch!(
            $backend,
            "gelu_row_bias",
            ((up.rows as u32).div_ceil(256), n as u32, 1),
            &mut $backend.work.up,
            &bias.up.bytes,
            &up.rows
        );
        launch!(
            $backend,
            "prefill_matmul",
            (down.rows as u32, tiles, 1),
            &down.bytes,
            &down.kind,
            &$backend.work.up,
            &mut $backend.work.down,
            &down.width,
            &down.rows,
            &n
        );
        launch!(
            $backend,
            "add_row_bias",
            (($width as u32).div_ceil(256), n as u32, 1),
            &mut $backend.work.down,
            &bias.down.bytes,
            &$width
        );
        let count = n * $width;
        launch!(
            $backend,
            "residual",
            ((count as u32).div_ceil(256), 1, 1),
            &mut $backend.work.x,
            &$backend.work.down,
            &count
        );
        if $parallel {
            launch!(
                $backend,
                "residual",
                ((count as u32).div_ceil(256), 1, 1),
                &mut $backend.work.x,
                &$backend.work.projected,
                &count
            );
        }
    }};
}

#[cfg(test)]
mod arithmetic;
mod batch;
mod cache;
mod decode;
mod eagle3;
pub mod eb_mtp;
pub mod engram;
pub mod engram_store;
pub(super) mod fp8;
#[cfg(test)]
mod grouped_bench;
mod kv;
#[cfg(test)]
mod model_quality;
#[cfg(test)]
mod model_replay;
pub mod nvfp4;
#[cfg(test)]
mod iq_tests;
#[cfg(test)]
mod q6k_mma_tests;
pub(crate) mod nvrtc;
#[cfg(test)]
mod packed_decode;
pub mod paged_kv;
#[cfg(feature = "qtip-research")]
pub mod plt1;
pub mod plt2_runtime;
pub mod layer_offload;
pub mod moe_cache;
pub mod split_memory;
#[cfg(test)]
mod prefill;
mod prefix;
#[cfg(feature = "qtip-research")]
mod qtip;
pub use crate::reference;
pub mod deepseek41_device;
mod gemma4_device;
mod hypersphere_resolvent_device;
mod lfm3_device;
mod qwen35_device;
mod wave3_device;
mod wave4_device;
#[cfg(test)]
mod residual;
#[cfg(test)]
mod residual_precise;
mod shared;
mod slot_batch;
mod slot_prefill;
mod slots;

pub struct CudaBackend {
    // Destroy captured references before their buffers and modules.
    decode: Option<decode::DecodeState>,
    /// One entry per slot; the active slot's entry is empty (its state is in
    /// the fields of this struct).
    parked: Vec<Option<slots::ParkedSlot>>,
    active_slot: usize,
    weights: Weights<DeviceTensor>,
    dense_offload: Option<DenseLayerOffload>,
    stream: Arc<CudaStream>,
    functions: HashMap<&'static str, CudaFunction>,
    /// Dynamic shared bytes per kernel (shared::configure); absent means none.
    dynamic_shared: HashMap<&'static str, u32>,
    work: Workspace,
    keys: Vec<kv::KvBuffer>,
    values: Vec<kv::KvBuffer>,
    sparse_kv_tokens: Option<u32>,
    k_bounds: Vec<CudaSlice<u16>>,
    quest_built_pages: usize,
    logits: Vec<f32>,
    state: State,
    memory: MemoryUsage,
    matmul: CudaMatmul,
    kv_format: kv::KvFormat,
    diagnostic: Option<diagnostics::Capture>,
    /// None: prefix cache disabled.
    prefix: Option<prefix::PrefixCache>,
    /// Between `restore_prefix` and `store_prefix`: evaluations are prompt chunks.
    prompt_open: bool,
    /// During a prompt evaluation of a chunk-invariant backend: every chunk takes
    /// the large-batch path, whatever its length.
    force_prefill_path: bool,
    /// Fused trellis matvec, when the model has QTIP3 projections.
    #[cfg(feature = "qtip-research")]
    qtip: Option<qtip::QtipKernel>,
    /// Every layer's seven projections are QTIP3 (Llama): decode then batches
    /// q/k/v and gate/up, fuses SwiGLU into down, and each launch zeroes the
    /// next projection's output instead of a memset.
    qtip_chain: bool,
    /// Optional embedded EAGLE-3 speculative draft head (loaded from PLT1).
    eagle3: Option<eagle3::Eagle3State>,
    /// Native Blackwell/Ada FP8 E4M3FN + BF16 LM-head kernels (compiled only when `has_fp8`).
    fp8: Option<fp8::Fp8Kernels>,
    slot_batch: Option<slot_batch::SlotBatch>,
    /// Set only during `prefill_slots`: batched last prompt chunks of several slots.
    slot_prefill: Option<slot_prefill::SlotPrefill>,
    /// Optional PLT1 HYB Q=5 projection overlay (loaded via `load_plt1_projections`).
    #[cfg(feature = "qtip-research")]
    plt1_hyb: Option<plt1::Plt1HybRuntime>,
    /// Canonical path of the loaded PLT1 projection overlay (guards against double-folding).
    #[cfg(feature = "qtip-research")]
    plt1_path: Option<std::path::PathBuf>,
    /// Device compute capability `(major, minor)` and optional on-disk PTX cache directory.
    compute_cap: (i32, i32),
    #[cfg_attr(not(feature = "qtip-research"), allow(dead_code))]
    kernel_cache_dir: Option<std::path::PathBuf>,
    /// Cached CUDA Graphs for `verify_chain_greedy` keyed by chain length `n` (`2..=16`).
    verify_graphs: HashMap<usize, cudarc::driver::CudaGraph>,
    /// Device-resident `[0, position, 0]` control buffer for `verify_graphs` (independent of `self.decode`).
    verify_control: CudaSlice<i32>,
    /// Evaluated token history for automatic EAGLE-3 + SuffixDecoding in `sample_decode_tokens`.
    prompt_history: Vec<i32>,
    /// Start position of the last evaluated chunk still sitting in `eagle3.tap_hidden`.
    eagle3_pending_start: usize,
    /// Optional zero-VRAM host-deferred `token_embd.weight` gatherer for untied models.
    deferred_embedding: Option<DeferredEmbedding>,
    /// Shared 16-token paged FP16 KV arena + radix prefix table when `--paged-kv` is active
    /// for `--parallel > 1` server slots (`None` on single-slot or contiguous legacy mode).
    paged_kv: Option<paged_kv::PagedKvArena>,
    /// Active slot's logical-to-physical page state when `paged_kv` is `Some`.
    paged_seq: Option<paged_kv::SequenceKvState>,
    /// Whether cross-request radix prefix caching is enabled for `paged_kv` (`!no_prefix_cache`).
    paged_prefix_cache: bool,
    /// Prepared append plan for single-slot `batched_prefill_inner` calls when `paged_kv` is active.
    active_paged_append: Option<paged_kv::AppendBatch>,
    /// Optional Living Model auto-tuning runtime state (`None` unless `CudaOptions::auto_tune` is set).
    autotune: Option<autotune::CudaAutoTuneState>,
}

/// Warps sharing one output row in `matvec_packed_rows` (mirrors the device
/// function of the same name in kernels.cu; both must agree to size the grid).
/// Block-aligned Q4_K rows use the wide layout (one warp step covers 4 blocks).
fn matvec_warps_per_row(kind: i32, rows: u32, selections: u32, width: u32) -> u32 {
    let blocks = (width / 256).max(1);
    if matches!(kind, 12 | 13) && width % 256 == 0 {
        let mut warps = 1u32;
        let target = (blocks / 8).clamp(1, 8);
        while warps * 2 <= target {
            warps *= 2;
        }
        while warps < 8 && warps * 4 < blocks && rows * selections * warps < 2048 {
            warps *= 2;
        }
        return warps;
    }
    // I-quants spend more instructions per byte: more warps per row keep more loads in flight.
    let limit = if matches!(kind, 16 | 17 | 19 | 21 | 23 | 29) { 4096 } else { 16384 };
    let mut warps = 1;
    while warps < 8 && warps < blocks && rows * selections * warps < limit {
        warps *= 2;
    }
    warps
}

/// Grid for a 256-thread `matvec` launch. The `f32-tiled` profile dispatches
/// `matvec_packed_rows` (8 warps per block, 1-8 warps per row); `f32` keeps one
/// block per row. Tensor shapes are validated positive when the model is uploaded.
/// Row matvec for a tensor kind; both kernels take the same arguments.
fn matvec_kernel(kind: i32) -> &'static str {
    if kind == crate::gguf::NVFP4_KIND as i32 {
        "nvfp4_matvec"
    } else {
        "matvec"
    }
}

/// I-quant kinds use their own generic kernel so `matvec` stays lean for K-quants.
pub(in crate::cuda) fn generic_matvec_kernel(kernel: &'static str, kind: i32) -> &'static str {
    if kernel == "matvec" && matches!(kind, 16 | 17 | 19 | 20 | 21 | 29) {
        "matvec_iq"
    } else {
        kernel
    }
}

pub(in crate::cuda) fn matvec_grid(
    matmul: CudaMatmul,
    kind: i32,
    rows: i32,
    selections: u32,
    width: i32,
) -> (u32, u32, u32) {
    let rows = rows as u32;
    if !matmul.f32_tiled() {
        return (rows, selections, 1);
    }
    let warps = if kind == crate::gguf::NVFP4_KIND as i32 {
        nvfp4::nvfp4_warps_per_row(rows, width as u32)
    } else {
        matvec_warps_per_row(kind, rows, selections, width as u32)
    };
    ((rows * warps).div_ceil(8), selections, 1)
}

pub(in crate::cuda) fn q8_1_warps_per_row(
    kind: i32,
    rows: u32,
    selections: u32,
    width: u32,
) -> u32 {
    if kind == 140 && width.is_multiple_of(256) {
        let blocks = (width / 256).max(1);
        let row_pairs = rows.div_ceil(2);
        let mut warps = 1u32;
        while warps < 8 && warps * 4 <= blocks && row_pairs * selections * warps < 3072 {
            warps *= 2;
        }
        return warps;
    }
    if matches!(kind, 8 | 42) || (kind == 14 && width.is_multiple_of(256)) {
        let blocks = (width / 256).max(1);
        let mut warps = 1u32;
        let limit = if kind == 14 { 8192 } else { 4096 };
        while warps < 8 && warps * 2 <= blocks && rows * selections * warps < limit {
            warps *= 2;
        }
        while warps < 8 && warps < blocks && rows * selections * warps < 512 {
            warps *= 2;
        }
        return warps;
    }
    matvec_warps_per_row(kind, rows, selections, width)
}

pub(in crate::cuda) fn q8_1_matvec_grid(
    kind: i32,
    rows: i32,
    selections: u32,
    width: i32,
) -> (u32, u32, u32) {
    let rows = rows as u32;
    let warps = q8_1_warps_per_row(kind, rows, selections, width as u32);
    if kind == 140 {
        let row_pairs = rows.div_ceil(2);
        return ((row_pairs * warps).div_ceil(8), selections, 1);
    }
    ((rows * warps).div_ceil(8), selections, 1)
}

fn f16_warps_per_pair(rows: u32, selections: u32, width: u32) -> u32 {
    let blocks = (width / 256).max(1);
    let pairs = rows.div_ceil(2);
    let mut warps = 1u32;
    while warps < 8 && warps * 2 <= blocks && pairs * selections * warps < 8192 {
        warps *= 2;
    }
    warps
}

fn f16_pair_matvec_grid(rows: i32, selections: u32, width: i32) -> (u32, u32, u32) {
    let rows = rows as u32;
    let warps = f16_warps_per_pair(rows, selections, width as u32);
    let pairs = rows.div_ceil(2);
    ((pairs * warps).div_ceil(8), selections, 1)
}

fn f16_gate_up_warps(rows: u32, selections: u32, width: u32) -> u32 {
    let blocks = (width / 256).max(1);
    let mut warps = 1u32;
    while warps < 8 && warps * 2 <= blocks && rows * selections * warps < 8192 {
        warps *= 2;
    }
    warps
}

fn f16_gate_up_matvec_grid(rows: i32, selections: u32, width: i32) -> (u32, u32, u32) {
    let rows = rows as u32;
    let warps = f16_gate_up_warps(rows, selections, width as u32);
    ((rows * warps).div_ceil(8), selections, 1)
}

fn q8_0_pair_warps(rows: u32, selections: u32, width: u32) -> u32 {
    let blocks = (width / 256).max(1);
    let pairs = rows.div_ceil(2);
    let mut warps = 1u32;
    while warps < 8 && warps * 2 <= blocks && pairs * selections * warps < 8192 {
        warps *= 2;
    }
    warps
}

fn q8_0_pair_matvec_grid(rows: i32, selections: u32, width: i32) -> (u32, u32, u32) {
    let rows = rows as u32;
    let warps = q8_0_pair_warps(rows, selections, width as u32);
    let pairs = rows.div_ceil(2);
    ((pairs * warps).div_ceil(8), selections, 1)
}

fn q8_0_gate_up_warps(rows: u32, selections: u32, width: u32) -> u32 {
    let blocks = (width / 256).max(1);
    let mut warps = 1u32;
    while warps < 8 && warps * 2 <= blocks && rows * selections * warps < 8192 {
        warps *= 2;
    }
    warps
}

fn q8_0_gate_up_matvec_grid(rows: i32, selections: u32, width: i32) -> (u32, u32, u32) {
    let rows = rows as u32;
    let warps = q8_0_gate_up_warps(rows, selections, width as u32);
    ((rows * warps).div_ceil(8), selections, 1)
}

pub(in crate::cuda) fn packed_decode_kind_ok(kind: i32, width: i32) -> bool {
    match kind {
        8 => width % 32 == 0,
        42 => width % 64 == 0,
        30 => width % 8 == 0,
        1 | 12 | 13 | 14 | 140 => width % 256 == 0,
        _ => false,
    }
}

/// The fused mixed-kind Q/K/V and gate/up kernels address rows of interleaved blocks, so
/// they cannot read `Q6_K SoA` (`140`): it is fused only with itself, by its own kernels.
fn fused_kinds_ok(kinds: &[i32]) -> bool {
    !kinds.contains(&140) || kinds.iter().all(|&kind| kind == 140)
}

pub(in crate::cuda) fn dp4a_q8_kind_ok(kind: i32, width: i32) -> bool {
    (kind == 8 && width >= 256 && width % 32 == 0) || (kind == 42 && width % 64 == 0)
}

/// Dense B=1 projections that take per-32 s8 activations (`dp4a`) instead of f32 ones.
/// Q8_0 then matches the activations of its own batched prefill; `PALITO_NO_Q8_0_DP4A=1`
/// keeps f32.
#[inline]
fn dense_dp4a_q8_kind_ok(kind: i32, width: i32) -> bool {
    static Q8_0: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    dense_dp4a_shape_ok(kind, width)
        && (kind != 8
            || *Q8_0.get_or_init(|| std::env::var_os("PALITO_NO_Q8_0_DP4A").is_none()))
}

/// Q8_0 needs whole 8-block steps: `load_q8_0_warp8` (kernels.cu) reads 8 blocks at a time.
fn dense_dp4a_shape_ok(kind: i32, width: i32) -> bool {
    match kind {
        42 => width % 64 == 0,
        8 | 140 => width >= 256 && width % 256 == 0,
        _ => false,
    }
}

/// Returns true when CUDA libraries and `device` can be initialized.
pub fn is_available(device: usize) -> bool {
    cfg!(target_os = "linux")
        && nvrtc::ensure_libraries().is_ok()
        && CudaContext::new(device).is_ok()
}

/// Returns true when at least one live offloaded MoE layer caches fewer than
/// all of its experts in VRAM.
pub fn has_partial_expert_cache() -> bool {
    wave4_device::has_partial_expert_cache()
}

/// Open the native CUDA backend for the model's architecture.
pub fn open_backend(
    path: &Path,
    config: &Config,
    options: CudaOptions,
) -> Result<Box<dyn Backend>> {
    if crate::plt1::is_plt2_file(path) {
        if options.auto_tune.is_some() {
            return Err(invalid("--auto-tune currently supports GGUF models only"));
        }
        return plt2_runtime::open_backend(path, config, options);
    }
    let metadata = crate::gguf::Gguf::read_scalar_metadata(path)?;
    match metadata.get("general.architecture") {
        Some(crate::gguf::Value::Text(arch))
            if matches!(arch.as_str(), "gemma4" | "gemma-embedding2") =>
        {
            if options.auto_tune.is_some() {
                return Err(invalid(format!(
                    "CUDA --auto-tune does not yet support {arch} architecture"
                )));
            }
            return gemma4_device::open(path, config, options);
        }
        Some(crate::gguf::Value::Text(arch)) if arch == "lfm3" => {
            if options.auto_tune.is_some() {
                return Err(invalid(format!(
                    "CUDA --auto-tune does not yet support {arch} architecture"
                )));
            }
            return lfm3_device::open(path, config, options);
        }
        Some(crate::gguf::Value::Text(arch))
            if matches!(arch.as_str(), "muse-glimmer" | "ricursive" | "flint") =>
        {
            if options.auto_tune.is_some() {
                return Err(invalid(format!(
                    "CUDA --auto-tune does not yet support {arch} architecture"
                )));
            }
            return wave3_device::open(path, config, options);
        }
        Some(crate::gguf::Value::Text(arch))
            if matches!(
                arch.as_str(),
                "nemotron_h"
                    | "nemotron_h_moe"
                    | "inkling2"
                    | "inkling2_loop"
                    | "qwen4exp"
            ) =>
        {
            if options.auto_tune.is_some() {
                return Err(invalid(format!(
                    "CUDA --auto-tune does not yet support {arch} architecture"
                )));
            }
            return wave4_device::open(path, config, options);
        }
        Some(crate::gguf::Value::Text(arch))
            if matches!(arch.as_str(), "qwen35" | "qwen35moe") =>
        {
            if options.auto_tune.is_some() {
                return Err(invalid(format!(
                    "CUDA --auto-tune does not yet support {arch} architecture"
                )));
            }
            if options.sparse_kv_tokens.is_some() {
                return Err(invalid(
                    "--sparse-kv is not supported for hybrid qwen35/qwen35moe models",
                ));
            }
            return qwen35_device::open(path, config, options);
        }
        Some(crate::gguf::Value::Text(arch)) if arch == "hypersphere_resolvent" => {
            if options.auto_tune.is_some() {
                return Err(invalid(format!(
                    "CUDA --auto-tune does not yet support {arch} architecture"
                )));
            }
            return hypersphere_resolvent_device::open(path, config, options);
        }
        Some(crate::gguf::Value::Text(arch)) if arch == "deepseek41" => {
            return deepseek41_device::open(path, config, options);
        }
        _ => {}
    }
    Ok(Box::new(CudaBackend::open(path, config, options)?))
}

/// A backend holding `options.slots` sequences. The Qwen3.5 reference backend
/// has one sequence and is refused; `gemma4`, `lfm3`, and `hypersphere_resolvent`
/// support multi-slot.
pub fn open_slot_backend(
    path: &Path,
    config: &Config,
    options: CudaOptions,
) -> Result<Box<dyn crate::slots::SlotBackend>> {
    if options.auto_tune.is_some() {
        return Err(invalid("CUDA --auto-tune currently requires --parallel 1"));
    }
    if crate::plt1::is_plt2_file(path) {
        return plt2_runtime::open_slot_backend(path, config, options);
    }
    let metadata = crate::gguf::Gguf::read_scalar_metadata(path)?;
    match metadata.get("general.architecture") {
        Some(crate::gguf::Value::Text(arch))
            if matches!(arch.as_str(), "gemma4" | "gemma-embedding2") =>
        {
            return gemma4_device::open_slots(path, config, options);
        }
        Some(crate::gguf::Value::Text(arch)) if arch == "lfm3" => {
            return lfm3_device::open_slots(path, config, options);
        }
        Some(crate::gguf::Value::Text(arch))
            if matches!(arch.as_str(), "muse-glimmer" | "ricursive" | "flint") =>
        {
            return wave3_device::open_slots(path, config, options);
        }
        Some(crate::gguf::Value::Text(arch))
            if matches!(
                arch.as_str(),
                "nemotron_h"
                    | "nemotron_h_moe"
                    | "inkling2"
                    | "inkling2_loop"
                    | "qwen4exp"
            ) =>
        {
            return wave4_device::open_slots(path, config, options);
        }
        Some(crate::gguf::Value::Text(arch))
            if matches!(arch.as_str(), "qwen35" | "qwen35moe") =>
        {
            return Err(invalid(
                "--parallel above 1 is not supported for this model",
            ));
        }
        Some(crate::gguf::Value::Text(arch)) if arch == "hypersphere_resolvent" => {
            return hypersphere_resolvent_device::open_slots(path, config, options);
        }
        Some(crate::gguf::Value::Text(arch)) if arch == "deepseek41" => {
            return Err(invalid(
                "--parallel above 1 is not supported for deepseek41 yet",
            ));
        }
        _ => {}
    }
    Ok(Box::new(CudaBackend::open(path, config, options)?))
}

impl CudaBackend {
    pub fn open(path: &Path, config: &Config, options: CudaOptions) -> Result<Self> {
        Self::open_internal(path, config, options, None)
    }

    /// Open a CUDA backend backed by a shared [`CudaContext`], a dedicated
    /// `CU_STREAM_NON_BLOCKING` [`CudaStream`] (eliminating legacy stream-0 fallback),
    /// and an explicit VRAM budget granted by `VramArbiter`.
    pub fn open_with_runtime(
        path: &Path,
        config: &Config,
        mut options: CudaOptions,
        context: Arc<CudaContext>,
        stream: Arc<CudaStream>,
        budget_bytes: u64,
    ) -> Result<Self> {
        options.memory_limit_bytes = options.memory_limit_bytes.min(budget_bytes);
        Self::open_internal(path, config, options, Some((context, stream)))
    }

    fn open_internal(
        path: &Path,
        config: &Config,
        mut options: CudaOptions,
        injected_runtime: Option<(Arc<CudaContext>, Arc<CudaStream>)>,
    ) -> Result<Self> {
        config.validate()?;
        let sparse_kv_tokens = normalize_sparse_kv_tokens(options.sparse_kv_tokens)?;
        options.sparse_kv_tokens = sparse_kv_tokens;
        if options.slots == 0 || options.slots > crate::slots::MAX_SLOTS {
            return Err(invalid(format!(
                "slots must be between 1 and {}",
                crate::slots::MAX_SLOTS
            )));
        }
        if !cfg!(target_os = "linux") {
            return Err(invalid("CUDA backend currently supports Linux only"));
        }
        if options.memory_limit_bytes == 0 || config.context_tokens > 65535 {
            return Err(invalid(
                "CUDA requires a positive device budget and context <= 65535",
            ));
        }
        if let Some(at_cfg) = &options.auto_tune {
            at_cfg.policy.validate()?;
            if options.slots > 1 {
                return Err(invalid("CUDA --auto-tune currently requires --parallel 1"));
            }
            if crate::plt1::is_plt1_file(path) || crate::plt1::is_plt2_file(path) {
                return Err(invalid("--auto-tune currently supports GGUF models only"));
            }
            options.decode_graph = false;
        }
        nvrtc::ensure_libraries().map_err(failure)?;
        let (context, injected_stream) = match injected_runtime {
            Some((ctx, stream)) => {
                ctx.bind_to_thread().map_err(failure)?;
                (ctx, Some(stream))
            }
            None => (CudaContext::new(options.device).map_err(failure)?, None),
        };
        let major = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(failure)?;
        let minor = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(failure)?;
        if options.matmul.tensor_cores() && major < 8 {
            return Err(invalid(
                "TF32 tensor-core mode requires compute capability >=8.0",
            ));
        }
        if options.matmul == CudaMatmul::ResidualInt8Research
            && (major < 6 || (major == 6 && minor < 1))
        {
            return Err(invalid(
                "residual INT8 research requires compute capability >=6.1",
            ));
        }
        if options.matmul.integer_mma() && major < 8 {
            return Err(invalid(
                "residual MMA3 research requires compute capability >=8.0",
            ));
        }
        #[cfg(feature = "qtip-research")]
        let mut weights = Weights::open_qtip3_deferred(path, config)?;
        #[cfg(not(feature = "qtip-research"))]
        let mut weights = Weights::open_deferred(path, config)?;
        let s = &weights.spec;
        let has_qtip = s
            .info
            .tensor_types
            .iter()
            .any(|kind| kind == "QTIP3" || kind == "QTIP2");
        if has_qtip
            && !matches!(
                options.matmul,
                CudaMatmul::F32 | CudaMatmul::F32Tiled | CudaMatmul::Int8Fast
            )
        {
            return Err(invalid(
                "QTIP3 CUDA requires --cuda-matmul f32, f32-tiled or int8-fast",
            ));
        }
        if matches!(
            s.info.architecture.as_str(),
            "gpt2" | "starcoder2" | "bloom" | "gptneox" | "olmo"
        ) && (options.decode_graph || options.matmul != CudaMatmul::F32)
        {
            return Err(invalid(format!(
                "{} CUDA requires f32 matmul without a decode graph",
                s.info.architecture
            )));
        }
        let has_nvfp4 = s.info.tensor_types.iter().any(|kind| kind == "NVFP4");
        if has_nvfp4
            && (s.experts != 0
                || !matches!(
                    options.matmul,
                    CudaMatmul::F32Tiled | CudaMatmul::Int8Prefill | CudaMatmul::Int8Fast
                ))
        {
            return Err(invalid(
                "native NVFP4 CUDA requires a dense model and f32-tiled, int8-prefill or int8-fast matmul",
            ));
        }
        let has_fp8 = spec_has_fp8(s);
        if has_fp8 && s.experts != 0 {
            return Err(invalid(
                "native FP8_B128 CUDA currently supports dense models only",
            ));
        }
        if s.info.tensor_types.iter().any(|kind| kind == "Q5_K") && s.experts != 0 {
            return Err(invalid("Q5_K CUDA currently supports dense models only"));
        }
        if s.info.tensor_types.iter().any(|kind| {
            matches!(
                kind.as_str(),
                "Q4_0" | "Q4_1" | "Q5_1" | "Q2_K" | "Q3_K" | "IQ4_NL"
            )
        }) && (s.experts != 0 || options.decode_graph || options.matmul != CudaMatmul::F32)
        {
            return Err(invalid(
                "Q4_0/Q4_1/Q5_1/Q2_K/Q3_K/IQ4_NL CUDA requires dense f32 matmul without a decode graph",
            ));
        }
        if options.decode_graph
            && weights.gemma.is_none()
            && !fused_attention_supported(s)
            && !split_attention_supported(s, options.matmul)
        {
            return Err(invalid(
                "decode graph requires head dimension <=256 and context <=1024 \
                 (any context with --cuda-matmul f32-tiled)",
            ));
        }
        if s.used > 65535
            || s.hidden
                .checked_mul(s.used)
                .is_none_or(|n| n > i32::MAX as usize)
        {
            return Err(invalid("expert batch exceeds CUDA indexing"));
        }
        if sparse_kv_tokens.is_some() {
            if !options.matmul.f32_tiled() {
                return Err(invalid(
                    "--sparse-kv requires --cuda-matmul f32-tiled, int8-prefill, or int8-fast",
                ));
            }
            if weights.gemma.is_some()
                || weights.embedding_norm.is_some()
                || s.dim == 0
                || s.dim > 128
                || !s.dim.is_multiple_of(4)
                || s.kv_heads == 0
                || !s.heads.is_multiple_of(s.kv_heads)
                || !(1..=8).contains(&(s.heads / s.kv_heads))
            {
                return Err(invalid(
                    "--sparse-kv requires standard GQA/MHA attention with head_dim <= 128 and group <= 8",
                ));
            }
        }
        #[cfg(feature = "qtip-research")]
        let is_plt1_open = crate::plt1::is_plt1_file(path);
        #[cfg(not(feature = "qtip-research"))]
        let _is_plt1_open = false;
        #[cfg(feature = "qtip-research")]
        let disable_eagle3 = options.slots > 1
            || std::env::var("PALITO_NO_EAGLE3").is_ok_and(|v| !v.is_empty() && v != "0");
        #[cfg(feature = "qtip-research")]
        let will_load_eagle3 = is_plt1_open
            && !disable_eagle3
            && std::fs::File::open(path)
                .ok()
                .and_then(|mut f| crate::plt1::Plt1Index::read_from(&mut f).ok())
                .is_some_and(|idx| {
                    idx.sections
                        .iter()
                        .any(|sec| sec.kind == crate::plt1::SectionKind::Eagle3SpecHead)
                });
        #[cfg(not(feature = "qtip-research"))]
        let will_load_eagle3 = false;

        let deferred_embedding = if cfg!(unix)
            && weights.output.is_some()
            && options.slots == 1
            && !has_qtip
            && !will_load_eagle3
            && matches!(
                weights.embedding.storage,
                Storage::DeferredPacked { length, .. } if length >= (64 << 20)
            ) {
            DeferredEmbedding::try_from_tensor(&mut weights.embedding, &context)?
        } else {
            None
        };

        weights.spec.multi_slot = options.slots > 1;
        let (free, _) = result::mem_get_info().map_err(failure)?;
        let free_u64 = free as u64;
        let kv_format = resolve_kv_and_fit_context(path, &mut weights, &options, free_u64)?;

        let base_source = concat!(
            include_str!("cuda/kernels.cu"),
            "\n",
            include_str!("cuda/prefill.cu"),
            "\n",
            include_str!("cuda/attention.cu")
        );
        #[cfg(feature = "cuda-packed-reduction-research")]
        let packed_reduction_source;
        #[cfg(feature = "cuda-packed-reduction-research")]
        let base_source = if options.matmul == CudaMatmul::ResidualMma3Research {
            let prefix = if cfg!(feature = "cuda-packed-down-research") {
                "#define CUDA_PACKED_DOWN_RESEARCH 1\n"
            } else {
                ""
            };
            let gate_up = if cfg!(feature = "cuda-packed-gate-up-research") {
                "#define CUDA_PACKED_GATE_UP_RESEARCH 1\n"
            } else {
                ""
            };
            packed_reduction_source =
                format!("{prefix}{gate_up}#define CUDA_PACKED_REDUCTION_RESEARCH 1\n{base_source}");
            &packed_reduction_source
        } else {
            base_source
        };
        #[cfg(feature = "cuda-block-reduction-research")]
        let block_reduction_source;
        #[cfg(feature = "cuda-block-reduction-research")]
        let base_source = if options.matmul == CudaMatmul::ResidualMma3Research {
            block_reduction_source =
                format!("#define CUDA_BLOCK_REDUCTION_RESEARCH 1\n{base_source}");
            &block_reduction_source
        } else {
            base_source
        };
        let base_source = if options.decode_graph {
            format!("{base_source}\n{}", include_str!("cuda/decode.cu"))
        } else {
            base_source.to_owned()
        };
        let source = if options.matmul.tensor_cores() || options.matmul == CudaMatmul::Int8Fast {
            format!("{base_source}\n{}", include_str!("cuda/tensorcore.cu"))
        } else {
            base_source
        };
        let source = match options.matmul {
            CudaMatmul::ResidualInt8Research => format!(
                "{source}\n{}\n{}",
                include_str!("cuda/residual.cu"),
                include_str!("cuda/residual_tile.cu")
            ),
            CudaMatmul::ResidualMma3Research | CudaMatmul::Int8Prefill | CudaMatmul::Int8Fast => {
                format!(
                    // Expert C3 MMQ, Qwen3-30B 2.9k prompt: NVRTC 12.8 PTX is fastest with
                    // 2 blocks/SM (348 ms TTFT; 1 block 374 ms), NVRTC 13.3 spills 3.7x
                    // more at 128 registers (420 ms) and is fastest with 1 block (352 ms).
                    "#define MMQ_C3_GROUPED_BLOCKS {}\n{source}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
                    if cache::nvrtc_version()?.0 >= 13 {
                        1
                    } else {
                        2
                    },
                    include_str!("cuda/residual.cu"),
                    include_str!("cuda/residual_precise.cu"),
                    include_str!("cuda/residual_mma.cu"),
                    include_str!("cuda/mmq.cu"),
                    include_str!("cuda/moe_prefill.cu"),
                    include_str!("cuda/attention_mma.cu"),
                    include_str!("cuda/gemm_f16.cu")
                )
            }
            _ => source,
        };
        let source = if cfg!(feature = "cuda-parallel-grouping-research")
            && options.matmul == CudaMatmul::ResidualMma3Research
        {
            format!("{source}\n{}", include_str!("cuda/grouping_parallel.cu"))
        } else {
            source
        };
        let source = if options.matmul.f32_tiled() {
            format!(
                "#define CUDA_PACKED_DECODE 1\n#define CUDA_REGISTER_PREFILL 1\n#define CUDA_NATIVE_HALF 1\n{source}\n{}",
                include_str!("cuda/gemm.cu")
            )
        } else {
            source
        };
        let source = if options.matmul == CudaMatmul::ResidualMma3Research {
            format!("#define CUDA_NORMALIZED_ATTENTION 1\n{source}")
        } else {
            source
        };
        let source = match kv_format {
            kv::KvFormat::F16 => format!("#define CUDA_KV_F16 1\n{source}"),
            kv::KvFormat::Q8 => format!("#define CUDA_KV_Q8 1\n{source}"),
            kv::KvFormat::Q4 => format!("#define CUDA_KV_Q4 1\n{source}"),
            kv::KvFormat::F32 => source,
        };
        let source = if options.matmul == CudaMatmul::Int8Prefill
            || (options.matmul == CudaMatmul::Int8Fast && kv_format == kv::KvFormat::F32)
        {
            format!("#define CUDA_SPLIT_FP16_ATTN 1\n{source}")
        } else {
            source
        };
        let source = if cfg!(feature = "cuda-mma3-wide-rows-research")
            && options.matmul == CudaMatmul::ResidualMma3Research
        {
            format!("#define CUDA_MMA3_WIDE_ROWS_RESEARCH 1\n{source}")
        } else {
            source
        };
        let source = if cfg!(feature = "cuda-mma3-splitk-research")
            && options.matmul == CudaMatmul::ResidualMma3Research
        {
            format!("#define CUDA_MMA3_SPLITK_RESEARCH 1\n{source}")
        } else {
            source
        };
        let source = if cfg!(feature = "cuda-decode-fusion-research")
            && options.matmul == CudaMatmul::ResidualMma3Research
        {
            format!("#define CUDA_DECODE_FUSION_RESEARCH 1\n{source}")
        } else {
            source
        };
        #[cfg(feature = "cuda-attention-reuse-research")]
        let source = if options.matmul == CudaMatmul::ResidualMma3Research {
            let pair = if cfg!(feature = "cuda-attention-query-pair-research") {
                "#define CUDA_ATTENTION_QUERY_PAIR_RESEARCH 1\n"
            } else {
                ""
            };
            format!("{pair}#define CUDA_ATTENTION_REUSE_RESEARCH 1\n{source}")
        } else {
            source
        };
        let ptx = cache::compile(
            options.kernel_cache_dir.as_deref(),
            &source,
            CompileOptions {
                fmad: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )?;
        let module = context.load_module(ptx).map_err(failure)?;
        let mut functions = HashMap::new();
        let mut dynamic_shared = HashMap::new();
        for name in [
            "embedding",
            "embedding_from_mapped",
            "check_finite",
            "matvec",
            "normalize",
            "layer_norm_affine",
            "layer_norm_plain",
            "add_position_embedding",
            "gelu_row_bias",
            "head_norm",
            "rotary",
            "rotary_partial_neox",
            "rotary_factored",
            "rotary_mrope_3d",
            "add_row_bias",
            "cache_kv",
            "attention_scores",
            "alibi_attention_scores",
            "attention_values",
            "gemma_attention_scores",
            "gemma_attention_values",
            "gemma_embedding_scale",
            "gemma_geglu",
            "gemma_softcap",
            "router",
            "router_full_softmax",
            "swiglu",
            "residual",
            "combine",
            "prefill_matmul",
            "prefill_matmul_8",
            "rotary_factored_cache_kv_batch",
            "rotary_factored_cache_kv_batch_graph",
            "rotary_tree",
            "rotary_factored_tree",
            "attention_tree",
            "prefill_embedding",
            "group_experts",
            "grouped_matmul",
            "combine_batch",
            "attention_fused",
            "attention_warp128",
            "attention_warp128_decode",
            "prefill_matmul_tiled",
            "group_experts_tiled",
            "grouped_matmul_tiled",
        ] {
            let entry = match name {
                "matvec" if options.matmul.f32_tiled() => "matvec_packed_rows",
                "normalize" if options.matmul.f32_tiled() => "normalize_warp",
                _ => name,
            };
            functions.insert(name, module.load_function(entry).map_err(failure)?);
        }
        if has_nvfp4 {
            functions.extend(nvfp4::projection_kernels(
                &context,
                (major, minor),
                options.kernel_cache_dir.as_deref(),
            )?);
        }
        let fp8_kernels = if has_fp8 {
            Some(fp8::Fp8Kernels::compile(
                &context,
                (major, minor),
                options.kernel_cache_dir.as_deref(),
            )?)
        } else {
            None
        };
        if options.matmul.f32_tiled() {
            for name in [
                "matvec_q6k_multi8",
                "matvec_q6k_multi16",
                "matvec_q6k_mma16",
                "matvec_q6k_lmhead_f32",
                "matvec_q4k_multi8",
                "eagle3_concat3",
                "eagle3_norm_cat",
                "residual_unit_norm",
                "combine_unit_norm",
                "group_experts_reg32",
                "grouped_matmul_reg32x32",
                "grouped_matmul_reg32_counted",
                "grouped_matmul_coalesced_k32",
                "grouped_matmul_unroll8",
                "prefill_matmul_ref2x16",
                "matvec_packed_gate_up_rows",
                "router_warp128",
                "router_warp64_full_softmax",
                "olmoe_qk_norm_rope_cache_decode",
                "attention_split",
                "attention_split_decode",
                "attention_combine",
                "attention_combine_decode",
                "attention_split_gqa",
                "attention_split_gqa_decode",
                "attention_combine_chunks",
                "attention_split_head",
                "attention_split_head_decode",
                "attention_split_group",
                "attention_split_group_decode",
                "attention_split_group_batch",
                "attention_prefill_flash4",
                "attention_prefill_flash4_dim",
                "gemm_packed_dense",
                "gemm_packed_grouped",
                "group_experts_fast32",
                "attention_combine_group",
                "attention_combine_group_decode",
                "attention_split_group_batch_graph",
                "attention_combine_group_batch",
                "attention_combine_group_batch_graph",
                "attention_split_group_shared",
                "attention_split_group_shared_graph",
                "attention_combine_group_shared",
                "attention_combine_group_shared_graph",
                "attention_tree_prefix_shared",
                "attention_tree_prefix_shared_graph",
                "attention_tree_combine",
                "attention_tree_combine_graph",
                "quest_build_page_bounds",
                "quest_update_page_on_boundary",
                "quest_update_and_select_pages_decode",
                "quest_score_pages",
                "quest_score_pages_tree_graph",
                "quest_score_and_update_decode",
                "quest_topk_pages",
                "quest_topk_pages_decode",
                "quest_topk_pages_tree_graph",
                "quest_select_pages",
                "quest_select_pages_decode",
                "quest_select_pages_tree_graph",
                "attention_split_group_sparse",
                "attention_split_group_sparse_decode",
                "attention_combine_group_sparse",
                "attention_combine_group_sparse_decode",
                "attention_tree_prefix_shared_sparse",
                "attention_tree_prefix_shared_sparse_graph",
                "attention_tree_combine_sparse",
                "attention_tree_combine_sparse_graph",
                "attention_combine_wide",
                "attention_combine_wide_decode",
                "attention_combine_chunks_decode",
                "qkv_head_norm_rope_cache",
                "qkv_head_norm_rope_cache_decode",
                "qkv_splitk_head_norm_rope_cache_decode",
                "qkv_head_norm_rope_cache_batch",
                "qkv_head_norm_rope_cache_batch_graph",
                "matvec_packed_qkv_rows",
                "matvec_f16_rows",
                "matvec_f16_qkv",
                "matvec_f16_gate_up",
                "matvec_f16_lmhead",
                "residual_rmsnorm",
                "combine_rmsnorm",
            ] {
                functions.insert(name, module.load_function(name).map_err(failure)?);
            }
            if options.matmul == CudaMatmul::ResidualInt8Research {
                for name in ["residual_quantize32", "residual_matmul32"] {
                    functions.insert(name, module.load_function(name).map_err(failure)?);
                }
            }
            if options.matmul.tensor_prefill() {
                for name in [
                    "gemm_f16",
                    "gemm_f16_small",
                    "gemm_f16_small_bk64",
                    "gemm_f16_small_bk64_qkv",
                    "gemm_f16_small_bk64_gate_up",
                    "f16_splitk_reduce_qkv",
                    "f16_splitk_reduce_swiglu",
                    "mmq_splitk_reduce",
                ] {
                    functions.insert(name, module.load_function(name).map_err(failure)?);
                }
            }
            if options.matmul == CudaMatmul::Int8Fast {
                for name in [
                    "quantize32_q8",
                    "swiglu_quantize32_q8",
                    "quantize_dp4a_q8_1",
                    "matvec_q8_1_rows",
                    "matvec_q8_1_lmhead",
                    "matvec_qkv_q8_1_rows",
                    "matvec_gate_up_q8_1_rows",
                    "repack_q6k_soa_chunk",
                    "matvec_q6k_soa",
                    "matvec_qkv_q6k_soa",
                    "matvec_gate_up_q6k_soa",
                    "matvec_q6k_soa_lmhead",
                    "attention_combine_rows_q8_1_decode",
                    "matvec_q6k_q8_1_fast",
                    "matvec_qkv_q6k_q8_1_fast",
                    "matvec_gate_up_q6k_q8_1_fast",
                    "matvec_q8_0_fast",
                    "matvec_qkv_q8_0_fast",
                    "matvec_gate_up_q8_0_fast",
                    "matvec_q8_0_lmhead_fast",
                    "gemm_q8_0_small_32",
                    "gemm_q8_0_small_64",
                    "gemm_q8_0_small_qkv_32",
                    "gemm_q8_0_small_qkv_64",
                    "gemm_q8_0_small_gate_up_32",
                    "gemm_q8_0_small_gate_up_64",
                    "q8_splitk_reduce_swiglu_q8",
                    "normalize_warp_q8_1",
                    "residual_rmsnorm_q8_1",
                    "combine_rmsnorm_q8_1",
                    "head_norm_rotary",
                    "prefill_matmul_tf32",
                    "mmq_splitk_reduce",
                    "mmq_c1_pipe128",
                    "mmq_c1_pipe128_splitk",
                    "mmq_c1_pipe64",
                    "mmq_c1_pipe32",
                    "mmq_c1_pipe32_splitk",
                    "mmq_q6k_pipe32",
                    "mmq_q6k_pipe32_splitk",
                    "mmq_q6k_soa_128",
                    "mmq_q6k_soa_128_splitk",
                    "mmq_q6k_soa_64",
                    "mmq_q6k_soa_64_splitk",
                    "mmq_q6k_soa_32",
                    "mmq_q6k_soa_32_splitk",
                    "router_tf32_tiled",
                    "router_tf32_small",
                    "group_experts_mixed",
                    "group_experts_mixed64",
                    "moe_q4_v2_32",
                    "moe_q4_v2_64",
                    "moe_q4_v2_128",
                    "moe_q4_v2_gate_up_32",
                    "moe_q4_v2_gate_up_64",
                    "moe_q4_v2_gate_up_128",
                    "moe_q6_v2_32",
                    "moe_q6_v2_64",
                    "moe_q6_v2_128",
                    "moe_q6_v2_gate_up_32",
                    "moe_q6_v2_gate_up_64",
                    "moe_q6_v2_gate_up_128",
                ] {
                    functions.insert(name, module.load_function(name).map_err(failure)?);
                }
                match kv_format {
                    kv::KvFormat::F16 => {
                        for (base, entry) in [
                            (
                                "attention_prefill_mma_fast",
                                "attention_prefill_mma_fast_f16",
                            ),
                            (
                                "attention_prefill_mma_fast4",
                                "attention_prefill_mma_fast4_f16",
                            ),
                            (
                                "attention_prefill_mma_fast_mha",
                                "attention_prefill_mma_fast_mha_f16",
                            ),
                            (
                                "attention_prefill_mma_fast_mha96",
                                "attention_prefill_mma_fast_mha96_f16",
                            ),
                            (
                                "attention_prefill_mma_fast_g4d64",
                                "attention_prefill_mma_fast_g4d64_f16",
                            ),
                            (
                                "attention_prefill_mma_fast_g4d128",
                                "attention_prefill_mma_fast_g4d128_f16",
                            ),
                            (
                                "attention_prefill_mma_fast4_g4d128",
                                "attention_prefill_mma_fast4_g4d128_f16",
                            ),
                            ("attention_decode_mma", "attention_decode_mma_fast_f16"),
                            (
                                "attention_decode_mma_decode",
                                "attention_decode_mma_fast_decode_f16",
                            ),
                            ("attention_decode_mma_v2_f16", "attention_decode_mma_v2_f16"),
                            (
                                "attention_decode_mma_v2_decode_f16",
                                "attention_decode_mma_v2_decode_f16",
                            ),
                            ("attention_combine_rows_v2", "attention_combine_rows_v2"),
                            (
                                "attention_combine_rows_v2_decode",
                                "attention_combine_rows_v2_decode",
                            ),
                            (
                                "attention_combine_rows_v2_q8_1_decode",
                                "attention_combine_rows_v2_q8_1_decode",
                            ),
                            (
                                "attention_decode_mma_sparse",
                                "attention_decode_mma_sparse_f16",
                            ),
                            (
                                "attention_decode_mma_sparse_decode",
                                "attention_decode_mma_sparse_decode_f16",
                            ),
                            ("attention_tree_prefix_mma", "attention_tree_prefix_mma_f16"),
                            (
                                "attention_tree_prefix_mma_graph",
                                "attention_tree_prefix_mma_graph_f16",
                            ),
                            (
                                "attention_tree_prefix_mma_sparse",
                                "attention_tree_prefix_mma_sparse_f16",
                            ),
                            (
                                "attention_tree_prefix_mma_sparse_graph",
                                "attention_tree_prefix_mma_sparse_graph_f16",
                            ),
                            ("attention_combine_rows", "attention_combine_rows"),
                            (
                                "attention_combine_rows_decode",
                                "attention_combine_rows_decode",
                            ),
                            ("cache_kv_slots", "cache_kv_slots_f16"),
                            (
                                "attention_prefill_slots",
                                "attention_prefill_mma_fast4_g4d128_slots_f16",
                            ),
                            ("qkv_rope_cache_slots", "qkv_head_norm_rope_cache_slots_f16"),
                            ("attention_decode_mma_slots", "attention_decode_mma_slots_f16"),
                            ("attention_combine_rows_slots", "attention_combine_rows_slots"),
                            ("attention_slots_prefix", "attention_slots_prefix_f16"),
                            ("attention_slots_suffix", "attention_slots_suffix_f16"),
                            (
                                "attention_combine_rows_slots_cascade",
                                "attention_combine_rows_slots_cascade",
                            ),
                            (
                                "attention_combine_rows_o_prep_decode",
                                "attention_combine_rows_o_prep_decode",
                            ),
                            (
                                "attention_combine_rows_sparse",
                                "attention_combine_rows_sparse",
                            ),
                            (
                                "attention_combine_rows_sparse_decode",
                                "attention_combine_rows_sparse_decode",
                            ),
                        ] {
                            functions.insert(base, module.load_function(entry).map_err(failure)?);
                        }
                    }
                    kv::KvFormat::Q8 => {
                        for (base, entry) in [
                            (
                                "attention_prefill_mma_fast",
                                "attention_prefill_mma_fast_q8",
                            ),
                            (
                                "attention_prefill_mma_fast4",
                                "attention_prefill_mma_fast4_q8",
                            ),
                            (
                                "attention_prefill_mma_fast_mha",
                                "attention_prefill_mma_fast_mha_q8",
                            ),
                            (
                                "attention_prefill_mma_fast_mha96",
                                "attention_prefill_mma_fast_mha96_q8",
                            ),
                            (
                                "attention_prefill_mma_fast_g4d64",
                                "attention_prefill_mma_fast_g4d64_q8",
                            ),
                            (
                                "attention_prefill_mma_fast_g4d128",
                                "attention_prefill_mma_fast_g4d128_q8",
                            ),
                            (
                                "attention_prefill_mma_fast4_g4d128",
                                "attention_prefill_mma_fast4_g4d128_q8",
                            ),
                            ("attention_decode_mma", "attention_decode_mma_q8"),
                            (
                                "attention_decode_mma_decode",
                                "attention_decode_mma_decode_q8",
                            ),
                            (
                                "attention_decode_mma_sparse",
                                "attention_decode_mma_sparse_q8",
                            ),
                            (
                                "attention_decode_mma_sparse_decode",
                                "attention_decode_mma_sparse_decode_q8",
                            ),
                            ("attention_tree_prefix_mma", "attention_tree_prefix_mma_q8"),
                            (
                                "attention_tree_prefix_mma_graph",
                                "attention_tree_prefix_mma_graph_q8",
                            ),
                            (
                                "attention_tree_prefix_mma_sparse",
                                "attention_tree_prefix_mma_sparse_q8",
                            ),
                            (
                                "attention_tree_prefix_mma_sparse_graph",
                                "attention_tree_prefix_mma_sparse_graph_q8",
                            ),
                            ("attention_combine_rows", "attention_combine_rows"),
                            (
                                "attention_combine_rows_decode",
                                "attention_combine_rows_decode",
                            ),
                            (
                                "attention_combine_rows_o_prep_decode",
                                "attention_combine_rows_o_prep_decode",
                            ),
                            (
                                "attention_combine_rows_sparse",
                                "attention_combine_rows_sparse",
                            ),
                            (
                                "attention_combine_rows_sparse_decode",
                                "attention_combine_rows_sparse_decode",
                            ),
                        ] {
                            functions.insert(base, module.load_function(entry).map_err(failure)?);
                        }
                    }
                    kv::KvFormat::Q4 => {
                        for (base, entry) in [
                            (
                                "attention_prefill_mma_fast",
                                "attention_prefill_mma_fast_q4",
                            ),
                            (
                                "attention_prefill_mma_fast4",
                                "attention_prefill_mma_fast4_q4",
                            ),
                            (
                                "attention_prefill_mma_fast_mha",
                                "attention_prefill_mma_fast_mha_q4",
                            ),
                            (
                                "attention_prefill_mma_fast_mha96",
                                "attention_prefill_mma_fast_mha96_q4",
                            ),
                            (
                                "attention_prefill_mma_fast_g4d64",
                                "attention_prefill_mma_fast_g4d64_q4",
                            ),
                            (
                                "attention_prefill_mma_fast_g4d128",
                                "attention_prefill_mma_fast_g4d128_q4",
                            ),
                            (
                                "attention_prefill_mma_fast4_g4d128",
                                "attention_prefill_mma_fast4_g4d128_q4",
                            ),
                            ("attention_decode_mma", "attention_decode_mma_q4"),
                            (
                                "attention_decode_mma_decode",
                                "attention_decode_mma_decode_q4",
                            ),
                            (
                                "attention_decode_mma_sparse",
                                "attention_decode_mma_sparse_q4",
                            ),
                            (
                                "attention_decode_mma_sparse_decode",
                                "attention_decode_mma_sparse_decode_q4",
                            ),
                            ("attention_tree_prefix_mma", "attention_tree_prefix_mma_q4"),
                            (
                                "attention_tree_prefix_mma_graph",
                                "attention_tree_prefix_mma_graph_q4",
                            ),
                            (
                                "attention_tree_prefix_mma_sparse",
                                "attention_tree_prefix_mma_sparse_q4",
                            ),
                            (
                                "attention_tree_prefix_mma_sparse_graph",
                                "attention_tree_prefix_mma_sparse_graph_q4",
                            ),
                            ("attention_combine_rows", "attention_combine_rows_q4"),
                            (
                                "attention_combine_rows_decode",
                                "attention_combine_rows_decode_q4",
                            ),
                            (
                                "attention_combine_rows_o_prep_decode",
                                "attention_combine_rows_o_prep_decode_q4",
                            ),
                            (
                                "attention_combine_rows_sparse",
                                "attention_combine_rows_sparse_q4",
                            ),
                            (
                                "attention_combine_rows_sparse_decode",
                                "attention_combine_rows_sparse_decode_q4",
                            ),
                        ] {
                            functions.insert(base, module.load_function(entry).map_err(failure)?);
                        }
                    }
                    kv::KvFormat::F32 => {
                        functions.insert(
                            "attention_prefill_mma",
                            module
                                .load_function("attention_prefill_mma")
                                .map_err(failure)?,
                        );
                    }
                }
                dynamic_shared = shared::configure(&context, &module, &functions)?;
                {
                    let q6k_query = module
                        .load_function("mmq_q6k_dynamic_shared")
                        .map_err(failure)?;
                    let qstream = injected_stream
                        .as_ref()
                        .cloned()
                        .unwrap_or_else(|| context.default_stream());
                    let mut qbytes = qstream.alloc_zeros::<i32>(1).map_err(failure)?;
                    let mut qargs = qstream.launch_builder(&q6k_query);
                    qargs.arg(&mut qbytes);
                    unsafe { qargs.launch(LaunchConfig::for_num_elems(1)) }.map_err(failure)?;
                    let q6k_soa_dyn = qstream.clone_dtoh(&qbytes).map_err(failure)?[0];
                    for name in ["mmq_q6k_soa_128", "mmq_q6k_soa_128_splitk"] {
                        if let Some(f) = functions.get(name) {
                            f.set_attribute(
                                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                q6k_soa_dyn,
                            )
                            .map_err(failure)?;
                            let _ = f.set_attribute(
                                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                                100,
                            );
                            dynamic_shared.insert(name, q6k_soa_dyn as u32);
                        }
                    }
                    for name in [
                        "mmq_q6k_pipe32",
                        "mmq_q6k_pipe32_splitk",
                        "mmq_q6k_soa_64",
                        "mmq_q6k_soa_64_splitk",
                        "mmq_q6k_soa_32",
                        "mmq_q6k_soa_32_splitk",
                        "attention_prefill_mma_fast",
                        "attention_prefill_mma_fast4",
                        "attention_prefill_mma_fast_mha",
                        "attention_prefill_mma_fast_mha96",
                        "attention_prefill_mma_fast_g4d64",
                        "attention_prefill_mma_fast_g4d128",
                        "attention_prefill_mma_fast4_g4d128",
                        "attention_decode_mma",
                        "attention_decode_mma_decode",
                        "attention_decode_mma_sparse",
                        "attention_decode_mma_sparse_decode",
                    ] {
                        if let Some(f) = functions.get(name) {
                            let _ = f.set_attribute(
                                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                                100,
                            );
                        }
                    }
                }
            }
            if options.matmul == CudaMatmul::Int8Prefill {
                for name in [
                    "quantize32_residual_pair",
                    "quantize32_residual_pair_q8w",
                    "residual_quantize32_precise3",
                    "mmq_c3",
                    "mmq_c3_rows32",
                    "mmq_c3_grouped",
                    "mmq_s16",
                    "mmq_s16_rows32",
                    "mmq_s16_grouped",
                    "attention_prefill_mma",
                    "attention_half_kv",
                    "attention_prefill_mma_half",
                ] {
                    functions.insert(name, module.load_function(name).map_err(failure)?);
                }
            }
            if options.matmul == CudaMatmul::ResidualMma3Research {
                if cfg!(feature = "cuda-attention-query-pair-research") {
                    let name = "attention_fused_query_pair";
                    functions.insert(name, module.load_function(name).map_err(failure)?);
                }
                if cfg!(feature = "cuda-mma3-wide-rows-research") {
                    let name = "residual_matmul_mma3_rows64";
                    functions.insert(name, module.load_function(name).map_err(failure)?);
                }
                if cfg!(feature = "cuda-mma3-splitk-research") {
                    for name in ["residual_matmul_mma3_splitk", "residual_splitk_reduce"] {
                        functions.insert(name, module.load_function(name).map_err(failure)?);
                    }
                }
                if cfg!(feature = "cuda-packed-down-research") {
                    let name = "matvec_packed_down_warp";
                    functions.insert(name, module.load_function(name).map_err(failure)?);
                }
                if cfg!(feature = "cuda-packed-gate-up-research") {
                    let name = "matvec_packed_gate_up";
                    functions.insert(name, module.load_function(name).map_err(failure)?);
                }
                if cfg!(feature = "cuda-decode-fusion-research") {
                    for name in ["matvec_packed_qkv", "router_warp128"] {
                        functions.insert(name, module.load_function(name).map_err(failure)?);
                    }
                }
                for name in ["residual_quantize32_precise3", "residual_matmul_mma3"] {
                    functions.insert(name, module.load_function(name).map_err(failure)?);
                }
                if cfg!(feature = "cuda-parallel-grouping-research") {
                    for name in ["group_parallel_count32", "group_parallel_emit32"] {
                        functions.insert(name, module.load_function(name).map_err(failure)?);
                    }
                }
            }
        }
        if options.matmul.tensor_cores() {
            for name in [
                "prefill_matmul_tf32",
                "grouped_matmul_tf32",
                "prefill_matmul_tf32x3",
                "grouped_matmul_tf32x3",
                "prefill_matmul_tf32x3_tiled",
                "grouped_matmul_tf32x3_tiled",
            ] {
                functions.insert(name, module.load_function(name).map_err(failure)?);
            }
        }
        if options.decode_graph {
            for name in [
                "embedding_decode",
                "rotary_decode",
                "rotary_factored_decode",
                "rotary_offset_decode",
                "rotary_factored_offset_decode",
                "rotary_factored_cache_kv_decode",
                "rotary_splitk_factored_cache_kv_decode",
                "cache_kv_decode",
                "attention_fused_decode",
                "gemma_attention_scores_decode",
                "gemma_attention_values_decode",
                "greedy_partials",
                "greedy_finish",
                "greedy_batch_argmax",
                "eagle3_argmax_d2t",
                "eagle3_argmax_d2t_step",
            ] {
                functions.insert(name, module.load_function(name).map_err(failure)?);
            }
        }
        let kv_overrides: &[(&str, &str)] = match kv_format {
            kv::KvFormat::F16 => kv::F16_KERNELS,
            kv::KvFormat::Q8 => kv::Q8_KERNELS,
            kv::KvFormat::Q4 => kv::Q4_KERNELS,
            kv::KvFormat::F32 => &[],
        };
        for &(name, entry) in kv_overrides {
            if functions.contains_key(name) {
                functions.insert(name, module.load_function(entry).map_err(failure)?);
            }
        }
        if kv_format == kv::KvFormat::Q4 {
            for &(name, entry) in kv::Q4_QUEST_KERNELS {
                if functions.contains_key(name) {
                    functions.insert(name, module.load_function(entry).map_err(failure)?);
                }
            }
        }
        let s = &weights.spec;
        let DeviceReservation {
            weight_bytes,
            kv_elements,
            kv_bytes,
            workspace_bytes,
            logits_bytes,
            reservation,
        } = device_reservation(path, &weights, &options, kv_format)?;
        let is_plt1_check = crate::plt1::is_plt1_file(path);
        let can_dense_offload = s.experts == 0
            && !is_plt1_check
            && options.slots == 1
            && options.auto_tune.is_none();
        let dense_offload_plan = if can_dense_offload
            && (options.gpu_layers.is_some()
                || admit(reservation, options.memory_limit_bytes, free_u64).is_err())
        {
            let layer_bytes: Vec<u64> = weights.layers.iter().map(layer_matrix_bytes).collect();
            let total_layer_bytes: u64 = layer_bytes.iter().copied().sum();
            let fixed_bytes = reservation.saturating_sub(total_layer_bytes);
            let headroom = 2u64 << 30;
            let vram_budget = options
                .memory_limit_bytes
                .min(free_u64.saturating_sub(headroom));
            let vram_for_layers = vram_budget.saturating_sub(fixed_bytes);
            let ram_avail = layer_offload::available_host_ram_bytes(4u64 << 30);
            let plan = layer_offload::plan_layer_tiers(
                &layer_bytes,
                vram_for_layers,
                ram_avail,
                options.gpu_layers,
            )?;
            if !plan.is_all_gpu() {
                options.decode_graph = false;
                Some(plan)
            } else {
                None
            }
        } else {
            None
        };
        if dense_offload_plan.is_none() {
            admit(reservation, options.memory_limit_bytes, free_u64).map_err(|error| {
                if options.slots > 1 {
                    invalid(format!(
                        "--parallel {} with {} context tokens per slot does not fit: {error}",
                        options.slots, s.info.context_tokens
                    ))
                } else {
                    error
                }
            })?;
        }
        let memory = MemoryUsage {
            allocation_domain: "cuda",
            weights_allocated_bytes: weight_bytes,
            kv_allocated_bytes: kv_bytes,
            kv_live_bytes: 0,
            workspace_allocated_bytes: workspace_bytes,
            logits_allocated_bytes: logits_bytes,
            token_state_allocated_bytes: if options.decode_graph {
                decode::DecodeState::bytes(s.info.vocab_tokens as usize) * u64::from(options.slots)
            } else {
                0
            },
            prefix_capacity_bytes: 0,
            prefix_allocated_bytes: 0,
            worker_scratch_bound_bytes: 0,
            numerical_reservation_bytes: reservation,
        };
        #[cfg(feature = "qtip-research")]
        let is_plt1 = crate::plt1::is_plt1_file(path);
        // The CUDA PLT1 path (slabs, kernels) is built only with `qtip-research`; without
        // it a .palito bundle would load as a plain GGUF and decode to non-finite logits.
        #[cfg(not(feature = "qtip-research"))]
        if crate::plt1::is_plt1_file(path) {
            return Err(Error::Invalid(
                ".palito (PLT1) models need palito built with the `qtip-research` feature for \
                 CUDA (for example `--features cuda,qtip-research`)"
                    .into(),
            ));
        }
        #[cfg(not(feature = "qtip-research"))]
        let is_plt1 = false;
        let stream = if let Some(stream) = injected_stream {
            stream
        } else if options.decode_graph || is_plt1 {
            // This backend owns one stream and never shares device buffers.
            unsafe {
                context.disable_event_tracking();
            }
            context.new_stream().map_err(failure)?
        } else {
            context.default_stream()
        };
        let verify_control = stream.alloc_zeros::<i32>(4).map_err(failure)?;
        let decode = if options.decode_graph {
            Some(decode::DecodeState::new(
                &stream,
                s.info.vocab_tokens as usize,
            )?)
        } else {
            None
        };
        let has_affine = weights.layers.iter().any(|l| l.affine.is_some());
        let mut work = Workspace::new(
            s,
            &stream,
            options.matmul,
            kv_format,
            sparse_kv_tokens,
            is_plt1 || has_affine,
        )?;
        if let Some(frac) = options.kv_pool_fraction {
            paged_kv::validate_kv_pool_fraction(frac)?;
        }
        let use_paged_kv = options.slots > 1
            && (options.paged_kv || options.kv_pool_fraction.is_some())
            && std::env::var_os("PALITO_NO_PAGED_KV").is_none()
            && kv_format == kv::KvFormat::F16
            && matches!(s.dim, 64 | 128 | 256)
            && sparse_kv_tokens.is_none()
            && s.kv_heads > 0
            && s.heads.is_multiple_of(s.kv_heads);
        let max_pages = s.info.context_tokens.div_ceil(QUEST_PAGE_TOKENS) as usize;
        let k_bounds_elements = if sparse_kv_tokens.is_some() {
            max_pages * s.kv_heads * 2 * s.dim
        } else {
            0
        };
        let mut keys = Vec::new();
        let mut values = Vec::new();
        let mut k_bounds = Vec::new();
        let (paged_kv_arena, paged_seq) = if use_paged_kv {
            let headroom = 2 * 1024 * 1024 * 1024u64;
            let non_kv_bytes = reservation.saturating_sub(kv_bytes);
            let limit_budget = options.memory_limit_bytes.saturating_sub(non_kv_bytes);
            let vram_budget = free_u64.saturating_sub(headroom).saturating_sub(non_kv_bytes);
            let available_kv_bytes = limit_budget.min(vram_budget);
            let pool_pages = paged_kv::compute_paged_kv_max_pages(
                options.slots as usize,
                s.info.context_tokens as usize,
                weights.layers.len(),
                s.kv_heads,
                s.dim,
                paged_kv::KvPageFormat::Fp16,
                options.kv_pool_fraction,
                available_kv_bytes,
            )?;
            let paged_cfg = paged_kv::PagedKvConfig {
                n_layers: weights.layers.len(),
                n_q_heads: s.heads,
                n_kv_heads: s.kv_heads,
                head_dim: s.dim,
                max_pages: pool_pages,
                max_seq_len: s.info.context_tokens as usize,
                format: paged_kv::KvPageFormat::Fp16,
                hot_tail_enabled: false,
                default_splits: 16,
            };
            let arena = paged_kv::PagedKvArena::new(
                context.clone(),
                stream.clone(),
                paged_cfg,
                options.kernel_cache_dir.as_deref(),
            )?;
            let seq0 = arena.new_sequence()?;
            (Some(arena), Some(seq0))
        } else {
            for _ in &weights.layers {
                keys.push(kv::KvBuffer::zeros(
                    &stream,
                    kv_elements as usize,
                    kv_format,
                )?);
                values.push(kv::KvBuffer::zeros(
                    &stream,
                    kv_elements as usize,
                    kv_format,
                )?);
                if k_bounds_elements > 0 {
                    k_bounds.push(
                        stream
                            .alloc_zeros::<u16>(k_bounds_elements)
                            .map_err(failure)?,
                    );
                }
            }
            (None, None)
        };
        let logits = vec![0.0; s.info.vocab_tokens as usize];
        let parked = slots::park_slots(
            &stream,
            &slots::SlotShape {
                slots: options.slots as usize,
                layers: weights.layers.len(),
                kv_elements: kv_elements as usize,
                k_bounds_elements,
                vocabulary: s.info.vocab_tokens as usize,
                kv_format,
                decode_graph: options.decode_graph,
                prefix_cache: options.prefix_cache,
            },
            paged_kv_arena.as_ref(),
        )?;
        let repack_q6k_fn = (options.matmul == CudaMatmul::Int8Fast
            && !is_plt1
            && s.experts == 0
            && weights.gemma.is_none()
            && options.auto_tune.is_none()
            && work.gate.len() * 4 >= 210)
        .then(|| functions.get("repack_q6k_soa_chunk"))
        .flatten();
        let offloaded_host_layers = dense_offload_plan
            .as_ref()
            .map(|plan| weights.layers.split_off(plan.gpu_layers));
        let mut upload_staging = DoublePinnedStaging::new(&stream);
        let (mut weights, autotune_state) = if let Some(at_cfg) = options.auto_tune.clone() {
            let (dev_weights, at_state) = upload_weights_with_autotune(
                path,
                weights,
                at_cfg,
                &context,
                &stream,
                &mut upload_staging,
            )?;
            (dev_weights, Some(at_state))
        } else {
            let dev_weights = weights.map(|t| {
                let repack = repack_q6k_fn.map(|f| (f, &mut work.gate));
                DeviceTensor::upload_with_pinned(t, &stream, &mut upload_staging, repack)
            })?;
            (dev_weights, None)
        };
        let dense_offload = match (dense_offload_plan, offloaded_host_layers) {
            (Some(plan), Some(offloaded)) if !offloaded.is_empty() => Some(
                DenseLayerOffload::new(&context, &stream, plan.gpu_layers, plan.ram_layers, offloaded)?,
            ),
            _ => None,
        };
        if repack_q6k_fn.is_some() {
            stream.memset_zeros(&mut work.gate).map_err(failure)?;
        }
        weights.spec.info.backend = format!(
            "rust-cuda-packed:device{}:{}",
            options.device,
            context.name().map_err(failure)?
        );
        let mut backend = Self {
            decode,
            parked,
            active_slot: 0,
            weights,
            dense_offload,
            stream,
            functions,
            dynamic_shared,
            work,
            keys,
            values,
            sparse_kv_tokens,
            k_bounds,
            quest_built_pages: 0,
            logits,
            state: State::default(),
            memory,
            matmul: options.matmul,
            kv_format,
            diagnostic: None,
            prefix: options.prefix_cache.then(prefix::PrefixCache::default),
            prompt_open: false,
            force_prefill_path: false,
            #[cfg(feature = "qtip-research")]
            qtip: None,
            qtip_chain: false,
            eagle3: None,
            fp8: fp8_kernels,
            slot_batch: None,
            slot_prefill: None,
            #[cfg(feature = "qtip-research")]
            plt1_hyb: None,
            #[cfg(feature = "qtip-research")]
            plt1_path: None,
            compute_cap: (major, minor),
            kernel_cache_dir: options.kernel_cache_dir.clone(),
            verify_graphs: HashMap::new(),
            verify_control,
            prompt_history: Vec::new(),
            eagle3_pending_start: 0,
            deferred_embedding,
            paged_kv: paged_kv_arena,
            paged_seq,
            paged_prefix_cache: options.prefix_cache,
            active_paged_append: None,
            autotune: autotune_state,
        };
        if backend.autotune.is_some() {
            backend.recompute_weight_memory();
        }
        #[cfg(feature = "qtip-research")]
        if has_qtip {
            let layers = &backend.weights.layers;
            let tensors = layers.iter().flat_map(|l| {
                [&l.q, &l.k, &l.v, &l.output, &l.up, &l.down]
                    .into_iter()
                    .chain(l.gate.as_ref())
            });
            backend.qtip = Some(qtip::QtipKernel::load(
                &context,
                (major, minor),
                options.kernel_cache_dir.as_deref(),
                tensors,
            )?);
            backend.qtip_chain = backend.weights.gemma.is_none()
                && backend.weights.layers.iter().all(|l| {
                    let gate = l.gate.as_ref();
                    l.router.is_none()
                        && l.affine.is_none()
                        && gate.is_some_and(|g| g.is_qtip() && g.width == l.up.width)
                        && [&l.q, &l.k, &l.v, &l.output, &l.up, &l.down]
                            .iter()
                            .all(|t| t.is_qtip())
                        && l.q.width == l.k.width
                        && l.k.width == l.v.width
                        // One multi launch runs one trellis width.
                        && l.q.kind == l.k.kind
                        && l.k.kind == l.v.kind
                        && gate.is_some_and(|g| g.kind == l.up.kind)
                });
        }
        #[cfg(feature = "qtip-research")]
        if is_plt1 {
            backend.load_plt1_projections_with_uploader(path, &mut upload_staging)?;
            if will_load_eagle3 {
                backend.load_eagle3_with_uploader(path, &mut upload_staging)?;
            }
        }
        drop(upload_staging);
        if options.decode_graph && backend.paged_kv.is_none() {
            backend.capture_decode_graph()?;
        }
        backend.stream.synchronize().map_err(failure)?;
        trim_default_mempool(options.device);
        Ok(backend)
    }

    fn step(
        &mut self,
        token: i32,
        position: usize,
        output_logits: bool,
        device_state: bool,
    ) -> Result<()> {
        let s = &self.weights.spec;
        let w = s.width as i32;
        let vector = |n: i32| ((n as u32).div_ceil(256), 1, 1);
        if let Some(def) = &mut self.deferred_embedding {
            let mapped_ptr = def.mapped_dev_ptr;
            if !device_state {
                self.stream.synchronize().map_err(failure)?;
                def.stage_decode_token(token)?;
            }
            launch!(
                self,
                "embedding_from_mapped",
                vector(w),
                &mapped_ptr,
                &mut self.work.x,
                &w
            );
        } else {
            let t = &self.weights.embedding;
            launch_position!(
                self,
                device_state,
                "embedding",
                "embedding_decode",
                vector(w),
                [&t.bytes, &t.kind, &mut self.work.x, &w],
                &token,
                []
            );
        }
        self.step_from_x(position, output_logits, device_state, true)
    }

    fn step_embedding(
        &mut self,
        embedding: &[f32],
        position: usize,
        output_logits: bool,
    ) -> Result<()> {
        self.step_embedding_vision(embedding, position, output_logits, None, None)
    }

    fn step_embedding_vision(
        &mut self,
        embedding: &[f32],
        position: usize,
        output_logits: bool,
        mrope_3d: Option<([i32; 3], [usize; 3], bool)>,
        deepstack_row: Option<(&[Vec<f32>], usize)>,
    ) -> Result<()> {
        let w = self.weights.spec.width;
        self.stream
            .memcpy_htod(embedding, &mut self.work.x.slice_mut(0..w))
            .map_err(failure)?;
        self.step_from_x_inner(
            position,
            output_logits,
            false,
            false,
            mrope_3d,
            deepstack_row,
        )
    }

    fn step_from_x(
        &mut self,
        position: usize,
        output_logits: bool,
        device_state: bool,
        apply_token_scale: bool,
    ) -> Result<()> {
        self.step_from_x_inner(position, output_logits, device_state, apply_token_scale, None, None)
    }

    fn step_from_x_inner(
        &mut self,
        position: usize,
        output_logits: bool,
        device_state: bool,
        apply_token_scale: bool,
        mrope_3d: Option<([i32; 3], [usize; 3], bool)>,
        deepstack_row: Option<(&[Vec<f32>], usize)>,
    ) -> Result<()> {
        let s = &self.weights.spec;
        let w = s.width as i32;
        let qw = (s.heads * s.dim) as i32;
        let kw = (s.kv_heads * s.dim) as i32;
        let dim = s.dim as i32;
        let pos = position as i32;
        let neox = i32::from(s.neox);
        let heads = s.heads as i32;
        let kv_heads = s.kv_heads as i32;
        let context = s.info.context_tokens as i32;
        let used = s.used as i32;
        let experts = s.experts as i32;
        let count = pos + 1;
        let vector = |n: i32| ((n as u32).div_ceil(256), 1, 1);
        let embedding_norm = self.weights.embedding_norm.as_ref();
        if apply_token_scale && let Some([weight, bias]) = embedding_norm {
            transformer_norm!(
                self,
                &self.work.x,
                Some(weight),
                Some(bias),
                1,
                w,
                s.epsilon
            );
            std::mem::swap(&mut self.work.x, &mut self.work.normalized);
        }
        let position_embedding = self.weights.position_embedding.as_ref();
        if apply_token_scale && let Some(t) = position_embedding {
            launch!(
                self,
                "add_position_embedding",
                vector(w),
                &mut self.work.x,
                &t.bytes,
                &t.kind,
                &w,
                &pos
            );
        }
        let gemma = self.weights.gemma.as_ref();
        if apply_token_scale && gemma.is_some() {
            let scale = (w as f32).sqrt();
            launch!(
                self,
                "gemma_embedding_scale",
                vector(w),
                &mut self.work.x,
                &w,
                &scale
            );
        } else if apply_token_scale && s.embedding_scale != 1.0 {
            launch!(
                self,
                "gemma_embedding_scale",
                vector(w),
                &mut self.work.x,
                &w,
                &s.embedding_scale
            );
        }
        #[cfg(feature = "qtip-research")]
        if let Some(plt1) = &self.plt1_hyb {
            plt1.r1_enter(&mut self.work.x, s.width, 1)?;
        }
        // Set when the previous layer's fused combine already wrote this layer's
        // attention RMSNorm into work.normalized.
        let mut attention_normalized = false;
        let mut norm_q8_ready = false;
        let use_q8_decode = self.autotune.is_none()
            && self.matmul == CudaMatmul::Int8Fast
            && self.work.decode_q8.is_some()
            && self.weights.layers.iter().any(|l| {
                [&l.q, &l.k, &l.v, &l.output, &l.up, &l.down]
                    .into_iter()
                    .chain(l.gate.as_ref())
                    .any(|t| dense_dp4a_q8_kind_ok(t.kind, t.width))
            });
        let n_layers = self
            .dense_offload
            .as_ref()
            .map_or(self.weights.layers.len(), |o| o.total_layers);
        if let Some(off) = &mut self.dense_offload
            && off.gpu_layers == 0
        {
            off.prefetch_layer(0)?;
        }
        for index in 0..n_layers {
            if let Some(off) = &mut self.dense_offload {
                if index + 1 == off.gpu_layers {
                    off.prefetch_layer(off.gpu_layers)?;
                } else if index >= off.gpu_layers {
                    off.bind_layer(index, &self.stream)?;
                    if index + 1 < n_layers {
                        off.prefetch_layer(index + 1)?;
                    }
                }
            }
            let l = if index < self.weights.layers.len() {
                &self.weights.layers[index]
            } else {
                self.dense_offload.as_ref().unwrap().bound_layer(index)
            };
            if let Some(eagle) = &mut self.eagle3
                && let Some(slot) = eagle.tap_layers.iter().position(|&tl| tl == index)
            {
                let src = self.work.x.slice(0..s.width);
                let mut dst = eagle.tap_hidden[slot].slice_mut(0..s.width);
                self.stream.memcpy_dtod(&src, &mut dst).map_err(failure)?;
            }
            let gemma_attention = gemma.map(|g| g.attention(s, index));
            let rope_base = gemma_attention.map_or(s.rope_base, |(_, base, _)| base);
            let affine = l.affine.as_ref();
            let olmo2 = s.info.architecture == "olmo2";
            let olmoe = s.info.architecture == "olmoe";
            if std::mem::take(&mut attention_normalized) {
            } else if olmo2 {
                norm_q8_ready = false;
                self.stream
                    .memcpy_dtod(
                        &self.work.x.slice(..s.width),
                        &mut self.work.normalized.slice_mut(..s.width),
                    )
                    .map_err(failure)?;
            } else if use_q8_decode
                && affine.is_none()
                && w % 32 == 0
                && let Some(norm_w) = l.norm.as_ref()
            {
                let q8_buf = self.work.decode_q8.as_mut().unwrap();
                launch!(
                    self,
                    "normalize_warp_q8_1",
                    (1, 1, 1); 1024,
                    &self.work.x,
                    &norm_w.bytes,
                    &mut self.work.normalized,
                    q8_buf,
                    &w,
                    &s.epsilon,
                    &mut self.work.status
                );
                norm_q8_ready = true;
            } else {
                norm_q8_ready = false;
                transformer_norm!(
                    self,
                    &self.work.x,
                    l.norm.as_ref(),
                    affine.map(|b| &b.norm),
                    1,
                    w,
                    s.epsilon
                );
            }
            if let Some(at) = self.autotune.as_mut() {
                at.dev_telemetry.record_domain(
                    &at.kernels,
                    &self.stream,
                    index,
                    crate::autotune::telemetry::InputDomain::AttnNorm,
                    &self.work.normalized,
                    1,
                    s.width,
                )?;
            }
            let has_mrope = s.mrope_sections.is_some();
            let fused_qk_chain = self.matmul.f32_tiled()
                && !has_mrope
                && !olmo2
                && !olmoe
                && position_embedding.is_none()
                && embedding_norm.is_none()
                && s.rotary_dim == s.dim
                && self.weights.rope_factors.is_none()
                && rope_base == s.rope_base;
            let fused_plain_rope_kv = device_state
                && !has_mrope
                && self.matmul.f32_tiled()
                && l.q_norm.is_none()
                && l.k_norm.is_none()
                && position_embedding.is_none()
                && embedding_norm.is_none()
                && s.rotary_dim == s.dim;
            #[cfg(feature = "qtip-research")]
            let mut qkv_splitk_partials: Option<(u64, i32)> = None;
            #[cfg(feature = "qtip-research")]
            let ran_plt1_qkv = if let Some(plt1) = &self.plt1_hyb {
                let pl = &plt1.layers[index];
                let can_fuse_qkv_splitk = device_state
                    && l.qkv_bias.is_none()
                    && dim == 128
                    && qw == heads * 128
                    && kw == kv_heads * 128
                    && (fused_plain_rope_kv
                        || (fused_qk_chain && l.q_norm.is_some() && l.k_norm.is_some()));
                if can_fuse_qkv_splitk {
                    qkv_splitk_partials = plt1.run_qkv_b1_partials(
                        &pl.q,
                        &pl.k,
                        &pl.v,
                        &mut self.work.q,
                        &mut self.work.k,
                        &mut self.work.v,
                        &self.work.normalized,
                    )?;
                } else {
                    let zero_self = index == 0 || plt1.layers[index - 1].moe_ffn;
                    plt1.run_multi(
                        &[
                            (&pl.q, &mut self.work.q),
                            (&pl.k, &mut self.work.k),
                            (&pl.v, &mut self.work.v),
                        ],
                        &self.work.normalized,
                        None,
                        1,
                        &[(&mut self.work.projected, pl.o.desc.rows as usize)],
                        zero_self,
                    )?;
                }
                true
            } else {
                false
            };
            #[cfg(not(feature = "qtip-research"))]
            let ran_plt1_qkv = false;
            let ran_autotune_qkv = if let Some(at) = self.autotune.as_mut()
                && (at.layers[index].q.is_tuned()
                    || at.layers[index].k.is_tuned()
                    || at.layers[index].v.is_tuned())
            {
                let layer_at = &at.layers[index];
                launch_dense_or_adaptive(
                    &self.stream,
                    &self.functions,
                    self.matmul,
                    &at.kernels,
                    &mut at.scratch_hot,
                    &mut at.scratch_cold,
                    &layer_at.q,
                    &l.q,
                    &self.work.normalized,
                    &mut self.work.q,
                    &self.work.ids,
                )?;
                launch_dense_or_adaptive(
                    &self.stream,
                    &self.functions,
                    self.matmul,
                    &at.kernels,
                    &mut at.scratch_hot,
                    &mut at.scratch_cold,
                    &layer_at.k,
                    &l.k,
                    &self.work.normalized,
                    &mut self.work.k,
                    &self.work.ids,
                )?;
                launch_dense_or_adaptive(
                    &self.stream,
                    &self.functions,
                    self.matmul,
                    &at.kernels,
                    &mut at.scratch_hot,
                    &mut at.scratch_cold,
                    &layer_at.v,
                    &l.v,
                    &self.work.normalized,
                    &mut self.work.v,
                    &self.work.ids,
                )?;
                true
            } else {
                false
            };
            if ran_plt1_qkv || ran_autotune_qkv {
            } else if self.qtip_chain {
                // The previous layer's down launch zeroed q, k and v.
                qtip_multi!(
                    self,
                    [&l.q, &l.k, &l.v],
                    [&mut self.work.q, &mut self.work.k, &mut self.work.v],
                    &self.work.normalized,
                    None,
                    [(&mut self.work.projected, l.output.rows as usize)],
                    index == 0
                );
            } else if cfg!(feature = "cuda-decode-fusion-research")
                && self.matmul == CudaMatmul::ResidualMma3Research
                && l.q.width == l.k.width
                && l.k.width == l.v.width
                && l.q.width % 256 == 0
                && matches!(l.q.kind, 12 | 14)
                && matches!(l.k.kind, 12 | 14)
                && matches!(l.v.kind, 12 | 14)
            {
                let total_rows = (l.q.rows + l.k.rows + l.v.rows) as u32;
                launch!(
                    self,
                    "matvec_packed_qkv",
                    (total_rows, 1, 1),
                    &l.q.bytes,
                    &l.q.kind,
                    &l.q.rows,
                    &mut self.work.q,
                    &l.k.bytes,
                    &l.k.kind,
                    &l.k.rows,
                    &mut self.work.k,
                    &l.v.bytes,
                    &l.v.kind,
                    &l.v.rows,
                    &mut self.work.v,
                    &self.work.normalized,
                    &l.q.width
                );
            } else if l.q.width == l.k.width
                && l.k.width == l.v.width
                && l.q.kind == crate::gguf::FP8_BLOCK128_KIND as i32
                && l.k.kind == crate::gguf::FP8_BLOCK128_KIND as i32
                && l.v.kind == crate::gguf::FP8_BLOCK128_KIND as i32
                && let Some(fp8) = &self.fp8
            {
                fp8.launch_matvec_qkv(
                    &self.stream,
                    &l.q.bytes,
                    &l.k.bytes,
                    &l.v.bytes,
                    &self.work.normalized,
                    &mut self.work.q,
                    &mut self.work.k,
                    &mut self.work.v,
                    l.q.rows,
                    l.k.rows,
                    l.v.rows,
                    l.q.width,
                    &mut self.work.status,
                )?;
            } else if self.matmul.f32_tiled()
                && l.q.width == l.k.width
                && l.k.width == l.v.width
                && l.q.kind == crate::gguf::NVFP4_KIND as i32
                && l.k.kind == crate::gguf::NVFP4_KIND as i32
                && l.v.kind == crate::gguf::NVFP4_KIND as i32
            {
                let total_rows = (l.q.rows + l.k.rows + l.v.rows) as u32;
                launch!(
                    self,
                    "nvfp4_matvec_qkv",
                    (total_rows.div_ceil(8), 1, 1); 256,
                    &l.q.bytes,
                    &l.q.rows,
                    &mut self.work.q,
                    &l.k.bytes,
                    &l.k.rows,
                    &mut self.work.k,
                    &l.v.bytes,
                    &l.v.rows,
                    &mut self.work.v,
                    &self.work.normalized,
                    &l.q.width
                );
            } else if self.matmul.f32_tiled()
                && l.q.width == l.k.width
                && l.k.width == l.v.width
                && packed_decode_kind_ok(l.q.kind, l.q.width)
                && packed_decode_kind_ok(l.k.kind, l.k.width)
                && packed_decode_kind_ok(l.v.kind, l.v.width)
                && fused_kinds_ok(&[l.q.kind, l.k.kind, l.v.kind])
            {
                let qkv_wants_q8 = use_q8_decode
                    && [&l.q, &l.k, &l.v]
                        .iter()
                        .any(|t| dense_dp4a_q8_kind_ok(t.kind, t.width));
                if qkv_wants_q8 {
                    if !norm_q8_ready {
                        let q_in = l.q.width;
                        let q8_buf = self.work.decode_q8.as_mut().unwrap();
                        launch!(
                            self,
                            "quantize_dp4a_q8_1",
                            vector(q_in),
                            &self.work.normalized,
                            q8_buf,
                            &q_in,
                            &mut self.work.status
                        );
                    }
                    let q8_buf = self.work.decode_q8.as_ref().unwrap();
                    if l.q.kind == 140 && l.k.kind == 140 && l.v.kind == 140 {
                        launch!(
                            self,
                            "matvec_qkv_q6k_soa",
                            q8_1_matvec_grid(140, l.q.rows + l.k.rows + l.v.rows, 1, l.q.width),
                            &l.q.bytes,
                            &l.q.rows,
                            &mut self.work.q,
                            &l.k.bytes,
                            &l.k.rows,
                            &mut self.work.k,
                            &l.v.bytes,
                            &l.v.rows,
                            &mut self.work.v,
                            q8_buf,
                            &l.q.width
                        );
                    } else if l.q.kind == 14 && l.k.kind == 14 && l.v.kind == 14 {
                        launch!(
                            self,
                            "matvec_qkv_q6k_q8_1_fast",
                            q8_1_matvec_grid(14, l.q.rows + l.k.rows + l.v.rows, 1, l.q.width),
                            &l.q.bytes,
                            &l.q.rows,
                            &mut self.work.q,
                            &l.k.bytes,
                            &l.k.rows,
                            &mut self.work.k,
                            &l.v.bytes,
                            &l.v.rows,
                            &mut self.work.v,
                            q8_buf,
                            &l.q.width
                        );
                    } else if l.q.kind == 8 && l.k.kind == 8 && l.v.kind == 8 {
                        launch!(
                            self,
                            "matvec_qkv_q8_0_fast",
                            q8_0_pair_matvec_grid(l.q.rows + l.k.rows + l.v.rows, 1, l.q.width),
                            &l.q.bytes,
                            &l.q.rows,
                            &mut self.work.q,
                            &l.k.bytes,
                            &l.k.rows,
                            &mut self.work.k,
                            &l.v.bytes,
                            &l.v.rows,
                            &mut self.work.v,
                            q8_buf,
                            &l.q.width
                        );
                    } else {
                        launch!(
                            self,
                            "matvec_qkv_q8_1_rows",
                            q8_1_matvec_grid(l.q.kind, l.q.rows + l.k.rows + l.v.rows, 1, l.q.width),
                            &l.q.bytes,
                            &l.q.kind,
                            &l.q.rows,
                            &mut self.work.q,
                            &l.k.bytes,
                            &l.k.kind,
                            &l.k.rows,
                            &mut self.work.k,
                            &l.v.bytes,
                            &l.v.kind,
                            &l.v.rows,
                            &mut self.work.v,
                            &self.work.normalized,
                            q8_buf,
                            &l.q.width
                        );
                    }
                } else if l.q.kind == 1
                    && l.k.kind == 1
                    && l.v.kind == 1
                    && l.q.rows % 2 == 0
                    && l.k.rows % 2 == 0
                    && l.v.rows % 2 == 0
                {
                    launch!(
                        self,
                        "matvec_f16_qkv",
                        f16_pair_matvec_grid(l.q.rows + l.k.rows + l.v.rows, 1, l.q.width),
                        &l.q.bytes,
                        &l.q.rows,
                        &mut self.work.q,
                        &l.k.bytes,
                        &l.k.rows,
                        &mut self.work.k,
                        &l.v.bytes,
                        &l.v.rows,
                        &mut self.work.v,
                        &self.work.normalized,
                        &l.q.width
                    );
                } else {
                    launch!(
                        self,
                        "matvec_packed_qkv_rows",
                        matvec_grid(
                            self.matmul,
                            l.q.kind,
                            l.q.rows + l.k.rows + l.v.rows,
                            1,
                            l.q.width
                        ),
                        &l.q.bytes,
                        &l.q.kind,
                        &l.q.rows,
                        &mut self.work.q,
                        &l.k.bytes,
                        &l.k.kind,
                        &l.k.rows,
                        &mut self.work.k,
                        &l.v.bytes,
                        &l.v.kind,
                        &l.v.rows,
                        &mut self.work.v,
                        &self.work.normalized,
                        &l.q.width
                    );
                }
            } else {
                let any_q8 = use_q8_decode
                    && [&l.q, &l.k, &l.v]
                        .iter()
                        .any(|t| !t.is_qtip() && dense_dp4a_q8_kind_ok(t.kind, t.width));
                if any_q8 && !norm_q8_ready {
                    let q8_buf = self.work.decode_q8.as_mut().unwrap();
                    launch!(
                        self,
                        "quantize_dp4a_q8_1",
                        vector(w),
                        &self.work.normalized,
                        q8_buf,
                        &w,
                        &mut self.work.status
                    );
                }
                for (tensor, output) in [
                    (&l.q, &mut self.work.q),
                    (&l.k, &mut self.work.k),
                    (&l.v, &mut self.work.v),
                ] {
                    if tensor.is_qtip() {
                        qtip_matvec!(self, tensor, &self.work.normalized, output);
                        continue;
                    }
                    if tensor.kind == crate::gguf::FP8_BLOCK128_KIND as i32
                        && let Some(fp8) = &self.fp8
                    {
                        fp8.launch_matvec(
                            &self.stream,
                            &tensor.bytes,
                            &self.work.normalized,
                            output,
                            tensor.rows,
                            tensor.width,
                            &mut self.work.status,
                        )?;
                        continue;
                    }
                    if use_q8_decode && dense_dp4a_q8_kind_ok(tensor.kind, tensor.width) {
                        let q8_buf = self.work.decode_q8.as_ref().unwrap();
                        if tensor.kind == 140 {
                            launch!(
                                self,
                                "matvec_q6k_soa",
                                q8_1_matvec_grid(140, tensor.rows, 1, tensor.width),
                                &tensor.bytes,
                                q8_buf,
                                output,
                                &tensor.width,
                                &tensor.rows
                            );
                        } else if tensor.kind == 8 {
                            launch!(
                                self,
                                "matvec_q8_0_fast",
                                q8_0_pair_matvec_grid(tensor.rows, 1, tensor.width),
                                &tensor.bytes,
                                q8_buf,
                                output,
                                &tensor.width,
                                &tensor.rows,
                                &self.work.ids,
                                &0i32,
                                &0i32
                            );
                        } else {
                            launch!(
                                self,
                                "matvec_q8_1_rows",
                                q8_1_matvec_grid(tensor.kind, tensor.rows, 1, tensor.width),
                                &tensor.bytes,
                                &tensor.kind,
                                &self.work.normalized,
                                q8_buf,
                                output,
                                &tensor.width,
                                &tensor.rows,
                                &self.work.ids,
                                &0i32,
                                &0i32
                            );
                        }
                    } else {
                        launch!(
                            self,
                            matvec_kernel(tensor.kind),
                            matvec_grid(self.matmul, tensor.kind, tensor.rows, 1, tensor.width),
                            &tensor.bytes,
                            &tensor.kind,
                            &self.work.normalized,
                            output,
                            &tensor.width,
                            &tensor.rows,
                            &self.work.ids,
                            &0i32,
                            &0i32
                        );
                    }
                }
            }
            if let Some(biases) = &l.qkv_bias {
                for (projection, bias) in [&mut self.work.q, &mut self.work.k, &mut self.work.v]
                    .into_iter()
                    .zip(biases)
                {
                    launch!(
                        self,
                        "add_row_bias",
                        vector(bias.width),
                        projection,
                        &bias.bytes,
                        &bias.width
                    );
                }
            }
            let fusion_research = cfg!(feature = "cuda-decode-fusion-research")
                && self.matmul == CudaMatmul::ResidualMma3Research;
            #[cfg(feature = "qtip-research")]
            let ran_qkv_splitk_rope = if let Some((partials_ptr, splits_i)) = qkv_splitk_partials {
                let control = &self
                    .decode
                    .as_ref()
                    .ok_or_else(|| failure("decode control missing"))?
                    .control;
                let total_qkv_heads = (heads + kv_heads) as u32;
                let r_threads = if self.kv_format == kv::KvFormat::Q4 {
                    256u32
                } else {
                    128u32
                };
                if l.q_norm.is_some() && l.k_norm.is_some() {
                    let qn = l.q_norm.as_ref().unwrap();
                    let kn = l.k_norm.as_ref().unwrap();
                    launch!(
                        self,
                        "qkv_splitk_head_norm_rope_cache_decode",
                        (total_qkv_heads, 1, 1); 256,
                        &partials_ptr,
                        &splits_i,
                        &mut self.work.q,
                        &qn.bytes,
                        &heads,
                        &mut self.keys[index],
                        &mut self.values[index],
                        &kn.bytes,
                        &kv_heads,
                        &s.epsilon,
                        control,
                        &s.rope_base,
                        &neox
                    );
                } else if let Some(factors) = &self.weights.rope_factors {
                    launch!(
                        self,
                        "rotary_splitk_factored_cache_kv_decode",
                        (total_qkv_heads, 1, 1); r_threads,
                        &partials_ptr,
                        &splits_i,
                        &mut self.work.q,
                        &qw,
                        &mut self.keys[index],
                        &mut self.values[index],
                        &kw,
                        &dim,
                        control,
                        &rope_base,
                        &neox,
                        &factors.bytes,
                        &s.rope_attn_factor
                    );
                } else {
                    let null_factors = 0u64;
                    let unit_mag = 1.0f32;
                    launch!(
                        self,
                        "rotary_splitk_factored_cache_kv_decode",
                        (total_qkv_heads, 1, 1); r_threads,
                        &partials_ptr,
                        &splits_i,
                        &mut self.work.q,
                        &qw,
                        &mut self.keys[index],
                        &mut self.values[index],
                        &kw,
                        &dim,
                        control,
                        &rope_base,
                        &neox,
                        &null_factors,
                        &unit_mag
                    );
                }
                true
            } else {
                false
            };
            #[cfg(not(feature = "qtip-research"))]
            let ran_qkv_splitk_rope = false;
            if ran_qkv_splitk_rope {
            } else if !has_mrope
                && (fusion_research || fused_qk_chain)
                && dim == 128
                && qw == heads * 128
                && kw == kv_heads * 128
                && l.q_norm.is_some()
                && l.k_norm.is_some()
            {
                let qn = l.q_norm.as_ref().unwrap();
                let kn = l.k_norm.as_ref().unwrap();
                launch_position!(
                    self,
                    device_state,
                    "qkv_head_norm_rope_cache",
                    "qkv_head_norm_rope_cache_decode",
                    ((heads + kv_heads) as u32, 1, 1),
                    [
                        &mut self.work.q,
                        &qn.bytes,
                        &heads,
                        &mut self.work.k,
                        &kn.bytes,
                        &self.work.v,
                        &mut self.keys[index],
                        &mut self.values[index],
                        &kv_heads,
                        &s.epsilon
                    ],
                    &pos,
                    [&s.rope_base, &neox]
                );
            } else if !has_mrope
                && device_state
                && self.matmul.f32_tiled()
                && olmoe
                && s.rotary_dim == s.dim
                && self.weights.rope_factors.is_none()
                && qw <= 4096
                && kw <= 4096
                && l.q_norm.is_some()
                && l.k_norm.is_some()
            {
                let qn = l.q_norm.as_ref().unwrap();
                let kn = l.k_norm.as_ref().unwrap();
                let control = &self
                    .decode
                    .as_ref()
                    .ok_or_else(|| failure("decode control missing"))?
                    .control;
                launch!(
                    self,
                    "olmoe_qk_norm_rope_cache_decode",
                    (2, 1, 1); 1024,
                    &mut self.work.q,
                    &qn.bytes,
                    &qw,
                    &mut self.work.k,
                    &kn.bytes,
                    &self.work.v,
                    &mut self.keys[index],
                    &mut self.values[index],
                    &kw,
                    &dim,
                    control,
                    &rope_base,
                    &neox,
                    &s.epsilon
                );
            } else if fused_plain_rope_kv {
                let control = &self
                    .decode
                    .as_ref()
                    .ok_or_else(|| failure("decode control missing"))?
                    .control;
                let k_threads = if self.kv_format.is_block_quantized() {
                    kw as u32
                } else {
                    (kw / 2) as u32
                };
                let total_pairs = (((qw / 2) as u32).div_ceil(32) * 32 + k_threads).div_ceil(256);
                if let Some(factors) = &self.weights.rope_factors {
                    launch!(
                        self,
                        "rotary_factored_cache_kv_decode",
                        (total_pairs, 1, 1),
                        &mut self.work.q,
                        &qw,
                        &mut self.work.k,
                        &self.work.v,
                        &mut self.keys[index],
                        &mut self.values[index],
                        &kw,
                        &dim,
                        control,
                        &rope_base,
                        &neox,
                        &factors.bytes,
                        &s.rope_attn_factor
                    );
                } else {
                    let null_factors = 0u64;
                    let unit_mag = 1.0f32;
                    launch!(
                        self,
                        "rotary_factored_cache_kv_decode",
                        (total_pairs, 1, 1),
                        &mut self.work.q,
                        &qw,
                        &mut self.work.k,
                        &self.work.v,
                        &mut self.keys[index],
                        &mut self.values[index],
                        &kw,
                        &dim,
                        control,
                        &rope_base,
                        &neox,
                        &null_factors,
                        &unit_mag
                    );
                }
            } else {
                for (norm, vector, size) in [
                    (&l.q_norm, &mut self.work.q, qw),
                    (&l.k_norm, &mut self.work.k, kw),
                ] {
                    if let Some(norm) = norm {
                        let norm_width = if olmo2 || olmoe { size } else { dim };
                        launch!(
                            self,
                            "head_norm",
                            ((size / norm_width) as u32, 1, 1),
                            &mut *vector,
                            &norm.bytes,
                            &norm_width,
                            &s.epsilon
                        );
                    }
                    if position_embedding.is_some() || embedding_norm.is_some() {
                        continue;
                    }
                    let grid = (((size / 2) as u32).div_ceil(256), 1, 1);
                    if let Some(([pt, py, px], [s0, s1, s2], interleaved)) = mrope_3d {
                        let s0 = s0 as i32;
                        let s1 = s1 as i32;
                        let s2 = s2 as i32;
                        let interleaved_i = i32::from(interleaved);
                        launch!(
                            self,
                            "rotary_mrope_3d",
                            grid,
                            vector,
                            &size,
                            &dim,
                            &pt,
                            &py,
                            &px,
                            &rope_base,
                            &s0,
                            &s1,
                            &s2,
                            &interleaved_i
                        );
                    } else if has_mrope {
                        let rope_pos = (pos + self.state.rope_delta).max(0);
                        if s.rotary_dim != s.dim {
                            let rotary_dim = s.rotary_dim as i32;
                            launch!(self, "rotary_partial_neox", grid;
                                256, vector, &size, &dim, &rope_pos, &rope_base, &rotary_dim);
                        } else if let Some(factors) = &self.weights.rope_factors {
                            launch_position!(
                                self,
                                device_state,
                                "rotary_factored",
                                "rotary_factored_offset_decode",
                                grid,
                                [vector, &size, &dim],
                                &rope_pos,
                                [&rope_base, &neox, &factors.bytes, &s.rope_attn_factor]
                            );
                        } else {
                            launch_position!(
                                self,
                                device_state,
                                "rotary",
                                "rotary_offset_decode",
                                grid,
                                [vector, &size, &dim],
                                &rope_pos,
                                [&rope_base, &neox]
                            );
                        }
                    } else if s.rotary_dim != s.dim {
                        let rotary_dim = s.rotary_dim as i32;
                        launch!(self, "rotary_partial_neox", grid;
                            256, vector, &size, &dim, &pos, &rope_base, &rotary_dim);
                    } else if let Some(factors) = &self.weights.rope_factors {
                        launch_position!(
                            self,
                            device_state,
                            "rotary_factored",
                            "rotary_factored_decode",
                            grid,
                            [vector, &size, &dim],
                            &pos,
                            [&rope_base, &neox, &factors.bytes, &s.rope_attn_factor]
                        );
                    } else {
                        launch_position!(
                            self,
                            device_state,
                            "rotary",
                            "rotary_decode",
                            grid,
                            [vector, &size, &dim],
                            &pos,
                            [&rope_base, &neox]
                        );
                    }
                }
                launch_position!(
                    self,
                    device_state,
                    "cache_kv",
                    "cache_kv_decode",
                    vector(kw),
                    [
                        &self.work.k,
                        &self.work.v,
                        &mut self.keys[index],
                        &mut self.values[index],
                        &kw
                    ],
                    &pos,
                    []
                );
            }
            if let Some(attn_scale) = s.attention_scale {
                let q_scale = attn_scale * (s.dim as f32).sqrt();
                launch!(
                    self,
                    "gemma_embedding_scale",
                    vector(qw),
                    &mut self.work.q,
                    &qw,
                    &q_scale
                );
            }
            if !self.k_bounds.is_empty() && !device_state && ((pos + 1) & 63) == 0 {
                let page_idx = pos >> 6;
                let one_page = 1i32;
                launch!(
                    self,
                    "quest_build_page_bounds",
                    (kv_heads as u32, 1, 1); 128,
                    &self.keys[index],
                    &mut self.k_bounds[index],
                    &dim,
                    &kv_heads,
                    &page_idx,
                    &one_page
                );
            }
            #[cfg(feature = "qtip-research")]
            let mut o_prepacked = false;
            let mut o_q8_ready = false;
            if embedding_norm.is_some() {
                alibi_attention!(self, index, heads, kv_heads, dim, context, count, 1);
            } else if let Some((window, _, scale)) = gemma_attention {
                let softcap = gemma.unwrap().attention_softcap;
                if device_state {
                    let control = &self
                        .decode
                        .as_ref()
                        .ok_or_else(|| failure("decode control missing"))?
                        .control;
                    let chunks = (context as u32).min(256);
                    launch!(
                        self,
                        "gemma_attention_scores_decode",
                        (heads as u32, chunks, 1),
                        &self.work.q,
                        &self.keys[index],
                        &mut self.work.scores,
                        &dim,
                        &heads,
                        &kv_heads,
                        &context,
                        control,
                        &window,
                        &scale,
                        &softcap
                    );
                    launch!(
                        self,
                        "gemma_attention_values_decode",
                        (heads as u32, 1, 1),
                        &mut self.work.scores,
                        &self.values[index],
                        &mut self.work.attended,
                        &dim,
                        &heads,
                        &kv_heads,
                        &context,
                        control,
                        &window
                    );
                } else {
                    gemma_attention!(
                        self, index, heads, kv_heads, dim, context, count, 1, window, scale,
                        softcap
                    );
                }
            } else if let Some(partials) = &mut self.work.attention_partials {
                let splits = attention_splits(s) as i32;
                let control = match &self.decode {
                    Some(decode) if device_state => Some(&decode.control),
                    _ if device_state => return Err(failure("decode control missing")),
                    _ => None,
                };
                // Chunked passes size each block's key range on the device from the live
                // count. dim <= 128: grouped warp-per-head pass for GQA, otherwise the
                // vectorized one-head-per-block pass. dim <= 256: one block per query
                // head through the head-group pass. Otherwise fixed 16-key splits.
                let chunks = splits.min(attention_chunks(s) as i32);
                let decode = control.is_some();
                let pick =
                    |device: &'static str, host: &'static str| if decode { device } else { host };
                let group = (heads / kv_heads) as u32;
                let vector = dim <= 128 && dim % 4 == 0 && chunks <= 1024;
                let mut threads = 256;
                let mut combine_threads = 256;
                let rows = self.matmul == CudaMatmul::Int8Fast
                    && self.kv_format.is_sub_f32()
                    && dim == 128
                    && (2..=8).contains(&group);
                let max_row_chunks = if s.info.context_tokens > 8192 && self.eagle3.is_none() {
                    192
                } else {
                    ATTENTION_ROW_CHUNKS
                };
                let row_chunks = splits.min(max_row_chunks).min(chunks);
                let sparse_budget = self.sparse_kv_tokens.filter(|_| {
                    !self.k_bounds.is_empty()
                        && self.work.quest_pages.is_some()
                        && self.work.quest_scores.is_some()
                });
                if let Some(budget_u32) = sparse_budget {
                    let budget_i32 = budget_u32 as i32;
                    {
                        let quest_scores = self.work.quest_scores.as_mut().unwrap();
                        match control {
                            Some(control) => launch!(
                                self,
                                "quest_score_and_update_decode",
                                (kv_heads as u32, QUEST_SCORE_SPLITS, 1); 256,
                                &self.work.q,
                                &self.keys[index],
                                &mut self.k_bounds[index],
                                quest_scores,
                                &dim,
                                &heads,
                                &kv_heads,
                                control,
                                &budget_i32
                            ),
                            None => {
                                let one_tok = 1i32;
                                launch!(
                                    self,
                                    "quest_score_pages",
                                    (kv_heads as u32, QUEST_SCORE_SPLITS, 1); 256,
                                    &self.work.q,
                                    &self.k_bounds[index],
                                    quest_scores,
                                    &dim,
                                    &heads,
                                    &kv_heads,
                                    &one_tok,
                                    &count,
                                    &budget_i32
                                );
                            }
                        }
                    }
                    {
                        let quest_scores = self.work.quest_scores.as_ref().unwrap();
                        let quest_pages = self.work.quest_pages.as_mut().unwrap();
                        match control {
                            Some(control) => launch!(
                                self,
                                "quest_topk_pages_decode",
                                (kv_heads as u32, 1, 1); 256,
                                quest_scores,
                                quest_pages,
                                &kv_heads,
                                control,
                                &budget_i32
                            ),
                            None => launch!(
                                self,
                                "quest_topk_pages",
                                (kv_heads as u32, 1, 1); 256,
                                quest_scores,
                                quest_pages,
                                &kv_heads,
                                &count,
                                &budget_i32
                            ),
                        }
                    }
                    let quest_pages = self.work.quest_pages.as_ref().unwrap();
                    let sparse_row_chunks = if self.kv_format.is_block_quantized() {
                        ((budget_u32 / 32) as i32).clamp(1, row_chunks)
                    } else {
                        ((budget_u32 / 64) as i32).clamp(1, row_chunks)
                    };
                    let (split, combine, grid, blocks) = if rows && sparse_row_chunks >= 1 {
                        threads = 32;
                        combine_threads = (dim as u32).max(32);
                        (
                            pick(
                                "attention_decode_mma_sparse_decode",
                                "attention_decode_mma_sparse",
                            ),
                            pick(
                                "attention_combine_rows_sparse_decode",
                                "attention_combine_rows_sparse",
                            ),
                            (kv_heads as u32, sparse_row_chunks as u32, 1),
                            sparse_row_chunks,
                        )
                    } else {
                        threads = 32 * group;
                        (
                            pick(
                                "attention_split_group_sparse_decode",
                                "attention_split_group_sparse",
                            ),
                            pick(
                                "attention_combine_group_sparse_decode",
                                "attention_combine_group_sparse",
                            ),
                            (kv_heads as u32, chunks as u32, 1),
                            chunks,
                        )
                    };
                    match control {
                        Some(control) => launch!(
                            self, split, grid; threads, &self.work.q, &self.keys[index],
                            &self.values[index], &mut *partials, quest_pages, &dim, &heads,
                            &kv_heads, control, &budget_i32
                        ),
                        None => launch!(
                            self, split, grid; threads, &self.work.q, &self.keys[index],
                            &self.values[index], &mut *partials, quest_pages, &dim, &heads,
                            &kv_heads, &count, &budget_i32
                        ),
                    }
                    match control {
                        Some(control) => launch!(
                            self, combine, (heads as u32, 1, 1); combine_threads, &*partials,
                            &mut self.work.attended, &dim, &blocks, control, &budget_i32
                        ),
                        None => launch!(
                            self, combine, (heads as u32, 1, 1); combine_threads, &*partials,
                            &mut self.work.attended, &dim, &blocks, &count, &budget_i32
                        ),
                    }
                } else {
                    #[cfg(feature = "qtip-research")]
                    let plt1_o_prep =
                        self.plt1_hyb.is_some() && dim == 128 && heads % 2 == 0;
                    #[cfg(not(feature = "qtip-research"))]
                    let plt1_o_prep = false;
                    let use_decode_v2 =
                        rows && self.kv_format == kv::KvFormat::F16 && !plt1_o_prep;
                    let v2_chunks =
                        splits.min(decode_v2_row_chunks(kv_heads as usize) as i32).min(chunks);
                    let (split, combine, grid, blocks) = if use_decode_v2 && v2_chunks >= 1 {
                        // 4-warp FP16 Tensor-Core GQA decode (12 warps/SM, 1 wave of ~504 CTAs
                        // on 170 SMs) + 1024-thread (8x parallel) combine.
                        threads = 128;
                        combine_threads = 1024;
                        (
                            pick(
                                "attention_decode_mma_v2_decode_f16",
                                "attention_decode_mma_v2_f16",
                            ),
                            pick(
                                "attention_combine_rows_v2_decode",
                                "attention_combine_rows_v2",
                            ),
                            (kv_heads as u32, v2_chunks as u32, 1),
                            v2_chunks,
                        )
                    } else if rows && row_chunks >= 1 {
                        // FP16 (PLT1 o-prep) / Q8_0 / Q4_0 cache: one warp per key range.
                        threads = 32;
                        combine_threads = (dim as u32).max(32);
                        (
                            pick("attention_decode_mma_decode", "attention_decode_mma"),
                            pick("attention_combine_rows_decode", "attention_combine_rows"),
                            (kv_heads as u32, row_chunks as u32, 1),
                            row_chunks,
                        )
                    } else if vector && (2..=8).contains(&group) {
                        // Grouped-query attention: one block per KV head and chunk, one warp
                        // per query head, so the group shares each key/value row through L1.
                        threads = 32 * group;
                        (
                            pick("attention_split_group_decode", "attention_split_group"),
                            pick("attention_combine_group_decode", "attention_combine_group"),
                            (kv_heads as u32, chunks as u32, 1),
                            chunks,
                        )
                    } else if vector {
                        (
                            pick("attention_split_head_decode", "attention_split_head"),
                            pick("attention_combine_wide_decode", "attention_combine_wide"),
                            (heads as u32, chunks as u32, 1),
                            chunks,
                        )
                    } else if dim <= 256 && 256 % dim == 0 {
                        (
                            pick("attention_split_gqa_decode", "attention_split_gqa"),
                            pick(
                                "attention_combine_chunks_decode",
                                "attention_combine_chunks",
                            ),
                            (heads as u32, chunks as u32, 1),
                            chunks,
                        )
                    } else {
                        (
                            pick("attention_split_decode", "attention_split"),
                            pick("attention_combine_decode", "attention_combine"),
                            (heads as u32, splits as u32, 1),
                            splits,
                        )
                    };
                    // Both split kernels take (q, keys, values, partial, dim, heads, kv_heads,
                    // count | control); both combines take (partial, out, dim, blocks, ...).
                    match control {
                        Some(control) => launch!(
                            self, split, grid; threads, &self.work.q, &self.keys[index],
                            &self.values[index], &mut *partials, &dim, &heads, &kv_heads, control
                        ),
                        None => launch!(
                            self, split, grid; threads, &self.work.q, &self.keys[index],
                            &self.values[index], &mut *partials, &dim, &heads, &kv_heads, &count
                        ),
                    }
                    match control {
                        Some(control) => {
                            #[cfg(feature = "qtip-research")]
                            let o_prep_info =
                                if rows && row_chunks >= 1 && dim == 128 && heads % 2 == 0 {
                                    self.plt1_hyb.as_ref().map(|plt1| {
                                        plt1.o_col_signs_ptr_and_skip(&plt1.layers[index].o)
                                    })
                                } else {
                                    None
                                };
                            #[cfg(feature = "qtip-research")]
                            if let Some((o_col_signs_ptr, o_skip_in)) = o_prep_info {
                                launch!(
                                    self,
                                    "attention_combine_rows_o_prep_decode",
                                    ((heads / 2) as u32, 1, 1); 256,
                                    &*partials,
                                    &mut self.work.attended,
                                    &o_col_signs_ptr,
                                    &blocks,
                                    control,
                                    &o_skip_in
                                );
                                o_prepacked = true;
                            } else if rows
                                && blocks >= 1
                                && dim == 128
                                && self.kv_format != kv::KvFormat::Q4
                                && use_q8_decode
                                && dense_dp4a_q8_kind_ok(l.output.kind, l.output.width)
                            {
                                let q8_buf = self.work.decode_q8.as_mut().unwrap();
                                let (q8_combine, q8_threads) = if use_decode_v2 {
                                    ("attention_combine_rows_v2_q8_1_decode", 1024u32)
                                } else {
                                    ("attention_combine_rows_q8_1_decode", 128u32)
                                };
                                launch!(
                                    self,
                                    q8_combine,
                                    (heads as u32, 1, 1); q8_threads,
                                    &*partials,
                                    &mut self.work.attended,
                                    q8_buf,
                                    &blocks,
                                    control,
                                    &mut self.work.status
                                );
                                o_q8_ready = true;
                            } else {
                                launch!(
                                    self, combine, (heads as u32, 1, 1); combine_threads,
                                    &*partials, &mut self.work.attended, &dim, &blocks, control
                                );
                            }
                            #[cfg(not(feature = "qtip-research"))]
                            if rows
                                && blocks >= 1
                                && dim == 128
                                && self.kv_format != kv::KvFormat::Q4
                                && use_q8_decode
                                && dense_dp4a_q8_kind_ok(l.output.kind, l.output.width)
                            {
                                let q8_buf = self.work.decode_q8.as_mut().unwrap();
                                let (q8_combine, q8_threads) = if use_decode_v2 {
                                    ("attention_combine_rows_v2_q8_1_decode", 1024u32)
                                } else {
                                    ("attention_combine_rows_q8_1_decode", 128u32)
                                };
                                launch!(
                                    self,
                                    q8_combine,
                                    (heads as u32, 1, 1); q8_threads,
                                    &*partials,
                                    &mut self.work.attended,
                                    q8_buf,
                                    &blocks,
                                    control,
                                    &mut self.work.status
                                );
                                o_q8_ready = true;
                            } else {
                                launch!(
                                    self, combine, (heads as u32, 1, 1); combine_threads, &*partials,
                                    &mut self.work.attended, &dim, &blocks, control
                                );
                            }
                        }
                        None => launch!(
                            self, combine, (heads as u32, 1, 1); combine_threads, &*partials,
                            &mut self.work.attended, &dim, &blocks, &count
                        ),
                    }
                }
            } else if device_state {
                let control = &self
                    .decode
                    .as_ref()
                    .ok_or_else(|| failure("decode control missing"))?
                    .control;
                launch!(
                    self,
                    "attention_fused_decode",
                    (heads as u32, 1, 1),
                    &self.work.q,
                    &self.keys[index],
                    &self.values[index],
                    &mut self.work.attended,
                    &dim,
                    &heads,
                    &kv_heads,
                    control
                );
            } else {
                launch!(
                    self,
                    "attention_scores",
                    (heads as u32, count as u32, 1),
                    &self.work.q,
                    &self.keys[index],
                    &mut self.work.scores,
                    &dim,
                    &heads,
                    &kv_heads,
                    &context,
                    &count
                );
                launch!(
                    self,
                    "attention_values",
                    (heads as u32, 1, 1),
                    &mut self.work.scores,
                    &self.values[index],
                    &mut self.work.attended,
                    &dim,
                    &heads,
                    &kv_heads,
                    &context,
                    &count
                );
            }
            let t = &l.output;
            if let Some(at) = self.autotune.as_mut() {
                at.dev_telemetry.record_domain(
                    &at.kernels,
                    &self.stream,
                    index,
                    crate::autotune::telemetry::InputDomain::AttnOut,
                    &self.work.attended,
                    1,
                    s.heads * s.dim,
                )?;
            }
            #[cfg(feature = "qtip-research")]
            let ran_plt1_o = if let Some(plt1) = &self.plt1_hyb {
                let pl = &plt1.layers[index];
                if o_prepacked {
                    plt1.run_o_b1_prepacked(&pl.o, &mut self.work.projected, &self.work.attended)?;
                } else if pl.moe_ffn {
                    plt1.run_multi(
                        &[(&pl.o, &mut self.work.projected)],
                        &self.work.attended,
                        None,
                        1,
                        &[],
                        false,
                    )?;
                } else {
                    plt1.run_multi(
                        &[(&pl.o, &mut self.work.projected)],
                        &self.work.attended,
                        None,
                        1,
                        &[
                            (&mut self.work.gate, pl.gate.desc.rows as usize),
                            (&mut self.work.up, pl.up.desc.rows as usize),
                        ],
                        false,
                    )?;
                }
                true
            } else {
                false
            };
            #[cfg(not(feature = "qtip-research"))]
            let ran_plt1_o = false;
            let ran_autotune_o = if let Some(at) = self.autotune.as_mut()
                && at.layers[index].output.is_tuned()
            {
                launch_dense_or_adaptive(
                    &self.stream,
                    &self.functions,
                    self.matmul,
                    &at.kernels,
                    &mut at.scratch_hot,
                    &mut at.scratch_cold,
                    &at.layers[index].output,
                    t,
                    &self.work.attended,
                    &mut self.work.projected,
                    &self.work.ids,
                )?;
                true
            } else {
                false
            };
            if ran_plt1_o || ran_autotune_o {
            } else if self.qtip_chain {
                let gate = l.gate.as_ref().expect("QTIP3 chain layers are gated");
                qtip_multi!(
                    self,
                    [t],
                    [&mut self.work.projected],
                    &self.work.attended,
                    None,
                    [
                        (&mut self.work.gate, gate.rows as usize),
                        (&mut self.work.up, l.up.rows as usize)
                    ],
                    false
                );
            } else if t.is_qtip() {
                qtip_matvec!(self, t, &self.work.attended, &mut self.work.projected);
            } else if t.kind == crate::gguf::FP8_BLOCK128_KIND as i32
                && let Some(fp8) = &self.fp8
            {
                fp8.launch_matvec(
                    &self.stream,
                    &t.bytes,
                    &self.work.attended,
                    &mut self.work.projected,
                    t.rows,
                    t.width,
                    &mut self.work.status,
                )?;
            } else if use_q8_decode && dense_dp4a_q8_kind_ok(t.kind, t.width) {
                if !o_q8_ready {
                    let q8_buf = self.work.decode_q8.as_mut().unwrap();
                    launch!(
                        self,
                        "quantize_dp4a_q8_1",
                        vector(t.width),
                        &self.work.attended,
                        q8_buf,
                        &t.width,
                        &mut self.work.status
                    );
                }
                let q8_buf = self.work.decode_q8.as_ref().unwrap();
                if t.kind == 140 {
                    launch!(
                        self,
                        "matvec_q6k_soa",
                        q8_1_matvec_grid(140, t.rows, 1, t.width),
                        &t.bytes,
                        q8_buf,
                        &mut self.work.projected,
                        &t.width,
                        &t.rows
                    );
                } else if t.kind == 14 {
                    launch!(
                        self,
                        "matvec_q6k_q8_1_fast",
                        q8_1_matvec_grid(14, t.rows, 1, t.width),
                        &t.bytes,
                        q8_buf,
                        &mut self.work.projected,
                        &t.width,
                        &t.rows,
                        &self.work.ids,
                        &0i32,
                        &0i32
                    );
                } else if t.kind == 8 {
                    launch!(
                        self,
                        "matvec_q8_0_fast",
                        q8_0_pair_matvec_grid(t.rows, 1, t.width),
                        &t.bytes,
                        q8_buf,
                        &mut self.work.projected,
                        &t.width,
                        &t.rows,
                        &self.work.ids,
                        &0i32,
                        &0i32
                    );
                } else {
                    launch!(
                        self,
                        "matvec_q8_1_rows",
                        q8_1_matvec_grid(t.kind, t.rows, 1, t.width),
                        &t.bytes,
                        &t.kind,
                        &self.work.attended,
                        q8_buf,
                        &mut self.work.projected,
                        &t.width,
                        &t.rows,
                        &self.work.ids,
                        &0i32,
                        &0i32
                    );
                }
            } else if self.matmul.f32_tiled() && t.kind == 1 && t.width % 256 == 0 {
                launch!(
                    self,
                    "matvec_f16_rows",
                    f16_pair_matvec_grid(t.rows, 1, t.width),
                    &t.bytes,
                    &self.work.attended,
                    &mut self.work.projected,
                    &t.width,
                    &t.rows,
                    &self.work.ids,
                    &0i32,
                    &0i32
                );
            } else {
                launch!(
                    self,
                    matvec_kernel(t.kind),
                    matvec_grid(self.matmul, t.kind, t.rows, 1, t.width),
                    &t.bytes,
                    &t.kind,
                    &self.work.attended,
                    &mut self.work.projected,
                    &t.width,
                    &t.rows,
                    &self.work.ids,
                    &0i32,
                    &0i32
                );
            }
            if let Some(b) = affine {
                launch!(
                    self,
                    "add_row_bias",
                    vector(w),
                    &mut self.work.projected,
                    &b.attention.bytes,
                    &w
                );
            }
            #[cfg(feature = "qtip-research")]
            let plt1_active = self.plt1_hyb.is_some();
            #[cfg(not(feature = "qtip-research"))]
            let plt1_active = false;
            #[cfg(feature = "qtip-research")]
            let plt1_fused_norm = self.plt1_hyb.as_ref().is_some_and(|p| p.folded_rmsnorm)
                && self.functions.contains_key("residual_unit_norm")
                && !olmo2
                && affine.is_none()
                && l.post_norms.is_none()
                && !s.parallel_residual;
            #[cfg(not(feature = "qtip-research"))]
            let plt1_fused_norm = false;
            let unit_norm_threads = if s.width % 4 == 0 && s.width <= 4096 {
                ((s.width / 4).next_power_of_two().clamp(32, 1024)) as u32
            } else {
                256
            };
            let fused_norm = self.autotune.is_none()
                && !plt1_active
                && s.residual_scale == 1.0
                && self.matmul.f32_tiled()
                && s.width <= FUSED_NORM_MAX_WIDTH;
            norm_q8_ready = false;
            let fused_ffn_norm = if plt1_fused_norm {
                launch!(
                    self,
                    "residual_unit_norm",
                    (1, 1, 1); unit_norm_threads,
                    &mut self.work.x,
                    &self.work.projected,
                    &mut self.work.normalized,
                    &w,
                    &s.epsilon
                );
                true
            } else {
                match &l.ffn_norm {
                    Some(norm)
                        if fused_norm
                            && l.post_norms.is_none()
                            && !s.parallel_residual
                            && !olmo2
                            && affine.is_none() =>
                    {
                        if use_q8_decode && w % 32 == 0 {
                            let q8_buf = self.work.decode_q8.as_mut().unwrap();
                            launch!(
                                self,
                                "residual_rmsnorm_q8_1",
                                (1, 1, 1); 1024,
                                &mut self.work.x,
                                &self.work.projected,
                                &norm.bytes,
                                &mut self.work.normalized,
                                q8_buf,
                                &w,
                                &s.epsilon,
                                &mut self.work.status
                            );
                            norm_q8_ready = true;
                        } else {
                            launch!(
                                self,
                                "residual_rmsnorm",
                                (1, 1, 1); 1024,
                                &mut self.work.x,
                                &self.work.projected,
                                &norm.bytes,
                                &mut self.work.normalized,
                                &w,
                                &s.epsilon
                            );
                        }
                        true
                    }
                    _ => false,
                }
            };
            if fused_ffn_norm {
            } else if let Some([post_attn, _]) = &l.post_norms {
                gemma_post_norm!(self, projected, post_attn, 1, w, s.epsilon);
            } else if !s.parallel_residual {
                if s.residual_scale != 1.0 {
                    launch!(
                        self,
                        "gemma_embedding_scale",
                        vector(w),
                        &mut self.work.projected,
                        &w,
                        &s.residual_scale
                    );
                }
                launch!(
                    self,
                    "residual",
                    vector(w),
                    &mut self.work.x,
                    &self.work.projected,
                    &w
                );
            }
            if fused_ffn_norm {
            } else if olmo2 {
                self.stream
                    .memcpy_dtod(
                        &self.work.x.slice(..s.width),
                        &mut self.work.normalized.slice_mut(..s.width),
                    )
                    .map_err(failure)?;
            } else if use_q8_decode
                && affine.is_none()
                && w % 32 == 0
                && let Some(norm_w) = l.ffn_norm.as_ref()
            {
                let q8_buf = self.work.decode_q8.as_mut().unwrap();
                launch!(
                    self,
                    "normalize_warp_q8_1",
                    (1, 1, 1); 1024,
                    &self.work.x,
                    &norm_w.bytes,
                    &mut self.work.normalized,
                    q8_buf,
                    &w,
                    &s.epsilon,
                    &mut self.work.status
                );
                norm_q8_ready = true;
            } else {
                transformer_norm!(
                    self,
                    &self.work.x,
                    l.ffn_norm.as_ref(),
                    affine.map(|b| &b.ffn_norm),
                    1,
                    w,
                    s.epsilon
                );
            }
            if let Some(at) = self.autotune.as_mut() {
                at.dev_telemetry.record_domain(
                    &at.kernels,
                    &self.stream,
                    index,
                    crate::autotune::telemetry::InputDomain::FfnNorm,
                    &self.work.normalized,
                    1,
                    s.width,
                )?;
            }
            if let Some(b) = affine {
                affine_ffn!(self, l, b, 1i32, w, s.parallel_residual);
                continue;
            }
            if let Some(t) = &l.router {
                launch!(
                    self,
                    matvec_kernel(t.kind),
                    matvec_grid(self.matmul, t.kind, t.rows, 1, t.width),
                    &t.bytes,
                    &t.kind,
                    &self.work.normalized,
                    &mut self.work.router,
                    &t.width,
                    &t.rows,
                    &self.work.ids,
                    &0i32,
                    &0i32
                );
                let warp_router = self.matmul.f32_tiled() && !olmoe
                    || cfg!(feature = "cuda-decode-fusion-research")
                        && self.matmul == CudaMatmul::ResidualMma3Research;
                if warp_router && experts == 128 && used <= 32 {
                    launch!(
                        self,
                        "router_warp128",
                        (1, 1, 1); 32,
                        &self.work.router,
                        &used,
                        &mut self.work.ids,
                        &mut self.work.probabilities,
                        &mut self.work.status
                    );
                } else if self.matmul.f32_tiled() && olmoe && experts == 64 && used <= 32 {
                    launch!(
                        self,
                        "router_warp64_full_softmax",
                        (1, 1, 1); 32,
                        &self.work.router,
                        &used,
                        &mut self.work.ids,
                        &mut self.work.probabilities,
                        &mut self.work.status
                    );
                } else {
                    launch!(
                        self,
                        if olmoe {
                            "router_full_softmax"
                        } else {
                            "router"
                        },
                        (1, 1, 1),
                        &self.work.router,
                        &experts,
                        &used,
                        &mut self.work.ids,
                        &mut self.work.probabilities,
                        &mut self.work.status
                    );
                }
                if let Some(at) = self.autotune.as_mut() {
                    at.dev_telemetry.record_moe_hits(
                        &at.kernels,
                        &self.stream,
                        index,
                        &self.work.ids,
                        s.used,
                        s.experts,
                    )?;
                }
            }
            let moe = i32::from(l.router.is_some());
            let gate = l.gate.as_ref().expect("gated CUDA layer");
            let ran_autotune_moe = if moe != 0
                && let Some(at) = self.autotune.as_mut()
                && at.layers[index].has_tuned_moe()
            {
                run_adaptive_moe_layer(
                    &self.stream,
                    &self.functions,
                    self.matmul,
                    &at.kernels,
                    &at.layers[index],
                    gate,
                    &l.up,
                    &l.down,
                    &self.work.normalized,
                    &self.work.ids,
                    &self.work.probabilities,
                    &mut self.work.gate,
                    &mut self.work.up,
                    &mut self.work.down,
                    &mut self.work.projected,
                    s.width,
                    s.hidden,
                    s.experts,
                    s.used,
                    gemma.is_some(),
                )?;
                true
            } else {
                false
            };
            let ran_autotune_dense_gu = if !ran_autotune_moe
                && moe == 0
                && let Some(at) = self.autotune.as_mut()
                && (at.layers[index].gate.is_tuned() || at.layers[index].up.is_tuned())
            {
                let layer_at = &at.layers[index];
                launch_dense_or_adaptive(
                    &self.stream,
                    &self.functions,
                    self.matmul,
                    &at.kernels,
                    &mut at.scratch_hot,
                    &mut at.scratch_cold,
                    &layer_at.gate,
                    gate,
                    &self.work.normalized,
                    &mut self.work.gate,
                    &self.work.ids,
                )?;
                launch_dense_or_adaptive(
                    &self.stream,
                    &self.functions,
                    self.matmul,
                    &at.kernels,
                    &mut at.scratch_hot,
                    &mut at.scratch_cold,
                    &layer_at.up,
                    &l.up,
                    &self.work.normalized,
                    &mut self.work.up,
                    &self.work.ids,
                )?;
                at.kernels.gated_activation(
                    &self.stream,
                    &mut self.work.gate,
                    &self.work.up,
                    s.hidden,
                    gemma.is_some(),
                )?;
                true
            } else {
                false
            };
            #[cfg(feature = "qtip-research")]
            let ran_plt1_mlp = if let Some(plt1) = &self.plt1_hyb {
                let pl = &plt1.layers[index];
                if pl.moe_ffn {
                    plt1.run_moe_mlp_b1(
                        &pl.gate,
                        &pl.up,
                        &pl.down,
                        &self.work.normalized,
                        &self.work.ids,
                        &mut self.work.gate,
                        &mut self.work.up,
                        &mut self.work.down,
                        s.used,
                    )?;
                } else {
                    plt1.run_dense_mlp_b1(
                        &pl.gate,
                        &pl.up,
                        &pl.down,
                        &self.work.normalized,
                        &mut self.work.gate,
                        &mut self.work.up,
                        &mut self.work.down,
                    )?;
                }
                true
            } else {
                false
            };
            #[cfg(not(feature = "qtip-research"))]
            let ran_plt1_mlp = false;
            if ran_plt1_mlp || ran_autotune_moe || ran_autotune_dense_gu {
            } else if self.qtip_chain {
                // SwiGLU happens inside the down launch below.
                qtip_multi!(
                    self,
                    [gate, &l.up],
                    [&mut self.work.gate, &mut self.work.up],
                    &self.work.normalized,
                    None,
                    [(&mut self.work.down, l.down.rows as usize)],
                    false
                );
            } else if cfg!(feature = "cuda-packed-gate-up-research")
                && self.matmul == CudaMatmul::ResidualMma3Research
                && moe != 0
                && gate.width == 2048
                && l.up.width == 2048
                && gate.rows == l.up.rows
                && matches!(gate.kind, 12 | 14)
                && matches!(l.up.kind, 12 | 14)
            {
                launch!(
                    self,
                    "matvec_packed_gate_up",
                    (gate.rows as u32, used as u32, 1),
                    &gate.bytes,
                    &gate.kind,
                    &l.up.bytes,
                    &l.up.kind,
                    &self.work.normalized,
                    &mut self.work.gate,
                    &gate.rows,
                    &self.work.ids
                );
            } else if gemma.is_none()
                && moe == 0
                && gate.width == l.up.width
                && gate.rows == l.up.rows
                && gate.kind == crate::gguf::FP8_BLOCK128_KIND as i32
                && l.up.kind == crate::gguf::FP8_BLOCK128_KIND as i32
                && let Some(fp8) = &self.fp8
            {
                fp8.launch_matvec_gate_up_swiglu(
                    &self.stream,
                    &gate.bytes,
                    &l.up.bytes,
                    &self.work.normalized,
                    &mut self.work.gate,
                    gate.rows,
                    gate.width,
                    &mut self.work.status,
                )?;
            } else if self.matmul.f32_tiled()
                && gemma.is_none()
                && moe == 0
                && gate.width == l.up.width
                && gate.rows == l.up.rows
                && gate.kind == crate::gguf::NVFP4_KIND as i32
                && l.up.kind == crate::gguf::NVFP4_KIND as i32
            {
                launch!(
                    self,
                    "nvfp4_matvec_gate_up_swiglu",
                    ((gate.rows as u32).div_ceil(8), 1, 1); 256,
                    &gate.bytes,
                    &l.up.bytes,
                    &self.work.normalized,
                    &mut self.work.gate,
                    &gate.width,
                    &gate.rows
                );
            } else if self.matmul.f32_tiled()
                && gemma.is_none()
                && gate.width == l.up.width
                && gate.rows == l.up.rows
                && packed_decode_kind_ok(gate.kind, gate.width)
                && packed_decode_kind_ok(l.up.kind, l.up.width)
                && fused_kinds_ok(&[gate.kind, l.up.kind])
            {
                let mlp_wants_q8 = use_q8_decode
                    && (dense_dp4a_q8_kind_ok(gate.kind, gate.width)
                        || dense_dp4a_q8_kind_ok(l.up.kind, l.up.width));
                if mlp_wants_q8 {
                    if !norm_q8_ready {
                        let gw = gate.width;
                        let q8_buf = self.work.decode_q8.as_mut().unwrap();
                        launch!(
                            self,
                            "quantize_dp4a_q8_1",
                            vector(gw),
                            &self.work.normalized,
                            q8_buf,
                            &gw,
                            &mut self.work.status
                        );
                    }
                    let q8_buf = self.work.decode_q8.as_ref().unwrap();
                    if gate.kind == 140 && l.up.kind == 140 && moe == 0 {
                        launch!(
                            self,
                            "matvec_gate_up_q6k_soa",
                            q8_1_matvec_grid(140, gate.rows, 1, gate.width),
                            &gate.bytes,
                            &l.up.bytes,
                            q8_buf,
                            &mut self.work.gate,
                            &gate.width,
                            &gate.rows
                        );
                    } else if gate.kind == 14 && l.up.kind == 14 {
                        launch!(
                            self,
                            "matvec_gate_up_q6k_q8_1_fast",
                            q8_1_matvec_grid(14, gate.rows, used as u32, gate.width),
                            &gate.bytes,
                            &l.up.bytes,
                            q8_buf,
                            &mut self.work.gate,
                            &gate.width,
                            &gate.rows,
                            &self.work.ids,
                            &moe
                        );
                    } else if gate.kind == 8 && l.up.kind == 8 {
                        launch!(
                            self,
                            "matvec_gate_up_q8_0_fast",
                            q8_0_gate_up_matvec_grid(gate.rows, used as u32, gate.width),
                            &gate.bytes,
                            &l.up.bytes,
                            q8_buf,
                            &mut self.work.gate,
                            &gate.width,
                            &gate.rows,
                            &self.work.ids,
                            &moe
                        );
                    } else {
                        launch!(
                            self,
                            "matvec_gate_up_q8_1_rows",
                            q8_1_matvec_grid(gate.kind, gate.rows, used as u32, gate.width),
                            &gate.bytes,
                            &gate.kind,
                            &l.up.bytes,
                            &l.up.kind,
                            &self.work.normalized,
                            q8_buf,
                            &mut self.work.gate,
                            &gate.width,
                            &gate.rows,
                            &self.work.ids,
                            &moe
                        );
                    }
                } else if gate.kind == 1 && l.up.kind == 1 {
                    launch!(
                        self,
                        "matvec_f16_gate_up",
                        f16_gate_up_matvec_grid(gate.rows, used as u32, gate.width),
                        &gate.bytes,
                        &l.up.bytes,
                        &self.work.normalized,
                        &mut self.work.gate,
                        &gate.width,
                        &gate.rows,
                        &self.work.ids,
                        &moe
                    );
                } else {
                    launch!(
                        self,
                        "matvec_packed_gate_up_rows",
                        matvec_grid(self.matmul, gate.kind, gate.rows, used as u32, gate.width),
                        &gate.bytes,
                        &gate.kind,
                        &l.up.bytes,
                        &l.up.kind,
                        &self.work.normalized,
                        &mut self.work.gate,
                        &gate.width,
                        &gate.rows,
                        &self.work.ids,
                        &moe
                    );
                }
            } else {
                let any_q8 = use_q8_decode
                    && [gate, &l.up]
                        .iter()
                        .any(|t| !(t.is_qtip() && moe == 0) && dense_dp4a_q8_kind_ok(t.kind, t.width));
                if any_q8 && !norm_q8_ready {
                    let q8_buf = self.work.decode_q8.as_mut().unwrap();
                    launch!(
                        self,
                        "quantize_dp4a_q8_1",
                        vector(w),
                        &self.work.normalized,
                        q8_buf,
                        &w,
                        &mut self.work.status
                    );
                }
                for (t, out) in [(gate, &mut self.work.gate), (&l.up, &mut self.work.up)] {
                    if t.is_qtip() && moe == 0 {
                        qtip_matvec!(self, t, &self.work.normalized, out);
                        continue;
                    }
                    if t.kind == crate::gguf::FP8_BLOCK128_KIND as i32
                        && moe == 0
                        && let Some(fp8) = &self.fp8
                    {
                        fp8.launch_matvec(
                            &self.stream,
                            &t.bytes,
                            &self.work.normalized,
                            out,
                            t.rows,
                            t.width,
                            &mut self.work.status,
                        )?;
                        continue;
                    }
                    if use_q8_decode && dense_dp4a_q8_kind_ok(t.kind, t.width) {
                        let q8_buf = self.work.decode_q8.as_ref().unwrap();
                        if t.kind == 140 && moe == 0 {
                            launch!(
                                self,
                                "matvec_q6k_soa",
                                q8_1_matvec_grid(140, t.rows, 1, t.width),
                                &t.bytes,
                                q8_buf,
                                out,
                                &t.width,
                                &t.rows
                            );
                        } else if t.kind == 8 {
                            launch!(
                                self,
                                "matvec_q8_0_fast",
                                q8_0_pair_matvec_grid(t.rows, used as u32, t.width),
                                &t.bytes,
                                q8_buf,
                                out,
                                &t.width,
                                &t.rows,
                                &self.work.ids,
                                &moe,
                                &0i32
                            );
                        } else {
                            launch!(
                                self,
                                "matvec_q8_1_rows",
                                q8_1_matvec_grid(t.kind, t.rows, used as u32, t.width),
                                &t.bytes,
                                &t.kind,
                                &self.work.normalized,
                                q8_buf,
                                out,
                                &t.width,
                                &t.rows,
                                &self.work.ids,
                                &moe,
                                &0i32
                            );
                        }
                    } else {
                        launch!(
                            self,
                            matvec_kernel(t.kind),
                            matvec_grid(self.matmul, t.kind, t.rows, used as u32, t.width),
                            &t.bytes,
                            &t.kind,
                            &self.work.normalized,
                            out,
                            &t.width,
                            &t.rows,
                            &self.work.ids,
                            &moe,
                            &0i32
                        );
                    }
                }
                let activated = (s.hidden * s.used) as i32;
                launch!(
                    self,
                    if gemma.is_some() {
                        "gemma_geglu"
                    } else {
                        "swiglu"
                    },
                    vector(activated),
                    &mut self.work.gate,
                    &self.work.up,
                    &activated
                );
            }
            let t = &l.down;
            if moe == 0
                && let Some(at) = self.autotune.as_mut()
            {
                at.dev_telemetry.record_domain(
                    &at.kernels,
                    &self.stream,
                    index,
                    crate::autotune::telemetry::InputDomain::FfnDown,
                    &self.work.gate,
                    1,
                    s.hidden,
                )?;
            }
            let ran_autotune_down = if !ran_autotune_moe
                && moe == 0
                && let Some(at) = self.autotune.as_mut()
                && at.layers[index].down.is_tuned()
            {
                launch_dense_or_adaptive(
                    &self.stream,
                    &self.functions,
                    self.matmul,
                    &at.kernels,
                    &mut at.scratch_hot,
                    &mut at.scratch_cold,
                    &at.layers[index].down,
                    t,
                    &self.work.gate,
                    &mut self.work.down,
                    &self.work.ids,
                )?;
                true
            } else {
                false
            };
            if ran_plt1_mlp || ran_autotune_moe || ran_autotune_down {
            } else if cfg!(feature = "cuda-packed-down-research")
                && self.matmul == CudaMatmul::ResidualMma3Research
                && moe != 0
                && t.width == 768
                && matches!(t.kind, 12 | 14)
            {
                launch!(
                    self,
                    "matvec_packed_down_warp",
                    ((t.rows as u32).div_ceil(8), used as u32, 1),
                    &t.bytes,
                    &t.kind,
                    &self.work.gate,
                    &mut self.work.down,
                    &t.rows,
                    &self.work.ids
                );
            } else if self.qtip_chain {
                let up = &self.work.up;
                if let Some(next) = self.weights.layers.get(index + 1) {
                    qtip_multi!(
                        self,
                        [t],
                        [&mut self.work.down],
                        &self.work.gate,
                        Some(up),
                        [
                            (&mut self.work.q, next.q.rows as usize),
                            (&mut self.work.k, next.k.rows as usize),
                            (&mut self.work.v, next.v.rows as usize)
                        ],
                        false
                    );
                } else {
                    qtip_multi!(
                        self,
                        [t],
                        [&mut self.work.down],
                        &self.work.gate,
                        Some(up),
                        [],
                        false
                    );
                }
            } else if t.is_qtip() && moe == 0 {
                qtip_matvec!(self, t, &self.work.gate, &mut self.work.down);
            } else if t.kind == crate::gguf::FP8_BLOCK128_KIND as i32
                && moe == 0
                && let Some(fp8) = &self.fp8
            {
                fp8.launch_matvec(
                    &self.stream,
                    &t.bytes,
                    &self.work.gate,
                    &mut self.work.down,
                    t.rows,
                    t.width,
                    &mut self.work.status,
                )?;
            } else if use_q8_decode && dense_dp4a_q8_kind_ok(t.kind, t.width) {
                let act_elems = t.width * used;
                let q8_buf = self.work.decode_q8.as_mut().unwrap();
                launch!(
                    self,
                    "quantize_dp4a_q8_1",
                    vector(act_elems),
                    &self.work.gate,
                    q8_buf,
                    &act_elems,
                    &mut self.work.status
                );
                let q8_buf = self.work.decode_q8.as_ref().unwrap();
                if t.kind == 140 && moe == 0 {
                    launch!(
                        self,
                        "matvec_q6k_soa",
                        q8_1_matvec_grid(140, t.rows, 1, t.width),
                        &t.bytes,
                        q8_buf,
                        &mut self.work.down,
                        &t.width,
                        &t.rows
                    );
                } else if t.kind == 14 {
                    launch!(
                        self,
                        "matvec_q6k_q8_1_fast",
                        q8_1_matvec_grid(14, t.rows, used as u32, t.width),
                        &t.bytes,
                        q8_buf,
                        &mut self.work.down,
                        &t.width,
                        &t.rows,
                        &self.work.ids,
                        &moe,
                        &1i32
                    );
                } else if t.kind == 8 {
                    launch!(
                        self,
                        "matvec_q8_0_fast",
                        q8_0_pair_matvec_grid(t.rows, used as u32, t.width),
                        &t.bytes,
                        q8_buf,
                        &mut self.work.down,
                        &t.width,
                        &t.rows,
                        &self.work.ids,
                        &moe,
                        &1i32
                    );
                } else {
                    launch!(
                        self,
                        "matvec_q8_1_rows",
                        q8_1_matvec_grid(t.kind, t.rows, used as u32, t.width),
                        &t.bytes,
                        &t.kind,
                        &self.work.gate,
                        q8_buf,
                        &mut self.work.down,
                        &t.width,
                        &t.rows,
                        &self.work.ids,
                        &moe,
                        &1i32
                    );
                }
            } else if self.matmul.f32_tiled() && t.kind == 1 && t.width % 256 == 0 {
                launch!(
                    self,
                    "matvec_f16_rows",
                    f16_pair_matvec_grid(t.rows, used as u32, t.width),
                    &t.bytes,
                    &self.work.gate,
                    &mut self.work.down,
                    &t.width,
                    &t.rows,
                    &self.work.ids,
                    &moe,
                    &1i32
                );
            } else {
                launch!(
                    self,
                    matvec_kernel(t.kind),
                    matvec_grid(self.matmul, t.kind, t.rows, used as u32, t.width),
                    &t.bytes,
                    &t.kind,
                    &self.work.gate,
                    &mut self.work.down,
                    &t.width,
                    &t.rows,
                    &self.work.ids,
                    &moe,
                    &1i32
                );
            }
            norm_q8_ready = false;
            let ds_vec = deepstack_row.and_then(|(layers, global_idx)| {
                layers
                    .get(index)
                    .map(|ds| &ds[global_idx * s.width..(global_idx + 1) * s.width])
            });
            let allow_plt1_next_norm = plt1_fused_norm && ds_vec.is_none();
            let next_norm = if ds_vec.is_some() {
                None
            } else {
                self.weights
                    .layers
                    .get(index + 1)
                    .filter(|next| next.affine.is_none() && !olmo2)
                    .and_then(|next| next.norm.as_ref())
            };
            if ran_autotune_moe {
                if let Some([_, post_ffn]) = &l.post_norms {
                    gemma_post_norm!(self, projected, post_ffn, 1, w, s.epsilon);
                } else {
                    if s.residual_scale != 1.0 {
                        launch!(
                            self,
                            "gemma_embedding_scale",
                            vector(w),
                            &mut self.work.projected,
                            &w,
                            &s.residual_scale
                        );
                    }
                    launch!(
                        self,
                        "residual",
                        vector(w),
                        &mut self.work.x,
                        &self.work.projected,
                        &w
                    );
                }
            } else if allow_plt1_next_norm && s.used == 1 && index + 1 < self.weights.layers.len() {
                launch!(
                    self,
                    "residual_unit_norm",
                    (1, 1, 1); unit_norm_threads,
                    &mut self.work.x,
                    &self.work.down,
                    &mut self.work.normalized,
                    &w,
                    &s.epsilon
                );
                attention_normalized = true;
            } else if allow_plt1_next_norm
                && s.used > 1
                && index + 1 < self.weights.layers.len()
                && self.functions.contains_key("combine_unit_norm")
            {
                launch!(
                    self,
                    "combine_unit_norm",
                    (1, 1, 1); unit_norm_threads,
                    &mut self.work.x,
                    &self.work.down,
                    &self.work.probabilities,
                    &mut self.work.normalized,
                    &w,
                    &used,
                    &s.epsilon
                );
                attention_normalized = true;
            } else if let Some([_, post_ffn]) = &l.post_norms {
                gemma_post_norm!(self, down, post_ffn, 1, w, s.epsilon);
            } else if let Some(norm) = next_norm.filter(|_| {
                fused_norm
                    || (allow_plt1_next_norm
                        && self.matmul.f32_tiled()
                        && s.width <= FUSED_NORM_MAX_WIDTH)
            }) {
                if use_q8_decode && w % 32 == 0 {
                    let q8_buf = self.work.decode_q8.as_mut().unwrap();
                    launch!(
                        self,
                        "combine_rmsnorm_q8_1",
                        (1, 1, 1); 1024,
                        &mut self.work.x,
                        &self.work.down,
                        &self.work.probabilities,
                        &w,
                        &used,
                        &norm.bytes,
                        &mut self.work.normalized,
                        q8_buf,
                        &s.epsilon,
                        &mut self.work.status
                    );
                    norm_q8_ready = true;
                } else {
                    launch!(
                        self,
                        "combine_rmsnorm",
                        (1, 1, 1); 1024,
                        &mut self.work.x,
                        &self.work.down,
                        &self.work.probabilities,
                        &w,
                        &used,
                        &norm.bytes,
                        &mut self.work.normalized,
                        &s.epsilon
                    );
                }
                attention_normalized = true;
            } else {
                if s.residual_scale != 1.0 {
                    let down_elems = w * used;
                    launch!(
                        self,
                        "gemma_embedding_scale",
                        vector(down_elems),
                        &mut self.work.down,
                        &down_elems,
                        &s.residual_scale
                    );
                }
                launch!(
                    self,
                    "combine",
                    vector(w),
                    &mut self.work.x,
                    &self.work.down,
                    &self.work.probabilities,
                    &w,
                    &used
                );
            }
            if let Some(ds) = ds_vec {
                self.stream
                    .memcpy_htod(ds, &mut self.work.projected.slice_mut(0..s.width))
                    .map_err(failure)?;
                launch!(
                    self,
                    "residual",
                    vector(w),
                    &mut self.work.x,
                    &self.work.projected,
                    &w
                );
            }
            if let Some(off) = &mut self.dense_offload
                && index >= off.gpu_layers
            {
                off.mark_layer_done(index, &self.stream)?;
            }
        }
        #[cfg(feature = "qtip-research")]
        if let Some(plt1) = &self.plt1_hyb {
            plt1.r1_exit(&mut self.work.x, s.width, 1)?;
        }
        if !output_logits {
            // Skipped logits must not hide a failed intermediate token's numerical state.
            launch!(
                self,
                "check_finite",
                vector(w),
                &self.work.x,
                &w,
                &mut self.work.status
            );
            return Ok(());
        }
        self.project_logits(0)
    }

    fn project_logits(&mut self, offset: usize) -> Result<()> {
        let s = &self.weights.spec;
        let w = s.width as i32;
        let input = self.work.x.slice(offset..offset + s.width);
        let t = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.embedding);
        let head_wants_q8 = self.matmul == CudaMatmul::Int8Fast
            && self.work.decode_q8.is_some()
            && dense_dp4a_q8_kind_ok(t.kind, t.width);
        if head_wants_q8
            && self.weights.output_norm_bias.is_none()
            && w % 32 == 0
            && let Some(norm_w) = self.weights.output_norm.as_ref()
        {
            let q8_buf = self.work.decode_q8.as_mut().unwrap();
            launch!(
                self,
                "normalize_warp_q8_1",
                (1, 1, 1); 1024,
                &input,
                &norm_w.bytes,
                &mut self.work.normalized,
                q8_buf,
                &w,
                &s.epsilon,
                &mut self.work.status
            );
            let q8_buf = self.work.decode_q8.as_ref().unwrap();
            if t.kind == 140 {
                if t.rows >= 32768 && t.width % 1024 == 0 {
                    launch!(
                        self,
                        "matvec_q6k_soa_lmhead",
                        ((t.rows as u32).div_ceil(16), 1, 1),
                        &t.bytes,
                        q8_buf,
                        &mut self.work.logits,
                        &t.width,
                        &t.rows
                    );
                } else {
                    launch!(
                        self,
                        "matvec_q6k_soa",
                        q8_1_matvec_grid(140, t.rows, 1, t.width),
                        &t.bytes,
                        q8_buf,
                        &mut self.work.logits,
                        &t.width,
                        &t.rows
                    );
                }
            } else if t.kind == 14 {
                launch!(
                    self,
                    "matvec_q6k_q8_1_fast",
                    q8_1_matvec_grid(14, t.rows, 1, t.width),
                    &t.bytes,
                    q8_buf,
                    &mut self.work.logits,
                    &t.width,
                    &t.rows,
                    &self.work.ids,
                    &0i32,
                    &0i32
                );
            } else if t.kind == 8 {
                if t.rows >= 32768 {
                    launch!(
                        self,
                        "matvec_q8_0_lmhead_fast",
                        ((t.rows as u32).div_ceil(32), 1, 1),
                        &t.bytes,
                        q8_buf,
                        &mut self.work.logits,
                        &t.width,
                        &t.rows
                    );
                } else {
                    launch!(
                        self,
                        "matvec_q8_0_fast",
                        q8_0_pair_matvec_grid(t.rows, 1, t.width),
                        &t.bytes,
                        q8_buf,
                        &mut self.work.logits,
                        &t.width,
                        &t.rows,
                        &self.work.ids,
                        &0i32,
                        &0i32
                    );
                }
            } else if t.rows >= 32768 && t.width <= 12288 && t.width % 64 == 0 {
                launch!(
                    self,
                    "matvec_q8_1_lmhead",
                    ((t.rows as u32).div_ceil(32), 1, 1),
                    &t.bytes,
                    &t.kind,
                    q8_buf,
                    &mut self.work.logits,
                    &t.width,
                    &t.rows
                );
            } else {
                launch!(
                    self,
                    "matvec_q8_1_rows",
                    q8_1_matvec_grid(t.kind, t.rows, 1, t.width),
                    &t.bytes,
                    &t.kind,
                    &self.work.normalized,
                    q8_buf,
                    &mut self.work.logits,
                    &t.width,
                    &t.rows,
                    &self.work.ids,
                    &0i32,
                    &0i32
                );
            }
        } else {
            transformer_norm!(
                self,
                &input,
                self.weights.output_norm.as_ref(),
                self.weights.output_norm_bias.as_ref(),
                1,
                w,
                s.epsilon
            );
            if head_wants_q8 {
                let q8_buf = self.work.decode_q8.as_mut().unwrap();
                launch!(
                    self,
                    "quantize_dp4a_q8_1",
                    ((t.width as u32).div_ceil(256), 1, 1),
                    &self.work.normalized,
                    q8_buf,
                    &t.width,
                    &mut self.work.status
                );
                let q8_buf = self.work.decode_q8.as_ref().unwrap();
                if t.kind == 140 {
                    if t.rows >= 32768 && t.width % 1024 == 0 {
                        launch!(
                            self,
                            "matvec_q6k_soa_lmhead",
                            ((t.rows as u32).div_ceil(16), 1, 1),
                            &t.bytes,
                            q8_buf,
                            &mut self.work.logits,
                            &t.width,
                            &t.rows
                        );
                    } else {
                        launch!(
                            self,
                            "matvec_q6k_soa",
                            q8_1_matvec_grid(140, t.rows, 1, t.width),
                            &t.bytes,
                            q8_buf,
                            &mut self.work.logits,
                            &t.width,
                            &t.rows
                        );
                    }
                } else if t.kind == 8 {
                    if t.rows >= 32768 {
                        launch!(
                            self,
                            "matvec_q8_0_lmhead_fast",
                            ((t.rows as u32).div_ceil(32), 1, 1),
                            &t.bytes,
                            q8_buf,
                            &mut self.work.logits,
                            &t.width,
                            &t.rows
                        );
                    } else {
                        launch!(
                            self,
                            "matvec_q8_0_fast",
                            q8_0_pair_matvec_grid(t.rows, 1, t.width),
                            &t.bytes,
                            q8_buf,
                            &mut self.work.logits,
                            &t.width,
                            &t.rows,
                            &self.work.ids,
                            &0i32,
                            &0i32
                        );
                    }
                } else if t.rows >= 32768 && t.width <= 10240 && t.width % 64 == 0 {
                    launch!(
                        self,
                        "matvec_q8_1_lmhead",
                        ((t.rows as u32).div_ceil(32), 1, 1),
                        &t.bytes,
                        &t.kind,
                        q8_buf,
                        &mut self.work.logits,
                        &t.width,
                        &t.rows
                    );
                } else {
                    launch!(
                        self,
                        "matvec_q8_1_rows",
                        q8_1_matvec_grid(t.kind, t.rows, 1, t.width),
                        &t.bytes,
                        &t.kind,
                        &self.work.normalized,
                        q8_buf,
                        &mut self.work.logits,
                        &t.width,
                        &t.rows,
                        &self.work.ids,
                        &0i32,
                        &0i32
                    );
                }
            } else if self.matmul.f32_tiled()
                && t.kind == 1
                && t.rows >= 32768
                && t.width <= 4096
                && t.width % 256 == 0
            {
                launch!(
                    self,
                    "matvec_f16_lmhead",
                    ((t.rows as u32).div_ceil(32), 1, 1),
                    &t.bytes,
                    &self.work.normalized,
                    &mut self.work.logits,
                    &t.width,
                    &t.rows
                );
            } else if self.matmul.f32_tiled() && t.kind == 1 && t.width % 256 == 0 {
                launch!(
                    self,
                    "matvec_f16_rows",
                    f16_pair_matvec_grid(t.rows, 1, t.width),
                    &t.bytes,
                    &self.work.normalized,
                    &mut self.work.logits,
                    &t.width,
                    &t.rows,
                    &self.work.ids,
                    &0i32,
                    &0i32
                );
            } else if self.matmul.f32_tiled()
                && t.kind == 14
                && t.rows >= 32768
                && t.width % 512 == 0
            {
                launch!(
                    self,
                    "matvec_q6k_lmhead_f32",
                    ((t.rows as u32).div_ceil(16), 1, 1),
                    &t.bytes,
                    &self.work.normalized,
                    &mut self.work.logits,
                    &t.width,
                    &t.rows
                );
            } else if t.kind == crate::gguf::FP8_BLOCK128_KIND as i32
                && let Some(fp8) = &self.fp8
            {
                fp8.launch_matvec(
                    &self.stream,
                    &t.bytes,
                    &self.work.normalized,
                    &mut self.work.logits,
                    t.rows,
                    t.width,
                    &mut self.work.status,
                )?;
            } else {
                launch!(
                    self,
                    matvec_kernel(t.kind),
                    matvec_grid(self.matmul, t.kind, t.rows, 1, t.width),
                    &t.bytes,
                    &t.kind,
                    &self.work.normalized,
                    &mut self.work.logits,
                    &t.width,
                    &t.rows,
                    &self.work.ids,
                    &0i32,
                    &0i32
                );
            }
        }
        if s.logit_scale != 1.0 {
            let inv = s.logit_scale.recip();
            launch!(
                self,
                "gemma_embedding_scale",
                ((t.rows as u32).div_ceil(256), 1, 1),
                &mut self.work.logits,
                &t.rows,
                &inv
            );
        }
        if let Some(gemma) = &self.weights.gemma
            && gemma.final_softcap > 0.0
        {
            launch!(
                self,
                "gemma_softcap",
                ((t.rows as u32).div_ceil(256), 1, 1),
                &mut self.work.logits,
                &t.rows,
                &gemma.final_softcap,
                &mut self.work.status
            );
        }
        Ok(())
    }

    fn finish_evaluation(&mut self) -> Result<()> {
        self.stream
            .memcpy_dtoh(&self.work.logits, &mut self.logits)
            .map_err(failure)?;
        let mut status = [0i32];
        self.stream
            .memcpy_dtoh(&self.work.status, &mut status[..])
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if status[0] != 0 || self.logits.iter().any(|x| !x.is_finite()) {
            return Err(failure(
                "nonfinite router scores, logits or residual INT8 arithmetic; request poisoned",
            ));
        }
        Ok(())
    }
}

/// Device buffers CudaBackend::open allocates for `weights.spec` (its context and
/// prefill capacity) under `options`.
struct DeviceReservation {
    weight_bytes: u64,
    kv_elements: u64,
    kv_bytes: u64,
    workspace_bytes: u64,
    logits_bytes: u64,
    reservation: u64,
}

fn plt1_extra_bytes(path: &Path, spec: &Spec, kv_format: kv::KvFormat, slots: u32) -> u64 {
    if !crate::plt1::is_plt1_file(path) {
        return 0;
    }
    let Ok(mut f) = std::fs::File::open(path) else {
        return 0;
    };
    let Ok(idx) = crate::plt1::Plt1Index::read_from(&mut f) else {
        return 0;
    };
    let disable_eagle3 = slots > 1
        || std::env::var("PALITO_NO_EAGLE3").is_ok_and(|v| !v.is_empty() && v != "0");
    let has_eagle3 = !disable_eagle3
        && idx
            .sections
            .iter()
            .any(|s| s.kind == crate::plt1::SectionKind::Eagle3SpecHead);
    let mut total = 0u64;
    for t in &idx.tensors {
        let is_eagle_tensor = t.name == "fc.weight"
            || t.name == "lm_head.weight"
            || t.name == "norm.weight"
            || t.name.starts_with("midlayer.");
        if is_eagle_tensor && !has_eagle3 {
            continue;
        }
        total = total.saturating_add(t.data_size);
    }
    if has_eagle3 {
        let eagle_kv_elems = (spec.kv_heads as u64)
            .saturating_mul(spec.dim as u64)
            .saturating_mul(u64::from(spec.info.context_tokens));
        if let Some(b) = kv_format.bytes_for_elements(eagle_kv_elems) {
            total = total.saturating_add(2 * b);
        }
    }
    total
}

fn device_reservation(
    path: &Path,
    weights: &Weights<Tensor>,
    options: &CudaOptions,
    kv_format: kv::KvFormat,
) -> Result<DeviceReservation> {
    let s = &weights.spec;
    let weight_bytes = weights
        .bytes()
        .checked_add(plt1_extra_bytes(path, s, kv_format, options.slots))
        .ok_or_else(|| invalid("weight byte overflow"))?;
    // FP8_B128 tensors repack from 132-byte/128-elem GGUF superblocks into ~1.0003x planar device
    // buffers (`codes_bytes + 16B align + scales`), slightly smaller than `weights.bytes()`.
    let fp8_planar_savings: u64 = if spec_has_fp8(s) {
        let tensor_savings = |t: &Tensor| -> u64 {
            let (kind, raw_len) = match &t.storage {
                Storage::Packed { kind, bytes } => (*kind, bytes.len()),
                Storage::DeferredPacked { kind, length, .. } => (*kind, *length),
                Storage::F32(_) => return 0,
            };
            if kind != crate::gguf::FP8_BLOCK128_KIND || t.dims.len() < 2 {
                return 0;
            }
            let width = t.dims[0];
            let rows = t.dims[1];
            crate::fp8::fp8_planes_layout(width, rows)
                .map(|(_, _, planar)| raw_len.saturating_sub(planar) as u64)
                .unwrap_or(0)
        };
        weights
            .layers
            .iter()
            .map(|l| {
                tensor_savings(&l.q)
                    + tensor_savings(&l.k)
                    + tensor_savings(&l.v)
                    + tensor_savings(&l.output)
                    + l.gate.as_ref().map_or(0, tensor_savings)
                    + tensor_savings(&l.up)
                    + tensor_savings(&l.down)
            })
            .sum()
    } else {
        0
    };
    let weight_bytes = weight_bytes.saturating_sub(fp8_planar_savings);
    let kv_elements = (s.kv_heads as u64)
        .checked_mul(s.dim as u64)
        .and_then(|n| n.checked_mul(u64::from(s.info.context_tokens)))
        .ok_or_else(|| invalid("KV overflow"))?;
    // Keys and values, per layer and slot.
    let per_kv_buf_bytes = kv_format
        .bytes_for_elements(kv_elements)
        .ok_or_else(|| invalid("KV byte overflow"))?;
    let quest_bounds_bytes = if options.sparse_kv_tokens.is_some() {
        let max_pages = u64::from(s.info.context_tokens.div_ceil(QUEST_PAGE_TOKENS));
        max_pages
            .checked_mul(s.kv_heads as u64)
            .and_then(|n| n.checked_mul(s.dim as u64))
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_mul(weights.layers.len() as u64))
            .and_then(|n| n.checked_mul(u64::from(options.slots)))
            .ok_or_else(|| invalid("Quest KV bounds byte overflow"))?
    } else {
        0
    };
    let kv_bytes = per_kv_buf_bytes
        .checked_mul(weights.layers.len() as u64)
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_mul(u64::from(options.slots)))
        .and_then(|n| n.checked_add(quest_bounds_bytes))
        .ok_or_else(|| invalid("KV byte overflow"))?;
    let routing = routing_elements(s)? as u64;
    let groups = group_workspace_elements(s, options.matmul)? as u64;
    let quest_pages_elems = match normalize_sparse_kv_tokens(options.sparse_kv_tokens)? {
        Some(budget) if s.kv_heads > 0 => {
            (s.kv_heads as u64) * (u64::from(budget / QUEST_PAGE_TOKENS) + 1024)
        }
        _ => 0,
    };
    let workspace_bytes = workspace_sizes(s, options.matmul)?
        .into_iter()
        .try_fold(0u64, |sum, n| sum.checked_add(n as u64))
        .and_then(|n| n.checked_add(routing * 2 + groups + 1))
        .and_then(|n| n.checked_add(parallel_group_count_elements(s, options.matmul) as u64))
        .and_then(|n| n.checked_add(attention_partial_elements(s, options.matmul) as u64))
        .and_then(|n| n.checked_add(quest_pages_elems))
        .and_then(|n| {
            n.checked_add(if prefill_capacity(s) > 1 {
                prefill_capacity(s) as u64
            } else {
                0
            })
        })
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| invalid("workspace byte overflow"))?;
    let workspace_bytes = workspace_bytes
        .checked_add(residual_workspace_bytes(s, options.matmul)?)
        .and_then(|n| decode_q8_bytes(s, options.matmul).ok().and_then(|q| n.checked_add(q)))
        .and_then(|n| fp8_workspace_bytes(s).ok().and_then(|f| n.checked_add(f)))
        .and_then(|n| {
            n.checked_add(attention_half_elements(s, options.matmul, kv_format) as u64 * 2)
        })
        .ok_or_else(|| invalid("workspace byte overflow"))?;
    let logits_bytes = u64::from(s.info.vocab_tokens) * 4;
    let reservation = weight_bytes
        .checked_add(kv_bytes)
        .and_then(|n| n.checked_add(workspace_bytes))
        .and_then(|n| n.checked_add(logits_bytes))
        .and_then(|n| {
            n.checked_add(if options.decode_graph {
                decode::DecodeState::bytes(s.info.vocab_tokens as usize) * u64::from(options.slots)
            } else {
                0
            })
        })
        .ok_or_else(|| invalid("device reservation overflow"))?;
    Ok(DeviceReservation {
        weight_bytes,
        kv_elements,
        kv_bytes,
        workspace_bytes,
        logits_bytes,
        reservation,
    })
}

/// Granularity of fitted contexts.
const FIT_CONTEXT_STEP: u32 = 256;

/// Resolves `KvCacheType` to a concrete `KvFormat` and optionally fits `context_tokens`
/// to the available VRAM budget. Under `Auto` + `Int8Fast`, keeps `F16` when the target
/// context fits in VRAM, upgrades to `Q8_0` (`-43.75%` KV bytes, `1.78x` context) when
/// `F16` would shrink context, and cascades to `Q4_0` (`-68.75%` KV bytes, `3.20x` context)
/// when `Q8_0` still cannot fit the requested/trained context without shrinking.
fn resolve_kv_and_fit_context(
    path: &Path,
    weights: &mut Weights<Tensor>,
    options: &CudaOptions,
    free: u64,
) -> Result<kv::KvFormat> {
    let dim = weights.spec.dim;
    let can_block_kv = dim > 0 && dim.is_multiple_of(32);
    let mut kv_format = options.kv_cache.resolve(options.matmul, dim);
    if options.kv_cache == KvCacheType::Auto && kv_format == kv::KvFormat::F16 && can_block_kv {
        let f16_res = device_reservation(path, weights, options, kv::KvFormat::F16)?.reservation;
        if admit(f16_res, options.memory_limit_bytes, free).is_err() {
            let q8_res = device_reservation(path, weights, options, kv::KvFormat::Q8)?.reservation;
            if admit(q8_res, options.memory_limit_bytes, free).is_ok() {
                kv_format = kv::KvFormat::Q8;
            } else {
                kv_format = kv::KvFormat::Q4;
            }
        }
    }
    if options.fit_context {
        fit_context(path, weights, options, kv_format, free)?;
    }
    Ok(kv_format)
}

/// Shrinks `weights.spec` context (and prefill capacity with it) to the largest
/// multiple of FIT_CONTEXT_STEP whose device reservation is admitted; leaves the
/// requested context when it fits or when not even one step does (open then reports
/// the shortfall).
fn fit_context(
    path: &Path,
    weights: &mut Weights<Tensor>,
    options: &CudaOptions,
    kv_format: kv::KvFormat,
    free: u64,
) -> Result<()> {
    let requested = weights.spec.info.context_tokens;
    let batch = weights.spec.info.batch_tokens;
    let fits = |weights: &mut Weights<Tensor>, context: u32| -> Result<bool> {
        weights.spec.info.context_tokens = context;
        weights.spec.info.batch_tokens = batch.min(context);
        let reservation = device_reservation(path, weights, options, kv_format)?.reservation;
        Ok(admit(reservation, options.memory_limit_bytes, free).is_ok())
    };
    if fits(weights, requested)? {
        return Ok(());
    }
    let (mut low, mut high) = (0u32, requested / FIT_CONTEXT_STEP);
    // Invariant: low steps fit (0 means none checked yet), high + 1 steps do not.
    while low < high {
        let middle = (low + high).div_ceil(2);
        if fits(weights, middle * FIT_CONTEXT_STEP)? {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    let context = if low == 0 {
        requested
    } else {
        low * FIT_CONTEXT_STEP
    };
    weights.spec.info.context_tokens = context;
    weights.spec.info.batch_tokens = batch.min(context);
    Ok(())
}

fn admit(reservation: u64, budget: u64, free: u64) -> Result<()> {
    let headroom = 2 * 1024 * 1024 * 1024;
    if reservation > budget || reservation > free.saturating_sub(headroom) {
        return Err(invalid(format!(
            "device buffers need {reservation} bytes; budget {budget}, free {free}; preserving 2 GiB headroom"
        )));
    }
    Ok(())
}

impl Backend for CudaBackend {
    fn info(&self) -> &ModelInfo {
        &self.weights.spec.info
    }
    fn logits(&self) -> Result<&[f32]> {
        if self.decode.as_ref().is_some_and(|d| d.sampled.is_some()) {
            return Err(failure(
                "token-only evaluation; use evaluate to materialize host logits",
            ));
        }
        self.state.logits(&self.logits)
    }
    fn tokenize(&self, text: &str) -> Result<Vec<i32>> {
        self.weights
            .spec
            .tokenizer
            .as_ref()
            .map_err(failure)?
            .tokenize(text)
    }
    fn detokenize(&self, tokens: &[i32]) -> Result<String> {
        self.weights
            .spec
            .tokenizer
            .as_ref()
            .map_err(failure)?
            .detokenize(tokens)
    }
    fn shared_tokenizer(&self) -> Option<std::sync::Arc<crate::tokenizer::Tokenizer>> {
        self.weights.spec.tokenizer.as_ref().ok().cloned()
    }
    fn reset(&mut self) -> Result<()> {
        self.stream.synchronize().map_err(failure)?;
        self.stream
            .memset_zeros(&mut self.work.status)
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        self.state = State::default();
        self.diagnostic = None;
        if let Some(decode) = &mut self.decode {
            decode.sampled = None;
        }
        self.quest_built_pages = 0;
        self.prompt_history.clear();
        self.eagle3_pending_start = 0;
        self.prompt_open = false;
        self.active_paged_append = None;
        if let (Some(arena), Some(seq)) = (&mut self.paged_kv, &mut self.paged_seq) {
            arena.free_sequence(seq)?;
        }
        Ok(())
    }
    fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.evaluate_inner(tokens, position, true)
    }
    fn evaluate_for_sampling(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.evaluate_inner(tokens, position, self.decode.is_none())
    }
    fn embedding_dim(&self) -> Option<usize> {
        Some(self.weights.spec.width)
    }
    fn evaluate_embeddings(&mut self, embeddings: &[f32], position: u32) -> Result<()> {
        self.evaluate_embeddings_inner(embeddings, position, true)
    }
    fn evaluate_embeddings_for_sampling(
        &mut self,
        embeddings: &[f32],
        position: u32,
    ) -> Result<()> {
        self.evaluate_embeddings_inner(embeddings, position, self.decode.is_none())
    }
    fn evaluate_vision_embeddings(
        &mut self,
        slice: crate::backend::VisionChunkSlice<'_>,
        position: u32,
    ) -> Result<()> {
        self.evaluate_vision_embeddings_inner(slice, position, true)
    }
    fn evaluate_vision_embeddings_for_sampling(
        &mut self,
        slice: crate::backend::VisionChunkSlice<'_>,
        position: u32,
    ) -> Result<()> {
        self.evaluate_vision_embeddings_inner(slice, position, self.decode.is_none())
    }
    fn sample_tokens(&mut self, maximum: usize, mode: crate::GenerationMode) -> Result<Vec<i32>> {
        self.sample_decode_tokens(maximum, mode, &mut |_| Ok(()))
    }
    fn sample_tokens_streaming(
        &mut self,
        maximum: usize,
        mode: crate::GenerationMode,
        sink: &mut dyn FnMut(i32) -> Result<()>,
    ) -> Result<Vec<i32>> {
        self.sample_decode_tokens(maximum, mode, sink)
    }
    fn sample_greedy(&mut self) -> Result<i32> {
        self.state.logits(&[])?;
        if let Some(token) = self.decode.as_ref().and_then(|d| d.sampled) {
            Ok(token)
        } else {
            greedy(self.logits()?)
        }
    }
    fn is_eog(&self, token: i32) -> bool {
        self.weights.spec.eog.contains(&token)
    }
    fn memory_usage(&self) -> Option<MemoryUsage> {
        let mut usage = self.memory.clone();
        if let Some(arena) = &self.paged_kv {
            let cfg = arena.config();
            let page_bytes = cfg.n_layers * cfg.n_kv_heads * cfg.format.page_head_bytes(cfg.head_dim);
            usage.kv_allocated_bytes = (cfg.max_pages * page_bytes) as u64;
            usage.kv_live_bytes = (arena.allocator.used_pages() * page_bytes) as u64;
            return Some(usage);
        }
        let live_elems = self.state.position as u64
            * self.weights.spec.kv_heads as u64
            * self.weights.spec.dim as u64
            * self.weights.layers.len() as u64;
        usage.kv_live_bytes = self
            .kv_format
            .bytes_for_elements(live_elems)
            .unwrap_or(live_elems * 4)
            * 2;
        Some(usage)
    }
    fn kv_precision(&self) -> Option<&'static str> {
        Some(self.kv_format.name())
    }
    fn embed(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        let info = &self.weights.spec.info;
        if tokens.is_empty()
            || tokens.len() > info.context_tokens as usize
            || tokens
                .iter()
                .any(|&t| t < 0 || t as u32 >= info.vocab_tokens)
        {
            return Err(invalid(
                "empty tokens, invalid token ID, or input exceeds context",
            ));
        }
        self.reset()?;
        if let Some(prefix) = &mut self.prefix {
            prefix.overwrite(0);
        }
        #[cfg_attr(not(feature = "qtip-research"), allow(unused_mut))]
        let mut capacity = prefill_capacity(&self.weights.spec);
        #[cfg(feature = "qtip-research")]
        if self.plt1_hyb.is_some() {
            let plt1_cap = if self.weights.spec.experts > 0 || self.matmul.tensor_prefill() {
                2048
            } else {
                1024
            };
            capacity = capacity.min(plt1_cap);
        }
        let mut last_chunk_len = 1usize;
        let eval_res = (|| -> Result<()> {
            for (index, chunk) in tokens.chunks(capacity).enumerate() {
                let offset = index * capacity;
                if chunk.len() > 1 {
                    self.batched_prefill(chunk, offset, false)?;
                } else {
                    self.step(chunk[0], offset, false, false)?;
                }
                self.ensure_quest_bounds(offset + chunk.len())?;
                last_chunk_len = chunk.len();
            }
            let width = self.weights.spec.width;
            let last_offset = (last_chunk_len - 1) * width;
            let w = width as i32;
            let eps = self.weights.spec.epsilon;
            let input = self.work.x.slice(last_offset..last_offset + width);
            transformer_norm!(
                self,
                &input,
                self.weights.output_norm.as_ref(),
                self.weights.output_norm_bias.as_ref(),
                1,
                w,
                eps
            );
            Ok(())
        })();
        if let Err(err) = eval_res {
            self.state.failed = true;
            return Err(err);
        }
        let width = self.weights.spec.width;
        let mut out = vec![0.0f32; width];
        self.stream
            .memcpy_dtoh(&self.work.normalized.slice(0..width), &mut out)
            .map_err(failure)?;
        let mut status = [0i32];
        self.stream
            .memcpy_dtoh(&self.work.status, &mut status[..])
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        if status[0] != 0 || out.iter().any(|x| !x.is_finite()) {
            self.state.failed = true;
            return Err(failure("nonfinite hidden state during embedding"));
        }
        self.reset()?;
        crate::backend::l2_normalize(&mut out);
        Ok(out)
    }
    fn restore_prefix(&mut self, prompt: &[i32]) -> Result<usize> {
        // Called before every prompt, cache or not: the chunks up to
        // `store_prefix` are prompt chunks.
        self.prompt_open = true;
        if let (Some(arena), Some(seq)) = (&mut self.paged_kv, &mut self.paged_seq) {
            if self.state.position != 0 || self.state.valid || self.state.failed {
                return Err(invalid("prefix restoration requires a reset backend"));
            }
            let restored = arena.restore_sequence_from_prefix_into(
                seq,
                prompt,
                self.paged_prefix_cache,
            )?;
            self.state.position = restored;
            return Ok(restored);
        }
        if self.prefix.is_none() {
            return Ok(0);
        }
        if self.state.position != 0 || self.state.valid || self.state.failed {
            return Err(invalid("prefix restoration requires a reset backend"));
        }
        self.adopt_shared_prefix(prompt)?;
        let exact = self.prompt_chunk_invariant();
        let Some(prefix) = &mut self.prefix else {
            return Ok(0);
        };
        let restored = prefix.restore(prompt, exact);
        self.state.position = restored;
        self.quest_built_pages = 0;
        self.ensure_quest_bounds(restored)?;
        if (self.eagle3.is_some() || self.token_recycling_enabled()) && restored > 0 {
            self.prompt_history.clear();
            self.prompt_history.extend_from_slice(&prompt[..restored]);
            self.eagle3_pending_start = restored;
        }
        Ok(restored)
    }
    fn store_prefix(&mut self, prompt: &[i32]) -> Result<()> {
        self.prompt_open = false;
        if let Some(prefix) = &mut self.prefix {
            prefix.store(prompt);
        }
        Ok(())
    }
    fn on_request_complete(&mut self) -> Result<()> {
        self.flush_pending_autotune_telemetry()?;
        let should_idle_tune = match self.autotune.as_ref() {
            Some(at) => {
                at.sink.submit_snapshot(&at.telemetry);
                at.config.auto_tune_on_idle
                    && !at.overlay_applied
                    && at.telemetry.total_tokens() >= at.config.policy.min_tokens
            }
            None => return Ok(()),
        };
        if should_idle_tune {
            self.run_idle_tune()?;
        }
        let save_info = self.autotune.as_ref().and_then(|at| {
            at.overlay_dirty.then(|| {
                (
                    at.fingerprint,
                    at.telemetry.total_tokens(),
                    at.sidecars.overlay.clone(),
                )
            })
        });
        if let Some((fingerprint, tuned_after_tokens, overlay_path)) = save_info
            && let Ok(overlay) = self.build_overlay_file(fingerprint, tuned_after_tokens)
        {
            let saved = overlay.save_atomic(&overlay_path).is_ok();
            drop(overlay);
            if saved && let Some(at) = self.autotune.as_mut() {
                at.overlay_dirty = false;
            }
        }
        Ok(())
    }
}

fn launch_single_matvec(
    stream: &Arc<CudaStream>,
    functions: &HashMap<&'static str, CudaFunction>,
    matmul: CudaMatmul,
    t: &DeviceTensor,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    ids: &CudaSlice<i32>,
) -> Result<()> {
    let kernel = matvec_kernel(t.kind);
    let grid = matvec_grid(matmul, t.kind, t.rows, 1, t.width);
    let cfg = LaunchConfig {
        grid_dim: grid,
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let zero = 0i32;
    let mut args = stream.launch_builder(&functions[kernel]);
    args.arg(&t.bytes);
    args.arg(&t.kind);
    args.arg(x);
    args.arg(y);
    args.arg(&t.width);
    args.arg(&t.rows);
    args.arg(ids);
    args.arg(&zero);
    args.arg(&zero);
    // SAFETY: Kernel signatures, validated shapes, and thread counts agree with `step_from_x`.
    unsafe { args.launch(cfg) }.map_err(failure)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_dense_or_adaptive(
    stream: &Arc<CudaStream>,
    functions: &HashMap<&'static str, CudaFunction>,
    matmul: CudaMatmul,
    kernels: &autotune::CudaAutoTuneKernels,
    scratch_hot: &mut CudaSlice<f32>,
    scratch_cold: &mut CudaSlice<f32>,
    proj: &autotune::CudaAdaptiveDense,
    base_t: &DeviceTensor,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    ids: &CudaSlice<i32>,
) -> Result<()> {
    match proj {
        autotune::CudaAdaptiveDense::Untuned => {
            launch_single_matvec(stream, functions, matmul, base_t, x, y, ids)
        }
        autotune::CudaAdaptiveDense::Tuned {
            hot,
            hot_blocks_dev,
            hot_blocks,
            cold,
            cold_blocks_dev,
            cold_blocks,
            width,
            ..
        } => {
            if let (Some(hot_dt), Some(hot_dev)) = (hot, hot_blocks_dev) {
                autotune::gather_col_blocks(
                    kernels,
                    stream,
                    x,
                    1,
                    *width,
                    hot_dev,
                    hot_blocks.len(),
                    scratch_hot,
                )?;
                launch_single_matvec(stream, functions, matmul, hot_dt, scratch_hot, y, ids)?;
                autotune::gather_col_blocks(
                    kernels,
                    stream,
                    x,
                    1,
                    *width,
                    cold_blocks_dev,
                    cold_blocks.len(),
                    scratch_cold,
                )?;
                cold.matmul(kernels, stream, scratch_cold, 1, y, true)?;
            } else {
                autotune::gather_col_blocks(
                    kernels,
                    stream,
                    x,
                    1,
                    *width,
                    cold_blocks_dev,
                    cold_blocks.len(),
                    scratch_cold,
                )?;
                cold.matmul(kernels, stream, scratch_cold, 1, y, false)?;
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_moe_expert_slot(
    stream: &Arc<CudaStream>,
    functions: &HashMap<&'static str, CudaFunction>,
    matmul: CudaMatmul,
    kernels: &autotune::CudaAutoTuneKernels,
    proj: &autotune::CudaAdaptiveMoe,
    base_t: &DeviceTensor,
    total_experts: usize,
    expert: usize,
    x: &CudaSlice<f32>,
    y: &mut CudaSlice<f32>,
    ids: &CudaSlice<i32>,
) -> Result<()> {
    match proj {
        autotune::CudaAdaptiveMoe::Tuned { experts, .. } => match &experts[expert] {
            autotune::CudaExpertSlot::Hot(dt) => {
                launch_single_matvec(stream, functions, matmul, dt, x, y, ids)
            }
            autotune::CudaExpertSlot::Cold(bit1) => {
                bit1.matmul(kernels, stream, x, 1, y, false)
            }
        },
        autotune::CudaAdaptiveMoe::Untuned => {
            let expert_bytes = base_t.bytes.len() / total_experts;
            let view = base_t
                .bytes
                .slice(expert * expert_bytes..(expert + 1) * expert_bytes);
            let kernel = matvec_kernel(base_t.kind);
            let grid = matvec_grid(matmul, base_t.kind, base_t.rows, 1, base_t.width);
            let cfg = LaunchConfig {
                grid_dim: grid,
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let zero = 0i32;
            let mut args = stream.launch_builder(&functions[kernel]);
            args.arg(&view);
            args.arg(&base_t.kind);
            args.arg(x);
            args.arg(y);
            args.arg(&base_t.width);
            args.arg(&base_t.rows);
            args.arg(ids);
            args.arg(&zero);
            args.arg(&zero);
            // SAFETY: Single-expert slice has exact `[width, rows]` layout for `matvec`.
            unsafe { args.launch(cfg) }.map_err(failure)?;
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_adaptive_moe_layer(
    stream: &Arc<CudaStream>,
    functions: &HashMap<&'static str, CudaFunction>,
    matmul: CudaMatmul,
    kernels: &autotune::CudaAutoTuneKernels,
    at_layer: &autotune::CudaLayerAutoTune,
    base_gate: &DeviceTensor,
    base_up: &DeviceTensor,
    base_down: &DeviceTensor,
    normalized: &CudaSlice<f32>,
    ids: &CudaSlice<i32>,
    probabilities: &CudaSlice<f32>,
    gate_buf: &mut CudaSlice<f32>,
    up_buf: &mut CudaSlice<f32>,
    down_buf: &mut CudaSlice<f32>,
    projected_buf: &mut CudaSlice<f32>,
    width: usize,
    hidden: usize,
    total_experts: usize,
    used: usize,
    use_gelu: bool,
) -> Result<()> {
    let mut ids_host = vec![0i32; used];
    let mut probs_host = vec![0.0f32; used];
    stream
        .memcpy_dtoh(&ids.slice(0..used), &mut ids_host)
        .map_err(failure)?;
    stream
        .memcpy_dtoh(&probabilities.slice(0..used), &mut probs_host)
        .map_err(failure)?;
    stream
        .memset_zeros(&mut projected_buf.slice_mut(0..width))
        .map_err(failure)?;

    for (&e_i32, &prob) in ids_host.iter().zip(&probs_host) {
        if e_i32 < 0 || (e_i32 as usize) >= total_experts {
            continue;
        }
        let e = e_i32 as usize;
        eval_moe_expert_slot(
            stream,
            functions,
            matmul,
            kernels,
            &at_layer.moe_gate,
            base_gate,
            total_experts,
            e,
            normalized,
            gate_buf,
            ids,
        )?;
        eval_moe_expert_slot(
            stream,
            functions,
            matmul,
            kernels,
            &at_layer.moe_up,
            base_up,
            total_experts,
            e,
            normalized,
            up_buf,
            ids,
        )?;
        kernels.gated_activation(stream, gate_buf, up_buf, hidden, use_gelu)?;
        eval_moe_expert_slot(
            stream,
            functions,
            matmul,
            kernels,
            &at_layer.moe_down,
            base_down,
            total_experts,
            e,
            gate_buf,
            down_buf,
            ids,
        )?;
        kernels.axpy(stream, down_buf, prob, projected_buf, width)?;
    }
    Ok(())
}

fn upload_weights_with_autotune(
    path: &Path,
    weights: Weights<Tensor>,
    at_cfg: crate::autotune::AutoTuneConfig,
    context: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    staging: &mut DoublePinnedStaging,
) -> Result<(Weights<DeviceTensor>, autotune::CudaAutoTuneState)> {
    use crate::autotune::overlay::{OverlayEntry, OverlayFile, VaultReader};
    use crate::autotune::telemetry::{AsyncTelemetrySink, LayerTelemetrySpec, TelemetryStore};
    use crate::autotune::sidecar_paths;

    let vault = VaultReader::open(path)?;
    let fingerprint = vault.fingerprint();
    let sidecars = sidecar_paths(path)?;
    let s = &weights.spec;
    let width = s.width;
    let q_width = s.heads * s.dim;
    let hidden = s.hidden;
    let experts = s.experts;

    let specs: Vec<LayerTelemetrySpec> = weights
        .layers
        .iter()
        .map(|l| LayerTelemetrySpec {
            attn_norm_cols: width,
            attn_out_cols: q_width,
            ffn_norm_cols: width,
            ffn_down_cols: if l.router.is_some() { 0 } else { hidden },
            experts: if l.router.is_some() { experts } else { 0 },
        })
        .collect();

    let telemetry = if sidecars.stats.exists() {
        match TelemetryStore::load_verified(&sidecars.stats, &fingerprint) {
            Ok(mut loaded) if loaded.layer_count() == specs.len() => {
                loaded.set_heal_window_tokens(at_cfg.policy.heal_window_tokens);
                loaded
            }
            _ => TelemetryStore::new(fingerprint, &specs, at_cfg.policy.heal_window_tokens),
        }
    } else {
        TelemetryStore::new(fingerprint, &specs, at_cfg.policy.heal_window_tokens)
    };

    let mut overlay_map: HashMap<String, OverlayEntry> = HashMap::new();
    if sidecars.overlay.exists()
        && let Ok(overlay) = OverlayFile::load_verified(&sidecars.overlay, &fingerprint)
    {
        for entry in overlay.entries {
            let name = match &entry {
                OverlayEntry::DenseBlocks { tensor_name, .. }
                | OverlayEntry::MoeExperts { tensor_name, .. } => tensor_name.clone(),
            };
            overlay_map.insert(name, entry);
        }
    }

    let kernels = autotune::CudaAutoTuneKernels::compile(context)?;
    let dev_telemetry = autotune::CudaTelemetryBuffers::new(&specs, stream)?;
    let scratch_len = width.max(q_width).max(hidden).max(256);
    let scratch_hot = stream.alloc_zeros::<f32>(scratch_len).map_err(failure)?;
    let scratch_cold = stream.alloc_zeros::<f32>(scratch_len).map_err(failure)?;

    let mut overlay_applied = false;
    let mut at_layers = Vec::with_capacity(weights.layers.len());
    let mut dev_layers = Vec::with_capacity(weights.layers.len());

    let upload_normal = |t: Tensor, staging: &mut DoublePinnedStaging| -> Result<DeviceTensor> {
        DeviceTensor::upload_with_pinned(t, stream, staging, None)
    };

    let try_upload_dense = |tensor: Tensor,
                            name: String,
                            overlay_map: &HashMap<String, OverlayEntry>,
                            staging: &mut DoublePinnedStaging,
                            overlay_applied: &mut bool|
     -> Result<(DeviceTensor, autotune::CudaAdaptiveDense)> {
        if let Some(OverlayEntry::DenseBlocks {
            width: ew,
            rows: er,
            cold_blocks,
            bit1,
            ..
        }) = overlay_map.get(&name)
            && tensor.dims.len() == 2
            && tensor.dims[0] == *ew as usize
            && tensor.dims[1] == *er as usize
            && let Ok(adaptive) = autotune::CudaAdaptiveDense::from_overlay(
                &name,
                *ew as usize,
                *er as usize,
                cold_blocks.clone(),
                bit1,
                &vault,
                stream,
            )
        {
            *overlay_applied = true;
            return Ok((DeviceTensor::placeholder(stream)?, adaptive));
        }
        let dt = DeviceTensor::upload_with_pinned(tensor, stream, staging, None)?;
        Ok((dt, autotune::CudaAdaptiveDense::Untuned))
    };

    let try_upload_moe = |tensor: Tensor,
                          name: String,
                          overlay_map: &HashMap<String, OverlayEntry>,
                          staging: &mut DoublePinnedStaging,
                          overlay_applied: &mut bool|
     -> Result<(DeviceTensor, autotune::CudaAdaptiveMoe)> {
        if let Some(OverlayEntry::MoeExperts {
            width: ew,
            rows: er,
            total_experts,
            cold_experts,
            ..
        }) = overlay_map.get(&name)
            && tensor.dims.len() == 3
            && tensor.dims[0] == *ew as usize
            && tensor.dims[1] == *er as usize
            && tensor.dims[2] == *total_experts as usize
            && !cold_experts.is_empty()
            && let Ok(adaptive) = autotune::CudaAdaptiveMoe::from_overlay(
                &name,
                *ew as usize,
                *er as usize,
                *total_experts as usize,
                cold_experts,
                &vault,
                stream,
            )
        {
            *overlay_applied = true;
            return Ok((DeviceTensor::placeholder(stream)?, adaptive));
        }
        let dt = DeviceTensor::upload_with_pinned(tensor, stream, staging, None)?;
        Ok((dt, autotune::CudaAdaptiveMoe::Untuned))
    };

    for (layer_idx, layer) in weights.layers.into_iter().enumerate() {
        let mut at_layer = autotune::CudaLayerAutoTune::untuned();
        let is_moe = layer.router.is_some();

        let (q, q_at) = try_upload_dense(
            layer.q,
            format!("blk.{layer_idx}.attn_q.weight"),
            &overlay_map,
            staging,
            &mut overlay_applied,
        )?;
        at_layer.q = q_at;
        let (k, k_at) = try_upload_dense(
            layer.k,
            format!("blk.{layer_idx}.attn_k.weight"),
            &overlay_map,
            staging,
            &mut overlay_applied,
        )?;
        at_layer.k = k_at;
        let (v, v_at) = try_upload_dense(
            layer.v,
            format!("blk.{layer_idx}.attn_v.weight"),
            &overlay_map,
            staging,
            &mut overlay_applied,
        )?;
        at_layer.v = v_at;
        let (output, o_at) = try_upload_dense(
            layer.output,
            format!("blk.{layer_idx}.attn_output.weight"),
            &overlay_map,
            staging,
            &mut overlay_applied,
        )?;
        at_layer.output = o_at;

        let (gate, up, down) = if is_moe {
            let gate = match layer.gate {
                Some(g) => {
                    let (dt, m) = try_upload_moe(
                        g,
                        format!("blk.{layer_idx}.ffn_gate_exps.weight"),
                        &overlay_map,
                        staging,
                        &mut overlay_applied,
                    )?;
                    at_layer.moe_gate = m;
                    Some(dt)
                }
                None => None,
            };
            let (up, m_up) = try_upload_moe(
                layer.up,
                format!("blk.{layer_idx}.ffn_up_exps.weight"),
                &overlay_map,
                staging,
                &mut overlay_applied,
            )?;
            at_layer.moe_up = m_up;
            let (down, m_down) = try_upload_moe(
                layer.down,
                format!("blk.{layer_idx}.ffn_down_exps.weight"),
                &overlay_map,
                staging,
                &mut overlay_applied,
            )?;
            at_layer.moe_down = m_down;
            (gate, up, down)
        } else {
            let gate = match layer.gate {
                Some(g) => {
                    let (dt, d) = try_upload_dense(
                        g,
                        format!("blk.{layer_idx}.ffn_gate.weight"),
                        &overlay_map,
                        staging,
                        &mut overlay_applied,
                    )?;
                    at_layer.gate = d;
                    Some(dt)
                }
                None => None,
            };
            let (up, d_up) = try_upload_dense(
                layer.up,
                format!("blk.{layer_idx}.ffn_up.weight"),
                &overlay_map,
                staging,
                &mut overlay_applied,
            )?;
            at_layer.up = d_up;
            let (down, d_down) = try_upload_dense(
                layer.down,
                format!("blk.{layer_idx}.ffn_down.weight"),
                &overlay_map,
                staging,
                &mut overlay_applied,
            )?;
            at_layer.down = d_down;
            (gate, up, down)
        };

        dev_layers.push(crate::transformer::Layer {
            norm: layer
                .norm
                .map(|t| upload_normal(t, staging))
                .transpose()?,
            q,
            k,
            v,
            qkv_bias: layer
                .qkv_bias
                .map(|[qb, kb, vb]| {
                    Ok::<_, Error>([
                        upload_normal(qb, staging)?,
                        upload_normal(kb, staging)?,
                        upload_normal(vb, staging)?,
                    ])
                })
                .transpose()?,
            output,
            q_norm: layer
                .q_norm
                .map(|t| upload_normal(t, staging))
                .transpose()?,
            k_norm: layer
                .k_norm
                .map(|t| upload_normal(t, staging))
                .transpose()?,
            ffn_norm: layer
                .ffn_norm
                .map(|t| upload_normal(t, staging))
                .transpose()?,
            router: layer
                .router
                .map(|t| upload_normal(t, staging))
                .transpose()?,
            gate,
            up,
            down,
            post_norms: layer
                .post_norms
                .map(|[a, b]| Ok::<_, Error>([upload_normal(a, staging)?, upload_normal(b, staging)?]))
                .transpose()?,
            affine: layer
                .affine
                .map(|b| {
                    Ok::<_, Error>(crate::transformer::AffineLayer {
                        norm: upload_normal(b.norm, staging)?,
                        attention: upload_normal(b.attention, staging)?,
                        ffn_norm: upload_normal(b.ffn_norm, staging)?,
                        up: upload_normal(b.up, staging)?,
                        down: upload_normal(b.down, staging)?,
                    })
                })
                .transpose()?,
        });
        at_layers.push(at_layer);
    }

    let dev_weights = Weights {
        spec: weights.spec,
        embedding: upload_normal(weights.embedding, staging)?,
        position_embedding: weights
            .position_embedding
            .map(|t| upload_normal(t, staging))
            .transpose()?,
        embedding_norm: weights
            .embedding_norm
            .map(|[w, b]| Ok::<_, Error>([upload_normal(w, staging)?, upload_normal(b, staging)?]))
            .transpose()?,
        output_norm: weights
            .output_norm
            .map(|t| upload_normal(t, staging))
            .transpose()?,
        output_norm_bias: weights
            .output_norm_bias
            .map(|t| upload_normal(t, staging))
            .transpose()?,
        output: weights
            .output
            .map(|t| upload_normal(t, staging))
            .transpose()?,
        rope_factors: weights
            .rope_factors
            .map(|t| upload_normal(t, staging))
            .transpose()?,
        layers: dev_layers,
        gemma: weights.gemma,
    };

    let sink = AsyncTelemetrySink::spawn(sidecars.stats.clone());
    let at_state = autotune::CudaAutoTuneState {
        config: at_cfg,
        fingerprint,
        sidecars,
        telemetry,
        sink,
        vault,
        kernels,
        dev_telemetry,
        stream: Arc::clone(stream),
        pending_tokens: 0,
        layers: at_layers,
        scratch_hot,
        scratch_cold,
        overlay_applied,
        overlay_dirty: false,
    };
    Ok((dev_weights, at_state))
}

impl CudaBackend {
    fn recompute_weight_memory(&mut self) {
        let dt_bytes = |dt: &DeviceTensor| dt.bytes.len() as u64;
        let opt_bytes = |dt: &Option<DeviceTensor>| dt.as_ref().map_or(0, dt_bytes);
        let mut total = dt_bytes(&self.weights.embedding)
            + opt_bytes(&self.weights.position_embedding)
            + self
                .weights
                .embedding_norm
                .as_ref()
                .map_or(0, |[a, b]| dt_bytes(a) + dt_bytes(b))
            + opt_bytes(&self.weights.output_norm)
            + opt_bytes(&self.weights.output_norm_bias)
            + opt_bytes(&self.weights.output)
            + opt_bytes(&self.weights.rope_factors);
        for l in &self.weights.layers {
            total += opt_bytes(&l.norm)
                + dt_bytes(&l.q)
                + dt_bytes(&l.k)
                + dt_bytes(&l.v)
                + l.qkv_bias
                    .as_ref()
                    .map_or(0, |[a, b, c]| dt_bytes(a) + dt_bytes(b) + dt_bytes(c))
                + dt_bytes(&l.output)
                + opt_bytes(&l.q_norm)
                + opt_bytes(&l.k_norm)
                + opt_bytes(&l.ffn_norm)
                + opt_bytes(&l.router)
                + opt_bytes(&l.gate)
                + dt_bytes(&l.up)
                + dt_bytes(&l.down)
                + l.post_norms
                    .as_ref()
                    .map_or(0, |[a, b]| dt_bytes(a) + dt_bytes(b))
                + l.affine.as_ref().map_or(0, |a| {
                    dt_bytes(&a.norm)
                        + dt_bytes(&a.attention)
                        + dt_bytes(&a.ffn_norm)
                        + dt_bytes(&a.up)
                        + dt_bytes(&a.down)
                });
        }
        if let Some(at) = &self.autotune {
            total += at.allocated_bytes();
        }
        self.memory.weights_allocated_bytes = total;
    }

    fn finish_autotune_tokens(&mut self, count: usize) -> Result<()> {
        let should_sync = match self.autotune.as_mut() {
            Some(at) => {
                at.pending_tokens = at.pending_tokens.saturating_add(count);
                let heal_window = at.config.policy.heal_window_tokens as usize;
                heal_window > 0 && at.pending_tokens >= heal_window
            }
            None => return Ok(()),
        };
        if should_sync {
            self.flush_pending_autotune_telemetry()?;
        }
        Ok(())
    }

    fn flush_pending_autotune_telemetry(&mut self) -> Result<()> {
        let should_heal = match self.autotune.as_mut() {
            Some(at) => {
                if at.pending_tokens == 0 {
                    return Ok(());
                }
                let pending = std::mem::take(&mut at.pending_tokens);
                at.dev_telemetry
                    .sync_into_store(&self.stream, &mut at.telemetry, pending)?
            }
            None => return Ok(()),
        };
        if should_heal {
            self.heal_spiked_regions();
            if let Some(at) = self.autotune.as_mut() {
                at.telemetry.reset_recent_window();
            }
        }
        Ok(())
    }

    fn heal_spiked_regions(&mut self) {
        use crate::autotune::BIT1_BLOCK_COLS;
        use crate::autotune::telemetry::InputDomain;

        let Some(at) = self.autotune.as_mut() else {
            return;
        };
        let spike_ratio = at.config.policy.heal_spike_ratio;
        let mut any_healed = false;

        let heal_dense = |proj: &mut autotune::CudaAdaptiveDense,
                          base_slot: &mut DeviceTensor,
                          layer_idx: usize,
                          suffix: &str,
                          domain: InputDomain,
                          telemetry: &crate::autotune::telemetry::TelemetryStore,
                          vault: &crate::autotune::overlay::VaultReader,
                          stream: &Arc<CudaStream>|
         -> bool {
            let cold_blocks = proj.cold_blocks();
            if cold_blocks.is_empty() {
                return false;
            }
            let (width, _) = proj.dims(base_slot);
            if width < 512 || !width.is_multiple_of(BIT1_BLOCK_COLS) {
                return false;
            }
            let recent = telemetry.recent_domain_energy(layer_idx, domain);
            if recent.len() != width {
                return false;
            }
            let n_blocks = width / BIT1_BLOCK_COLS;
            let mut block_e = Vec::with_capacity(n_blocks);
            for b in 0..n_blocks {
                let start = b * BIT1_BLOCK_COLS;
                let sum: f32 = recent[start..start + BIT1_BLOCK_COLS].iter().sum();
                block_e.push(sum);
            }
            let hot_positive: Vec<f32> = (0..n_blocks)
                .filter(|&b| !cold_blocks.contains(&(b as u16)) && block_e[b] > 0.0)
                .map(|b| block_e[b])
                .collect();
            let to_heal: Vec<u16> = if hot_positive.is_empty() {
                cold_blocks
                    .iter()
                    .copied()
                    .filter(|&b| (b as usize) < block_e.len() && block_e[b as usize] > 0.0)
                    .collect()
            } else {
                let reference = autotune::median_f32(&hot_positive);
                let threshold = spike_ratio * reference;
                cold_blocks
                    .iter()
                    .copied()
                    .filter(|&b| (b as usize) < block_e.len() && block_e[b as usize] >= threshold)
                    .collect()
            };
            if to_heal.is_empty() {
                return false;
            }
            let tensor_name = format!("blk.{layer_idx}.{suffix}");
            matches!(
                proj.heal_blocks(base_slot, &to_heal, vault, &tensor_name, stream),
                Ok(n) if n > 0
            )
        };

        for (layer_idx, (layer, at_layer)) in self
            .weights
            .layers
            .iter_mut()
            .zip(at.layers.iter_mut())
            .enumerate()
        {
            for (proj, base_slot, suffix, domain) in [
                (&mut at_layer.q, &mut layer.q, "attn_q.weight", InputDomain::AttnNorm),
                (&mut at_layer.k, &mut layer.k, "attn_k.weight", InputDomain::AttnNorm),
                (&mut at_layer.v, &mut layer.v, "attn_v.weight", InputDomain::AttnNorm),
                (
                    &mut at_layer.output,
                    &mut layer.output,
                    "attn_output.weight",
                    InputDomain::AttnOut,
                ),
            ] {
                if heal_dense(
                    proj,
                    base_slot,
                    layer_idx,
                    suffix,
                    domain,
                    &at.telemetry,
                    &at.vault,
                    &self.stream,
                ) {
                    any_healed = true;
                }
            }

            if layer.router.is_some() {
                if at_layer.moe_gate.has_cold_experts()
                    || at_layer.moe_up.has_cold_experts()
                    || at_layer.moe_down.has_cold_experts()
                {
                    let recent = at.telemetry.recent_expert_hits(layer_idx);
                    if !recent.is_empty() {
                        let recent_f32: Vec<f32> = recent.iter().map(|&h| h as f32).collect();
                        let median = autotune::median_f32(&recent_f32).max(1.0);
                        let threshold = spike_ratio * median;
                        let to_heal: Vec<usize> = recent
                            .iter()
                            .enumerate()
                            .filter_map(|(e, &hits)| {
                                (hits > 0 && (hits as f32) >= threshold).then_some(e)
                            })
                            .collect();
                        if !to_heal.is_empty() {
                            if let Some(base_g) = layer.gate.as_mut()
                                && let Ok(n) = at_layer.moe_gate.heal_experts(
                                    base_g,
                                    &to_heal,
                                    &at.vault,
                                    &format!("blk.{layer_idx}.ffn_gate_exps.weight"),
                                    &self.stream,
                                )
                                && n > 0
                            {
                                any_healed = true;
                            }
                            if let Ok(n) = at_layer.moe_up.heal_experts(
                                &mut layer.up,
                                &to_heal,
                                &at.vault,
                                &format!("blk.{layer_idx}.ffn_up_exps.weight"),
                                &self.stream,
                            ) && n > 0
                            {
                                any_healed = true;
                            }
                            if let Ok(n) = at_layer.moe_down.heal_experts(
                                &mut layer.down,
                                &to_heal,
                                &at.vault,
                                &format!("blk.{layer_idx}.ffn_down_exps.weight"),
                                &self.stream,
                            ) && n > 0
                            {
                                any_healed = true;
                            }
                        }
                    }
                }
            } else {
                if let Some(base_g) = layer.gate.as_mut()
                    && heal_dense(
                        &mut at_layer.gate,
                        base_g,
                        layer_idx,
                        "ffn_gate.weight",
                        InputDomain::FfnNorm,
                        &at.telemetry,
                        &at.vault,
                        &self.stream,
                    )
                {
                    any_healed = true;
                }
                if heal_dense(
                    &mut at_layer.up,
                    &mut layer.up,
                    layer_idx,
                    "ffn_up.weight",
                    InputDomain::FfnNorm,
                    &at.telemetry,
                    &at.vault,
                    &self.stream,
                ) {
                    any_healed = true;
                }
                if heal_dense(
                    &mut at_layer.down,
                    &mut layer.down,
                    layer_idx,
                    "ffn_down.weight",
                    InputDomain::FfnDown,
                    &at.telemetry,
                    &at.vault,
                    &self.stream,
                ) {
                    any_healed = true;
                }
            }
        }

        if any_healed {
            at.overlay_dirty = true;
            self.recompute_weight_memory();
        }
    }

    fn run_idle_tune(&mut self) -> Result<bool> {
        let Some(at) = self.autotune.as_ref() else {
            return Ok(false);
        };
        let dense_pct = at.config.policy.effective_dense_percentile();
        let moe_pct = at.config.policy.effective_moe_percentile();
        let demoted = self.tune_now_split_inner(dense_pct, moe_pct, false)?;
        Ok(demoted > 0)
    }

    fn build_overlay_file(
        &self,
        fingerprint: crate::autotune::VaultFingerprint,
        tuned_after_tokens: u64,
    ) -> Result<crate::autotune::overlay::OverlayFile> {
        let mut entries = Vec::new();
        if let Some(at) = &self.autotune {
            for (layer_idx, (layer, at_layer)) in
                self.weights.layers.iter().zip(at.layers.iter()).enumerate()
            {
                for (proj, suffix) in [
                    (&at_layer.q, "attn_q.weight"),
                    (&at_layer.k, "attn_k.weight"),
                    (&at_layer.v, "attn_v.weight"),
                    (&at_layer.output, "attn_output.weight"),
                ] {
                    if let Some(e) =
                        proj.to_overlay_entry(format!("blk.{layer_idx}.{suffix}"), &self.stream)?
                    {
                        entries.push(e);
                    }
                }
                if layer.router.is_some() {
                    for (proj, suffix) in [
                        (&at_layer.moe_gate, "ffn_gate_exps.weight"),
                        (&at_layer.moe_up, "ffn_up_exps.weight"),
                        (&at_layer.moe_down, "ffn_down_exps.weight"),
                    ] {
                        if let Some(e) = proj.to_overlay_entry(
                            format!("blk.{layer_idx}.{suffix}"),
                            &self.stream,
                        )? {
                            entries.push(e);
                        }
                    }
                } else {
                    for (proj, suffix) in [
                        (&at_layer.gate, "ffn_gate.weight"),
                        (&at_layer.up, "ffn_up.weight"),
                        (&at_layer.down, "ffn_down.weight"),
                    ] {
                        if let Some(e) = proj.to_overlay_entry(
                            format!("blk.{layer_idx}.{suffix}"),
                            &self.stream,
                        )? {
                            entries.push(e);
                        }
                    }
                }
            }
        }
        Ok(crate::autotune::overlay::OverlayFile {
            fingerprint,
            tuned_after_tokens,
            entries,
        })
    }

    pub fn autotune_stats(&self) -> Option<crate::autotune::AutoTuneLiveStats> {
        use crate::autotune::{AutoTuneLiveStats, BIT1_BLOCK_COLS};

        let at = self.autotune.as_ref()?;
        let mut total_dense_blocks = 0usize;
        let mut cold_dense_blocks = 0usize;
        let mut total_moe_experts = 0usize;
        let mut cold_moe_experts = 0usize;
        let n_experts = self.weights.spec.experts;

        let mut count_dense = |proj: &autotune::CudaAdaptiveDense, base: &DeviceTensor| {
            let (width, rows) = proj.dims(base);
            if width >= 512 && width.is_multiple_of(BIT1_BLOCK_COLS) && rows > 0 {
                total_dense_blocks += width / BIT1_BLOCK_COLS;
                cold_dense_blocks += proj.cold_blocks().len();
            }
        };

        for (layer_idx, (layer, at_layer)) in
            self.weights.layers.iter().zip(at.layers.iter()).enumerate()
        {
            count_dense(&at_layer.q, &layer.q);
            count_dense(&at_layer.k, &layer.k);
            count_dense(&at_layer.v, &layer.v);
            count_dense(&at_layer.output, &layer.output);
            if layer.router.is_some() {
                let expected = at.telemetry.expert_hits(layer_idx).len();
                let eligible = [
                    layer
                        .gate
                        .as_ref()
                        .map(|g| (&at_layer.moe_gate, g)),
                    Some((&at_layer.moe_up, &layer.up)),
                    Some((&at_layer.moe_down, &layer.down)),
                ]
                .into_iter()
                .flatten()
                .filter(|(proj, base)| {
                    let (w, rows, exps) = proj.dims(base, n_experts);
                    w > 0
                        && w.is_multiple_of(BIT1_BLOCK_COLS)
                        && rows > 0
                        && exps >= 2
                        && exps == expected
                })
                .collect::<Vec<_>>();
                if !eligible.is_empty() {
                    total_moe_experts += expected;
                    for e in 0..expected {
                        if eligible.iter().any(|(proj, _)| proj.is_expert_cold(e)) {
                            cold_moe_experts += 1;
                        }
                    }
                }
            } else {
                if let Some(g) = layer.gate.as_ref() {
                    count_dense(&at_layer.gate, g);
                }
                count_dense(&at_layer.up, &layer.up);
                count_dense(&at_layer.down, &layer.down);
            }
        }

        Some(AutoTuneLiveStats {
            total_tokens: at.telemetry.total_tokens() + at.pending_tokens as u64,
            cold_dense_blocks,
            total_dense_blocks,
            cold_moe_experts,
            total_moe_experts,
        })
    }

    pub fn tune_now(&mut self, bottom_percentile: u8) -> Result<usize> {
        if !(1..=90).contains(&bottom_percentile) {
            return Err(invalid(format!(
                "bottom_percentile must be in 1..=90, got {bottom_percentile}"
            )));
        }
        self.tune_now_split(bottom_percentile, bottom_percentile)
    }

    pub fn tune_now_split(&mut self, dense_percentile: u8, moe_percentile: u8) -> Result<usize> {
        if dense_percentile > 90
            || moe_percentile > 90
            || (dense_percentile == 0 && moe_percentile == 0)
        {
            return Err(invalid(format!(
                "dense_percentile ({dense_percentile}) and moe_percentile ({moe_percentile}) must be in 0..=90 with at least one >= 1"
            )));
        }
        self.flush_pending_autotune_telemetry()?;
        self.tune_now_split_inner(dense_percentile, moe_percentile, true)
    }

    fn tune_now_split_inner(
        &mut self,
        dense_percentile: u8,
        moe_percentile: u8,
        save_now: bool,
    ) -> Result<usize> {
        use crate::autotune::{BIT1_BLOCK_COLS, select_cold_indices};
        use crate::autotune::telemetry::InputDomain;

        let Some(at) = self.autotune.as_mut() else {
            return Err(invalid("auto-tune is not enabled on this CudaBackend"));
        };
        let n_experts = self.weights.spec.experts;
        let mut newly_demoted = 0usize;

        let demote_dense = |proj: &mut autotune::CudaAdaptiveDense,
                            base_slot: &mut DeviceTensor,
                            layer_idx: usize,
                            suffix: &str,
                            domain: InputDomain,
                            pct: u8,
                            telemetry: &crate::autotune::telemetry::TelemetryStore,
                            vault: &crate::autotune::overlay::VaultReader,
                            stream: &Arc<CudaStream>|
         -> Result<usize> {
            let (width, rows) = proj.dims(base_slot);
            if width < 512 || !width.is_multiple_of(BIT1_BLOCK_COLS) || rows == 0 {
                return Ok(0);
            }
            let energy = telemetry.domain_energy(layer_idx, domain);
            if energy.len() != width {
                return Ok(0);
            }
            let n_blocks = width / BIT1_BLOCK_COLS;
            let mut block_scores = Vec::with_capacity(n_blocks);
            for b in 0..n_blocks {
                let start = b * BIT1_BLOCK_COLS;
                block_scores.push(energy[start..start + BIT1_BLOCK_COLS].iter().sum());
            }
            let target_indices = select_cold_indices(&block_scores, pct);
            if target_indices.is_empty() {
                return Ok(0);
            }
            let target_u16: Vec<u16> = target_indices.into_iter().map(|b| b as u16).collect();
            let tensor_name = format!("blk.{layer_idx}.{suffix}");
            proj.demote_blocks(base_slot, &target_u16, energy, vault, &tensor_name, stream)
        };

        for (layer_idx, (layer, at_layer)) in self
            .weights
            .layers
            .iter_mut()
            .zip(at.layers.iter_mut())
            .enumerate()
        {
            if dense_percentile > 0 {
                for (proj, base_slot, suffix, domain) in [
                    (&mut at_layer.q, &mut layer.q, "attn_q.weight", InputDomain::AttnNorm),
                    (&mut at_layer.k, &mut layer.k, "attn_k.weight", InputDomain::AttnNorm),
                    (&mut at_layer.v, &mut layer.v, "attn_v.weight", InputDomain::AttnNorm),
                    (
                        &mut at_layer.output,
                        &mut layer.output,
                        "attn_output.weight",
                        InputDomain::AttnOut,
                    ),
                ] {
                    newly_demoted += demote_dense(
                        proj,
                        base_slot,
                        layer_idx,
                        suffix,
                        domain,
                        dense_percentile,
                        &at.telemetry,
                        &at.vault,
                        &self.stream,
                    )?;
                }
            }

            if layer.router.is_some() {
                if moe_percentile == 0 {
                    continue;
                }
                let hits = at.telemetry.expert_hits(layer_idx);
                if hits.len() >= 2 && hits.len() == n_experts {
                    let scores: Vec<f64> = hits.iter().map(|&h| h as f64).collect();
                    let target_cold = select_cold_indices(&scores, moe_percentile);
                    if !target_cold.is_empty() {
                        let ffn_norm_energy =
                            at.telemetry.domain_energy(layer_idx, InputDomain::FfnNorm);
                        let mut layer_newly = vec![false; n_experts];
                        if let Some(base_g) = layer.gate.as_mut() {
                            let (w, _, _) = at_layer.moe_gate.dims(base_g, n_experts);
                            let uniform;
                            let energy: &[f64] = if ffn_norm_energy.len() == w {
                                ffn_norm_energy
                            } else {
                                uniform = vec![1.0f64; w];
                                &uniform
                            };
                            for e in at_layer.moe_gate.demote_experts(
                                base_g,
                                n_experts,
                                &target_cold,
                                energy,
                                &at.vault,
                                &format!("blk.{layer_idx}.ffn_gate_exps.weight"),
                                &self.stream,
                            )? {
                                layer_newly[e] = true;
                            }
                        }
                        {
                            let (w, _, _) = at_layer.moe_up.dims(&layer.up, n_experts);
                            let uniform;
                            let energy: &[f64] = if ffn_norm_energy.len() == w {
                                ffn_norm_energy
                            } else {
                                uniform = vec![1.0f64; w];
                                &uniform
                            };
                            for e in at_layer.moe_up.demote_experts(
                                &mut layer.up,
                                n_experts,
                                &target_cold,
                                energy,
                                &at.vault,
                                &format!("blk.{layer_idx}.ffn_up_exps.weight"),
                                &self.stream,
                            )? {
                                layer_newly[e] = true;
                            }
                        }
                        {
                            let (w, _, _) = at_layer.moe_down.dims(&layer.down, n_experts);
                            let uniform = vec![1.0f64; w];
                            for e in at_layer.moe_down.demote_experts(
                                &mut layer.down,
                                n_experts,
                                &target_cold,
                                &uniform,
                                &at.vault,
                                &format!("blk.{layer_idx}.ffn_down_exps.weight"),
                                &self.stream,
                            )? {
                                layer_newly[e] = true;
                            }
                        }
                        newly_demoted += layer_newly.into_iter().filter(|&v| v).count();
                    }
                }
            } else if dense_percentile > 0 {
                if let Some(base_g) = layer.gate.as_mut() {
                    newly_demoted += demote_dense(
                        &mut at_layer.gate,
                        base_g,
                        layer_idx,
                        "ffn_gate.weight",
                        InputDomain::FfnNorm,
                        dense_percentile,
                        &at.telemetry,
                        &at.vault,
                        &self.stream,
                    )?;
                }
                newly_demoted += demote_dense(
                    &mut at_layer.up,
                    &mut layer.up,
                    layer_idx,
                    "ffn_up.weight",
                    InputDomain::FfnNorm,
                    dense_percentile,
                    &at.telemetry,
                    &at.vault,
                    &self.stream,
                )?;
                newly_demoted += demote_dense(
                    &mut at_layer.down,
                    &mut layer.down,
                    layer_idx,
                    "ffn_down.weight",
                    InputDomain::FfnDown,
                    dense_percentile,
                    &at.telemetry,
                    &at.vault,
                    &self.stream,
                )?;
            }
        }

        at.overlay_applied = true;
        let save_info = if newly_demoted > 0 {
            at.overlay_dirty = true;
            save_now.then(|| {
                (
                    at.fingerprint,
                    at.telemetry.total_tokens(),
                    at.sidecars.overlay.clone(),
                )
            })
        } else {
            None
        };

        if newly_demoted > 0 {
            self.recompute_weight_memory();
        }
        if let Some((fingerprint, tuned_after_tokens, overlay_path)) = save_info
            && let Ok(overlay) = self.build_overlay_file(fingerprint, tuned_after_tokens)
        {
            let saved = overlay.save_atomic(&overlay_path).is_ok();
            drop(overlay);
            if saved && let Some(at) = self.autotune.as_mut() {
                at.overlay_dirty = false;
            }
        }
        Ok(newly_demoted)
    }

    pub fn reset_to_vault_in_place(&mut self) -> Result<usize> {
        self.flush_pending_autotune_telemetry()?;
        let Some(at) = self.autotune.as_mut() else {
            return Err(invalid("auto-tune is not enabled on this CudaBackend"));
        };
        let mut healed = 0usize;
        for (layer_idx, (layer, at_layer)) in self
            .weights
            .layers
            .iter_mut()
            .zip(at.layers.iter_mut())
            .enumerate()
        {
            for (proj, base_slot, suffix) in [
                (&mut at_layer.q, &mut layer.q, "attn_q.weight"),
                (&mut at_layer.k, &mut layer.k, "attn_k.weight"),
                (&mut at_layer.v, &mut layer.v, "attn_v.weight"),
                (&mut at_layer.output, &mut layer.output, "attn_output.weight"),
            ] {
                healed += proj.heal_all(
                    base_slot,
                    &at.vault,
                    &format!("blk.{layer_idx}.{suffix}"),
                    &self.stream,
                )?;
            }
            if layer.router.is_some() {
                let mut layer_healed = std::collections::BTreeSet::new();
                if let Some(base_g) = layer.gate.as_mut() {
                    for e in at_layer.moe_gate.heal_all(
                        base_g,
                        &at.vault,
                        &format!("blk.{layer_idx}.ffn_gate_exps.weight"),
                        &self.stream,
                    )? {
                        layer_healed.insert(e);
                    }
                }
                for e in at_layer.moe_up.heal_all(
                    &mut layer.up,
                    &at.vault,
                    &format!("blk.{layer_idx}.ffn_up_exps.weight"),
                    &self.stream,
                )? {
                    layer_healed.insert(e);
                }
                for e in at_layer.moe_down.heal_all(
                    &mut layer.down,
                    &at.vault,
                    &format!("blk.{layer_idx}.ffn_down_exps.weight"),
                    &self.stream,
                )? {
                    layer_healed.insert(e);
                }
                healed += layer_healed.len();
            } else {
                if let Some(base_g) = layer.gate.as_mut() {
                    healed += at_layer.gate.heal_all(
                        base_g,
                        &at.vault,
                        &format!("blk.{layer_idx}.ffn_gate.weight"),
                        &self.stream,
                    )?;
                }
                healed += at_layer.up.heal_all(
                    &mut layer.up,
                    &at.vault,
                    &format!("blk.{layer_idx}.ffn_up.weight"),
                    &self.stream,
                )?;
                healed += at_layer.down.heal_all(
                    &mut layer.down,
                    &at.vault,
                    &format!("blk.{layer_idx}.ffn_down.weight"),
                    &self.stream,
                )?;
            }
        }
        let _ = std::fs::remove_file(&at.sidecars.overlay);
        at.overlay_applied = false;
        at.overlay_dirty = false;
        self.recompute_weight_memory();
        Ok(healed)
    }
}

impl CudaBackend {
    /// Whether prompt evaluation gives every row the same bytes whatever chunk it is
    /// evaluated in, once every prompt chunk takes the large-batch path: PLT1 dense
    /// projections with int8 tensor-core prefill (integer accumulation, per-row
    /// activation scales; only chunks of up to 16 tokens took another path). Then the
    /// prefix cache resumes at the exact divergence token. `PALITO_NO_EXACT_PREFIX=1`
    /// restores chunk-start resumption.
    pub(crate) fn prompt_chunk_invariant(&self) -> bool {
        self.prompt_prefill_forced() && self.eagle3.is_none()
    }

    /// Whether every prompt chunk takes the large-batch (int8 tensor-core) prefill
    /// path, including chunks of up to 16 tokens. This decides the prompt's bytes, so
    /// it must not depend on whether an EAGLE-3 head is loaded: greedy output with
    /// the head has to equal greedy output without it. Only the exact prefix-cache
    /// resumption in `prompt_chunk_invariant` stays off with EAGLE-3.
    pub(crate) fn prompt_prefill_forced(&self) -> bool {
        #[cfg(feature = "qtip-research")]
        {
            self.plt1_hyb.is_some()
                && self.weights.spec.experts == 0
                && self.matmul.tensor_prefill()
                && self.diagnostic.is_none()
                && std::env::var_os("PALITO_NO_EXACT_PREFIX").is_none()
        }
        #[cfg(not(feature = "qtip-research"))]
        false
    }

    /// Returns the resolved on-device KV cache precision (`"f32"`, `"f16"`, `"q8_0"`, or `"q4_0"`).
    pub fn kv_cache_format(&self) -> &'static str {
        self.kv_format.name()
    }

    /// Evaluates a speculative chain `[root, draft_0, ..., draft_{k-1}]` (`1 <= k <= 16`)
    /// at `position` in a single batched forward pass and returns the greedy argmax
    /// next-token prediction for every position `0..k`.
    ///
    /// Leaves the KV cache populated at `position..position + k`; call
    /// Runs output norm + batched LM head + batched greedy argmax for `n` tokens
    /// into `self.work.batch_tokens[0..n]`. All output buffers must already be allocated.
    fn verify_chain_tail(&mut self, n: usize) -> Result<()> {
        let n_i32 = n as i32;
        let width_i32 = self.weights.spec.width as i32;
        let vocab_i32 = self.weights.spec.info.vocab_tokens as i32;

        transformer_norm!(
            self,
            &self.work.x,
            self.weights.output_norm.as_ref(),
            self.weights.output_norm_bias.as_ref(),
            n_i32,
            width_i32,
            self.weights.spec.epsilon
        );

        let t = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.embedding);
        let batch_logits = self.work.batch_logits.as_mut().unwrap();
        let q6k_mma = n > 8
            && self.functions.contains_key("matvec_q6k_mma16")
            && std::env::var_os("PALITO_NO_Q6K_MMA").is_none();
        if t.kind == 30
            && t.width % 64 == 0
            && let Some(fp8) = &self.fp8
        {
            fp8.launch_bf16_slot_lmhead(
                &self.stream,
                &t.bytes,
                &self.work.normalized,
                batch_logits,
                t.rows,
                t.width,
                n_i32,
                &mut self.work.status,
            )?;
        } else if t.kind == crate::gguf::FP8_BLOCK128_KIND as i32
            && let Some(fp8) = &self.fp8
        {
            if n == 1 {
                fp8.launch_matvec(
                    &self.stream,
                    &t.bytes,
                    &self.work.normalized,
                    batch_logits,
                    t.rows,
                    t.width,
                    &mut self.work.status,
                )?;
            } else {
                let fp8_q = self
                    .work
                    .fp8_q
                    .as_mut()
                    .ok_or_else(|| failure("FP8 activation workspace missing"))?;
                let fp8_scales = self
                    .work
                    .fp8_scales
                    .as_mut()
                    .ok_or_else(|| failure("FP8 scale workspace missing"))?;
                fp8.launch_quantize_128(
                    &self.stream,
                    &self.work.normalized,
                    fp8_q,
                    fp8_scales,
                    n_i32 * t.width,
                    &mut self.work.status,
                )?;
                let w_ptr = cudarc::driver::DevicePtr::device_ptr(&t.bytes, &self.stream).0;
                let y_ptr =
                    cudarc::driver::DevicePtrMut::device_ptr_mut(batch_logits, &self.stream).0;
                fp8.launch_prompt_multi(
                    &self.stream,
                    &[(w_ptr, y_ptr, t.rows)],
                    fp8_q,
                    fp8_scales,
                    t.width,
                    n_i32,
                    None,
                    &mut self.work.status,
                )?;
            }
        } else if t.kind == crate::gguf::NVFP4_KIND as i32 {
            let (kname, grid, threads) =
                nvfp4::nvfp4_matmul_launch(t.rows as u32, n as u32);
            launch!(
                self,
                kname,
                grid; threads,
                &t.bytes,
                &t.kind,
                &self.work.normalized,
                batch_logits,
                &t.width,
                &t.rows,
                &n_i32
            );
        } else if t.kind == 140 && t.width % 256 == 0 {
            let total_in = (n * t.width as usize) as i32;
            let work = self
                .work
                .residual_mma3
                .as_mut()
                .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
            let cfg_q = LaunchConfig {
                grid_dim: ((total_in as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut qargs = self.stream.launch_builder(&self.functions["quantize32_q8"]);
            qargs.arg(&self.work.normalized);
            qargs.arg(&mut work.values);
            qargs.arg(&mut work.scales);
            qargs.arg(&mut work.sums);
            qargs.arg(&total_in);
            qargs.arg(&mut self.work.status);
            unsafe { qargs.launch(cfg_q) }.map_err(failure)?;
            let work = self.work.residual_mma3.as_ref().unwrap();
            let used = 1i32;
            let zero = 0i32;
            launch!(
                self,
                "mmq_q6k_soa_32",
                ((t.rows as u32).div_ceil(64), (n as u32).div_ceil(32), 1); 256,
                &t.bytes,
                &t.kind,
                &work.values,
                &work.scales,
                &work.sums,
                batch_logits,
                &t.width,
                &t.rows,
                &n_i32,
                &self.work.ids,
                &used,
                &zero,
                &zero,
                &mut self.work.status
            );
        } else if t.kind == 14 && t.width % 256 == 0 && q6k_mma {
            // Tensor cores: 32 output rows x up to 16 tokens per warp.
            launch!(
                self,
                "matvec_q6k_mma16",
                ((t.rows as u32).div_ceil(256), 1, 1); 256,
                &t.bytes,
                &self.work.normalized,
                batch_logits,
                &t.width,
                &t.rows,
                &n_i32
            );
        } else if t.kind == 14 && t.width % 256 == 0 {
            let kernel = if n <= 8 {
                "matvec_q6k_multi8"
            } else {
                "matvec_q6k_multi16"
            };
            launch!(
                self,
                kernel,
                ((t.rows as u32).div_ceil(8), 1, 1),
                &t.bytes,
                &self.work.normalized,
                batch_logits,
                &t.width,
                &t.rows,
                &n_i32
            );
        } else if t.kind == 12 && t.width % 256 == 0 && n <= 8 {
            launch!(
                self,
                "matvec_q4k_multi8",
                ((t.rows as u32).div_ceil(2), 1, 1),
                &t.bytes,
                &self.work.normalized,
                batch_logits,
                &t.width,
                &t.rows,
                &n_i32
            );
        } else {
            launch!(
                self,
                "prefill_matmul_8",
                (t.rows as u32, (n as u32).div_ceil(8), 1),
                &t.bytes,
                &t.kind,
                &self.work.normalized,
                batch_logits,
                &t.width,
                &t.rows,
                &n_i32
            );
        }

        let batch_logits_ref = self.work.batch_logits.as_ref().unwrap();
        let batch_tokens = self.work.batch_tokens.as_mut().unwrap();
        launch!(
            self,
            "greedy_batch_argmax",
            (n as u32, 1, 1),
            batch_logits_ref,
            &vocab_i32,
            batch_tokens,
            &mut self.work.status
        );
        Ok(())
    }

    fn capture_verify_graph(&mut self, n: usize) -> Result<()> {
        self.stream.synchronize().map_err(failure)?;
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(failure)?;
        let submitted = self
            .batched_prefill_graph(n)
            .and_then(|()| self.verify_chain_tail(n));
        let captured = self.stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        submitted?;
        let graph = captured
            .map_err(failure)?
            .ok_or_else(|| failure("verify graph capture was empty"))?;
        self.verify_graphs.insert(n, graph);
        Ok(())
    }

    pub(super) fn ensure_tree_attention_partials(&mut self) -> Result<()> {
        let s = &self.weights.spec;
        let mut grew = false;
        if let Some(partials) = &mut self.work.attention_partials {
            let need = 16 * s.heads * (ATTENTION_ROW_CHUNKS as usize) * (s.dim + 2);
            if partials.len() < need {
                self.stream.synchronize().map_err(failure)?;
                *partials = self.stream.alloc_zeros(need).map_err(failure)?;
                self.verify_graphs.clear();
                grew = true;
            }
        }
        if grew && self.decode.as_ref().is_some_and(|d| d.has_graph()) {
            self.capture_decode_graph()?;
        }
        Ok(())
    }

    /// Ensures Quest 64-token page `[k_min, k_max]` bounds are built up to
    /// `completed_tokens / 64` across all layers.
    pub(super) fn ensure_quest_bounds(&mut self, completed_tokens: usize) -> Result<()> {
        if self.k_bounds.is_empty() {
            return Ok(());
        }
        let target_pages = completed_tokens / 64;
        if target_pages <= self.quest_built_pages {
            return Ok(());
        }
        let start_page = self.quest_built_pages as i32;
        let num_pages = (target_pages - self.quest_built_pages) as i32;
        let dim = self.weights.spec.dim as i32;
        let kv_heads = self.weights.spec.kv_heads as i32;
        for layer in 0..self.keys.len() {
            launch!(
                self,
                "quest_build_page_bounds",
                (kv_heads as u32, num_pages as u32, 1); 128,
                &self.keys[layer],
                &mut self.k_bounds[layer],
                &dim,
                &kv_heads,
                &start_page,
                &num_pages
            );
        }
        self.quest_built_pages = target_pages;
        Ok(())
    }

    /// `rewind_to(position + accepted)` so the next step starts cleanly right
    /// after the accepted prefix.
    pub fn verify_chain_greedy(&mut self, tokens: &[i32], position: u32) -> Result<Vec<i32>> {
        if tokens.is_empty() || tokens.len() > 16 {
            return Err(invalid(
                "verify_chain_greedy requires between 1 and 16 tokens",
            ));
        }
        if tokens.len() == 1 {
            self.evaluate_for_sampling(tokens, position)?;
            return Ok(vec![self.sample_greedy()?]);
        }
        self.quest_built_pages = self.quest_built_pages.min((position as usize) / 64);
        self.ensure_quest_bounds(position as usize)?;
        self.state
            .begin(tokens, position, &self.weights.spec.info)?;
        if let Some(prefix) = &mut self.prefix {
            prefix.overwrite(position as usize);
        }
        if let Some(decode) = &mut self.decode {
            decode.sampled = None;
        }
        self.ensure_tree_attention_partials()?;
        let n = tokens.len();
        let vocab = self.weights.spec.info.vocab_tokens as usize;
        if self
            .work
            .batch_logits
            .as_ref()
            .is_none_or(|b| b.len() < 16 * vocab)
        {
            self.work.batch_logits = Some(self.stream.alloc_zeros(16 * vocab).map_err(failure)?);
        }
        if self.work.batch_tokens.is_none() {
            self.work.batch_tokens = Some(self.stream.alloc_zeros(16).map_err(failure)?);
        }

        #[cfg(feature = "qtip-research")]
        let can_graph = self.plt1_hyb.is_some()
            && self.matmul.f32_tiled()
            && self.diagnostic.is_none()
            && self.deferred_embedding.is_none()
            && self.weights.gemma.is_none()
            && self.weights.embedding_norm.is_none()
            && self.weights.position_embedding.is_none()
            && self.weights.spec.rotary_dim == self.weights.spec.dim
            && self.work.tokens.is_some();
        #[cfg(not(feature = "qtip-research"))]
        let can_graph = false;

        if can_graph && self.verify_graphs.contains_key(&n) {
            let ids = self.work.tokens.as_mut().unwrap();
            self.stream
                .memcpy_htod(tokens, &mut ids.slice_mut(0..n))
                .map_err(failure)?;
            self.stream
                .memcpy_htod(
                    &[0i32, position as i32, 0, self.state.rope_delta],
                    &mut self.verify_control,
                )
                .map_err(failure)?;
            self.verify_graphs[&n].launch().map_err(failure)?;
        } else {
            self.batched_prefill(tokens, position as usize, false)?;
            self.verify_chain_tail(n)?;
            if can_graph {
                let mut out = vec![0i32; n];
                self.stream
                    .memcpy_dtoh(
                        &self.work.batch_tokens.as_ref().unwrap().slice(0..n),
                        &mut out,
                    )
                    .map_err(failure)?;
                self.stream.synchronize().map_err(failure)?;
                if let Err(e) = self.capture_verify_graph(n) {
                    eprintln!("verify_graph({n}) capture skipped: {e}");
                }
                self.state.finish(tokens.len());
                return Ok(out);
            }
        }

        let mut out = vec![0i32; n];
        self.stream
            .memcpy_dtoh(
                &self.work.batch_tokens.as_ref().unwrap().slice(0..n),
                &mut out,
            )
            .map_err(failure)?;
        self.stream.synchronize().map_err(failure)?;
        self.state.finish(tokens.len());
        Ok(out)
    }

    /// Evaluates a speculative tree (`1 <= tree.len() <= 16`) rooted at
    /// `position` using depth-indexed RoPE and `[u64; 64]` bitmask causal
    /// attention, returning the greedy argmax next-token prediction for every
    /// tree node `0..tree.len()`.
    ///
    /// After calling `tree.verify_greedy(&target_argmax)` to get `(accepted, path_nodes)`,
    /// call `compact_tree_kv(position, &path_nodes)` to compact accepted KV rows
    /// and EAGLE-3 tapped features into contiguous positions `position..position+accepted.len()`.
    pub fn verify_tree_greedy(
        &mut self,
        tree: &crate::speculative::SpecTree,
        position: u32,
    ) -> Result<Vec<i32>> {
        let n = tree.len();
        if n == 0 || n > 16 {
            return Err(invalid(
                "verify_tree_greedy requires between 1 and 16 nodes",
            ));
        }
        let tokens_i32: Vec<i32> = tree.tokens.iter().map(|&t| t as i32).collect();
        if n == 1 {
            self.evaluate_for_sampling(&tokens_i32, position)?;
            return Ok(vec![self.sample_greedy()?]);
        }
        self.quest_built_pages = self.quest_built_pages.min((position as usize) / 64);
        self.ensure_quest_bounds(position as usize)?;
        self.state
            .begin(&tokens_i32, position, &self.weights.spec.info)?;
        if let Some(prefix) = &mut self.prefix {
            prefix.overwrite(position as usize);
        }
        if let Some(decode) = &mut self.decode {
            decode.sampled = None;
        }
        self.ensure_tree_attention_partials()?;
        let vocab = self.weights.spec.info.vocab_tokens as usize;
        if self
            .work
            .batch_logits
            .as_ref()
            .is_none_or(|b| b.len() < 16 * vocab)
        {
            self.work.batch_logits = Some(self.stream.alloc_zeros(16 * vocab).map_err(failure)?);
        }
        if self.work.batch_tokens.is_none() {
            self.work.batch_tokens = Some(self.stream.alloc_zeros(16).map_err(failure)?);
        }
        let tree_pos_host: Vec<i32> = tree
            .depths
            .iter()
            .map(|&d| position as i32 + i32::from(d))
            .collect();
        let tree_mask_host: Vec<u64> = tree.attn_mask[..n].to_vec();
        if self.work.tree_pos.is_none() {
            self.work.tree_pos = Some(self.stream.alloc_zeros(16).map_err(failure)?);
            self.work.tree_mask = Some(self.stream.alloc_zeros(16).map_err(failure)?);
        }
        let mut d_tree_pos = self.work.tree_pos.take().unwrap();
        let mut d_tree_mask = self.work.tree_mask.take().unwrap();
        self.stream
            .memcpy_htod(&tree_pos_host, &mut d_tree_pos.slice_mut(0..n))
            .map_err(failure)?;
        self.stream
            .memcpy_htod(&tree_mask_host, &mut d_tree_mask.slice_mut(0..n))
            .map_err(failure)?;

        let res =
            self.batched_prefill_tree(&tokens_i32, position as usize, &d_tree_pos, &d_tree_mask);
        self.work.tree_pos = Some(d_tree_pos);
        self.work.tree_mask = Some(d_tree_mask);
        res?;

        if self.decode.is_some() && self.functions.contains_key("greedy_batch_argmax") {
            self.verify_chain_tail(n)?;
            let mut out = vec![0i32; n];
            self.stream
                .memcpy_dtoh(
                    &self.work.batch_tokens.as_ref().unwrap().slice(0..n),
                    &mut out,
                )
                .map_err(failure)?;
            self.stream.synchronize().map_err(failure)?;
            self.state.finish(n);
            return Ok(out);
        }

        let n_i32 = n as i32;
        let width_i32 = self.weights.spec.width as i32;

        transformer_norm!(
            self,
            &self.work.x,
            self.weights.output_norm.as_ref(),
            self.weights.output_norm_bias.as_ref(),
            n_i32,
            width_i32,
            self.weights.spec.epsilon
        );

        let t = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.embedding);
        let batch_logits = self.work.batch_logits.as_mut().unwrap();
        if t.kind == 140 && t.width % 256 == 0 {
            let total_in = (n * t.width as usize) as i32;
            let work = self
                .work
                .residual_mma3
                .as_mut()
                .ok_or_else(|| failure("residual MMA3 workspace missing"))?;
            let cfg_q = LaunchConfig {
                grid_dim: ((total_in as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut qargs = self.stream.launch_builder(&self.functions["quantize32_q8"]);
            qargs.arg(&self.work.normalized);
            qargs.arg(&mut work.values);
            qargs.arg(&mut work.scales);
            qargs.arg(&mut work.sums);
            qargs.arg(&total_in);
            qargs.arg(&mut self.work.status);
            unsafe { qargs.launch(cfg_q) }.map_err(failure)?;
            let work = self.work.residual_mma3.as_ref().unwrap();
            let used = 1i32;
            let zero = 0i32;
            launch!(
                self,
                "mmq_q6k_soa_32",
                ((t.rows as u32).div_ceil(64), (n as u32).div_ceil(32), 1); 256,
                &t.bytes,
                &t.kind,
                &work.values,
                &work.scales,
                &work.sums,
                batch_logits,
                &t.width,
                &t.rows,
                &n_i32,
                &self.work.ids,
                &used,
                &zero,
                &zero,
                &mut self.work.status
            );
        } else if t.kind == 14 && t.width % 256 == 0 {
            let kernel = if n <= 8 {
                "matvec_q6k_multi8"
            } else {
                "matvec_q6k_multi16"
            };
            launch!(
                self,
                kernel,
                ((t.rows as u32).div_ceil(8), 1, 1),
                &t.bytes,
                &self.work.normalized,
                batch_logits,
                &t.width,
                &t.rows,
                &n_i32
            );
        } else {
            launch!(
                self,
                "prefill_matmul_8",
                (t.rows as u32, (n as u32).div_ceil(8), 1),
                &t.bytes,
                &t.kind,
                &self.work.normalized,
                batch_logits,
                &t.width,
                &t.rows,
                &n_i32
            );
        }

        let mut out = Vec::with_capacity(n);
        for tok_idx in 0..n {
            let logits_slice = self
                .work
                .batch_logits
                .as_ref()
                .unwrap()
                .slice(tok_idx * vocab..(tok_idx + 1) * vocab);
            self.stream
                .memcpy_dtoh(&logits_slice, &mut self.logits)
                .map_err(failure)?;
            self.stream.synchronize().map_err(failure)?;
            out.push(greedy(&self.logits)?);
        }
        self.state.finish(n);
        Ok(out)
    }

    /// Compacts accepted tree nodes `path_nodes` (where `path_nodes[0] == 0`)
    /// from `position + path_nodes[i]` into contiguous KV rows `position + i`
    /// across all layers (and EAGLE-3 tapped hidden states), then rewinds
    /// `self.state.position` to `position + path_nodes.len()`.
    pub fn compact_tree_kv(&mut self, position: u32, path_nodes: &[usize]) -> Result<()> {
        let base = position as usize;
        let kv_width = self.weights.spec.kv_heads * self.weights.spec.dim;
        let width = self.weights.spec.width;
        // path_nodes is strictly increasing (parent < child), so in-place copy
        // from src = base + node_idx to dst = base + i (dst <= src) never clobbers.
        for (i, &node_idx) in path_nodes.iter().enumerate() {
            if node_idx == i {
                continue;
            }
            for layer in 0..self.keys.len() {
                self.keys[layer].copy_row(&self.stream, base + node_idx, base + i, kv_width)?;
                self.values[layer].copy_row(&self.stream, base + node_idx, base + i, kv_width)?;
            }
            if let Some(eagle) = &mut self.eagle3 {
                for slot in 0..3 {
                    let src_start = node_idx * width;
                    let dst_start = i * width;
                    // Disjoint ranges since dst_start < src_start.
                    let (mut left, right) = eagle.tap_hidden[slot].split_at_mut(src_start);
                    let src = right.slice(0..width);
                    let mut dst = left.slice_mut(dst_start..dst_start + width);
                    self.stream.memcpy_dtod(&src, &mut dst).map_err(failure)?;
                }
            }
        }
        self.state.position = base + path_nodes.len();
        self.quest_built_pages = self.quest_built_pages.min(base / 64);
        self.ensure_quest_bounds(self.state.position)?;
        Ok(())
    }

    /// Returns `true` if a PLT1 HYB Q=5 projection overlay is loaded.
    #[cfg(feature = "qtip-research")]
    pub fn has_plt1(&self) -> bool {
        self.plt1_hyb.is_some()
    }

    /// Loads all attention & MLP projections from a `.palito` (`PLT1 HYB Q=5`)
    /// file onto the GPU, replacing the GGUF projections at runtime. When
    /// `FOLDED_RMSNORM` is set in the PLT1 header, layer RMSNorm weights are set
    /// to 1.0 (unit-variance RMSNorm) since gamma was folded offline.
    ///
    /// Idempotent when called again with the same PLT1 file (e.g. a caller passing
    /// `--plt1 $B` after `CudaBackend::open($B)` already auto-loaded it). Rejects
    /// loading a different PLT1 file because folded norms and MoE routers are
    /// mutated in-place on first load.
    #[cfg(feature = "qtip-research")]
    pub fn load_plt1_projections(&mut self, path: &Path) -> Result<()> {
        let mut uploader = DoublePinnedStaging::new(&self.stream);
        self.load_plt1_projections_with_uploader(path, &mut uploader)
    }

    #[cfg(feature = "qtip-research")]
    fn load_plt1_projections_with_uploader(
        &mut self,
        path: &Path,
        uploader: &mut DoublePinnedStaging,
    ) -> Result<()> {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if self.plt1_hyb.is_some() {
            if self.plt1_path.as_ref() == Some(&canonical) {
                return Ok(());
            }
            return Err(invalid(
                "PLT1 projections are already loaded; cannot load a different PLT1 file",
            ));
        }
        let rt = plt1::Plt1HybRuntime::open_with_uploader(
            path,
            self.stream.context(),
            self.stream.clone(),
            self.compute_cap,
            self.kernel_cache_dir.as_deref(),
            uploader,
        )?;
        if rt.layers.len() != self.weights.layers.len() {
            return Err(invalid(format!(
                "PLT1 has {} layers but target model has {}",
                rt.layers.len(),
                self.weights.layers.len()
            )));
        }
        if rt.folded_rmsnorm {
            let width = self.weights.spec.width;
            let r1_host: Option<Vec<f32>> = rt
                .r1_signs
                .as_ref()
                .map(|s| self.stream.clone_dtoh(s).map_err(failure))
                .transpose()?;
            let ones: Vec<u8> = vec![1.0f32; width]
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            for layer in &mut self.weights.layers {
                // For MoE routers (F32), fold ffn_norm * R_1 into W_router once at load time
                // so the router runs directly on R_1-rotated unit-norm activations with zero overhead.
                if let (Some(router), Some(ffn_norm), Some(r1)) =
                    (&mut layer.router, &layer.ffn_norm, &r1_host)
                    && router.kind == 0
                    && width % 256 == 0
                {
                    let gamma_bytes = self.stream.clone_dtoh(&ffn_norm.bytes).map_err(failure)?;
                    let gamma: Vec<f32> = gamma_bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    let w_bytes = self.stream.clone_dtoh(&router.bytes).map_err(failure)?;
                    let mut w_f32: Vec<f32> = w_bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    let scale = 1.0f32 / 16.0;
                    for row in w_f32.chunks_exact_mut(width) {
                        for ((v, &g), &s) in row.iter_mut().zip(&gamma).zip(r1) {
                            *v *= g * s;
                        }
                        for chunk in row.chunks_exact_mut(256) {
                            let mut h = 1usize;
                            while h < 256 {
                                for base in (0..256).step_by(h * 2) {
                                    for j in 0..h {
                                        let a = chunk[base + j];
                                        let b = chunk[base + j + h];
                                        chunk[base + j] = a + b;
                                        chunk[base + j + h] = a - b;
                                    }
                                }
                                h *= 2;
                            }
                            for v in chunk.iter_mut() {
                                *v *= scale;
                            }
                        }
                    }
                    let out_bytes: Vec<u8> =
                        w_f32.into_iter().flat_map(|v| v.to_le_bytes()).collect();
                    self.stream
                        .memcpy_htod(&out_bytes, &mut router.bytes)
                        .map_err(failure)?;
                }
                if let Some(n) = &mut layer.norm {
                    self.stream
                        .memcpy_htod(&ones, &mut n.bytes)
                        .map_err(failure)?;
                }
                if let Some(n) = &mut layer.ffn_norm {
                    self.stream
                        .memcpy_htod(&ones, &mut n.bytes)
                        .map_err(failure)?;
                }
            }
        }
        self.plt1_hyb = Some(rt);
        self.plt1_path = Some(canonical);
        self.verify_graphs.clear();
        if self.decode.as_ref().is_some_and(|d| d.has_graph()) {
            self.capture_decode_graph()?;
        }
        Ok(())
    }

    /// Rewinds the logical KV position after speculative verification rejects
    /// trailing draft tokens.
    pub fn rewind_to(&mut self, position: u32) -> Result<()> {
        let pos = position as usize;
        if pos > self.state.position {
            return Err(invalid("rewind_to cannot advance past current position"));
        }
        self.state.position = pos;
        self.quest_built_pages = self.quest_built_pages.min(pos / 64);
        self.ensure_quest_bounds(pos)?;
        Ok(())
    }

    fn evaluate_inner(&mut self, tokens: &[i32], position: u32, host_logits: bool) -> Result<()> {
        self.state
            .begin(tokens, position, &self.weights.spec.info)?;
        self.quest_built_pages = self.quest_built_pages.min((position as usize) / 64);
        self.ensure_quest_bounds(position as usize)?;
        if let Some(prefix) = &mut self.prefix {
            prefix.overwrite(position as usize);
        }
        if let Some(capture) = &self.diagnostic {
            capture.validate_batch(tokens.len(), prefill_capacity(&self.weights.spec))?;
        }
        if let Some(decode) = &mut self.decode {
            decode.sampled = None;
        }
        #[cfg_attr(not(feature = "qtip-research"), allow(unused_mut))]
        let mut capacity = prefill_capacity(&self.weights.spec);
        #[cfg(feature = "qtip-research")]
        if self.plt1_hyb.is_some() {
            let plt1_cap = if self.weights.spec.experts > 0 || self.matmul.tensor_prefill() {
                2048
            } else {
                1024
            };
            capacity = capacity.min(plt1_cap);
        }
        let use_decode_graph = self.decode.as_ref().is_some_and(|d| d.has_graph());
        let eagle3_active = self.auto_eagle3_active(position as usize + tokens.len());
        // Flush any pending tapped hidden states from the previous evaluation before
        // `step` / `replay_decode` / `batched_prefill` overwrites `eagle3.tap_hidden[0]`.
        if eagle3_active
            && !tokens.is_empty()
            && position as usize == self.prompt_history.len()
            && self.eagle3_pending_start < position as usize
        {
            let pending_start = self.eagle3_pending_start;
            let pending_len = position as usize - pending_start;
            let mut flush_toks = Vec::with_capacity(pending_len);
            if pending_len > 1 {
                flush_toks.extend_from_slice(&self.prompt_history[pending_start + 1..]);
            }
            flush_toks.push(tokens[0]);
            self.eagle3_ingest_tapped_opt(&flush_toks, pending_start, false)?;
            self.eagle3_pending_start = position as usize;
        }
        let width = self.weights.spec.width;
        let invariant = self.prompt_open && self.prompt_prefill_forced();
        for (index, chunk) in tokens.chunks(capacity).enumerate() {
            let offset = index * capacity;
            let output_logits = offset + chunk.len() == tokens.len();
            if self.autotune.is_some() && chunk.len() > 1 {
                for (j, &tok) in chunk.iter().enumerate() {
                    let is_last = output_logits && (j + 1 == chunk.len());
                    self.step(tok, position as usize + offset + j, is_last, false)?;
                }
            } else if self.paged_kv.is_some() {
                let chunk_pos = position as usize + offset;
                let register_radix = self.prompt_open && self.paged_prefix_cache;
                let batch_plan = {
                    let arena = self.paged_kv.as_mut().unwrap();
                    let seq = self
                        .paged_seq
                        .as_mut()
                        .ok_or_else(|| failure("active slot paged KV state missing"))?;
                    if chunk_pos < seq.seq_len {
                        arena.rewind_to(seq, chunk_pos)?;
                    }
                    arena.begin_append_with_radix(seq, chunk, register_radix)?
                };
                self.active_paged_append = Some(batch_plan);
                let result = self.batched_prefill(chunk, chunk_pos, output_logits);
                self.active_paged_append = None;
                result?;
            } else if invariant {
                self.force_prefill_path = true;
                let result = self.batched_prefill(chunk, position as usize + offset, output_logits);
                self.force_prefill_path = false;
                result?;
            } else if chunk.len() > 1 {
                self.batched_prefill(chunk, position as usize + offset, output_logits)?;
            } else if use_decode_graph && output_logits {
                self.replay_decode(chunk[0], position as usize + offset)?;
            } else {
                self.step(chunk[0], position as usize + offset, output_logits, false)?;
            }
            self.ensure_quest_bounds(position as usize + offset + chunk.len())?;
            if eagle3_active && !output_logits {
                let next_toks = &tokens[offset + 1..offset + 1 + chunk.len()];
                self.eagle3_ingest_tapped_opt(next_toks, position as usize + offset, false)?;
                self.eagle3_pending_start = position as usize + offset + chunk.len();
            } else if eagle3_active {
                if chunk.len() > 1 {
                    // Ingest all `chunk.len() - 1` prompt tokens whose next token is already
                    // known during prefill, leaving only the single final token pending.
                    self.eagle3_ingest_tapped_opt(&chunk[1..], position as usize + offset, false)?;
                    let last_idx = chunk.len() - 1;
                    if let Some(eagle) = &mut self.eagle3 {
                        for slot in 0..3 {
                            let (mut left, right) =
                                eagle.tap_hidden[slot].split_at_mut(last_idx * width);
                            let src = right.slice(0..width);
                            let mut dst = left.slice_mut(0..width);
                            self.stream.memcpy_dtod(&src, &mut dst).map_err(failure)?;
                        }
                    }
                    self.eagle3_pending_start = position as usize + offset + last_idx;
                } else {
                    self.eagle3_pending_start = position as usize + offset;
                }
            }
        }
        if host_logits {
            self.finish_evaluation()?;
        } else {
            // Batched prefill (including a 1-token invariant tail) or uncaptured PLT1 step
            // runs its final device reduction here.
            if invariant || tokens.len() != 1 || !use_decode_graph {
                self.prepare_decode(0, position as usize + tokens.len() - 1, 0)?;
                self.device_sample()?;
            }
            let sampled = self.read_decode_tokens(1)?[0];
            self.decode.as_mut().unwrap().sampled = Some(sampled);
        }
        self.state.finish(tokens.len());
        if self.eagle3.is_some() || self.token_recycling_enabled() {
            let pos = position as usize;
            if pos < self.prompt_history.len() {
                self.prompt_history.truncate(pos);
            }
            if pos == self.prompt_history.len() {
                self.prompt_history.extend_from_slice(tokens);
            }
        }
        if let Some(prefix) = &mut self.prefix {
            prefix.evaluated(tokens, position as usize);
        }
        if self.autotune.is_some() {
            self.finish_autotune_tokens(tokens.len())?;
        }
        Ok(())
    }

    fn evaluate_embeddings_inner(
        &mut self,
        embeddings: &[f32],
        position: u32,
        host_logits: bool,
    ) -> Result<()> {
        let width = self.weights.spec.width;
        if embeddings.is_empty() || !embeddings.len().is_multiple_of(width) {
            return Err(invalid(
                "embeddings length must be a positive multiple of hidden width",
            ));
        }
        let count = embeddings.len() / width;
        self.state
            .begin_embeddings(count, position, &self.weights.spec.info)?;
        self.quest_built_pages = self.quest_built_pages.min((position as usize) / 64);
        self.ensure_quest_bounds(position as usize)?;
        if let Some(prefix) = &mut self.prefix {
            prefix.overwrite(position as usize);
        }
        if let Some(decode) = &mut self.decode {
            decode.sampled = None;
        }
        for i in 0..count {
            let row = &embeddings[i * width..(i + 1) * width];
            let output_logits = i + 1 == count;
            self.step_embedding(row, position as usize + i, output_logits)?;
            self.ensure_quest_bounds(position as usize + i + 1)?;
        }
        if host_logits {
            self.finish_evaluation()?;
        } else {
            self.prepare_decode(0, position as usize + count - 1, 0)?;
            self.device_sample()?;
            let sampled = self.read_decode_tokens(1)?[0];
            self.decode.as_mut().unwrap().sampled = Some(sampled);
        }
        self.state.finish(count);
        if self.autotune.is_some() {
            self.finish_autotune_tokens(count)?;
        }
        Ok(())
    }

    fn evaluate_vision_embeddings_inner(
        &mut self,
        slice: crate::backend::VisionChunkSlice<'_>,
        position: u32,
        host_logits: bool,
    ) -> Result<()> {
        let width = self.weights.spec.width;
        if slice.embeddings.is_empty() || !slice.embeddings.len().is_multiple_of(width) {
            return Err(invalid(
                "embeddings length must be a positive multiple of hidden width",
            ));
        }
        let count = slice.embeddings.len() / width;
        let is_spatial = slice.grid_w > 0 || slice.grid_h > 0;
        if is_spatial && slice.grid_w.checked_mul(slice.grid_h) != Some(slice.total_tokens) {
            return Err(invalid("vision grid dimensions do not match total_tokens"));
        }
        if slice
            .token_offset
            .checked_add(count)
            .is_none_or(|end| end > slice.total_tokens)
            || (is_spatial && (position as usize) < slice.token_offset)
        {
            return Err(invalid("vision chunk token_offset out of range"));
        }
        let expected_ds = slice.total_tokens.checked_mul(width);
        if !slice
            .deepstack
            .iter()
            .all(|ds| expected_ds == Some(ds.len()))
        {
            return Err(invalid("vision deepstack tensor length mismatch"));
        }
        self.state
            .begin_embeddings(count, position, &self.weights.spec.info)?;
        self.quest_built_pages = self.quest_built_pages.min((position as usize) / 64);
        self.ensure_quest_bounds(position as usize)?;
        if let Some(prefix) = &mut self.prefix {
            prefix.overwrite(position as usize);
        }
        if let Some(decode) = &mut self.decode {
            decode.sampled = None;
        }
        let mrope_sections = self.weights.spec.mrope_sections;
        let mrope_interleaved = self.weights.spec.mrope_interleaved;
        let rope_delta = self.state.rope_delta;
        for i in 0..count {
            let row = &slice.embeddings[i * width..(i + 1) * width];
            let output_logits = i + 1 == count;
            let global_idx = slice.token_offset + i;
            let mrope_3d = if is_spatial {
                mrope_sections.map(|sections| {
                    let img_kv_start = (position as usize) - slice.token_offset;
                    let p_0 = img_kv_start as i32 + rope_delta;
                    let r = (global_idx / slice.grid_w) as i32;
                    let c = (global_idx % slice.grid_w) as i32;
                    ([p_0, p_0 + r, p_0 + c], sections, mrope_interleaved)
                })
            } else {
                None
            };
            let deepstack_row = if slice.deepstack.is_empty() {
                None
            } else {
                Some((slice.deepstack, global_idx))
            };
            self.step_embedding_vision(
                row,
                position as usize + i,
                output_logits,
                mrope_3d,
                deepstack_row,
            )?;
            self.ensure_quest_bounds(position as usize + i + 1)?;
        }
        if mrope_sections.is_some()
            && slice.grid_w > 0
            && slice.grid_h > 0
            && slice.grid_w.checked_mul(slice.grid_h) == Some(slice.total_tokens)
            && slice.token_offset + count == slice.total_tokens
        {
            self.state.rope_delta +=
                (slice.grid_h.max(slice.grid_w) as i32) - (slice.total_tokens as i32);
        }
        if host_logits {
            self.finish_evaluation()?;
        } else {
            self.prepare_decode(0, position as usize + count - 1, 0)?;
            self.device_sample()?;
            let sampled = self.read_decode_tokens(1)?[0];
            self.decode.as_mut().unwrap().sampled = Some(sampled);
        }
        self.state.finish(count);
        if self.autotune.is_some() {
            self.finish_autotune_tokens(count)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn packed_fixture(kind: u32, width: usize, rows: usize, experts: usize) -> Tensor {
        use half::f16;
        let (block, size, _) = crate::gguf::layout(kind).unwrap();
        let mut bytes = vec![0u8; width * rows * experts / block * size];
        for (b, data) in bytes.chunks_exact_mut(size).enumerate() {
            for (i, byte) in data.iter_mut().enumerate() {
                *byte = ((b * 17 + i * 13) % 251) as u8;
            }
            if kind == 0 {
                data.copy_from_slice(&((b % 31) as f32 / 64.0).to_le_bytes());
            } else {
                let offset = if kind == 14 { 208 } else { 0 };
                data[offset..offset + 2]
                    .copy_from_slice(&f16::from_f32(0.015625).to_bits().to_le_bytes());
                if kind == 12 {
                    data[2..4].copy_from_slice(&f16::from_f32(0.0078125).to_bits().to_le_bytes());
                }
            }
        }
        let storage = if kind == 0 {
            Storage::F32(
                bytes
                    .chunks_exact(4)
                    .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
                    .collect(),
            )
        } else {
            Storage::Packed { kind, bytes }
        };
        Tensor {
            dims: vec![width, rows, experts],
            storage,
            accelerated: false,
            int8_kernels: false,
            block_elements: block,
        }
    }

    #[test]
    fn int8_fast_mixed_groups_fit_workspace_and_skip_dense() {
        let mut spec = Spec {
            info: ModelInfo {
                backend: "test".into(),
                revision: "test".into(),
                architecture: "qwen3moe".into(),
                tensor_types: vec![],
                weight_bytes: 0,
                parameters: 0,
                context_tokens: 1024,
                batch_tokens: 512,
                vocab_tokens: 3,
                capabilities: crate::backend::Capabilities {
                    token_step: true,
                    chunked_prefill: true,
                },
            },
            width: 2048,
            heads: 32,
            kv_heads: 4,
            dim: 128,
            rotary_dim: 128,
            parallel_residual: false,
            hidden: 768,
            experts: 128,
            used: 8,
            epsilon: 1e-6,
            rope_base: 1_000_000.0,
            rope_attn_factor: 1.0,
            attention_scale: None,
            embedding_scale: 1.0,
            residual_scale: 1.0,
            logit_scale: 1.0,
            neox: true,
            mrope_sections: None,
            mrope_interleaved: false,
            n_deepstack_layers: 0,
            multi_slot: false,
            eog: vec![],
            tokenizer: Err(invalid("tokenizer unused by workspace sizing")),
        };
        for capacity in [64u32, 600, 1433, 4096] {
            spec.info.batch_tokens = capacity;
            let reserved = group_workspace_elements(&spec, CudaMatmul::Int8Fast).unwrap();
            let assignments = routing_elements(&spec).unwrap();
            for chunk in [16usize, 64, 553, capacity as usize] {
                let used = chunk.min(capacity as usize) * spec.used;
                let (regions, elements) = mixed_group_regions(used, spec.experts, 32, 96);
                assert!(elements <= reserved, "capacity {capacity} chunk {chunk}");
                assert!(regions[1].1 == regions[0].0 as usize * 129);
                assert!(regions[2].1 == regions[1].1 + regions[1].0 as usize * 65);
            }
            assert!(mixed_group_regions(assignments, spec.experts, 0, 64).1 <= reserved);
        }
        spec.experts = 0;
        spec.used = 0;
        assert_eq!(
            group_workspace_elements(&spec, CudaMatmul::Int8Fast).unwrap(),
            0
        );
    }

    #[test]
    fn register_group_workspace_covers_large_and_fallback_chunks() {
        let mut spec = Spec {
            info: ModelInfo {
                backend: "test".into(),
                revision: "test".into(),
                architecture: "qwen3moe".into(),
                tensor_types: vec![],
                weight_bytes: 0,
                parameters: 0,
                context_tokens: 1024,
                batch_tokens: 512,
                vocab_tokens: 3,
                capabilities: crate::backend::Capabilities {
                    token_step: true,
                    chunked_prefill: true,
                },
            },
            width: 2048,
            heads: 32,
            kv_heads: 4,
            dim: 128,
            rotary_dim: 128,
            parallel_residual: false,
            hidden: 768,
            experts: 128,
            used: 8,
            epsilon: 1e-6,
            rope_base: 1_000_000.0,
            rope_attn_factor: 1.0,
            attention_scale: None,
            embedding_scale: 1.0,
            residual_scale: 1.0,
            logit_scale: 1.0,
            neox: true,
            mrope_sections: None,
            mrope_interleaved: false,
            n_deepstack_layers: 0,
            multi_slot: false,
            eog: vec![],
            tokenizer: Err(invalid("tokenizer unused by workspace sizing")),
        };
        for capacity in [1, 2, 31, 32, 33, 46, 127, 128, 255, 256, 257, 511, 512] {
            spec.info.batch_tokens = capacity;
            let count =
                residual_workspace_elements(&spec, CudaMatmul::ResidualInt8Research).unwrap();
            assert_eq!(
                count,
                if capacity < 256 {
                    0
                } else {
                    capacity as usize * 768 * 8
                }
            );
            assert_eq!(
                residual_workspace_bytes(&spec, CudaMatmul::ResidualInt8Research).unwrap(),
                count as u64 * 2 + count as u64 / 32 * 16
            );
            let precise_count = if capacity < 32 {
                0
            } else {
                capacity as usize * 768 * 8
            };
            assert_eq!(
                residual_workspace_elements(&spec, CudaMatmul::ResidualMma3Research).unwrap(),
                precise_count
            );
            assert_eq!(
                residual_workspace_bytes(&spec, CudaMatmul::ResidualMma3Research).unwrap(),
                precise_count as u64 * 3 + precise_count as u64 / 32 * 24
            );
            assert_eq!(
                residual_workspace_elements(&spec, CudaMatmul::F32Tiled).unwrap(),
                0
            );
            assert_eq!(
                group_workspace_elements(&spec, CudaMatmul::ResidualInt8Research).unwrap(),
                group_workspace_elements(&spec, CudaMatmul::F32Tiled).unwrap()
            );
            let reserved = group_workspace_elements(&spec, CudaMatmul::F32Tiled).unwrap();
            let precise_reserved =
                group_workspace_elements(&spec, CudaMatmul::ResidualMma3Research).unwrap();
            assert_eq!(
                precise_reserved,
                if capacity >= 32 {
                    reserved.max(group_elements_with(&spec, 32).unwrap())
                } else {
                    reserved
                }
            );
            let legacy = group_elements_with(&spec, 8).unwrap();
            if capacity < 256 {
                assert_eq!(reserved, legacy);
            }
            if capacity == 512 {
                assert_eq!((reserved - legacy) * size_of::<i32>(), 10_656);
            }
            for chunk in 1..=capacity {
                spec.info.batch_tokens = chunk;
                let tile = if register_group_shape(&spec, CudaMatmul::F32Tiled, chunk as usize) {
                    32
                } else {
                    8
                };
                assert!(group_elements_with(&spec, tile).unwrap() <= reserved);
                assert!(group_elements_with(&spec, 8).unwrap() <= reserved);
                assert!(group_elements_with(&spec, 8).unwrap() <= precise_reserved);
                if chunk >= 32 {
                    assert!(group_elements_with(&spec, 32).unwrap() <= precise_reserved);
                }
            }
        }
        spec.experts = 64;
        assert_eq!(
            group_workspace_elements(&spec, CudaMatmul::F32Tiled).unwrap(),
            group_elements_with(&spec, 8).unwrap()
        );
        assert_eq!(
            group_workspace_elements(&spec, CudaMatmul::F32).unwrap(),
            group_elements(&spec).unwrap()
        );
        assert!(
            group_workspace_elements(&spec, CudaMatmul::ResidualInt8Research).unwrap()
                >= group_elements_with(&spec, 32).unwrap()
        );
        assert!(
            group_workspace_elements(&spec, CudaMatmul::ResidualMma3Research).unwrap()
                >= group_elements_with(&spec, 32).unwrap()
        );
        spec.used = 1;
        assert_eq!(
            residual_workspace_elements(&spec, CudaMatmul::ResidualInt8Research).unwrap(),
            4096 * 512
        );
        spec.hidden = 8192;
        assert_eq!(
            residual_workspace_elements(&spec, CudaMatmul::ResidualInt8Research).unwrap(),
            8192 * 512
        );
        assert_eq!(
            residual_workspace_elements(&spec, CudaMatmul::ResidualMma3Research).unwrap(),
            8192 * 512
        );
        spec.hidden = 1_400_000;
        assert!(residual_workspace_elements(&spec, CudaMatmul::ResidualInt8Research).is_ok());
        assert!(residual_workspace_elements(&spec, CudaMatmul::ResidualMma3Research).is_err());
        spec.hidden = usize::MAX;
        assert!(residual_workspace_elements(&spec, CudaMatmul::ResidualInt8Research).is_err());
        assert!(residual_workspace_elements(&spec, CudaMatmul::ResidualMma3Research).is_err());
    }

    #[test]
    fn admission_errors_preserve_logits_and_failed_execution_requires_reset() {
        let info = ModelInfo {
            backend: "test".into(),
            revision: "test".into(),
            architecture: "test".into(),
            tensor_types: vec![],
            weight_bytes: 0,
            parameters: 0,
            context_tokens: 4,
            batch_tokens: 2,
            vocab_tokens: 3,
            capabilities: crate::backend::Capabilities {
                token_step: true,
                chunked_prefill: true,
            },
        };
        let mut state = State::default();
        assert!(state.logits(&[0.0]).is_err());
        state.begin(&[0, 1], 0, &info).unwrap();
        state.finish(2);
        for (tokens, position) in [(vec![3], 2), (vec![0], 1), (vec![0, 1, 2], 2)] {
            assert!(state.begin(&tokens, position, &info).is_err());
            assert!(state.logits(&[0.0]).is_ok());
        }
        state.begin(&[0, 2], 2, &info).unwrap();
        assert!(state.logits(&[0.0]).is_err());
        assert!(state.begin(&[0], 2, &info).is_err());
        state.finish(2);
        assert!(state.begin(&[0], 4, &info).is_err());
    }

    #[test]
    #[ignore = "requires a CUDA 13 NVRTC/driver and a free GPU; run serially in release mode"]
    fn qwen35_cuda_delta_tracks_decayed_state_across_tokens() {
        const DIM: usize = 128;
        const HEADS: usize = 16;
        const INNER: usize = HEADS * DIM;
        let context = CudaContext::new(0).unwrap();
        let module = context
            .load_module(
                compile_ptx_with_opts(
                    include_str!("cuda/qwen35_delta.cu"),
                    CompileOptions {
                        fmad: Some(false),
                        arch: Some("compute_75"),
                        ..Default::default()
                    },
                )
                .unwrap(),
            )
            .unwrap();
        let stream = context.default_stream();
        let kernel = module.load_function("qwen35_delta_step").unwrap();
        let mut state = stream.alloc_zeros::<f32>(INNER * DIM).unwrap();
        let mut output = stream.alloc_zeros::<f32>(INNER).unwrap();
        let initial_value: Vec<_> = (0..INNER).map(|i| (i % 31) as f32 * 0.125).collect();
        let mut projection = vec![0.0; 3 * INNER];
        projection[2 * INNER..].copy_from_slice(&initial_value);
        for head in 0..HEADS {
            projection[head * DIM + head] = 1.0;
            projection[INNER + head * DIM + head] = 1.0;
        }
        let projection = stream.clone_htod(&projection).unwrap();
        let decay = stream.clone_htod(&[0.5f32; HEADS]).unwrap();
        let beta = stream.clone_htod(&[0.25f32; HEADS]).unwrap();
        for factor in [0.25, 0.34375, 0.37890625] {
            let mut args = stream.launch_builder(&kernel);
            args.arg(&projection)
                .arg(&decay)
                .arg(&beta)
                .arg(&mut state)
                .arg(&mut output);
            // A block handles one head; each of its 128 threads owns one state row.
            unsafe {
                args.launch(LaunchConfig {
                    grid_dim: (HEADS as u32, 1, 1),
                    block_dim: (DIM as u32, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .unwrap();
            let values = stream.clone_dtoh(&output).unwrap();
            for (actual, input) in values.iter().zip(&initial_value) {
                assert!((actual - input * factor / (DIM as f32).sqrt()).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn qwen35_cuda_wy_chunkwise_matches_sequential_panel_and_decode() {
        const DIM: usize = 128;
        const HEADS: usize = 16;
        const INNER: usize = HEADS * DIM;
        const CHANNELS: usize = 3 * INNER;

        let Ok(context) = CudaContext::new(0) else {
            return;
        };
        let major = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap_or(7);
        let minor = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .unwrap_or(5);
        let source = concat!(
            "#define CUDA_PACKED_DECODE 1\n#define CUDA_NATIVE_HALF 1\n",
            include_str!("cuda/kernels.cu"),
            "\n#define QWEN35_HYBRID 1\n",
            include_str!("cuda/decode.cu"),
            "\n",
            include_str!("cuda/qwen35_delta.cu")
        );
        let ptx = compile_ptx_with_opts(
            source,
            CompileOptions {
                fmad: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )
        .unwrap();
        let module = context.load_module(ptx).unwrap();
        let stream = context.default_stream();

        let fn_panel = module.load_function("qwen35_delta_panel").unwrap();
        let fn_batch = module.load_function("qwen35_delta_batch").unwrap();
        let fn_wy_prep = module.load_function("qwen35_delta_wy_prep").unwrap();
        let fn_wy_sweep = module.load_function("qwen35_delta_wy_sweep").unwrap();

        let max_toks = 513usize;
        let mut qkv_host = vec![0.0f32; max_toks * CHANNELS];
        let mut log_alpha_host = vec![0.0f32; max_toks * HEADS];
        let mut alpha_host = vec![0.0f32; max_toks * HEADS];
        let mut beta_host = vec![0.0f32; max_toks * HEADS];

        for t in 0..max_toks {
            for h in 0..HEADS {
                let q_off = t * CHANNELS + h * DIM;
                let k_off = q_off + INNER;
                let v_off = k_off + INNER;
                let mut q_sq = 0.0f32;
                let mut k_sq = 0.0f32;
                for i in 0..DIM {
                    let s1 = (((t * 131 + h * 17 + i * 7) % 97) as f32 - 48.0) / 48.0;
                    let s2 = (((t * 73 + h * 29 + i * 11) % 89) as f32 - 44.0) / 44.0;
                    let s3 = (((t * 53 + h * 41 + i * 13) % 83) as f32 - 41.0) / 82.0;
                    qkv_host[q_off + i] = s1;
                    qkv_host[k_off + i] = s2;
                    qkv_host[v_off + i] = s3;
                    q_sq += s1 * s1;
                    k_sq += s2 * s2;
                }
                let q_inv = 1.0 / (q_sq + 1e-6).sqrt();
                let k_inv = 1.0 / (k_sq + 1e-6).sqrt();
                for i in 0..DIM {
                    qkv_host[q_off + i] *= q_inv;
                    qkv_host[k_off + i] *= k_inv;
                }
                // Include sharp log_alpha = -95.0 resets to test underflow immunity!
                let la = if (t == 19 || t == 131 || t == 333) && h % 2 == 0 {
                    -95.0f32
                } else {
                    -0.02f32 * (((t * 19 + h * 7) % 23 + 1) as f32)
                };
                log_alpha_host[t * HEADS + h] = la;
                alpha_host[t * HEADS + h] = la.exp();
                beta_host[t * HEADS + h] =
                    0.15f32 + 0.75f32 * (((t * 31 + h * 11) % 19) as f32 / 19.0);
            }
        }

        let d_qkv = stream.clone_htod(&qkv_host).unwrap();
        let d_log_alpha = stream.clone_htod(&log_alpha_host).unwrap();
        let d_alpha = stream.clone_htod(&alpha_host).unwrap();
        let d_beta = stream.clone_htod(&beta_host).unwrap();

        let max_chunks = 9usize;
        let mut d_wy_u = stream
            .alloc_zeros::<f32>(HEADS * max_chunks * 64 * DIM)
            .unwrap();
        let mut d_wy_w = stream
            .alloc_zeros::<f32>(HEADS * max_chunks * 64 * DIM)
            .unwrap();
        let mut d_wy_a = stream
            .alloc_zeros::<f32>(HEADS * max_chunks * 64 * 64)
            .unwrap();
        let mut d_wy_g = stream.alloc_zeros::<f32>(HEADS * max_chunks * 64).unwrap();

        for &prefill_n in &[1usize, 17, 64, 192, 512] {
            let total_n = prefill_n + 1;
            let mut state_seq = stream.alloc_zeros::<f32>(HEADS * DIM * DIM).unwrap();
            let mut out_seq = stream.alloc_zeros::<f32>(total_n * INNER).unwrap();

            // 1. Sequential reference: panel/batch on prefill_n, then 1-token decode step
            let n_i32 = prefill_n as i32;
            let one_i32 = 1i32;
            {
                let seq_fn = if prefill_n >= 16 {
                    &fn_panel
                } else {
                    &fn_batch
                };
                let mut b = stream.launch_builder(seq_fn);
                b.arg(&d_qkv)
                    .arg(&d_alpha)
                    .arg(&d_beta)
                    .arg(&mut state_seq)
                    .arg(&mut out_seq)
                    .arg(&n_i32);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (HEADS as u32, (DIM / 32) as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();

                let qkv_step = d_qkv.slice(prefill_n * CHANNELS..);
                let alpha_step = d_alpha.slice(prefill_n * HEADS..);
                let beta_step = d_beta.slice(prefill_n * HEADS..);
                let mut out_step = out_seq.slice_mut(prefill_n * INNER..);
                let mut b2 = stream.launch_builder(&fn_batch);
                b2.arg(&qkv_step)
                    .arg(&alpha_step)
                    .arg(&beta_step)
                    .arg(&mut state_seq)
                    .arg(&mut out_step)
                    .arg(&one_i32);
                unsafe {
                    b2.launch(LaunchConfig {
                        grid_dim: (HEADS as u32, (DIM / 32) as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();
            }

            // 2. Candidate: WY chunkwise prefill (for all prefill_n including 1, 17, 64, 192, 512!)
            //    followed by 1-token decode step via qwen35_delta_batch
            let mut state_wy = stream.alloc_zeros::<f32>(HEADS * DIM * DIM).unwrap();
            let mut out_wy = stream.alloc_zeros::<f32>(total_n * INNER).unwrap();
            let num_chunks = prefill_n.div_ceil(64) as i32;
            {
                let mut bp = stream.launch_builder(&fn_wy_prep);
                bp.arg(&d_qkv)
                    .arg(&d_log_alpha)
                    .arg(&d_beta)
                    .arg(&mut d_wy_u)
                    .arg(&mut d_wy_w)
                    .arg(&mut d_wy_a)
                    .arg(&mut d_wy_g)
                    .arg(&n_i32)
                    .arg(&num_chunks);
                unsafe {
                    bp.launch(LaunchConfig {
                        grid_dim: (HEADS as u32, num_chunks as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();

                let mut bs = stream.launch_builder(&fn_wy_sweep);
                bs.arg(&d_qkv)
                    .arg(&d_wy_u)
                    .arg(&d_wy_w)
                    .arg(&d_wy_a)
                    .arg(&d_wy_g)
                    .arg(&mut state_wy)
                    .arg(&mut out_wy)
                    .arg(&n_i32)
                    .arg(&num_chunks);
                unsafe {
                    bs.launch(LaunchConfig {
                        grid_dim: (HEADS as u32, (DIM / 16) as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();

                let qkv_step = d_qkv.slice(prefill_n * CHANNELS..);
                let alpha_step = d_alpha.slice(prefill_n * HEADS..);
                let beta_step = d_beta.slice(prefill_n * HEADS..);
                let mut out_step = out_wy.slice_mut(prefill_n * INNER..);
                let mut b2 = stream.launch_builder(&fn_batch);
                b2.arg(&qkv_step)
                    .arg(&alpha_step)
                    .arg(&beta_step)
                    .arg(&mut state_wy)
                    .arg(&mut out_step)
                    .arg(&one_i32);
                unsafe {
                    b2.launch(LaunchConfig {
                        grid_dim: (HEADS as u32, (DIM / 32) as u32, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();
            }

            let h_out_seq = stream.clone_dtoh(&out_seq).unwrap();
            let h_out_wy = stream.clone_dtoh(&out_wy).unwrap();
            let h_state_seq = stream.clone_dtoh(&state_seq).unwrap();
            let h_state_wy = stream.clone_dtoh(&state_wy).unwrap();

            let check = |a: &[f32], b: &[f32], label: &str| {
                let mut max_abs = 0.0f32;
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for (&x, &y) in a.iter().zip(b) {
                    assert!(x.is_finite() && y.is_finite(), "non-finite in {label}");
                    max_abs = max_abs.max((x - y).abs());
                    dot += (x as f64) * (y as f64);
                    na += (x as f64) * (x as f64);
                    nb += (y as f64) * (y as f64);
                }
                let cos = dot / (na.sqrt() * nb.sqrt());
                assert!(
                    max_abs < 1e-5 && cos >= 0.999999,
                    "{label} (prefill_n={prefill_n}): max_abs={max_abs:e}, cos={cos:.9}"
                );
            };
            check(&h_out_seq, &h_out_wy, "WY output+decode");
            check(&h_state_seq, &h_state_wy, "WY state+decode");
        }
    }

    #[test]
    #[ignore = "microbenchmark for isolated Gated-DeltaNet panel vs WY chunkwise latency"]
    fn bench_qwen35_delta_panel_vs_wy_chunkwise() {
        const DIM: usize = 128;
        const HEADS: usize = 16;
        const INNER: usize = HEADS * DIM;
        const CHANNELS: usize = 3 * INNER;

        let context = CudaContext::new(0).unwrap();
        let major = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap();
        let minor = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .unwrap();
        let source = concat!(
            "#define CUDA_PACKED_DECODE 1\n#define CUDA_NATIVE_HALF 1\n",
            include_str!("cuda/kernels.cu"),
            "\n#define QWEN35_HYBRID 1\n",
            include_str!("cuda/decode.cu"),
            "\n",
            include_str!("cuda/qwen35_delta.cu")
        );
        let ptx = compile_ptx_with_opts(
            source,
            CompileOptions {
                fmad: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )
        .unwrap();
        let module = context.load_module(ptx).unwrap();
        let stream = context.default_stream();

        let fn_panel = module.load_function("qwen35_delta_panel").unwrap();
        let fn_wy_prep = module.load_function("qwen35_delta_wy_prep").unwrap();
        let fn_wy_sweep = module.load_function("qwen35_delta_wy_sweep").unwrap();

        let max_t = 4096usize;
        let d_qkv = stream.alloc_zeros::<f32>(max_t * CHANNELS).unwrap();
        let d_alpha = stream.clone_htod(&vec![0.95f32; max_t * HEADS]).unwrap();
        let d_log_alpha = stream.clone_htod(&vec![-0.05f32; max_t * HEADS]).unwrap();
        let d_beta = stream.clone_htod(&vec![0.5f32; max_t * HEADS]).unwrap();
        let mut d_state = stream.alloc_zeros::<f32>(HEADS * DIM * DIM).unwrap();
        let mut d_out = stream.alloc_zeros::<f32>(max_t * INNER).unwrap();

        let max_chunks = max_t / 64;
        let mut d_wy_u = stream
            .alloc_zeros::<f32>(HEADS * max_chunks * 64 * DIM)
            .unwrap();
        let mut d_wy_w = stream
            .alloc_zeros::<f32>(HEADS * max_chunks * 64 * DIM)
            .unwrap();
        let mut d_wy_a = stream
            .alloc_zeros::<f32>(HEADS * max_chunks * 64 * 64)
            .unwrap();
        let mut d_wy_g = stream.alloc_zeros::<f32>(HEADS * max_chunks * 64).unwrap();

        for &toks in &[512usize, 2048, 4096] {
            let n_i32 = toks as i32;
            let num_chunks = (toks / 64) as i32;
            let iters = 20;

            for _ in 0..3 {
                let mut b = stream.launch_builder(&fn_panel);
                b.arg(&d_qkv)
                    .arg(&d_alpha)
                    .arg(&d_beta)
                    .arg(&mut d_state)
                    .arg(&mut d_out)
                    .arg(&n_i32);
                unsafe {
                    b.launch(LaunchConfig {
                        grid_dim: (16, 4, 1),
                        block_dim: (32, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();
            }
            stream.synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                for _layer in 0..18 {
                    let mut b = stream.launch_builder(&fn_panel);
                    b.arg(&d_qkv)
                        .arg(&d_alpha)
                        .arg(&d_beta)
                        .arg(&mut d_state)
                        .arg(&mut d_out)
                        .arg(&n_i32);
                    unsafe {
                        b.launch(LaunchConfig {
                            grid_dim: (16, 4, 1),
                            block_dim: (32, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .unwrap();
                }
            }
            stream.synchronize().unwrap();
            let panel_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

            for _ in 0..3 {
                let mut bp = stream.launch_builder(&fn_wy_prep);
                bp.arg(&d_qkv)
                    .arg(&d_log_alpha)
                    .arg(&d_beta)
                    .arg(&mut d_wy_u)
                    .arg(&mut d_wy_w)
                    .arg(&mut d_wy_a)
                    .arg(&mut d_wy_g)
                    .arg(&n_i32)
                    .arg(&num_chunks);
                unsafe {
                    bp.launch(LaunchConfig {
                        grid_dim: (16, num_chunks as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();
                let mut bs = stream.launch_builder(&fn_wy_sweep);
                bs.arg(&d_qkv)
                    .arg(&d_wy_u)
                    .arg(&d_wy_w)
                    .arg(&d_wy_a)
                    .arg(&d_wy_g)
                    .arg(&mut d_state)
                    .arg(&mut d_out)
                    .arg(&n_i32)
                    .arg(&num_chunks);
                unsafe {
                    bs.launch(LaunchConfig {
                        grid_dim: (16, 8, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .unwrap();
            }
            stream.synchronize().unwrap();
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                for _layer in 0..18 {
                    let mut bp = stream.launch_builder(&fn_wy_prep);
                    bp.arg(&d_qkv)
                        .arg(&d_log_alpha)
                        .arg(&d_beta)
                        .arg(&mut d_wy_u)
                        .arg(&mut d_wy_w)
                        .arg(&mut d_wy_a)
                        .arg(&mut d_wy_g)
                        .arg(&n_i32)
                        .arg(&num_chunks);
                    unsafe {
                        bp.launch(LaunchConfig {
                            grid_dim: (16, num_chunks as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .unwrap();
                    let mut bs = stream.launch_builder(&fn_wy_sweep);
                    bs.arg(&d_qkv)
                        .arg(&d_wy_u)
                        .arg(&d_wy_w)
                        .arg(&d_wy_a)
                        .arg(&d_wy_g)
                        .arg(&mut d_state)
                        .arg(&mut d_out)
                        .arg(&n_i32)
                        .arg(&num_chunks);
                    unsafe {
                        bs.launch(LaunchConfig {
                            grid_dim: (16, 8, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .unwrap();
                }
            }
            stream.synchronize().unwrap();
            let wy_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            println!(
                "ISOLATED_18L_DELTANET T={toks:4}: panel={panel_ms:.3} ms (1L={:.4} ms) vs WY_C64={wy_ms:.3} ms (1L={:.4} ms) -> {:.2}x speedup",
                panel_ms / 18.0,
                wy_ms / 18.0,
                panel_ms / wy_ms
            );
        }
    }

    #[test]
    fn matvec_warps_per_row_fills_the_gpu_without_exceeding_row_blocks() {
        // Q6_K and other kinds: one 256-value block per warp step.
        assert_eq!(matvec_warps_per_row(14, 151_936, 1, 2048), 1);
        assert_eq!(matvec_warps_per_row(14, 2048, 8, 768), 1);
        assert_eq!(matvec_warps_per_row(14, 768, 8, 2048), 4);
        assert_eq!(matvec_warps_per_row(14, 512, 1, 2048), 8);
        assert_eq!(matvec_warps_per_row(0, 3, 1, 512), 2);
        assert_eq!(matvec_warps_per_row(14, 3, 1, 256), 1);
        // Q4_K wide layout: one warp step covers four blocks.
        assert_eq!(matvec_warps_per_row(12, 768, 8, 2048), 1);
        assert_eq!(matvec_warps_per_row(12, 2048, 8, 768), 1);
        assert_eq!(matvec_warps_per_row(12, 2048, 1, 4096), 2);
        assert_eq!(matvec_warps_per_row(12, 512, 1, 2048), 2);
        assert_eq!(matvec_warps_per_row(12, 3, 1, 8192), 8);
        assert_eq!(matvec_warps_per_row(12, 3, 1, 256), 1);
        assert_eq!(matvec_grid(CudaMatmul::F32, 12, 512, 1, 2048), (512, 1, 1));
        assert_eq!(
            matvec_grid(CudaMatmul::F32Tiled, 14, 512, 1, 2048),
            (512, 1, 1)
        );
        assert_eq!(
            matvec_grid(CudaMatmul::F32Tiled, 12, 512, 1, 2048),
            (128, 1, 1)
        );
        assert_eq!(
            matvec_grid(CudaMatmul::F32Tiled, 14, 2048, 8, 768),
            (256, 8, 1)
        );
        assert_eq!(matvec_grid(CudaMatmul::F32Tiled, 14, 3, 1, 256), (1, 1, 1));
    }

    #[test]
    #[ignore = "requires a CUDA 13 NVRTC/driver and a free GPU; run serially in release mode"]
    fn packed_row_matvec_matches_cpu_for_every_warp_split() -> Result<()> {
        use crate::gguf::layout;
        let context = CudaContext::new(0).unwrap();
        let source = format!(
            "#define CUDA_PACKED_DECODE 1\n#define CUDA_NATIVE_HALF 1\n{}",
            include_str!("cuda/kernels.cu")
        );
        let ptx = compile_ptx_with_opts(
            source,
            CompileOptions {
                fmad: Some(false),
                arch: Some("compute_75"),
                ..Default::default()
            },
        )
        .unwrap();
        let module = context.load_module(ptx).unwrap();
        struct Harness {
            stream: Arc<CudaStream>,
            functions: HashMap<&'static str, CudaFunction>,
        }
        let harness = Harness {
            stream: context.default_stream(),
            functions: HashMap::from([(
                "matvec",
                module.load_function("matvec_packed_rows").unwrap(),
            )]),
        };
        let small = [0u32, 1, 6, 8, 12, 14].into_iter().flat_map(|kind| {
            let block = layout(kind).unwrap().0;
            [(block, 3), (768, 3), (2048, 3), (4096, 5)].map(|(w, r)| (kind, w, r))
        });
        // Large row counts reach the 1-, 2- and 4-warp splits for packed K-quants.
        let large = [12u32, 14]
            .into_iter()
            .flat_map(|kind| [(2048, 1500), (2048, 5000), (768, 9000)].map(|(w, r)| (kind, w, r)));
        for (kind, width, rows) in small.chain(large) {
            let tensor = packed_fixture(kind, width, rows, 3);
            let input: Vec<f32> = (0..width * 2)
                .map(|i| (i % 23) as f32 / 23.0 - 0.5)
                .collect();
            // Sum of |w * x| per output: the scale of F32 reordering error.
            let magnitude = |expert: usize, row: usize, x: &[f32]| -> f32 {
                let mut w = vec![0.0f32; width];
                let first = (expert * rows + row) * width;
                match &tensor.storage {
                    Storage::F32(values) => w.copy_from_slice(&values[first..first + width]),
                    Storage::Packed { kind, bytes } => {
                        let (block, size, _) = layout(*kind).unwrap();
                        let start = first / block * size;
                        for (b, chunk) in bytes[start..start + width / block * size]
                            .chunks_exact(size)
                            .enumerate()
                        {
                            crate::gguf::decode(*kind, chunk, &mut w[b * block..(b + 1) * block]);
                        }
                    }
                    Storage::DeferredPacked { .. } => unreachable!(),
                }
                w.iter().zip(x).map(|(a, b)| (a * b).abs()).sum()
            };
            let expected: Vec<Vec<(f32, f32)>> = (0..=1)
                .map(|batched| {
                    let mut out = vec![0.0; rows * 2];
                    let mut scale = vec![0.0; rows * 2];
                    for (slot, expert) in [2, 0].into_iter().enumerate() {
                        let start = if batched == 1 { slot * width } else { 0 };
                        let x = &input[start..start + width];
                        tensor.multiply_expert(expert, x, &mut out[slot * rows..(slot + 1) * rows]);
                        for row in 0..rows {
                            scale[slot * rows + row] = magnitude(expert, row, x);
                        }
                    }
                    out.into_iter().zip(scale).collect()
                })
                .collect();
            let t = DeviceTensor::upload(tensor, &harness.stream).unwrap();
            let x = harness.stream.clone_htod(&input).unwrap();
            let ids = harness.stream.clone_htod(&[2i32, 0]).unwrap();
            for (batched, expected) in expected.iter().enumerate() {
                let batched = batched as i32;
                let mut out = harness
                    .stream
                    .clone_htod(&vec![12345.0f32; rows * 2])
                    .unwrap();
                launch!(
                    harness,
                    "matvec",
                    matvec_grid(CudaMatmul::F32Tiled, t.kind, t.rows, 2, t.width),
                    &t.bytes,
                    &t.kind,
                    &x,
                    &mut out,
                    &t.width,
                    &t.rows,
                    &ids,
                    &1i32,
                    &batched
                );
                let actual = harness.stream.clone_dtoh(&out).unwrap();
                for (a, (e, scale)) in actual.iter().zip(expected) {
                    // A lost or duplicated 256-value block would err by ~scale / blocks.
                    assert!(
                        (a - e).abs() < 0.0001 + scale * 1e-6,
                        "kind={kind}, width={width}, rows={rows}, batched={batched}: {a} != {e}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA 13 NVRTC/driver and a free GPU; run serially in release mode"]
    fn cuda_quantizers_expert_offsets_and_router_match_independent_cpu_kernels() -> Result<()> {
        use crate::gguf::layout;
        let context = CudaContext::new(0).unwrap();
        let module = context
            .load_module(
                compile_ptx_with_opts(
                    include_str!("cuda/kernels.cu"),
                    CompileOptions {
                        fmad: Some(false),
                        arch: Some("compute_75"),
                        ..Default::default()
                    },
                )
                .unwrap(),
            )
            .unwrap();
        struct Harness {
            stream: Arc<CudaStream>,
            functions: HashMap<&'static str, CudaFunction>,
        }
        let harness = Harness {
            stream: context.default_stream(),
            functions: ["matvec", "router", "check_finite"]
                .into_iter()
                .map(|name| (name, module.load_function(name).unwrap()))
                .collect(),
        };
        for (kind, width) in [0, 1, 6, 8, 12, 14].into_iter().flat_map(|kind| {
            let block = layout(kind).unwrap().0;
            [block, 512, 768, 2048]
                .into_iter()
                .map(move |width| (kind, width))
        }) {
            let rows = 3;
            let tensor = packed_fixture(kind, width, rows, 3);
            let input: Vec<f32> = (0..width * 2)
                .map(|i| (i % 23) as f32 / 23.0 - 0.5)
                .collect();
            let expected: Vec<_> = (0..=1)
                .map(|batched| {
                    let mut out = vec![0.0; rows * 2];
                    for (slot, expert) in [2, 0].into_iter().enumerate() {
                        let start = if batched == 1 { slot * width } else { 0 };
                        tensor.multiply_expert(
                            expert,
                            &input[start..start + width],
                            &mut out[slot * rows..(slot + 1) * rows],
                        );
                    }
                    out
                })
                .collect();
            let t = DeviceTensor::upload(tensor, &harness.stream).unwrap();
            let x = harness.stream.clone_htod(&input).unwrap();
            let ids = harness.stream.clone_htod(&[2i32, 0]).unwrap();
            let mut out = harness.stream.alloc_zeros::<f32>(rows * 2).unwrap();
            for (batched, expected) in expected.iter().enumerate() {
                let batched = batched as i32;
                launch!(
                    harness,
                    "matvec",
                    (rows as u32, 2, 1),
                    &t.bytes,
                    &t.kind,
                    &x,
                    &mut out,
                    &t.width,
                    &t.rows,
                    &ids,
                    &1i32,
                    &batched
                );
                let actual = harness.stream.clone_dtoh(&out).unwrap();
                for (a, e) in actual.iter().zip(expected) {
                    assert!(
                        (a - e).abs() < 0.0001 + e.abs() * 1e-5,
                        "kind={kind}, width={width}, batched={batched}: {a} != {e}"
                    );
                }
            }
        }
        for (scores, used) in [
            (vec![1000.0, 1000.0, 999.0, -1000.0], 3),
            (vec![-0.0, 0.0, 0.0, -1.0], 3),
            (vec![f32::NAN, 1.0, 0.0, -1.0], 3),
            (vec![0.0; 128], 8),
            (
                (0..128)
                    .map(|i| ((i * 13 + 7) % 31) as f32 * 0.125)
                    .collect(),
                8,
            ),
            (
                (0..513)
                    .map(|i| ((i * 17 + 3) % 47) as f32 * 0.25)
                    .collect(),
                17,
            ),
            (
                {
                    let mut scores = vec![1.0; 513];
                    scores[330] = f32::INFINITY;
                    scores
                },
                8,
            ),
        ] {
            let count = scores.len() as i32;
            let selected = used as i32;
            let x = harness.stream.clone_htod(&scores).unwrap();
            let mut ids = harness.stream.alloc_zeros::<i32>(used).unwrap();
            let mut probabilities = harness.stream.alloc_zeros::<f32>(used).unwrap();
            let mut status = harness.stream.alloc_zeros::<i32>(1).unwrap();
            launch!(
                harness,
                "router",
                (1, 1, 1),
                &x,
                &count,
                &selected,
                &mut ids,
                &mut probabilities,
                &mut status
            );
            let flag = harness.stream.clone_dtoh(&status).unwrap()[0];
            if scores.iter().any(|v| !v.is_finite()) {
                assert_eq!(flag, 1);
                continue;
            }
            assert_eq!(flag, 0);
            let expected = crate::transformer::route(&scores, used).unwrap();
            assert_eq!(
                harness.stream.clone_dtoh(&ids).unwrap(),
                expected.iter().map(|p| p.0 as i32).collect::<Vec<_>>()
            );
            for (actual, expected) in harness
                .stream
                .clone_dtoh(&probabilities)
                .unwrap()
                .iter()
                .zip(expected)
            {
                assert!((actual - expected.1).abs() < 1e-6);
            }
        }
        let mut status = harness.stream.alloc_zeros::<i32>(1).unwrap();
        for values in [[f32::NAN, 1.0], [1.0, 2.0]] {
            let x = harness.stream.clone_htod(&values).unwrap();
            launch!(harness, "check_finite", (1, 1, 1), &x, &2i32, &mut status);
        }
        assert_eq!(harness.stream.clone_dtoh(&status).unwrap(), [1]);
        harness.stream.memset_zeros(&mut status).unwrap();
        let x = harness.stream.clone_htod(&[1.0f32, 2.0]).unwrap();
        launch!(harness, "check_finite", (1, 1, 1), &x, &2i32, &mut status);
        assert_eq!(harness.stream.clone_dtoh(&status).unwrap(), [0]);
        Ok(())
    }

    #[test]
    fn device_budget_checks_exact_boundary_and_shared_gpu_headroom() {
        let free = 3 * 1024 * 1024 * 1024;
        assert!(admit(1234, 1234, free).is_ok());
        assert!(admit(1234, 1233, free).is_err());
        assert!(admit(1025 * 1024 * 1024, free, free).is_err());
        assert!(admit(1, 1, 0).is_err());
    }

    #[test]
    #[ignore = "requires an sm_80+ GPU with CUDA 13"]
    fn q8_0_pair_mmq_does_not_overflow_on_exact_activation_blocks() -> Result<()> {
        let run_pair = |quantizer: &str, x_value: f32| -> Result<(Vec<f32>, i32)> {
            let context = CudaContext::new(0).map_err(failure)?;
            let source = format!(
                "{}\n{}",
                include_str!("cuda/kernels.cu"),
                shared::mmq_projection_source()
            );
            let module = context
                .load_module(
                    compile_ptx_with_opts(
                        source,
                        CompileOptions {
                            arch: Some("compute_80"),
                            ..Default::default()
                        },
                    )
                    .map_err(failure)?,
                )
                .map_err(failure)?;
            let stream = context.default_stream();
            let quantize = module.load_function(quantizer).map_err(failure)?;
            let mmq = module.load_function("mmq_s16_rows32").map_err(failure)?;
            let (width, rows, tokens) = (256usize, 128usize, 32usize);
            let count = (width * tokens) as i32;
            let mut q8_bytes = Vec::with_capacity(rows * width / 32 * 34);
            for _ in 0..rows * width / 32 {
                q8_bytes.extend_from_slice(&0x3C00u16.to_le_bytes());
                q8_bytes.extend(std::iter::repeat_n(127u8, 32));
            }
            let weights = stream.clone_htod(&q8_bytes).map_err(failure)?;
            let x = stream
                .clone_htod(&vec![x_value; width * tokens])
                .map_err(failure)?;
            let mut values = stream.alloc_zeros::<i8>(2 * width * tokens).map_err(failure)?;
            let mut scales = stream
                .alloc_zeros::<f32>(2 * width * tokens / 32)
                .map_err(failure)?;
            let mut sums = stream
                .alloc_zeros::<i32>(2 * width * tokens / 32)
                .map_err(failure)?;
            let mut status = stream.alloc_zeros::<i32>(1).map_err(failure)?;
            let zero_ids = stream.alloc_zeros::<i32>(1).map_err(failure)?;
            let mut y = stream.alloc_zeros::<f32>(rows * tokens).map_err(failure)?;
            let cfg = LaunchConfig {
                grid_dim: ((count as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = stream.launch_builder(&quantize);
            args.arg(&x)
                .arg(&mut values)
                .arg(&mut scales)
                .arg(&mut sums)
                .arg(&count)
                .arg(&mut status);
            unsafe { args.launch(cfg) }.map_err(failure)?;
            let (kind, width_i32, rows_i32, tokens_i32) =
                (8i32, width as i32, rows as i32, tokens as i32);
            let (zero, one) = (0i32, 1i32);
            let cfg = LaunchConfig {
                grid_dim: ((rows as u32).div_ceil(128), (tokens as u32).div_ceil(32), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = stream.launch_builder(&mmq);
            args.arg(&weights)
                .arg(&kind)
                .arg(&values)
                .arg(&scales)
                .arg(&sums)
                .arg(&mut y)
                .arg(&width_i32)
                .arg(&rows_i32)
                .arg(&tokens_i32)
                .arg(&zero_ids)
                .arg(&one)
                .arg(&zero)
                .arg(&zero)
                .arg(&mut status);
            unsafe { args.launch(cfg) }.map_err(failure)?;
            let y = stream.clone_dtoh(&y).map_err(failure)?;
            let status = stream.clone_dtoh(&status).map_err(failure)?[0];
            Ok((y, status))
        };

        let x_value = 0.5f32;
        let expected = 127.0 * 256.0 * x_value;
        let close = |y: &[f32]| y.iter().all(|&v| (v - expected).abs() <= 1e-3 * expected);
        let (y, status) = run_pair("quantize32_residual_pair_q8w", x_value)?;
        assert_eq!(status, 0);
        assert!(close(&y));
        let (y_gen, _) = run_pair("quantize32_residual_pair", x_value)?;
        assert!(!close(&y_gen));
        Ok(())
    }

    #[test]
    fn q8_0_fast_grid_shapes_saturate_sm120() {
        // Qwen3-8B Q8_0 B=1 shapes: O(4096x4096), Down(4096x12288), QKV(6144x4096), Gate+Up(12288x4096)
        assert_eq!(q8_0_pair_warps(4096, 1, 4096), 4);
        assert_eq!(q8_0_pair_matvec_grid(4096, 1, 4096), (1024, 1, 1));
        assert_eq!(q8_0_pair_warps(4096, 1, 12288), 4);
        assert_eq!(q8_0_pair_matvec_grid(4096, 1, 12288), (1024, 1, 1));
        assert_eq!(q8_0_pair_warps(6144, 1, 4096), 4);
        assert_eq!(q8_0_pair_matvec_grid(6144, 1, 4096), (1536, 1, 1));
        assert_eq!(q8_0_gate_up_warps(12288, 1, 4096), 1);
        assert_eq!(q8_0_gate_up_matvec_grid(12288, 1, 4096), (1536, 1, 1));
        // Odd row count rounds pairs up cleanly: pairs=66, blocks=2 -> warps=2 -> ceil(132/8)=17.
        assert_eq!(q8_0_pair_matvec_grid(131, 1, 512), (17, 1, 1));
    }

    #[test]
    #[ignore = "GPU parity + microbenchmark for Q8_0 fast B=1 decode and small-M (2..64) prefill kernels"]
    fn q8_0_fast_decode_and_small_m_prefill_parity() -> Result<()> {
        let context = CudaContext::new(0).map_err(failure)?;
        let major = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap_or(0);
        let minor = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .unwrap_or(0);
        assert!(major >= 8, "requires sm_80+ for mma.m16n8k32.s8");
        let source = format!(
            "#define CUDA_PACKED_DECODE 1\n#define CUDA_NATIVE_HALF 1\n{}\n{}\n{}",
            include_str!("cuda/kernels.cu"),
            include_str!("cuda/gemm_f16.cu"),
            shared::mmq_projection_source()
        );
        let ptx = cache::compile(
            None,
            &source,
            CompileOptions {
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )?;
        let module = context.load_module(ptx).map_err(failure)?;
        let stream = context.default_stream();

        let fn_q8_1 = module.load_function("quantize_dp4a_q8_1").map_err(failure)?;
        let fn_mv = module.load_function("matvec_q8_0_fast").map_err(failure)?;
        let fn_qkv = module.load_function("matvec_qkv_q8_0_fast").map_err(failure)?;
        let fn_gu = module.load_function("matvec_gate_up_q8_0_fast").map_err(failure)?;
        let fn_lm = module.load_function("matvec_q8_0_lmhead_fast").map_err(failure)?;
        let fn_q32 = module.load_function("quantize32_q8").map_err(failure)?;
        let fn_sm32 = module.load_function("gemm_q8_0_small_32").map_err(failure)?;
        let fn_sm64 = module.load_function("gemm_q8_0_small_64").map_err(failure)?;
        let fn_sm_qkv32 = module.load_function("gemm_q8_0_small_qkv_32").map_err(failure)?;
        let fn_sm_gu64 = module.load_function("gemm_q8_0_small_gate_up_64").map_err(failure)?;
        let fn_red = module.load_function("mmq_splitk_reduce").map_err(failure)?;
        let fn_red_qkv = module.load_function("f16_splitk_reduce_qkv").map_err(failure)?;
        let fn_red_swiglu = module.load_function("q8_splitk_reduce_swiglu_q8").map_err(failure)?;

        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b) {
                assert!(x.is_finite() && y.is_finite());
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt())
        };
        let rel_max = |a: &[f32], b: &[f32]| -> f32 {
            let scale = b.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-6);
            a.iter()
                .zip(b)
                .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()))
                / scale
        };

        let (width, rows, max_toks) = (1024usize, 131usize, 64usize);
        let fixture = packed_fixture(8, width, rows, 1);
        let raw_bytes = match &fixture.storage {
            Storage::Packed { bytes, .. } => bytes.clone(),
            _ => unreachable!(),
        };
        let d_w = stream.clone_htod(&raw_bytes).map_err(failure)?;
        let x_host: Vec<f32> = (0..max_toks * width)
            .map(|i| ((i * 19 + 7) % 101) as f32 / 50.5 - 1.0)
            .collect();
        let d_x = stream.clone_htod(&x_host).map_err(failure)?;
        let mut d_status = stream.alloc_zeros::<i32>(1).map_err(failure)?;
        let d_ids = stream.alloc_zeros::<i32>(1).map_err(failure)?;

        // CPU F32 reference for all tokens
        let mut cpu_ref = vec![0.0f32; max_toks * rows];
        for t in 0..max_toks {
            let mut row_out = vec![0.0f32; rows];
            fixture.multiply_expert(0, &x_host[t * width..(t + 1) * width], &mut row_out);
            cpu_ref[t * rows..(t + 1) * rows].copy_from_slice(&row_out);
        }

        // 1. Decode `matvec_q8_0_fast`, `matvec_qkv_q8_0_fast`, `matvec_gate_up_q8_0_fast`, `matvec_q8_0_lmhead_fast`
        let mut d_q8_1 = stream.alloc_zeros::<u8>((width / 32) * 40).map_err(failure)?;
        let width_i32 = width as i32;
        let rows_i32 = rows as i32;
        let zero = 0i32;
        let mut qargs = stream.launch_builder(&fn_q8_1);
        qargs.arg(&d_x).arg(&mut d_q8_1).arg(&width_i32).arg(&mut d_status);
        unsafe { qargs.launch(LaunchConfig::for_num_elems(width as u32)) }.map_err(failure)?;

        let mut d_y = stream.alloc_zeros::<f32>(rows).map_err(failure)?;
        let mut margs = stream.launch_builder(&fn_mv);
        margs
            .arg(&d_w)
            .arg(&d_q8_1)
            .arg(&mut d_y)
            .arg(&width_i32)
            .arg(&rows_i32)
            .arg(&d_ids)
            .arg(&zero)
            .arg(&zero);
        unsafe {
            margs.launch(LaunchConfig {
                grid_dim: q8_0_pair_matvec_grid(rows_i32, 1, width_i32),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        let out_mv = stream.clone_dtoh(&d_y).map_err(failure)?;
        let ref_t0 = &cpu_ref[..rows];
        assert!(cosine(&out_mv, ref_t0) >= 0.9999, "matvec_q8_0_fast cos < 0.9999");
        assert!(rel_max(&out_mv, ref_t0) < 1e-2, "matvec_q8_0_fast rel err >= 1e-2");

        // LM-head 4-row-per-warp parity
        let mut d_ylm = stream.alloc_zeros::<f32>(rows).map_err(failure)?;
        let mut lmargs = stream.launch_builder(&fn_lm);
        lmargs
            .arg(&d_w)
            .arg(&d_q8_1)
            .arg(&mut d_ylm)
            .arg(&width_i32)
            .arg(&rows_i32);
        unsafe {
            lmargs.launch(LaunchConfig {
                grid_dim: ((rows as u32).div_ceil(32), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        let out_lm = stream.clone_dtoh(&d_ylm).map_err(failure)?;
        assert!(cosine(&out_lm, ref_t0) >= 0.9999, "matvec_q8_0_lmhead_fast cos < 0.9999");

        // Fused QKV parity (q=rows, k=rows, v=rows)
        let mut d_yq = stream.alloc_zeros::<f32>(rows).map_err(failure)?;
        let mut d_yk = stream.alloc_zeros::<f32>(rows).map_err(failure)?;
        let mut d_yv = stream.alloc_zeros::<f32>(rows).map_err(failure)?;
        let mut qkv_args = stream.launch_builder(&fn_qkv);
        qkv_args
            .arg(&d_w)
            .arg(&rows_i32)
            .arg(&mut d_yq)
            .arg(&d_w)
            .arg(&rows_i32)
            .arg(&mut d_yk)
            .arg(&d_w)
            .arg(&rows_i32)
            .arg(&mut d_yv)
            .arg(&d_q8_1)
            .arg(&width_i32);
        unsafe {
            qkv_args.launch(LaunchConfig {
                grid_dim: q8_0_pair_matvec_grid(rows_i32 * 3, 1, width_i32),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        for out in [&d_yq, &d_yk, &d_yv] {
            let v = stream.clone_dtoh(out).map_err(failure)?;
            assert!(cosine(&v, ref_t0) >= 0.9999, "matvec_qkv_q8_0_fast cos < 0.9999");
        }

        // Fused Gate+Up+SwiGLU parity
        let mut d_ygu = stream.alloc_zeros::<f32>(rows).map_err(failure)?;
        let mut gu_args = stream.launch_builder(&fn_gu);
        gu_args
            .arg(&d_w)
            .arg(&d_w)
            .arg(&d_q8_1)
            .arg(&mut d_ygu)
            .arg(&width_i32)
            .arg(&rows_i32)
            .arg(&d_ids)
            .arg(&zero);
        unsafe {
            gu_args.launch(LaunchConfig {
                grid_dim: q8_0_gate_up_matvec_grid(rows_i32, 1, width_i32),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        let out_gu = stream.clone_dtoh(&d_ygu).map_err(failure)?;
        let ref_swiglu: Vec<f32> = ref_t0
            .iter()
            .map(|&g| g / (1.0 + (-g).exp()) * g)
            .collect();
        assert!(cosine(&out_gu, &ref_swiglu) >= 0.9999, "matvec_gate_up_q8_0_fast cos < 0.9999");

        // 2. Small-M (M = 18, 32, 49, 64) INT8 Tensor-Core prefill parity (splits = 1 and splits = 4)
        let mut d_vals = stream.alloc_zeros::<i8>(max_toks * width).map_err(failure)?;
        let mut d_scales = stream.alloc_zeros::<f32>(max_toks * (width / 32)).map_err(failure)?;
        let mut d_sums = stream.alloc_zeros::<i32>(max_toks * (width / 32)).map_err(failure)?;
        let total_in = (max_toks * width) as i32;
        let mut q32_args = stream.launch_builder(&fn_q32);
        q32_args
            .arg(&d_x)
            .arg(&mut d_vals)
            .arg(&mut d_scales)
            .arg(&mut d_sums)
            .arg(&total_in)
            .arg(&mut d_status);
        unsafe {
            q32_args.launch(LaunchConfig {
                grid_dim: ((total_in as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;

        for &(toks, splits) in &[(18usize, 1u32), (18, 4), (32, 3), (49, 1), (49, 4), (64, 4)] {
            let fn_gemm = if toks <= 32 { &fn_sm32 } else { &fn_sm64 };
            let toks_i32 = toks as i32;
            let count = toks * rows;
            let count_i32 = count as i32;
            let splits_i32 = splits as i32;
            let mut d_out = stream.alloc_zeros::<f32>(count).map_err(failure)?;
            let mut d_part = stream
                .alloc_zeros::<f32>(count * splits as usize)
                .map_err(failure)?;
            let gx = (rows as u32).div_ceil(64);
            let mut gargs = stream.launch_builder(fn_gemm);
            gargs
                .arg(&d_w)
                .arg(&d_vals)
                .arg(&d_scales)
                .arg(if splits > 1 { &mut d_part } else { &mut d_out })
                .arg(&width_i32)
                .arg(&rows_i32)
                .arg(&toks_i32);
            unsafe {
                gargs.launch(LaunchConfig {
                    grid_dim: (gx, 1, splits),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            if splits > 1 {
                let mut rargs = stream.launch_builder(&fn_red);
                rargs
                    .arg(&d_part)
                    .arg(&mut d_out)
                    .arg(&count_i32)
                    .arg(&splits_i32)
                    .arg(&mut d_status);
                unsafe {
                    rargs.launch(LaunchConfig {
                        grid_dim: ((count as u32).div_ceil(256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(failure)?;
            }
            let got = stream.clone_dtoh(&d_out).map_err(failure)?;
            let expected = &cpu_ref[..count];
            let cos = cosine(&got, expected);
            let rerr = rel_max(&got, expected);
            assert!(
                cos >= 0.9999 && rerr < 1e-2,
                "gemm_q8_0_small M={toks} splits={splits}: cos={cos:.6} rel_err={rerr:.6}"
            );
        }

        // Fused QKV small-M (M=18, splits=3)
        {
            let (toks, splits) = (18usize, 3u32);
            let toks_i32 = toks as i32;
            let splits_i32 = splits as i32;
            let c = (toks * rows) as i32;
            let mut d_q = stream.alloc_zeros::<f32>(toks * rows).map_err(failure)?;
            let mut d_k = stream.alloc_zeros::<f32>(toks * rows).map_err(failure)?;
            let mut d_v = stream.alloc_zeros::<f32>(toks * rows).map_err(failure)?;
            let mut d_p = stream
                .alloc_zeros::<f32>(3 * toks * rows * splits as usize)
                .map_err(failure)?;
            let gx = (rows as u32).div_ceil(64) * 3;
            let mut args = stream.launch_builder(&fn_sm_qkv32);
            args.arg(&d_w)
                .arg(&rows_i32)
                .arg(&mut d_q)
                .arg(&d_w)
                .arg(&rows_i32)
                .arg(&mut d_k)
                .arg(&d_w)
                .arg(&rows_i32)
                .arg(&mut d_v)
                .arg(&mut d_p)
                .arg(&d_vals)
                .arg(&d_scales)
                .arg(&width_i32)
                .arg(&toks_i32);
            unsafe {
                args.launch(LaunchConfig {
                    grid_dim: (gx, 1, splits),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            let mut rargs = stream.launch_builder(&fn_red_qkv);
            rargs
                .arg(&d_p)
                .arg(&mut d_q)
                .arg(&mut d_k)
                .arg(&mut d_v)
                .arg(&c)
                .arg(&c)
                .arg(&c)
                .arg(&splits_i32);
            unsafe {
                rargs.launch(LaunchConfig {
                    grid_dim: (((3 * c) as u32).div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            let expected = &cpu_ref[..toks * rows];
            for out in [&d_q, &d_k, &d_v] {
                let got = stream.clone_dtoh(out).map_err(failure)?;
                assert!(cosine(&got, expected) >= 0.9999, "gemm_q8_0_small_qkv_32 cos < 0.9999");
            }
        }

        // Fused Gate+Up small-M + q8_splitk_reduce_swiglu_q8 (M=49, rows=128, splits=4)
        {
            let (toks, g_rows, splits) = (49usize, 128usize, 4u32);
            let g_fix = packed_fixture(8, width, g_rows, 1);
            let g_bytes = match &g_fix.storage {
                Storage::Packed { bytes, .. } => bytes.clone(),
                _ => unreachable!(),
            };
            let d_gw = stream.clone_htod(&g_bytes).map_err(failure)?;
            let g_rows_i32 = g_rows as i32;
            let toks_i32 = toks as i32;
            let splits_i32 = splits as i32;
            let count = toks * g_rows;
            let count_i32 = count as i32;
            let mut d_yg = stream.alloc_zeros::<f32>(count).map_err(failure)?;
            let mut d_yu = stream.alloc_zeros::<f32>(count).map_err(failure)?;
            let mut d_p = stream
                .alloc_zeros::<f32>(2 * count * splits as usize)
                .map_err(failure)?;
            let gx = (g_rows as u32).div_ceil(64);
            let mut args = stream.launch_builder(&fn_sm_gu64);
            args.arg(&d_gw)
                .arg(&d_gw)
                .arg(&d_vals)
                .arg(&d_scales)
                .arg(&mut d_yg)
                .arg(&mut d_yu)
                .arg(&mut d_p)
                .arg(&width_i32)
                .arg(&g_rows_i32)
                .arg(&toks_i32);
            unsafe {
                args.launch(LaunchConfig {
                    grid_dim: (2 * gx, 1, splits),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            let mut d_qout = stream.alloc_zeros::<i8>(count).map_err(failure)?;
            let mut d_sout = stream.alloc_zeros::<f32>(count / 32).map_err(failure)?;
            let mut d_sumout = stream.alloc_zeros::<i32>(count / 32).map_err(failure)?;
            let mut rargs = stream.launch_builder(&fn_red_swiglu);
            rargs
                .arg(&d_p)
                .arg(&mut d_qout)
                .arg(&mut d_sout)
                .arg(&mut d_sumout)
                .arg(&count_i32)
                .arg(&splits_i32)
                .arg(&mut d_status);
            unsafe {
                rargs.launch(LaunchConfig {
                    grid_dim: ((count as u32).div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            let qout = stream.clone_dtoh(&d_qout).map_err(failure)?;
            let sout = stream.clone_dtoh(&d_sout).map_err(failure)?;
            let got: Vec<f32> = (0..count)
                .map(|i| (qout[i] as f32) * sout[i / 32])
                .collect();
            let mut expected = vec![0.0f32; count];
            for t in 0..toks {
                let mut r = vec![0.0f32; g_rows];
                g_fix.multiply_expert(0, &x_host[t * width..(t + 1) * width], &mut r);
                for j in 0..g_rows {
                    let g = r[j];
                    expected[t * g_rows + j] = g / (1.0 + (-g).exp()) * g;
                }
            }
            assert!(
                cosine(&got, &expected) >= 0.9998,
                "gemm_q8_0_small_gate_up_64 + q8_splitk_reduce_swiglu_q8 cos < 0.9998"
            );
        }

        let status = stream.clone_dtoh(&d_status).map_err(failure)?[0];
        assert_eq!(status, 0, "device status != 0");
        Ok(())
    }

    #[test]
    fn q6k_soa_decode_and_mmq_match_cpu_reference() -> Result<()> {
        let Ok(context) = CudaContext::new(0) else {
            return Ok(());
        };
        let major = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .unwrap_or(0);
        let minor = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .unwrap_or(0);
        if major < 8 {
            return Ok(());
        }
        let source = format!(
            "#define CUDA_PACKED_DECODE 1\n#define CUDA_NATIVE_HALF 1\n{}\n{}\n{}",
            include_str!("cuda/kernels.cu"),
            include_str!("cuda/prefill.cu"),
            shared::mmq_projection_source()
        );
        let ptx = cache::compile(
            None,
            &source,
            CompileOptions {
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )?;
        let module = context.load_module(ptx).map_err(failure)?;
        let stream = context.default_stream();
        let fn_repack = module.load_function("repack_q6k_soa_chunk").map_err(failure)?;
        let fn_q8_1 = module.load_function("quantize_dp4a_q8_1").map_err(failure)?;
        let fn_matvec = module.load_function("matvec_q6k_soa").map_err(failure)?;
        let fn_q32 = module.load_function("quantize32_q8").map_err(failure)?;
        let fn_soa32 = module.load_function("mmq_q6k_soa_32").map_err(failure)?;
        let fn_soa64 = module.load_function("mmq_q6k_soa_64").map_err(failure)?;
        let fn_soa128 = module.load_function("mmq_q6k_soa_128").map_err(failure)?;
        let fn_dyn = module.load_function("mmq_q6k_dynamic_shared").map_err(failure)?;

        let mut d_dyn = stream.alloc_zeros::<i32>(1).map_err(failure)?;
        let mut dargs = stream.launch_builder(&fn_dyn);
        dargs.arg(&mut d_dyn);
        unsafe { dargs.launch(LaunchConfig::for_num_elems(1)) }.map_err(failure)?;
        let dyn_bytes = stream.clone_dtoh(&d_dyn).map_err(failure)?[0];
        fn_soa128
            .set_attribute(
                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                dyn_bytes,
            )
            .map_err(failure)?;

        let (width, rows, max_toks) = (1024usize, 130usize, 140usize);
        let fixture = packed_fixture(14, width, rows, 1);
        let raw_bytes = match &fixture.storage {
            Storage::Packed { bytes, .. } => bytes.clone(),
            _ => unreachable!(),
        };
        let d_raw = stream.clone_htod(&raw_bytes).map_err(failure)?;
        let mut d_soa = stream.alloc_zeros::<u8>(raw_bytes.len()).map_err(failure)?;
        let num_sb = (width / 256) as u64;
        let rows_u64 = rows as u64;
        let sb_base = 0u64;
        let chunk_sb = (rows * (width / 256)) as i32;
        let mut rargs = stream.launch_builder(&fn_repack);
        rargs
            .arg(&d_raw)
            .arg(&mut d_soa)
            .arg(&num_sb)
            .arg(&rows_u64)
            .arg(&sb_base)
            .arg(&chunk_sb);
        unsafe {
            rargs.launch(LaunchConfig {
                grid_dim: (((chunk_sb as u32) * 8).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;

        let x_host: Vec<f32> = (0..max_toks * width)
            .map(|i| ((i * 17 + 5) % 97) as f32 / 48.5 - 1.0)
            .collect();
        let d_x = stream.clone_htod(&x_host).map_err(failure)?;
        let mut d_status = stream.alloc_zeros::<i32>(1).map_err(failure)?;

        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b) {
                assert!(x.is_finite() && y.is_finite());
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt())
        };

        // 1. Decode `matvec_q6k_soa` parity
        let mut ref_1 = vec![0.0f32; rows];
        fixture.multiply_expert(0, &x_host[..width], &mut ref_1);
        let mut d_q8 = stream.alloc_zeros::<u8>((width / 32) * 40).map_err(failure)?;
        let w_i32 = width as i32;
        let r_i32 = rows as i32;
        let mut qargs = stream.launch_builder(&fn_q8_1);
        qargs.arg(&d_x).arg(&mut d_q8).arg(&w_i32).arg(&mut d_status);
        unsafe {
            qargs.launch(LaunchConfig {
                grid_dim: ((width as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        let mut d_y1 = stream.alloc_zeros::<f32>(rows).map_err(failure)?;
        let mut margs = stream.launch_builder(&fn_matvec);
        margs
            .arg(&d_soa)
            .arg(&d_q8)
            .arg(&mut d_y1)
            .arg(&w_i32)
            .arg(&r_i32);
        unsafe {
            margs.launch(LaunchConfig {
                grid_dim: q8_1_matvec_grid(140, r_i32, 1, w_i32),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        let out_1 = stream.clone_dtoh(&d_y1).map_err(failure)?;
        assert!(cosine(&out_1, &ref_1) >= 0.9999, "matvec_q6k_soa cos < 0.9999");

        // 2. Prefill `mmq_q6k_soa_{32, 64, 128}` parity
        let mut d_vals = stream.alloc_zeros::<i8>(max_toks * width).map_err(failure)?;
        let mut d_sc = stream
            .alloc_zeros::<f32>(max_toks * width / 32)
            .map_err(failure)?;
        let mut d_sums = stream
            .alloc_zeros::<i32>(max_toks * width / 32)
            .map_err(failure)?;
        let zero_ids = stream.alloc_zeros::<i32>(1).map_err(failure)?;
        for &(toks, ref func, bm, bn, shmem) in &[
            (19usize, &fn_soa32, 64u32, 32u32, 0u32),
            (70usize, &fn_soa64, 64u32, 64u32, 0u32),
            (140usize, &fn_soa128, 128u32, 128u32, dyn_bytes as u32),
        ] {
            let mut ref_n = vec![0.0f32; toks * rows];
            for t in 0..toks {
                fixture.multiply_expert(
                    0,
                    &x_host[t * width..(t + 1) * width],
                    &mut ref_n[t * rows..(t + 1) * rows],
                );
            }
            let total_in = (toks * width) as i32;
            let mut qa = stream.launch_builder(&fn_q32);
            qa.arg(&d_x)
                .arg(&mut d_vals)
                .arg(&mut d_sc)
                .arg(&mut d_sums)
                .arg(&total_in)
                .arg(&mut d_status);
            unsafe {
                qa.launch(LaunchConfig {
                    grid_dim: ((total_in as u32).div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            let mut d_yn = stream.alloc_zeros::<f32>(toks * rows).map_err(failure)?;
            let kind_140 = 140i32;
            let toks_i32 = toks as i32;
            let (one, zero) = (1i32, 0i32);
            let mut pa = stream.launch_builder(func);
            pa.arg(&d_soa)
                .arg(&kind_140)
                .arg(&d_vals)
                .arg(&d_sc)
                .arg(&d_sums)
                .arg(&mut d_yn)
                .arg(&w_i32)
                .arg(&r_i32)
                .arg(&toks_i32)
                .arg(&zero_ids)
                .arg(&one)
                .arg(&zero)
                .arg(&zero)
                .arg(&mut d_status);
            unsafe {
                pa.launch(LaunchConfig {
                    grid_dim: ((rows as u32).div_ceil(bm), (toks as u32).div_ceil(bn), 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: shmem,
                })
            }
            .map_err(failure)?;
            let out_n = stream.clone_dtoh(&d_yn).map_err(failure)?;
            let st = stream.clone_dtoh(&d_status).map_err(failure)?[0];
            assert_eq!(st, 0);
            let cos = cosine(&out_n, &ref_n);
            assert!(cos >= 0.9999, "mmq_q6k_soa bn={bn} cos={cos}");
        }
        Ok(())
    }

    #[test]
    fn decode_v2_row_chunks_wave_aligned() {
        assert_eq!(decode_v2_row_chunks(4), 126);
        assert_eq!(4 * decode_v2_row_chunks(4), 504);
        assert!(4 * decode_v2_row_chunks(4) <= 510);
        assert_eq!(decode_v2_row_chunks(8), 63);
        assert_eq!(8 * decode_v2_row_chunks(8), 504);
        assert!(8 * decode_v2_row_chunks(8) <= 510);
        assert_eq!(decode_v2_row_chunks(2), 126);
        assert_eq!(decode_v2_row_chunks(16), 32);
    }

    #[test]
    fn prefill_capacity_wave_aligned_for_long_context() {
        let mut spec = Spec {
            info: ModelInfo {
                backend: "test".into(),
                revision: "test".into(),
                architecture: "qwen3moe".into(),
                tensor_types: vec!["Q4_K".into()],
                weight_bytes: 0,
                parameters: 0,
                context_tokens: 36000,
                batch_tokens: 4096,
                vocab_tokens: 151936,
                capabilities: crate::backend::Capabilities {
                    token_step: true,
                    chunked_prefill: true,
                },
            },
            width: 2048,
            hidden: 768,
            heads: 32,
            kv_heads: 4,
            dim: 128,
            rotary_dim: 128,
            experts: 128,
            used: 8,
            epsilon: 1e-6,
            rope_base: 1_000_000.0,
            rope_attn_factor: 1.0,
            neox: true,
            parallel_residual: false,
            embedding_scale: 1.0,
            residual_scale: 1.0,
            logit_scale: 1.0,
            attention_scale: None,
            mrope_sections: None,
            mrope_interleaved: false,
            n_deepstack_layers: 0,
            multi_slot: false,
            eog: vec![],
            tokenizer: Err(invalid("tokenizer unused by capacity check")),
        };
        assert_eq!(prefill_capacity(&spec), 2032);
        assert_eq!(4 * (2032 / 8), 1016);
        assert!(4 * (2032 / 8) <= 1020);
        assert!(2032 * 8 / 128 >= 120);

        spec.info.context_tokens = 65535;
        assert_eq!(prefill_capacity(&spec), 1008);
        assert_eq!(4 * (1008 / 8), 504);

        spec.experts = 0;
        spec.used = 1;
        spec.kv_heads = 8;
        spec.info.context_tokens = 36000;
        assert_eq!(prefill_capacity(&spec), 1008);
        assert_eq!(8 * (1008 / 16), 504);
    }

    fn c3_cosine(a: &[f32], b: &[f32]) -> f32 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        (dot / (na.sqrt() * nb.sqrt()).max(1e-30)) as f32
    }

    #[test]
    #[ignore = "requires CUDA GPU (RTX 5090 / sm_80+)"]
    fn c3_attention_decode_v2_parity() -> Result<()> {
        use half::f16;
        let context = CudaContext::new(0).map_err(failure)?;
        let stream = context.default_stream();
        let major = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(failure)?;
        let minor = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(failure)?;
        let source = format!(
            "#define CUDA_KV_F16 1\n#define CUDA_PACKED_DECODE 1\n#define CUDA_NATIVE_HALF 1\n{}\n{}\n{}\n{}",
            include_str!("cuda/kernels.cu"),
            include_str!("cuda/prefill.cu"),
            include_str!("cuda/attention.cu"),
            include_str!("cuda/attention_mma.cu"),
        );
        let ptx = compile_ptx_with_opts(
            source,
            CompileOptions {
                fmad: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )
        .map_err(failure)?;
        let module = context.load_module(ptx).map_err(failure)?;
        let fn_v2 = module
            .load_function("attention_decode_mma_v2_f16")
            .map_err(failure)?;
        let fn_comb = module
            .load_function("attention_combine_rows_v2")
            .map_err(failure)?;
        let fn_v2_dec = module
            .load_function("attention_decode_mma_v2_decode_f16")
            .map_err(failure)?;
        let fn_comb_q8 = module
            .load_function("attention_combine_rows_v2_q8_1_decode")
            .map_err(failure)?;

        let (heads, kv_heads, dim) = (32usize, 4usize, 128usize);
        let group = heads / kv_heads;
        let max_count = 4097usize;
        let q_host: Vec<f32> = (0..heads * dim)
            .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let k_f32: Vec<f32> = (0..max_count * kv_heads * dim)
            .map(|i| (((i * 19 + 5) % 89) as f32 - 44.0) * 0.015)
            .collect();
        let v_f32: Vec<f32> = (0..max_count * kv_heads * dim)
            .map(|i| (((i * 29 + 7) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let k_f16: Vec<u16> = k_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let v_f16: Vec<u16> = v_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let k_ref: Vec<f32> = k_f16.iter().map(|&h| f16::from_bits(h).to_f32()).collect();
        let v_ref: Vec<f32> = v_f16.iter().map(|&h| f16::from_bits(h).to_f32()).collect();

        let d_q = stream.clone_htod(&q_host).map_err(failure)?;
        let d_k = stream.clone_htod(&k_f16).map_err(failure)?;
        let d_v = stream.clone_htod(&v_f16).map_err(failure)?;
        let chunks = decode_v2_row_chunks(kv_heads) as i32;
        let mut d_part = stream
            .alloc_zeros::<f32>(heads * chunks as usize * (dim + 2))
            .map_err(failure)?;
        let mut d_out = stream.alloc_zeros::<f32>(heads * dim).map_err(failure)?;
        let mut d_q8 = stream
            .alloc_zeros::<u8>((heads * dim / 32) * 40)
            .map_err(failure)?;
        let mut d_status = stream.alloc_zeros::<i32>(1).map_err(failure)?;

        let (dim_i, heads_i, kv_i) = (dim as i32, heads as i32, kv_heads as i32);
        let scale = 1.0f32 / (dim as f32).sqrt();
        for &count in &[1usize, 15, 16, 33, 257, 512, 4096, 4097] {
            let mut ref_out = vec![0.0f32; heads * dim];
            for h in 0..heads {
                let kvh = h / group;
                let qh = &q_host[h * dim..(h + 1) * dim];
                let mut scores = vec![0.0f32; count];
                let mut max_s = f32::NEG_INFINITY;
                for pos in 0..count {
                    let kh = &k_ref[(pos * kv_heads + kvh) * dim..][..dim];
                    let s: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                    scores[pos] = s;
                    max_s = max_s.max(s);
                }
                let mut denom = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                let out_h = &mut ref_out[h * dim..(h + 1) * dim];
                for pos in 0..count {
                    let w = scores[pos] / denom;
                    let vh = &v_ref[(pos * kv_heads + kvh) * dim..][..dim];
                    for d in 0..dim {
                        out_h[d] += w * vh[d];
                    }
                }
            }
            let count_i = count as i32;
            let mut b1 = stream.launch_builder(&fn_v2);
            b1.arg(&d_q)
                .arg(&d_k)
                .arg(&d_v)
                .arg(&mut d_part)
                .arg(&dim_i)
                .arg(&heads_i)
                .arg(&kv_i)
                .arg(&count_i);
            unsafe {
                b1.launch(LaunchConfig {
                    grid_dim: (kv_heads as u32, chunks as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            let mut b2 = stream.launch_builder(&fn_comb);
            b2.arg(&d_part)
                .arg(&mut d_out)
                .arg(&dim_i)
                .arg(&chunks)
                .arg(&count_i);
            unsafe {
                b2.launch(LaunchConfig {
                    grid_dim: (heads as u32, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            let got = stream.clone_dtoh(&d_out).map_err(failure)?;
            let cos = c3_cosine(&got, &ref_out);
            let max_abs = got
                .iter()
                .zip(&ref_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                cos >= 0.99995 && max_abs <= 1e-2,
                "v2 decode count={count}: cos={cos}, max_abs={max_abs}"
            );

            // Also verify decode-control + fused Q8_1 combine variant.
            let d_ctrl = stream
                .clone_htod(&[0i32, (count - 1) as i32])
                .map_err(failure)?;
            let mut b3 = stream.launch_builder(&fn_v2_dec);
            b3.arg(&d_q)
                .arg(&d_k)
                .arg(&d_v)
                .arg(&mut d_part)
                .arg(&dim_i)
                .arg(&heads_i)
                .arg(&kv_i)
                .arg(&d_ctrl);
            unsafe {
                b3.launch(LaunchConfig {
                    grid_dim: (kv_heads as u32, chunks as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            let mut b4 = stream.launch_builder(&fn_comb_q8);
            b4.arg(&d_part)
                .arg(&mut d_out)
                .arg(&mut d_q8)
                .arg(&chunks)
                .arg(&d_ctrl)
                .arg(&mut d_status);
            unsafe {
                b4.launch(LaunchConfig {
                    grid_dim: (heads as u32, 1, 1),
                    block_dim: (1024, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            let got_dec = stream.clone_dtoh(&d_out).map_err(failure)?;
            assert_eq!(got_dec, got, "v2 decode-control mismatch at count={count}");
            assert_eq!(stream.clone_dtoh(&d_status).map_err(failure)?[0], 0);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA GPU (RTX 5090 / sm_80+)"]
    fn c3_moe_v2_grouped_and_fused_gate_up_parity() -> Result<()> {
        let context = CudaContext::new(0).map_err(failure)?;
        let stream = context.default_stream();
        let major = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(failure)?;
        let minor = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(failure)?;
        let source = format!(
            "#define CUDA_PACKED_DECODE 1\n#define CUDA_REGISTER_PREFILL 1\n#define CUDA_NATIVE_HALF 1\n#define MMQ_C3_GROUPED_BLOCKS 2\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
            include_str!("cuda/kernels.cu"),
            include_str!("cuda/prefill.cu"),
            include_str!("cuda/residual.cu"),
            include_str!("cuda/residual_precise.cu"),
            include_str!("cuda/residual_mma.cu"),
            include_str!("cuda/mmq.cu"),
            include_str!("cuda/moe_prefill.cu"),
            include_str!("cuda/gemm.cu"),
        );
        let ptx = compile_ptx_with_opts(
            source,
            CompileOptions {
                fmad: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )
        .map_err(failure)?;
        let module = context.load_module(ptx).map_err(failure)?;
        let fn_q32 = module.load_function("quantize32_q8").map_err(failure)?;
        let fn_grp64 = module
            .load_function("group_experts_mixed64")
            .map_err(failure)?;
        let fn_grp128 = module
            .load_function("group_experts_mixed")
            .map_err(failure)?;

        let (experts, used, tokens, width, rows) = (8usize, 2usize, 320usize, 512usize, 256usize);
        let assignments = tokens * used;
        let ids_host: Vec<i32> = (0..assignments)
            .map(|a| {
                // Skewed distribution covering <=32, 33..64, 65..96, >96 buckets.
                let t = a / used;
                let k = a % used;
                if t < 110 && k == 0 {
                    0
                } else if t < 170 && k == 0 {
                    1
                } else if t < 210 && k == 0 {
                    2
                } else {
                    ((a * 5 + 3) % experts) as i32
                }
            })
            .collect();
        let x_host: Vec<f32> = (0..tokens * width)
            .map(|i| (((i * 23 + 7) % 101) as f32 - 50.0) * 0.015)
            .collect();

        let d_ids = stream.clone_htod(&ids_host).map_err(failure)?;
        let d_x = stream.clone_htod(&x_host).map_err(failure)?;
        let mut d_vals = stream.alloc_zeros::<i8>(tokens * width).map_err(failure)?;
        let mut d_sc = stream
            .alloc_zeros::<f32>(tokens * width / 32)
            .map_err(failure)?;
        let mut d_sums = stream
            .alloc_zeros::<i32>(tokens * width / 32)
            .map_err(failure)?;
        let mut d_status = stream.alloc_zeros::<i32>(1).map_err(failure)?;
        let total_in = (tokens * width) as i32;
        let mut qb = stream.launch_builder(&fn_q32);
        qb.arg(&d_x)
            .arg(&mut d_vals)
            .arg(&mut d_sc)
            .arg(&mut d_sums)
            .arg(&total_in)
            .arg(&mut d_status);
        unsafe {
            qb.launch(LaunchConfig {
                grid_dim: ((total_in as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;

        for &kind in &[12u32, 14u32] {
            let fg = packed_fixture(kind, width, rows, experts);
            let fu = packed_fixture(kind, width, rows, experts);
            let fg_bytes = match &fg.storage {
                Storage::Packed { bytes, .. } => bytes.as_slice(),
                _ => unreachable!(),
            };
            let fu_bytes = match &fu.storage {
                Storage::Packed { bytes, .. } => bytes.as_slice(),
                _ => unreachable!(),
            };
            let d_wg = stream.clone_htod(fg_bytes).map_err(failure)?;
            let d_wu = stream.clone_htod(fu_bytes).map_err(failure)?;
            let mut ref_g = vec![0.0f32; assignments * rows];
            let mut ref_u = vec![0.0f32; assignments * rows];
            for a in 0..assignments {
                let tok = a / used;
                let e = ids_host[a] as usize;
                fg.multiply_expert(
                    e,
                    &x_host[tok * width..(tok + 1) * width],
                    &mut ref_g[a * rows..(a + 1) * rows],
                );
                fu.multiply_expert(
                    e,
                    &x_host[tok * width..(tok + 1) * width],
                    &mut ref_u[a * rows..(a + 1) * rows],
                );
            }

            // Test both 2-region (64, 32) and 3-region (128, 64, 32) fused gate+up.
            let (regions_128, elems_128) = mixed_group_regions(assignments, experts, 32, 96);
            let slots64_2 = assignments / 33;
            let slots32_2 = experts.min(assignments);
            let regions_64 = [
                (0u32, 0usize),
                (slots64_2 as u32, 0usize),
                (slots32_2 as u32, slots64_2 * 65),
            ];
            let elems_64 = slots64_2 * 65 + slots32_2 * 33;
            let mut d_groups = stream
                .alloc_zeros::<i32>(elems_128.max(elems_64))
                .map_err(failure)?;

            let (exp_i, used_i, tok_i, w_i, r_i, small_i, large_i, one_i, zero_i) = (
                experts as i32,
                used as i32,
                tokens as i32,
                width as i32,
                rows as i32,
                32i32,
                96i32,
                1i32,
                0i32,
            );
            for (is_three, regions) in [(false, regions_64), (true, regions_128)] {
                if is_three {
                    let (s128, s64, s32) = (
                        regions[0].0 as i32,
                        regions[1].0 as i32,
                        regions[2].0 as i32,
                    );
                    let mut gb = stream.launch_builder(&fn_grp128);
                    gb.arg(&d_ids)
                        .arg(&mut d_groups)
                        .arg(&exp_i)
                        .arg(&used_i)
                        .arg(&tok_i)
                        .arg(&s128)
                        .arg(&s64)
                        .arg(&s32)
                        .arg(&small_i)
                        .arg(&large_i);
                    unsafe {
                        gb.launch(LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (1024, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(failure)?;
                } else {
                    let (s64, s32) = (regions[1].0 as i32, regions[2].0 as i32);
                    let mut gb = stream.launch_builder(&fn_grp64);
                    gb.arg(&d_ids)
                        .arg(&mut d_groups)
                        .arg(&exp_i)
                        .arg(&used_i)
                        .arg(&tok_i)
                        .arg(&s64)
                        .arg(&s32)
                        .arg(&small_i);
                    unsafe {
                        gb.launch(LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (1024, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(failure)?;
                }
                let mut d_og = stream
                    .alloc_zeros::<f32>(assignments * rows)
                    .map_err(failure)?;
                let mut d_ou = stream
                    .alloc_zeros::<f32>(assignments * rows)
                    .map_err(failure)?;
                let names = if kind == 12 {
                    [
                        "moe_q4_v2_gate_up_128",
                        "moe_q4_v2_gate_up_64",
                        "moe_q4_v2_gate_up_32",
                    ]
                } else {
                    [
                        "moe_q6_v2_gate_up_128",
                        "moe_q6_v2_gate_up_64",
                        "moe_q6_v2_gate_up_32",
                    ]
                };
                let row_tiles = (rows as u32).div_ceil(128);
                for (name, (slots, offset)) in names.into_iter().zip(regions) {
                    if slots == 0 {
                        continue;
                    }
                    let f = module.load_function(name).map_err(failure)?;
                    let reg = d_groups.slice(offset..);
                    let mut b = stream.launch_builder(&f);
                    b.arg(&d_wg).arg(&d_wu).arg(&d_vals).arg(&d_sc);
                    if kind == 12 {
                        b.arg(&d_sums);
                    }
                    b.arg(&mut d_og)
                        .arg(&mut d_ou)
                        .arg(&w_i)
                        .arg(&r_i)
                        .arg(&tok_i)
                        .arg(&reg)
                        .arg(&used_i)
                        .arg(&one_i)
                        .arg(&zero_i)
                        .arg(&mut d_status);
                    unsafe {
                        b.launch(LaunchConfig {
                            grid_dim: (row_tiles * 2, slots, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })
                    }
                    .map_err(failure)?;
                }
                let og = stream.clone_dtoh(&d_og).map_err(failure)?;
                let ou = stream.clone_dtoh(&d_ou).map_err(failure)?;
                assert_eq!(stream.clone_dtoh(&d_status).map_err(failure)?[0], 0);
                let cos_g = c3_cosine(&og, &ref_g);
                let cos_u = c3_cosine(&ou, &ref_u);
                assert!(
                    cos_g >= 0.9995 && cos_u >= 0.9995,
                    "moe v2 kind={kind} three={is_three}: cos_g={cos_g}, cos_u={cos_u}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn f16_decode_grid_helpers_fill_waves_for_llama_shapes() {
        assert_eq!(f16_warps_per_pair(4096, 1, 4096), 4);
        assert_eq!(f16_pair_matvec_grid(4096, 1, 4096), (1024, 1, 1));
        assert_eq!(f16_warps_per_pair(4096, 1, 14336), 4);
        assert_eq!(f16_pair_matvec_grid(4096, 1, 14336), (1024, 1, 1));
        assert_eq!(f16_warps_per_pair(6144, 1, 4096), 4);
        assert_eq!(f16_pair_matvec_grid(6144, 1, 4096), (1536, 1, 1));
        assert_eq!(f16_gate_up_warps(14336, 1, 4096), 1);
        assert_eq!(f16_gate_up_matvec_grid(14336, 1, 4096), (1792, 1, 1));
    }

    #[test]
    #[ignore = "slow CPU-only NVRTC sm_120 CUBIN compile check (~65s)"]
    fn int8_fast_main_module_compiles_directly_to_cubin_on_sm120() -> Result<()> {
        if nvrtc::ensure_libraries().is_err() {
            return Ok(());
        }
        let base_source = concat!(
            include_str!("cuda/kernels.cu"),
            "\n",
            include_str!("cuda/prefill.cu"),
            "\n",
            include_str!("cuda/attention.cu"),
            "\n",
            include_str!("cuda/decode.cu"),
        );
        let source = format!(
            "#define CUDA_KV_F16 1\n#define CUDA_PACKED_DECODE 1\n#define CUDA_REGISTER_PREFILL 1\n#define CUDA_NATIVE_HALF 1\n#define MMQ_C3_GROUPED_BLOCKS 1\n{base_source}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
            include_str!("cuda/tensorcore.cu"),
            include_str!("cuda/residual.cu"),
            include_str!("cuda/residual_precise.cu"),
            include_str!("cuda/residual_mma.cu"),
            include_str!("cuda/mmq.cu"),
            include_str!("cuda/attention_mma.cu"),
            include_str!("cuda/gemm_f16.cu"),
            include_str!("cuda/gemm.cu"),
        );
        let opts = CompileOptions {
            fmad: Some(false),
            options: vec!["--gpu-architecture=compute_120".into()],
            ..Default::default()
        };
        // First confirm PTX compiles cleanly (gives full diagnostics if anything fails).
        let _ptx = compile_ptx_with_opts(&source, opts.clone()).map_err(failure)?;
        let cubin = cache::try_compile_cubin_for_test(&source, &opts);
        assert!(
            cubin.as_ref().is_some_and(|c| c.starts_with(b"\x7fELF")),
            "expected direct SASS CUBIN for Int8Fast + F16 KV main module on sm_120"
        );
        #[cfg(feature = "qtip-research")]
        {
            let full_hyb = format!(
                "#define HYB_L 12\n#define HYB_B 6\n#define HYB_Q 5\n#define HYB_UNROLL 4\n\
                 #define HYB_SKIP_IN_RHT 0\n#define HYB_SKIP_OUT_RHT 0\n\
                 #define HYB_MAX_K 8\n#define HYB_VEC_K 8\n{}",
                include_str!("qtip/hyb_matvec.cu")
            );
            let small_hyb = format!(
                "#define HYB_ONLY_SMALL_K 1\n#define HYB_L 12\n#define HYB_B 6\n#define HYB_Q 5\n#define HYB_UNROLL 4\n\
                 #define HYB_SKIP_IN_RHT 0\n#define HYB_SKIP_OUT_RHT 0\n\
                 #define HYB_MAX_K 16\n#define HYB_VEC_K 8\n{}",
                include_str!("qtip/hyb_matvec.cu")
            );
            let hyb_opts = CompileOptions {
                options: vec!["--gpu-architecture=compute_120".into()],
                ..Default::default()
            };
            let full_cubin = cache::try_compile_cubin_for_test(&full_hyb, &hyb_opts)
                .expect("full hyb_matvec.cu must compile to CUBIN");
            let small_cubin = cache::try_compile_cubin_for_test(&small_hyb, &hyb_opts)
                .expect("HYB_ONLY_SMALL_K hyb_matvec.cu must compile to CUBIN");
            assert!(
                small_cubin.len() * 2 < full_cubin.len(),
                "expected HYB_ONLY_SMALL_K CUBIN ({}) to be < half of full ({})",
                small_cubin.len(),
                full_cubin.len()
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an sm_80+ GPU"]
    fn f16_decode_and_small_bk64_kernels_match_cpu_reference() -> Result<()> {
        let context = CudaContext::new(0).map_err(failure)?;
        let major = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .map_err(failure)?;
        let minor = context
            .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .map_err(failure)?;
        assert!(major >= 8);
        let source = format!(
            "#define CUDA_PACKED_DECODE 1\n#define CUDA_NATIVE_HALF 1\n{}\n{}\n{}",
            include_str!("cuda/kernels.cu"),
            include_str!("cuda/prefill.cu"),
            include_str!("cuda/gemm_f16.cu"),
        );
        let ptx = cache::compile(
            None,
            &source,
            CompileOptions {
                fmad: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )?;
        let module = context.load_module(ptx).map_err(failure)?;
        let stream = context.default_stream();

        let make_f16 = |len: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
            let mut bytes = Vec::with_capacity(len * 2);
            let mut vals = Vec::with_capacity(len);
            for i in 0..len {
                let raw = (((i.wrapping_mul(37).wrapping_add(seed * 17)) % 201) as f32 - 100.0)
                    * 0.015625;
                let h = half::f16::from_f32(raw);
                bytes.extend_from_slice(&h.to_le_bytes());
                vals.push(h.to_f32());
            }
            (bytes, vals)
        };
        let make_x = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i.wrapping_mul(19).wrapping_add(seed * 23)) % 131) as f32 - 65.0) * 0.03)
                .collect()
        };
        let matmul_ref = |w: &[f32], x: &[f32], rows: usize, width: usize, tokens: usize| {
            let mut y = vec![0.0f32; tokens * rows];
            for t in 0..tokens {
                for r in 0..rows {
                    let mut sum = 0.0f64;
                    for k in 0..width {
                        sum += (w[r * width + k] as f64) * (x[t * width + k] as f64);
                    }
                    y[t * rows + r] = sum as f32;
                }
            }
            y
        };
        let assert_close = |actual: &[f32], expected: &[f32], tol: f32, tag: &str| {
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (a - e).abs() <= tol + e.abs() * 2e-3,
                    "{tag}[{i}]: actual={a} expected={e}"
                );
            }
        };

        // 1. Decode kernels: matvec_f16_rows (SMEM <=4096 and global >4096), qkv, gate_up, lmhead.
        let ids = stream.alloc_zeros::<i32>(1).map_err(failure)?;
        for (width, rows) in [(512usize, 130usize), (4352usize, 65usize)] {
            let (wb, wf) = make_f16(rows * width, 1);
            let x = make_x(width, 2);
            let expected = matmul_ref(&wf, &x, rows, width, 1);
            let d_w = stream.clone_htod(&wb).map_err(failure)?;
            let d_x = stream.clone_htod(&x).map_err(failure)?;
            let mut d_y = stream.alloc_zeros::<f32>(rows).map_err(failure)?;
            let f = module.load_function("matvec_f16_rows").map_err(failure)?;
            let (wi, ri, zero) = (width as i32, rows as i32, 0i32);
            let mut b = stream.launch_builder(&f);
            b.arg(&d_w).arg(&d_x).arg(&mut d_y).arg(&wi).arg(&ri).arg(&ids).arg(&zero).arg(&zero);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: f16_pair_matvec_grid(ri, 1, wi),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            let actual = stream.clone_dtoh(&d_y).map_err(failure)?;
            assert_close(&actual, &expected, 1e-4, "matvec_f16_rows");
        }
        {
            let (width, qr, kr, vr) = (512usize, 128usize, 64usize, 64usize);
            let (wqb, wqf) = make_f16(qr * width, 3);
            let (wkb, wkf) = make_f16(kr * width, 4);
            let (wvb, wvf) = make_f16(vr * width, 5);
            let x = make_x(width, 6);
            let d_wq = stream.clone_htod(&wqb).map_err(failure)?;
            let d_wk = stream.clone_htod(&wkb).map_err(failure)?;
            let d_wv = stream.clone_htod(&wvb).map_err(failure)?;
            let d_x = stream.clone_htod(&x).map_err(failure)?;
            let mut d_yq = stream.alloc_zeros::<f32>(qr).map_err(failure)?;
            let mut d_yk = stream.alloc_zeros::<f32>(kr).map_err(failure)?;
            let mut d_yv = stream.alloc_zeros::<f32>(vr).map_err(failure)?;
            let f = module.load_function("matvec_f16_qkv").map_err(failure)?;
            let (wi, qi, ki, vi) = (width as i32, qr as i32, kr as i32, vr as i32);
            let mut b = stream.launch_builder(&f);
            b.arg(&d_wq).arg(&qi).arg(&mut d_yq)
                .arg(&d_wk).arg(&ki).arg(&mut d_yk)
                .arg(&d_wv).arg(&vi).arg(&mut d_yv)
                .arg(&d_x).arg(&wi);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: f16_pair_matvec_grid(qi + ki + vi, 1, wi),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            assert_close(&stream.clone_dtoh(&d_yq).map_err(failure)?, &matmul_ref(&wqf, &x, qr, width, 1), 1e-4, "matvec_f16_qkv.q");
            assert_close(&stream.clone_dtoh(&d_yk).map_err(failure)?, &matmul_ref(&wkf, &x, kr, width, 1), 1e-4, "matvec_f16_qkv.k");
            assert_close(&stream.clone_dtoh(&d_yv).map_err(failure)?, &matmul_ref(&wvf, &x, vr, width, 1), 1e-4, "matvec_f16_qkv.v");
        }
        {
            let (width, rows) = (512usize, 130usize);
            let (wgb, wgf) = make_f16(rows * width, 7);
            let (wub, wuf) = make_f16(rows * width, 8);
            let x = make_x(width, 9);
            let g_ref = matmul_ref(&wgf, &x, rows, width, 1);
            let u_ref = matmul_ref(&wuf, &x, rows, width, 1);
            let expected: Vec<f32> = g_ref
                .iter()
                .zip(&u_ref)
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let d_wg = stream.clone_htod(&wgb).map_err(failure)?;
            let d_wu = stream.clone_htod(&wub).map_err(failure)?;
            let d_x = stream.clone_htod(&x).map_err(failure)?;
            let mut d_y = stream.alloc_zeros::<f32>(rows).map_err(failure)?;
            let f = module.load_function("matvec_f16_gate_up").map_err(failure)?;
            let (wi, ri, zero) = (width as i32, rows as i32, 0i32);
            let mut b = stream.launch_builder(&f);
            b.arg(&d_wg).arg(&d_wu).arg(&d_x).arg(&mut d_y).arg(&wi).arg(&ri).arg(&ids).arg(&zero);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: f16_gate_up_matvec_grid(ri, 1, wi),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            assert_close(&stream.clone_dtoh(&d_y).map_err(failure)?, &expected, 1e-4, "matvec_f16_gate_up");

            let f_lm = module.load_function("matvec_f16_lmhead").map_err(failure)?;
            let mut d_lm = stream.alloc_zeros::<f32>(rows).map_err(failure)?;
            let mut b = stream.launch_builder(&f_lm);
            b.arg(&d_wg).arg(&d_x).arg(&mut d_lm).arg(&wi).arg(&ri);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: ((rows as u32).div_ceil(32), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(failure)?;
            assert_close(&stream.clone_dtoh(&d_lm).map_err(failure)?, &g_ref, 1e-4, "matvec_f16_lmhead");
        }

        // 2. Small-M BK=64 GEMM + arbitrary Split-K + fused QKV + fused Gate+Up+SwiGLU.
        let (width, rows, tokens) = (768usize, 130usize, 37usize);
        let (wgb, wgf) = make_f16(rows * width, 11);
        let (wub, wuf) = make_f16(rows * width, 12);
        let x = make_x(tokens * width, 13);
        let x_f16: Vec<f32> = x
            .iter()
            .map(|&v| half::f16::from_f32(v).to_f32())
            .collect();
        let g_ref = matmul_ref(&wgf, &x_f16, rows, width, tokens);
        let u_ref = matmul_ref(&wuf, &x_f16, rows, width, tokens);
        let swi_ref: Vec<f32> = g_ref
            .iter()
            .zip(&u_ref)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let d_wg = stream.clone_htod(&wgb).map_err(failure)?;
        let d_wu = stream.clone_htod(&wub).map_err(failure)?;
        let d_x = stream.clone_htod(&x).map_err(failure)?;
        let f_gu = module
            .load_function("gemm_f16_small_bk64_gate_up")
            .map_err(failure)?;
        let f_red = module
            .load_function("f16_splitk_reduce_swiglu")
            .map_err(failure)?;
        let splits = 3u32;
        let gx = (rows as u32).div_ceil(64);
        let gy = (tokens as u32).div_ceil(32);
        let mut d_yg = stream.alloc_zeros::<f32>(tokens * rows).map_err(failure)?;
        let mut d_dummy = stream.alloc_zeros::<f32>(1).map_err(failure)?;
        let mut d_part = stream
            .alloc_zeros::<f32>(2 * splits as usize * tokens * rows)
            .map_err(failure)?;
        let (kind, wi, ri, ti) = (1i32, width as i32, rows as i32, tokens as i32);
        let mut b = stream.launch_builder(&f_gu);
        b.arg(&d_wg).arg(&d_wu).arg(&kind).arg(&d_x)
            .arg(&mut d_yg).arg(&mut d_dummy).arg(&mut d_part)
            .arg(&wi).arg(&ri).arg(&ti);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (2 * gx, gy, splits),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        let count = (tokens * rows) as i32;
        let splits_i = splits as i32;
        let reduce_items = if count % 4 == 0 {
            (count / 4) as u32
        } else {
            count as u32
        };
        let mut b = stream.launch_builder(&f_red);
        b.arg(&d_part).arg(&mut d_yg).arg(&count).arg(&splits_i);
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (reduce_items.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(failure)?;
        assert_close(
            &stream.clone_dtoh(&d_yg).map_err(failure)?,
            &swi_ref,
            2e-2,
            "gemm_f16_small_bk64_gate_up_splitk_swiglu",
        );
        Ok(())
    }
}

#[cfg(test)]
mod mrope_cuda_tests {
    use super::*;
    use crate::backend::{Backend, VisionChunkSlice};
    use crate::cpu::CpuBackend;
    use crate::vision::PromptChunk;
    use std::path::PathBuf;

    fn gguf_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    #[allow(clippy::too_many_arguments)]
    fn synthetic_vlm_gguf(
        arch: &str,
        dim: u32,
        heads: u32,
        kv_heads: u32,
        hidden: u32,
        layers: u32,
        sections: [u32; 4],
        deepstack_layers: u32,
    ) -> Vec<u8> {
        let width = dim * heads;
        let kv_width = dim * kv_heads;
        let context = 256u32;
        let vocab = 16u32;
        let qk_norm = arch == "qwen3vl";
        let qkv_bias = arch == "qwen2vl";

        let mut kv_count = 14u64; // arch + 10 u32 + 2 f32 + sections
        if deepstack_layers > 0 {
            kv_count += 1;
        }

        let mut tensors: Vec<(String, Vec<u64>)> = vec![
            ("token_embd.weight".into(), vec![width as u64, vocab as u64]),
            ("output_norm.weight".into(), vec![width as u64]),
        ];
        for l in 0..layers {
            tensors.push((format!("blk.{l}.attn_norm.weight"), vec![width as u64]));
            tensors.push((
                format!("blk.{l}.attn_q.weight"),
                vec![width as u64, width as u64],
            ));
            tensors.push((
                format!("blk.{l}.attn_k.weight"),
                vec![width as u64, kv_width as u64],
            ));
            tensors.push((
                format!("blk.{l}.attn_v.weight"),
                vec![width as u64, kv_width as u64],
            ));
            if qkv_bias {
                tensors.push((format!("blk.{l}.attn_q.bias"), vec![width as u64]));
                tensors.push((format!("blk.{l}.attn_k.bias"), vec![kv_width as u64]));
                tensors.push((format!("blk.{l}.attn_v.bias"), vec![kv_width as u64]));
            }
            tensors.push((
                format!("blk.{l}.attn_output.weight"),
                vec![width as u64, width as u64],
            ));
            if qk_norm {
                tensors.push((format!("blk.{l}.attn_q_norm.weight"), vec![dim as u64]));
                tensors.push((format!("blk.{l}.attn_k_norm.weight"), vec![dim as u64]));
            }
            tensors.push((format!("blk.{l}.ffn_norm.weight"), vec![width as u64]));
            tensors.push((
                format!("blk.{l}.ffn_gate.weight"),
                vec![width as u64, hidden as u64],
            ));
            tensors.push((
                format!("blk.{l}.ffn_up.weight"),
                vec![width as u64, hidden as u64],
            ));
            tensors.push((
                format!("blk.{l}.ffn_down.weight"),
                vec![hidden as u64, width as u64],
            ));
        }

        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&kv_count.to_le_bytes());

        gguf_string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        gguf_string(&mut bytes, arch);

        let ints = [
            (format!("{arch}.embedding_length"), width),
            (format!("{arch}.attention.head_count"), heads),
            (format!("{arch}.attention.head_count_kv"), kv_heads),
            (format!("{arch}.attention.key_length"), dim),
            (format!("{arch}.attention.value_length"), dim),
            (format!("{arch}.block_count"), layers),
            (format!("{arch}.feed_forward_length"), hidden),
            (format!("{arch}.context_length"), context),
            (format!("{arch}.rope.dimension_count"), dim),
            ("tokenizer.ggml.eos_token_id".to_string(), 15u32),
        ];
        for (name, val) in ints {
            gguf_string(&mut bytes, &name);
            bytes.extend_from_slice(&4u32.to_le_bytes());
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        for (name, val) in [
            (format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5f32),
            (format!("{arch}.rope.freq_base"), 10000.0f32),
        ] {
            gguf_string(&mut bytes, &name);
            bytes.extend_from_slice(&6u32.to_le_bytes());
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        gguf_string(&mut bytes, &format!("{arch}.rope.dimension_sections"));
        bytes.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        bytes.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        bytes.extend_from_slice(&(sections.len() as u64).to_le_bytes());
        for s in sections {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        if deepstack_layers > 0 {
            gguf_string(&mut bytes, &format!("{arch}.n_deepstack_layers"));
            bytes.extend_from_slice(&4u32.to_le_bytes());
            bytes.extend_from_slice(&deepstack_layers.to_le_bytes());
        }

        let mut data = Vec::new();
        for (t_idx, (name, dims)) in tensors.iter().enumerate() {
            while data.len() % 32 != 0 {
                data.push(0);
            }
            gguf_string(&mut bytes, name);
            bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                bytes.extend_from_slice(&d.to_le_bytes());
            }
            bytes.extend_from_slice(&0u32.to_le_bytes()); // F32
            bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
            let count: u64 = dims.iter().product();
            for index in 0..count {
                let value = if dims.len() == 1 {
                    if name.ends_with(".bias") {
                        let seed = ((t_idx as u64 * 73 + index * 11 + 3) % 19) as f32;
                        (seed - 9.0) / 32.0
                    } else {
                        1.0f32
                    }
                } else {
                    let seed = ((t_idx as u64 * 131 + index * 17 + 5) % 29) as f32;
                    (seed - 14.0) / 64.0
                };
                data.extend_from_slice(&value.to_le_bytes());
            }
        }
        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        bytes.extend_from_slice(&data);
        bytes
    }

    struct TempGguf(PathBuf);
    impl TempGguf {
        fn write(tag: &str, bytes: &[u8]) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "palito_mrope_cuda_{tag}_{}",
                std::process::id()
            ));
            let _ = std::fs::create_dir_all(&dir);
            let path = dir.join("model.gguf");
            std::fs::write(&path, bytes).unwrap();
            Self(path)
        }
    }
    impl Drop for TempGguf {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
            if let Some(p) = self.0.parent() {
                let _ = std::fs::remove_dir(p);
            }
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn make_visual_embeddings(count: usize, width: usize) -> Vec<f32> {
        (0..count * width)
            .map(|i| (((i * 37 + 11) % 41) as f32 - 20.0) / 16.0)
            .collect()
    }

    fn make_deepstack(layers: usize, count: usize, width: usize) -> Vec<Vec<f32>> {
        (0..layers)
            .map(|l| {
                (0..count * width)
                    .map(|i| (((l * 101 + i * 29 + 7) % 31) as f32 - 15.0) / 12.0)
                    .collect()
            })
            .collect()
    }

    fn test_config() -> Config {
        Config {
            context_tokens: 256,
            batch_tokens: 64,
            prefill_chunk: 3,
            threads: 2,
        }
    }

    fn test_cuda_options() -> CudaOptions {
        CudaOptions {
            decode_graph: true,
            kv_cache: KvCacheType::F32,
            ..CudaOptions::default()
        }
    }

    #[test]
    fn qwen2vl_mrope_cuda_graph_parity_and_reset() {
        let gguf = synthetic_vlm_gguf("qwen2vl", 16, 2, 1, 32, 2, [2, 3, 3, 0], 0);
        let file = TempGguf::write("qwen2vl", &gguf);
        let width = 32usize;
        let grid_w = 4usize;
        let grid_h = 2usize;
        let n_vis = grid_w * grid_h;
        let vis = make_visual_embeddings(n_vis, width);
        let cfg = test_config();

        let mut cpu = CpuBackend::open(&file.0, &cfg).unwrap();
        let mut cuda = CudaBackend::open(&file.0, &cfg, test_cuda_options()).unwrap();
        assert!(
            cuda.decode.as_ref().is_some_and(decode::DecodeState::has_graph),
            "qwen2vl CUDA backend must capture decode graph"
        );

        // Prefill: Tokens(3), Embeddings(grid 4x2 = 8, chunked by 3 -> 3, 3, 2), Tokens(3)
        let prefix = [1i32, 2, 3];
        let suffix = [4i32, 5, 6];
        cpu.evaluate(&prefix, 0).unwrap();
        cuda.evaluate(&prefix, 0).unwrap();
        let mut pos = prefix.len() as u32;

        let mut offset = 0usize;
        while offset < n_vis {
            let sub = (n_vis - offset).min(3);
            let slice = VisionChunkSlice {
                embeddings: &vis[offset * width..(offset + sub) * width],
                grid_w,
                grid_h,
                token_offset: offset,
                total_tokens: n_vis,
                deepstack: &[],
            };
            cpu.evaluate_vision_embeddings(slice, pos).unwrap();
            cuda.evaluate_vision_embeddings(slice, pos).unwrap();
            pos += sub as u32;
            offset += sub;
        }
        cpu.evaluate(&suffix, pos).unwrap();
        cuda.evaluate(&suffix, pos).unwrap();
        pos += suffix.len() as u32;

        let prompt_diff = max_abs_diff(cpu.logits().unwrap(), cuda.logits().unwrap());
        assert!(
            prompt_diff < 1e-4,
            "qwen2vl prompt logits diverged: max_abs_diff = {prompt_diff}"
        );

        // 4 greedy decode steps exercising CUDA Graph replay_decode
        for step in 0..4 {
            let cpu_tok = cpu.sample_greedy().unwrap();
            let cuda_tok = cuda.sample_greedy().unwrap();
            assert_eq!(cpu_tok, cuda_tok, "qwen2vl greedy token mismatch at step {step}");
            cpu.evaluate(&[cpu_tok], pos).unwrap();
            cuda.evaluate(&[cuda_tok], pos).unwrap();
            pos += 1;
            let diff = max_abs_diff(cpu.logits().unwrap(), cuda.logits().unwrap());
            assert!(
                diff < 1e-4,
                "qwen2vl decode step {step} logits diverged: max_abs_diff = {diff}"
            );
        }

        // Executor::generate_multimodal_streaming end-to-end parity (exercises evaluate_vision_embeddings_for_sampling)
        let chunks = vec![
            PromptChunk::Tokens(prefix.to_vec()),
            PromptChunk::Embeddings {
                data: vis.clone(),
                count: n_vis,
                grid_w,
                grid_h,
                deepstack: Vec::new(),
            },
            PromptChunk::Tokens(suffix.to_vec()),
        ];
        let mut cpu_exec = crate::Executor::new(Box::new(cpu), cfg.clone()).unwrap();
        let mut cuda_exec = crate::Executor::new(Box::new(cuda), cfg.clone()).unwrap();
        let mut cpu_out = Vec::new();
        cpu_exec
            .generate_multimodal_streaming(
                &chunks,
                4,
                crate::GenerationMode::FixedLength,
                |t| {
                    cpu_out.push(t);
                    Ok(())
                },
            )
            .unwrap();
        let mut cuda_out = Vec::new();
        cuda_exec
            .generate_multimodal_streaming(
                &chunks,
                4,
                crate::GenerationMode::FixedLength,
                |t| {
                    cuda_out.push(t);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(
            cpu_out, cuda_out,
            "qwen2vl Executor::generate_multimodal_streaming parity failed"
        );

        // reset() + pure-text prompt parity (verifies rope_delta is zeroed)
        let text_prompt = [2i32, 4, 6, 8];
        let mut cpu_text = Vec::new();
        cpu_exec
            .generate_streaming(&text_prompt, 3, crate::GenerationMode::FixedLength, |t| {
                cpu_text.push(t);
                Ok(())
            })
            .unwrap();
        let mut cuda_text = Vec::new();
        cuda_exec
            .generate_streaming(&text_prompt, 3, crate::GenerationMode::FixedLength, |t| {
                cuda_text.push(t);
                Ok(())
            })
            .unwrap();
        assert_eq!(
            cpu_text, cuda_text,
            "qwen2vl post-reset pure-text parity failed"
        );
    }

    #[test]
    fn qwen3vl_dim128_imrope_qknorm_deepstack_cuda_graph_parity() {
        // dim = 128 exercises the QK-norm fused-kernel bypass path + interleaved [24, 20, 20] IMROPE + 2 DeepStack layers
        let gguf = synthetic_vlm_gguf("qwen3vl", 128, 2, 1, 128, 2, [24, 20, 20, 0], 2);
        let file = TempGguf::write("qwen3vl_dim128", &gguf);
        let width = 256usize;
        let grid_w = 3usize;
        let grid_h = 2usize;
        let n_vis = grid_w * grid_h;
        let vis = make_visual_embeddings(n_vis, width);
        let deepstack = make_deepstack(2, n_vis, width);
        let cfg = test_config();

        let mut cpu = CpuBackend::open(&file.0, &cfg).unwrap();
        let mut cuda = CudaBackend::open(&file.0, &cfg, test_cuda_options()).unwrap();
        assert!(
            cuda.decode.as_ref().is_some_and(decode::DecodeState::has_graph),
            "qwen3vl CUDA backend must capture decode graph"
        );

        let prefix = [1i32, 3];
        let suffix = [5i32, 7, 9, 11];
        cpu.evaluate(&prefix, 0).unwrap();
        cuda.evaluate(&prefix, 0).unwrap();
        let mut pos = prefix.len() as u32;

        // Chunked vision prefill: 6 tokens sliced into 4 + 2
        let mut offset = 0usize;
        while offset < n_vis {
            let sub = (n_vis - offset).min(4);
            let slice = VisionChunkSlice {
                embeddings: &vis[offset * width..(offset + sub) * width],
                grid_w,
                grid_h,
                token_offset: offset,
                total_tokens: n_vis,
                deepstack: &deepstack,
            };
            cpu.evaluate_vision_embeddings(slice, pos).unwrap();
            cuda.evaluate_vision_embeddings(slice, pos).unwrap();
            pos += sub as u32;
            offset += sub;
        }
        cpu.evaluate(&suffix, pos).unwrap();
        cuda.evaluate(&suffix, pos).unwrap();
        pos += suffix.len() as u32;

        let prompt_diff = max_abs_diff(cpu.logits().unwrap(), cuda.logits().unwrap());
        assert!(
            prompt_diff < 1e-4,
            "qwen3vl prompt logits diverged: max_abs_diff = {prompt_diff}"
        );

        // 4 greedy decode steps using CUDA Graph
        for step in 0..4 {
            let cpu_tok = cpu.sample_greedy().unwrap();
            let cuda_tok = cuda.sample_greedy().unwrap();
            assert_eq!(cpu_tok, cuda_tok, "qwen3vl greedy token mismatch at step {step}");
            cpu.evaluate(&[cpu_tok], pos).unwrap();
            cuda.evaluate(&[cuda_tok], pos).unwrap();
            pos += 1;
            let diff = max_abs_diff(cpu.logits().unwrap(), cuda.logits().unwrap());
            assert!(
                diff < 1e-4,
                "qwen3vl decode step {step} logits diverged: max_abs_diff = {diff}"
            );
        }

        // Executor::generate_multimodal_streaming parity
        let chunks = vec![
            PromptChunk::Tokens(prefix.to_vec()),
            PromptChunk::Embeddings {
                data: vis,
                count: n_vis,
                grid_w,
                grid_h,
                deepstack,
            },
            PromptChunk::Tokens(suffix.to_vec()),
        ];
        let mut cpu_exec = crate::Executor::new(Box::new(cpu), cfg.clone()).unwrap();
        let mut cuda_exec = crate::Executor::new(Box::new(cuda), cfg.clone()).unwrap();
        let mut cpu_out = Vec::new();
        cpu_exec
            .generate_multimodal_streaming(
                &chunks,
                4,
                crate::GenerationMode::FixedLength,
                |t| {
                    cpu_out.push(t);
                    Ok(())
                },
            )
            .unwrap();
        let mut cuda_out = Vec::new();
        cuda_exec
            .generate_multimodal_streaming(
                &chunks,
                4,
                crate::GenerationMode::FixedLength,
                |t| {
                    cuda_out.push(t);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(
            cpu_out, cuda_out,
            "qwen3vl Executor::generate_multimodal_streaming parity failed"
        );
    }

    #[test]
    fn mrope_cuda_validation_and_non_spatial_fallback() {
        let gguf = synthetic_vlm_gguf("qwen3vl", 16, 1, 1, 16, 2, [4, 2, 2, 0], 1);
        let file = TempGguf::write("qwen3vl_val", &gguf);
        let width = 16usize;
        let cfg = test_config();
        let mut cuda = CudaBackend::open(&file.0, &cfg, test_cuda_options()).unwrap();

        // Mismatched grid_w * grid_h != total_tokens must fail with Error::Invalid
        let bad_grid = VisionChunkSlice {
            embeddings: &vec![0.1f32; 4 * width],
            grid_w: 3,
            grid_h: 2,
            token_offset: 0,
            total_tokens: 4,
            deepstack: &[],
        };
        assert!(matches!(
            cuda.evaluate_vision_embeddings(bad_grid, 0),
            Err(Error::Invalid(_))
        ));

        // Mismatched deepstack length must fail with Error::Invalid
        let bad_ds_vec = vec![vec![0.1f32; 2 * width]];
        let bad_ds = VisionChunkSlice {
            embeddings: &vec![0.1f32; 4 * width],
            grid_w: 2,
            grid_h: 2,
            token_offset: 0,
            total_tokens: 4,
            deepstack: &bad_ds_vec,
        };
        assert!(matches!(
            cuda.evaluate_vision_embeddings(bad_ds, 0),
            Err(Error::Invalid(_))
        ));

        // Non-spatial (grid_w == 0 && grid_h == 0) leaves rope_delta == 0 and matches CpuBackend
        let mut cpu = CpuBackend::open(&file.0, &cfg).unwrap();
        let emb = make_visual_embeddings(3, width);
        let slice_1d = VisionChunkSlice {
            embeddings: &emb,
            grid_w: 0,
            grid_h: 0,
            token_offset: 0,
            total_tokens: 3,
            deepstack: &[],
        };
        cpu.evaluate_vision_embeddings(slice_1d, 0).unwrap();
        cuda.evaluate_vision_embeddings(slice_1d, 0).unwrap();
        let diff = max_abs_diff(cpu.logits().unwrap(), cuda.logits().unwrap());
        assert!(
            diff < 1e-4,
            "non-spatial 1D embeddings diverged: max_abs_diff = {diff}"
        );
    }

    #[test]
    fn qwen3vl_slot_run_cuda_vs_cpu_parity() {
        use crate::sampling::{Sampler, Sampling};
        use crate::slots::{Advance, SlotBackend, SlotRun};
        use std::sync::Arc;

        let gguf = synthetic_vlm_gguf("qwen3vl", 128, 2, 1, 128, 2, [24, 20, 20, 0], 2);
        let file = TempGguf::write("qwen3vl_slot_run", &gguf);
        let width = 256usize;
        let grid_w = 3usize;
        let grid_h = 2usize;
        let n_vis = grid_w * grid_h;
        let vis = make_visual_embeddings(n_vis, width);
        let deepstack = make_deepstack(2, n_vis, width);
        let cfg = test_config();

        let cpu = CpuBackend::open(&file.0, &cfg).unwrap();
        let mut cuda = CudaBackend::open(&file.0, &cfg, test_cuda_options()).unwrap();
        assert_eq!(cuda.slot_batch_capacity(), 0);
        assert_eq!(cuda.slot_prefill_capacity(), 0);
        assert!(!cuda.supports_prompt_chunks());

        let chunks = vec![
            PromptChunk::Tokens(vec![1, 3]),
            PromptChunk::Embeddings {
                data: vis,
                count: n_vis,
                grid_w,
                grid_h,
                deepstack,
            },
            PromptChunk::Tokens(vec![5, 7, 9, 11]),
        ];

        let mut cpu_tokens = Vec::new();
        let mut cpu_exec = crate::Executor::new(Box::new(cpu), cfg.clone()).unwrap();
        cpu_exec
            .generate_multimodal_streaming(
                &chunks,
                4,
                crate::GenerationMode::FixedLength,
                |tok| {
                    cpu_tokens.push(tok);
                    Ok(())
                },
            )
            .unwrap();

        let cuda_tokens = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink_tokens = Arc::clone(&cuda_tokens);
        let mut cuda_run = SlotRun::from_multimodal_token_sink(
            chunks,
            4,
            Sampler::new(Sampling::GREEDY).unwrap(),
            Arc::from([15i32]),
            move |tok| {
                sink_tokens.lock().unwrap().push(tok);
                true
            },
        );
        while cuda_run.advance(&mut cuda, false).unwrap() != Advance::Finished {}

        let cuda_tokens = cuda_tokens.lock().unwrap().clone();
        assert_eq!(cpu_tokens.len(), 4);
        assert_eq!(
            cpu_tokens, cuda_tokens,
            "qwen3vl SlotRun CUDA vs CPU parity failed"
        );
    }
}
