//! Native Apple Metal compute backend (`--features metal`, `--backend metal`)
//! for macOS Apple Silicon.
//!
//! Uses `StorageModeShared` unified-memory buffers (zero-copy CPU/GPU access)
//! and runtime-compiled MSL compute shaders (`src/metal/shaders.metal`) with
//! hardware `simd_sum()` reductions.

use crate::{
    Config, Error, Result,
    backend::{Backend, MemoryUsage, ModelInfo},
    gguf::{Storage, Tensor},
    plt1::{Codec, Plt1Index, SectionKind, flags, tensor_flags},
    transformer::{Weights, invalid},
};
use half::f16;
use metal::{
    Buffer, CommandQueue, CompileOptions, ComputePipelineState, Device as MtlDevice,
    MTLResourceOptions, MTLSize,
};
use serde::Serialize;
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

const SHADER_SOURCE: &str = include_str!("metal/shaders.metal");

const ENTRY_POINTS: &[&str] = &[
    "embedding",
    "embedding_batch",
    "rmsnorm",
    "rmsnorm_batch",
    "matvec",
    "matmul_batch",
    "add_row_bias",
    "add_row_bias_batch",
    "head_norm",
    "head_norm_batch",
    "rotary",
    "rotary_batch",
    "cache_kv",
    "cache_kv_batch",
    "attention",
    "attention_batch",
    "swiglu",
    "residual",
    "scale_vec",
    "softcap",
    "router",
    "combine_experts",
    "copy_last_token",
    "plt1_r1_enter",
    "plt1_r1_exit",
    "plt1_prep_input",
    "plt1_swiglu_prep",
    "plt1_hyb_matmul",
    "plt1_hyb_matmul_batch",
];

fn failure(message: impl std::fmt::Display) -> Error {
    Error::Backend(format!("Metal: {message}"))
}

#[derive(Clone, Debug, Serialize)]
pub struct MetalOptions {
    pub device: usize,
    pub memory_limit_bytes: u64,
    pub auto_context: bool,
}

impl Default for MetalOptions {
    fn default() -> Self {
        Self {
            device: 0,
            memory_limit_bytes: u64::MAX,
            auto_context: false,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PushParams {
    p: [u32; 8],
    f: [f32; 4],
}

struct DeviceTensor {
    buf: Buffer,
    kind: u32,
    width: u32,
    rows: u32,
}

struct Plt1MtlTensor {
    tiles: Buffer,
    /// Packed `[lut_f32(64), row_signs(rows), col_signs(cols), scales(experts_or_1)]`.
    meta: Buffer,
    rows: u32,
    cols: u32,
    pair_bits: u8,
    skip_in: bool,
    skip_out: bool,
}

impl Plt1MtlTensor {
    fn allocated_bytes(&self) -> u64 {
        self.tiles.length() + self.meta.length()
    }

    #[inline]
    fn col_signs_off(&self) -> u32 {
        64 + self.rows
    }
}

struct Plt1MtlLayer {
    q: Plt1MtlTensor,
    k: Plt1MtlTensor,
    v: Plt1MtlTensor,
    o: Plt1MtlTensor,
    gate: Plt1MtlTensor,
    up: Plt1MtlTensor,
    down: Plt1MtlTensor,
}

impl Plt1MtlLayer {
    fn allocated_bytes(&self) -> u64 {
        self.q.allocated_bytes()
            + self.k.allocated_bytes()
            + self.v.allocated_bytes()
            + self.o.allocated_bytes()
            + self.gate.allocated_bytes()
            + self.up.allocated_bytes()
            + self.down.allocated_bytes()
    }
}

struct Plt1MtlRuntime {
    layers: Vec<Plt1MtlLayer>,
    r1_signs: Option<Buffer>,
    state_bits: u32,
}

impl Plt1MtlRuntime {
    fn allocated_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(Plt1MtlLayer::allocated_bytes)
            .sum::<u64>()
            + self.r1_signs.as_ref().map_or(0, |b| b.length())
    }
}

#[derive(Default)]
struct State {
    position: usize,
    valid: bool,
    failed: bool,
}

impl State {
    fn begin(&mut self, tokens: &[i32], position: u32, info: &ModelInfo) -> Result<()> {
        if self.failed {
            return Err(failure("failed request must be reset"));
        }
        if tokens.is_empty()
            || tokens.len() > info.batch_tokens as usize
            || position as usize != self.position
            || self
                .position
                .checked_add(tokens.len())
                .is_none_or(|n| n > info.context_tokens as usize)
            || tokens
                .iter()
                .any(|&id| id < 0 || id as u32 >= info.vocab_tokens)
        {
            return Err(invalid("invalid IDs, batch, position, or context capacity"));
        }
        self.valid = false;
        self.failed = true;
        Ok(())
    }

    fn finish(&mut self, count: usize) {
        self.position += count;
        self.valid = true;
        self.failed = false;
    }

    fn logits<'a>(&self, logits: &'a [f32]) -> Result<&'a [f32]> {
        if !self.valid || self.failed {
            return Err(failure("no valid next-token logits"));
        }
        Ok(logits)
    }
}

struct Workspace {
    x: Buffer,
    normalized: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attended: Buffer,
    projected: Buffer,
    gate: Buffer,
    up: Buffer,
    down: Buffer,
    router: Buffer,
    ids: Buffer,
    token_ids: Buffer,
    probabilities: Buffer,
    logits: Buffer,
    plt1_x: Buffer,
    dummy: Buffer,
    batch_cap: usize,
}

#[allow(dead_code)]
struct MetalMoeLayerCache {
    cache: crate::offload::MoeExpertCache,
    /// `[gate, up, down]` expert byte sizes
    expert_bytes: [usize; 3],
    /// `[gate, up, down]` SSD deferred sources (Apple Silicon Unified RAM ↔ SSD)
    sources: [Option<crate::offload::SsdMatrixSource>; 3],
    host_bytes: [Vec<u8>; 3],
}

#[allow(dead_code)]
impl MetalMoeLayerCache {
    fn resolve_and_load(
        &mut self,
        expert_ids: &[i32],
        gate_buf: &Buffer,
        up_buf: &Buffer,
        down_buf: &Buffer,
    ) -> Result<Vec<i32>> {
        use std::io::{Read, Seek, SeekFrom};
        let (slot_ids, uploads) = self.cache.resolve_token(expert_ids);
        if uploads.is_empty() {
            return Ok(slot_ids);
        }
        let bufs = [gate_buf, up_buf, down_buf];
        for (eid, slot) in uploads {
            for mi in 0..3 {
                let eb = self.expert_bytes[mi];
                let dst_ptr = unsafe { (bufs[mi].contents() as *mut u8).add(slot * eb) };
                let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr, eb) };
                if let Some(src) = &self.sources[mi] {
                    let mut f = src
                        .file
                        .lock()
                        .map_err(|_| failure("poisoned Metal SSD expert cache lock"))?;
                    f.seek(SeekFrom::Start(src.file_offset + (eid * eb) as u64))?;
                    f.read_exact(dst_slice)?;
                } else {
                    let start = eid * eb;
                    dst_slice.copy_from_slice(&self.host_bytes[mi][start..start + eb]);
                }
            }
        }
        Ok(slot_ids)
    }
}

pub struct MetalBackend {
    _device: MtlDevice,
    queue: CommandQueue,
    pipelines: HashMap<&'static str, ComputePipelineState>,
    weights: Weights<DeviceTensor>,
    #[allow(dead_code)]
    moe_caches: Vec<Option<MetalMoeLayerCache>>,
    plt1: Option<Plt1MtlRuntime>,
    keys: Vec<Buffer>,
    values: Vec<Buffer>,
    work: Workspace,
    logits: Vec<f32>,
    state: State,
    memory: MemoryUsage,
}

fn alloc_shared(device: &MtlDevice, bytes: u64) -> Buffer {
    let size = bytes.max(4).div_ceil(4) * 4;
    let buf = device.new_buffer(size, MTLResourceOptions::StorageModeShared);
    unsafe {
        std::ptr::write_bytes(buf.contents().cast::<u8>(), 0, size as usize);
    }
    buf
}

fn upload_bytes(device: &MtlDevice, data: &[u8]) -> Buffer {
    let size = (data.len() as u64).max(4).div_ceil(4) * 4;
    let buf = device.new_buffer(size, MTLResourceOptions::StorageModeShared);
    unsafe {
        let dst = buf.contents().cast::<u8>();
        std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
        if (data.len() as u64) < size {
            std::ptr::write_bytes(dst.add(data.len()), 0, (size as usize) - data.len());
        }
    }
    buf
}

fn upload_tensor(device: &MtlDevice, tensor: Tensor) -> Result<DeviceTensor> {
    let width = u32::try_from(tensor.dims.first().copied().unwrap_or(0))
        .map_err(|_| invalid("tensor width overflow"))?;
    let rows = u32::try_from(tensor.dims.get(1).copied().unwrap_or(1))
        .map_err(|_| invalid("tensor rows overflow"))?;
    match tensor.storage {
        Storage::F32(v) => {
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    v.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(v.as_slice()),
                )
            };
            let buf = upload_bytes(device, bytes);
            Ok(DeviceTensor {
                buf,
                kind: 0,
                width,
                rows,
            })
        }
        Storage::Packed { kind, bytes } => {
            if !matches!(kind, 1 | 6 | 8 | 12 | 13 | 14) {
                return Err(invalid(format!(
                    "Metal backend does not yet support tensor kind {kind}"
                )));
            }
            let buf = upload_bytes(device, bytes.as_slice());
            Ok(DeviceTensor {
                buf,
                kind,
                width,
                rows,
            })
        }
        Storage::DeferredPacked {
            file,
            kind,
            offset,
            length,
            name,
            ..
        } => {
            if !matches!(kind, 1 | 6 | 8 | 12 | 13 | 14) {
                return Err(invalid(format!(
                    "Metal backend does not yet support tensor kind {kind}"
                )));
            }
            let (_, block_bytes, _) = crate::gguf::layout(kind)?;
            let size = (length as u64).max(4).div_ceil(4) * 4;
            let buf = device.new_buffer(size, MTLResourceOptions::StorageModeShared);
            let dst = unsafe { std::slice::from_raw_parts_mut(buf.contents().cast::<u8>(), size as usize) };
            let mut f = file
                .lock()
                .map_err(|_| failure("poisoned GGUF stream file lock"))?;
            f.seek(SeekFrom::Start(offset))?;
            f.read_exact(&mut dst[..length])?;
            if (length as u64) < size {
                dst[length..].fill(0);
            }
            for block in dst[..length].chunks_exact(block_bytes) {
                if !crate::gguf::finite_packed(kind, block) {
                    return Err(Error::Invalid(format!(
                        "GGUF: non-finite weights in {name}"
                    )));
                }
            }
            Ok(DeviceTensor {
                buf,
                kind,
                width,
                rows,
            })
        }
    }
}

fn read_u32_le(file: &mut File, dst: &mut [u32]) -> Result<()> {
    let mut raw = vec![0u8; dst.len() * 4];
    file.read_exact(&mut raw)?;
    for (slot, chunk) in dst.iter_mut().zip(raw.chunks_exact(4)) {
        *slot = u32::from_le_bytes(chunk.try_into().unwrap());
    }
    Ok(())
}

fn read_f32_le(file: &mut File, dst: &mut [f32]) -> Result<()> {
    let mut raw = vec![0u8; dst.len() * 4];
    file.read_exact(&mut raw)?;
    for (slot, chunk) in dst.iter_mut().zip(raw.chunks_exact(4)) {
        *slot = f32::from_le_bytes(chunk.try_into().unwrap());
    }
    Ok(())
}

fn open_plt1_streaming(
    path: &Path,
    device: &MtlDevice,
    n_experts: usize,
) -> Result<(Plt1MtlRuntime, Option<Vec<f32>>, bool)> {
    crate::plt1::reject_plt2_for_backend(path, "metal")?;
    let mut file = File::open(path)?;
    let index = Plt1Index::read_from(&mut file)?;

    let read_f32_opt = |file: &mut File, name: &str| -> Result<Option<Vec<f32>>> {
        let Some(desc) = index.tensors.iter().find(|t| t.name == name) else {
            return Ok(None);
        };
        if desc.data_size % 4 != 0 {
            return Err(invalid(format!(
                "PLT1 Metal: F32 tensor {name} data_size {} is not a multiple of 4",
                desc.data_size
            )));
        }
        let n = (desc.data_size / 4) as usize;
        let mut vals = vec![0.0f32; n];
        file.seek(SeekFrom::Start(desc.data_offset))?;
        read_f32_le(file, &mut vals)?;
        if vals.iter().any(|x| !x.is_finite()) {
            return Err(invalid(format!("PLT1 Metal: non-finite values in {name}")));
        }
        Ok(Some(vals))
    };

    let r1_host = read_f32_opt(&mut file, "plt1.r1_signs")?;
    let r1_signs = r1_host.as_ref().map(|v| {
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        upload_bytes(device, bytes)
    });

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
        return Err(invalid(format!(
            "PLT1 Metal: unsupported state_bits {state_bits}"
        )));
    }

    let mut meta_f32 = Vec::new();
    let mut load_hyb = |file: &mut File, name: &str, is_moe: bool| -> Result<Plt1MtlTensor> {
        let desc = index
            .tensors
            .iter()
            .find(|t| t.name == name && t.codec == Codec::QtipHybQ5)
            .ok_or_else(|| invalid(format!("missing PLT1 HYB Q=5 tensor {name}")))?
            .clone();
        if !(3..=6).contains(&desc.pair_bits) {
            return Err(invalid(format!(
                "PLT1 Metal: unsupported pair_bits {} on {name}",
                desc.pair_bits
            )));
        }
        if desc.lut_bits != 5 {
            return Err(invalid(format!(
                "PLT1 Metal: expected Q=5 LUT on {name}, got Q={}",
                desc.lut_bits
            )));
        }
        let rows = desc.rows as usize;
        let cols = desc.cols as usize;
        let skip_in = (desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
        let skip_out = (desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
        if rows % 16 != 0 || cols % 16 != 0 {
            return Err(invalid(format!(
                "PLT1 Metal: tensor {name} shape {rows}x{cols} not multiple of 16"
            )));
        }
        if (!skip_in && cols % 256 != 0) || (!skip_out && rows % 256 != 0) {
            return Err(invalid(format!(
                "PLT1 Metal: tensor {name} shape {rows}x{cols} requires multiple of 256 for FWHT-256"
            )));
        }
        if desc.data_size % 4 != 0 {
            return Err(invalid(format!(
                "PLT1 Metal: tensor {name} data_size {} not multiple of 4",
                desc.data_size
            )));
        }
        let wpt = 4 * usize::from(desc.pair_bits);
        let exp_mult = if is_moe { n_experts.max(1) } else { 1 };
        let expected_bytes = exp_mult * (rows / 16) * (cols / 16) * wpt * 4;
        if desc.data_size as usize != expected_bytes {
            return Err(invalid(format!(
                "PLT1 Metal: tensor {name} data_size {} != expected {expected_bytes}",
                desc.data_size
            )));
        }

        let size = desc.data_size.max(4);
        let tiles = device.new_buffer(size, MTLResourceOptions::StorageModeShared);
        let dst = unsafe {
            std::slice::from_raw_parts_mut(tiles.contents().cast::<u8>(), desc.data_size as usize)
        };
        file.seek(SeekFrom::Start(desc.data_offset))?;
        file.read_exact(dst)?;

        file.seek(SeekFrom::Start(desc.lut_offset))?;
        let mut lut_words = [0u32; 32];
        read_u32_le(file, &mut lut_words)?;

        let scales = match read_f32_opt(file, &format!("{name}.scales"))? {
            Some(sc) => {
                if is_moe && sc.len() != n_experts {
                    return Err(invalid(format!(
                        "PLT1 Metal: {name}.scales length {} != experts {n_experts}",
                        sc.len()
                    )));
                }
                sc
            }
            None => vec![desc.scale; exp_mult],
        };

        let signs_len = rows + cols;
        let total_meta = 64 + signs_len + scales.len();
        meta_f32.clear();
        meta_f32.resize(total_meta, 1.0f32);
        for (i, &packed) in lut_words.iter().enumerate() {
            let v0 = f16::from_bits((packed & 0xFFFF) as u16).to_f32();
            let v1 = f16::from_bits((packed >> 16) as u16).to_f32();
            if !v0.is_finite() || !v1.is_finite() {
                return Err(invalid(format!("PLT1 Metal: non-finite LUT on {name}")));
            }
            meta_f32[2 * i] = v0;
            meta_f32[2 * i + 1] = v1;
        }
        let signs_name = format!("{name}.signs");
        if let Some(s_desc) = index.tensors.iter().find(|t| t.name == signs_name) {
            if s_desc.data_size as usize != signs_len * 4 {
                return Err(invalid(format!(
                    "PLT1 Metal: {signs_name} size {} != {}",
                    s_desc.data_size,
                    signs_len * 4
                )));
            }
            file.seek(SeekFrom::Start(s_desc.data_offset))?;
            read_f32_le(file, &mut meta_f32[64..64 + signs_len])?;
            if meta_f32[64..64 + signs_len].iter().any(|x| !x.is_finite()) {
                return Err(invalid(format!("PLT1 Metal: non-finite {signs_name}")));
            }
        }
        meta_f32[64 + signs_len..].copy_from_slice(&scales);

        let meta_bytes = unsafe {
            std::slice::from_raw_parts(meta_f32.as_ptr().cast::<u8>(), meta_f32.len() * 4)
        };
        let meta = upload_bytes(device, meta_bytes);

        Ok(Plt1MtlTensor {
            tiles,
            meta,
            rows: desc.rows,
            cols: desc.cols,
            pair_bits: desc.pair_bits,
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
                load_hyb(&mut file, &format!("blk.{l}.ffn_gate_exps.weight"), true)?,
                load_hyb(&mut file, &format!("blk.{l}.ffn_up_exps.weight"), true)?,
                load_hyb(&mut file, &format!("blk.{l}.ffn_down_exps.weight"), true)?,
            )
        } else {
            (
                load_hyb(&mut file, &format!("blk.{l}.ffn_gate.weight"), false)?,
                load_hyb(&mut file, &format!("blk.{l}.ffn_up.weight"), false)?,
                load_hyb(&mut file, &format!("blk.{l}.ffn_down.weight"), false)?,
            )
        };
        layers.push(Plt1MtlLayer {
            q: load_hyb(&mut file, &format!("blk.{l}.attn_q.weight"), false)?,
            k: load_hyb(&mut file, &format!("blk.{l}.attn_k.weight"), false)?,
            v: load_hyb(&mut file, &format!("blk.{l}.attn_v.weight"), false)?,
            o: load_hyb(&mut file, &format!("blk.{l}.attn_output.weight"), false)?,
            gate,
            up,
            down,
        });
    }

    Ok((
        Plt1MtlRuntime {
            layers,
            r1_signs,
            state_bits,
        },
        r1_host,
        folded_rmsnorm,
    ))
}

fn greedy(logits: &[f32]) -> Result<i32> {
    if logits.is_empty() || logits.iter().any(|x| !x.is_finite()) {
        return Err(failure("invalid logits"));
    }
    let mut best = 0;
    for (i, &value) in logits.iter().enumerate().skip(1) {
        if value > logits[best] {
            best = i;
        }
    }
    Ok(best as i32)
}

pub fn open_backend(
    path: &Path,
    config: &Config,
    options: MetalOptions,
) -> Result<Box<dyn Backend>> {
    Ok(Box::new(MetalBackend::open(path, config, options)?))
}

impl MetalBackend {
    pub fn open(path: &Path, config: &Config, options: MetalOptions) -> Result<Self> {
        config.validate()?;
        if options.memory_limit_bytes == 0 || config.context_tokens > 65535 {
            return Err(invalid(
                "Metal requires a positive device budget and context <= 65535",
            ));
        }
        crate::plt1::reject_plt2_for_backend(path, "metal")?;
        let is_plt1 = crate::plt1::is_plt1_file(path);
        let all = MtlDevice::all();
        let device = if options.device == 0 {
            MtlDevice::system_default()
                .or_else(|| all.into_iter().next())
                .ok_or_else(|| failure("no Metal GPU device found"))?
        } else {
            all.into_iter()
                .nth(options.device)
                .ok_or_else(|| failure(format!("Metal device index {} out of range", options.device)))?
        };
        let device_name = device.name().to_owned();

        let mut raw = Weights::open_deferred(path, config)?;
        if raw.position_embedding.is_some()
            || raw.embedding_norm.is_some()
            || raw.output_norm_bias.is_some()
            || raw.layers.iter().any(|l| l.affine.is_some() || l.gate.is_none())
        {
            return Err(invalid(format!(
                "Metal backend does not yet support {} architecture",
                raw.spec.info.architecture
            )));
        }
        if raw.spec.dim > 256 {
            return Err(invalid(format!(
                "Metal backend requires head_dim <= 256, got {}",
                raw.spec.dim
            )));
        }
        raw.spec.info.backend = format!("metal ({device_name})");

        let library = device
            .new_library_with_source(SHADER_SOURCE, &CompileOptions::new())
            .map_err(|e| failure(format!("MSL compile error: {e}")))?;
        let mut pipelines = HashMap::with_capacity(ENTRY_POINTS.len());
        for &name in ENTRY_POINTS {
            let func = library
                .get_function(name, None)
                .map_err(|e| failure(format!("MSL function {name}: {e}")))?;
            let state = device
                .new_compute_pipeline_state_with_function(&func)
                .map_err(|e| failure(format!("Metal pipeline {name}: {e}")))?;
            pipelines.insert(name, state);
        }
        let queue = device.new_command_queue();

        let mut weights_bytes = 0u64;
        let plt1 = if is_plt1 {
            let (rt, r1_host, folded_rmsnorm) =
                open_plt1_streaming(path, &device, raw.spec.experts)?;
            if rt.layers.len() != raw.layers.len() {
                return Err(invalid(format!(
                    "PLT1 has {} layers but target model has {}",
                    rt.layers.len(),
                    raw.layers.len()
                )));
            }
            if rt.r1_signs.is_some() && raw.spec.width % 256 != 0 {
                return Err(invalid(format!(
                    "PLT1 Metal requires width multiple of 256, got {}",
                    raw.spec.width
                )));
            }
            if folded_rmsnorm {
                let width = raw.spec.width;
                for layer in &mut raw.layers {
                    if let (Some(router), Some(ffn_norm), Some(r1)) =
                        (&mut layer.router, &layer.ffn_norm, &r1_host)
                        && let Storage::F32(w_f32) = &mut router.storage
                    {
                        crate::cpu::plt1::fold_router_rmsnorm_r1(
                            w_f32.as_mut_slice(),
                            ffn_norm.floats(),
                            r1,
                            width,
                        );
                    }
                    if let Some(n) = &mut layer.norm
                        && let Storage::F32(vals) = &mut n.storage
                    {
                        vals.fill(1.0f32);
                    }
                    if let Some(n) = &mut layer.ffn_norm
                        && let Storage::F32(vals) = &mut n.storage
                    {
                        vals.fill(1.0f32);
                    }
                }
            }
            if !raw.spec.info.tensor_types.iter().any(|t| t == "HYB_Q5") {
                raw.spec.info.tensor_types.push("HYB_Q5".to_owned());
                raw.spec.info.tensor_types.sort();
            }
            weights_bytes += rt.allocated_bytes();
            Some(rt)
        } else {
            None
        };

        let mut weights = raw.map(|t| {
            let dt = upload_tensor(&device, t)?;
            weights_bytes += dt.buf.length();
            Ok(dt)
        })?;

        let s = &weights.spec;
        let alloc_f32 = |n: usize| alloc_shared(&device, (n as u64) * 4);
        let qw = s.heads * s.dim;
        let kw = s.kv_heads * s.dim;
        let batch_cap = if s.experts == 0 {
            (s.info.batch_tokens as usize).clamp(1, 64)
        } else {
            1
        };
        let work = Workspace {
            x: alloc_f32(s.width * batch_cap),
            normalized: alloc_f32(s.width * batch_cap),
            q: alloc_f32(qw * batch_cap),
            k: alloc_f32(kw * batch_cap),
            v: alloc_f32(kw * batch_cap),
            attended: alloc_f32(qw * batch_cap),
            projected: alloc_f32(s.width * batch_cap),
            gate: alloc_f32(s.used * s.hidden * batch_cap),
            up: alloc_f32(s.used * s.hidden * batch_cap),
            down: alloc_f32(s.used * s.width * batch_cap),
            router: alloc_f32(s.experts.max(1)),
            ids: alloc_shared(&device, (s.used.max(1) as u64) * 4),
            token_ids: alloc_shared(&device, (batch_cap as u64) * 4),
            probabilities: alloc_f32(s.used.max(1)),
            logits: alloc_f32(s.info.vocab_tokens as usize),
            plt1_x: if plt1.is_some() {
                alloc_f32(s.width.max(qw).max(s.used * s.hidden) * batch_cap)
            } else {
                alloc_shared(&device, 16)
            },
            dummy: alloc_shared(&device, 16),
            batch_cap,
        };
        let workspace_bytes = work.x.length()
            + work.normalized.length()
            + work.q.length()
            + work.k.length()
            + work.v.length()
            + work.attended.length()
            + work.projected.length()
            + work.gate.length()
            + work.up.length()
            + work.down.length()
            + work.router.length()
            + work.ids.length()
            + work.token_ids.length()
            + work.probabilities.length()
            + work.plt1_x.length();
        let logits_bytes = work.logits.length();

        if options.auto_context {
            let kv_bytes_per_token =
                (weights.spec.kv_heads as u64) * (weights.spec.dim as u64) * 2 * 2 * (weights.layers.len() as u64);
            let working_set = device.recommended_max_working_set_size();
            let capped = crate::engine::open::metal_auto_context_tokens(
                weights.spec.info.context_tokens,
                working_set,
                weights_bytes,
                kv_bytes_per_token,
                workspace_bytes + logits_bytes,
            );
            weights.spec.info.context_tokens = capped;
            weights.spec.info.batch_tokens = weights.spec.info.batch_tokens.min(capped);
        }
        let kv_elements = weights.spec.info.context_tokens as u64
            * weights.spec.kv_heads as u64
            * weights.spec.dim as u64;
        let kv_bytes_per_layer = kv_elements * 2;
        let kv_total_bytes = kv_bytes_per_layer * 2 * weights.layers.len() as u64;

        let mut keys = Vec::with_capacity(weights.layers.len());
        let mut values = Vec::with_capacity(weights.layers.len());
        for _ in 0..weights.layers.len() {
            keys.push(alloc_shared(&device, kv_bytes_per_layer));
            values.push(alloc_shared(&device, kv_bytes_per_layer));
        }
        let reservation = weights_bytes + kv_total_bytes + workspace_bytes + logits_bytes;
        if reservation > options.memory_limit_bytes {
            return Err(Error::Invalid(format!(
                "Metal reservation ({reservation} B) exceeds limit ({} B)",
                options.memory_limit_bytes
            )));
        }
        let memory = MemoryUsage {
            allocation_domain: "metal",
            weights_allocated_bytes: weights_bytes,
            kv_allocated_bytes: kv_total_bytes,
            kv_live_bytes: 0,
            workspace_allocated_bytes: workspace_bytes,
            logits_allocated_bytes: logits_bytes,
            token_state_allocated_bytes: 0,
            prefix_capacity_bytes: 0,
            prefix_allocated_bytes: 0,
            worker_scratch_bound_bytes: 0,
            numerical_reservation_bytes: reservation,
        };
        let vocab = weights.spec.info.vocab_tokens as usize;
        let moe_caches = (0..weights.layers.len()).map(|_| None).collect();
        Ok(Self {
            _device: device,
            queue,
            pipelines,
            weights,
            moe_caches,
            plt1,
            keys,
            values,
            work,
            logits: vec![0.0; vocab],
            state: State::default(),
            memory,
        })
    }

    fn dispatch(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        name: &str,
        bufs: [&Buffer; 6],
        params: PushParams,
        grid: (u32, u32, u32),
    ) {
        let pipe = &self.pipelines[name];
        enc.set_compute_pipeline_state(pipe);
        for (i, buf) in bufs.iter().enumerate() {
            enc.set_buffer(i as u64, Some(buf), 0);
        }
        enc.set_bytes(
            6,
            std::mem::size_of::<PushParams>() as u64,
            (&params as *const PushParams).cast(),
        );
        enc.dispatch_thread_groups(
            MTLSize::new(u64::from(grid.0), u64::from(grid.1), u64::from(grid.2)),
            MTLSize::new(256, 1, 1),
        );
    }

    fn dispatch_plt1_r1(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        name: &str,
        r1_signs: &Buffer,
        width: u32,
        tokens: u32,
    ) {
        let dummy = &self.work.dummy;
        let chunks = width / 256;
        self.dispatch(
            enc,
            name,
            [dummy, r1_signs, dummy, &self.work.x, dummy, dummy],
            PushParams {
                p: [chunks, 0, 0, 0, 0, 0, 0, 0],
                f: [0.0; 4],
            },
            (chunks * tokens, 1, 1),
        );
    }

    fn dispatch_plt1_matvec(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        pt: &Plt1MtlTensor,
        state_bits: u32,
        x_in: &Buffer,
        out: &Buffer,
        num_sel: u32,
        moe: bool,
        x_per_sel: bool,
        already_prepped: bool,
    ) {
        let dummy = &self.work.dummy;
        let actual_x = if !pt.skip_in && !already_prepped {
            let chunks = pt.cols / 256;
            let items = if x_per_sel { num_sel } else { 1 };
            self.dispatch(
                enc,
                "plt1_prep_input",
                [dummy, x_in, &pt.meta, &self.work.plt1_x, dummy, dummy],
                PushParams {
                    p: [chunks, pt.col_signs_off(), 0, 0, 0, 0, 0, 0],
                    f: [0.0; 4],
                },
                (chunks * items, 1, 1),
            );
            &self.work.plt1_x
        } else {
            x_in
        };
        let cfg = u32::from(pt.pair_bits)
            | (state_bits << 8)
            | (u32::from(pt.skip_out) << 16)
            | (u32::from(moe) << 17)
            | (u32::from(x_per_sel) << 18);
        self.dispatch(
            enc,
            "plt1_hyb_matmul",
            [&pt.tiles, actual_x, &pt.meta, out, dummy, &self.work.ids],
            PushParams {
                p: [pt.rows, pt.cols, cfg, pt.cols >> 4, 1, 0, 0, 0],
                f: [0.0; 4],
            },
            (pt.rows.div_ceil(256), num_sel, 1),
        );
    }

    fn dispatch_plt1_matmul_batch(
        &self,
        enc: &metal::ComputeCommandEncoderRef,
        pt: &Plt1MtlTensor,
        state_bits: u32,
        x_in: &Buffer,
        out: &Buffer,
        tokens: u32,
        already_prepped: bool,
    ) {
        let dummy = &self.work.dummy;
        let actual_x = if !pt.skip_in && !already_prepped {
            let chunks = pt.cols / 256;
            self.dispatch(
                enc,
                "plt1_prep_input",
                [dummy, x_in, &pt.meta, &self.work.plt1_x, dummy, dummy],
                PushParams {
                    p: [chunks, pt.col_signs_off(), 0, 0, 0, 0, 0, 0],
                    f: [0.0; 4],
                },
                (chunks * tokens, 1, 1),
            );
            &self.work.plt1_x
        } else {
            x_in
        };
        let cfg = u32::from(pt.pair_bits)
            | (state_bits << 8)
            | (u32::from(pt.skip_out) << 16);
        self.dispatch(
            enc,
            "plt1_hyb_matmul_batch",
            [&pt.tiles, actual_x, &pt.meta, out, dummy, dummy],
            PushParams {
                p: [pt.rows, pt.cols, cfg, tokens, 0, 0, 0, 0],
                f: [0.0; 4],
            },
            (pt.rows.div_ceil(256), tokens.div_ceil(4), 1),
        );
    }

    fn read_logits(&mut self) -> Result<()> {
        unsafe {
            let src = self.work.logits.contents().cast::<f32>();
            std::ptr::copy_nonoverlapping(src, self.logits.as_mut_ptr(), self.logits.len());
        }
        if self.logits.iter().any(|x| !x.is_finite()) {
            return Err(failure("nonfinite logits; request poisoned"));
        }
        Ok(())
    }

    fn evaluate_token(&mut self, token: i32, position: u32, compute_logits: bool) -> Result<()> {
        let s = &self.weights.spec;
        let w = s.width as u32;
        let heads = s.heads as u32;
        let kv_heads = s.kv_heads as u32;
        let dim = s.dim as u32;
        let qw = heads * dim;
        let kw = kv_heads * dim;
        let used = s.used as u32;
        let experts = s.experts as u32;
        let neox = u32::from(s.neox);
        let rotary_dim = s.rotary_dim as u32;
        let olmo2 = s.info.architecture == "olmo2";
        let olmoe = s.info.architecture == "olmoe";
        let gemma = self.weights.gemma.as_ref();
        let dummy = &self.work.dummy;

        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();

        self.dispatch(
            enc,
            "embedding",
            [&self.weights.embedding.buf, dummy, dummy, &self.work.x, dummy, dummy],
            PushParams { p: [token as u32, w, self.weights.embedding.kind, 0, 0, 0, 0, 0], f: [0.0; 4] },
            (w.div_ceil(256), 1, 1),
        );
        if gemma.is_some() {
            self.dispatch(
                enc,
                "scale_vec",
                [dummy, dummy, dummy, &self.work.x, dummy, dummy],
                PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [(s.width as f32).sqrt(), 0.0, 0.0, 0.0] },
                (w.div_ceil(256), 1, 1),
            );
        }
        if let Some(rt) = &self.plt1
            && let Some(r1) = &rt.r1_signs
        {
            self.dispatch_plt1_r1(enc, "plt1_r1_enter", r1, w, 1);
        }

        for (index, l) in self.weights.layers.iter().enumerate() {
            let plt1_layer = self.plt1.as_ref().map(|rt| (&rt.layers[index], rt.state_bits));
            let gemma_attn = gemma.map(|g| g.attention(s, index));
            let rope_base = gemma_attn.map_or(s.rope_base, |(_, base, _)| base);

            let attn_in = if olmo2 {
                &self.work.x
            } else if let Some(norm) = &l.norm {
                self.dispatch(
                    enc,
                    "rmsnorm",
                    [&norm.buf, &self.work.x, dummy, &self.work.normalized, dummy, dummy],
                    PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                    (1, 1, 1),
                );
                &self.work.normalized
            } else {
                &self.work.x
            };

            if let Some((pl, state_bits)) = plt1_layer {
                for (pt, out) in [(&pl.q, &self.work.q), (&pl.k, &self.work.k), (&pl.v, &self.work.v)] {
                    self.dispatch_plt1_matvec(enc, pt, state_bits, attn_in, out, 1, false, false, false);
                }
            } else {
                for (tensor, out) in [(&l.q, &self.work.q), (&l.k, &self.work.k), (&l.v, &self.work.v)] {
                    self.dispatch(
                        enc,
                        "matvec",
                        [&tensor.buf, attn_in, dummy, out, dummy, &self.work.ids],
                        PushParams { p: [tensor.kind, tensor.width, tensor.rows, 0, 0, 0, 0, 0], f: [0.0; 4] },
                        (tensor.rows.div_ceil(8), 1, 1),
                    );
                }
            }
            if let Some(biases) = &l.qkv_bias {
                for (out, bias) in [(&self.work.q, &biases[0]), (&self.work.k, &biases[1]), (&self.work.v, &biases[2])] {
                    self.dispatch(
                        enc,
                        "add_row_bias",
                        [&bias.buf, dummy, dummy, out, dummy, dummy],
                        PushParams { p: [bias.width, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                        (bias.width.div_ceil(256), 1, 1),
                    );
                }
            }

            let factors_buf = self.weights.rope_factors.as_ref().map_or(dummy, |f| &f.buf);
            let has_factors = u32::from(self.weights.rope_factors.is_some());
            for (norm, vec_buf, size) in [(&l.q_norm, &self.work.q, qw), (&l.k_norm, &self.work.k, kw)] {
                if let Some(norm) = norm {
                    let norm_w = if olmo2 || olmoe { size } else { dim };
                    self.dispatch(
                        enc,
                        "head_norm",
                        [&norm.buf, dummy, dummy, vec_buf, dummy, dummy],
                        PushParams { p: [norm_w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                        (size / norm_w, 1, 1),
                    );
                }
                let pairs = (size / dim) * (rotary_dim / 2);
                self.dispatch(
                    enc,
                    "rotary",
                    [dummy, dummy, factors_buf, vec_buf, dummy, dummy],
                    PushParams {
                        p: [size, dim, position, neox, rotary_dim, has_factors, 0, 0],
                        f: [rope_base, s.rope_attn_factor, 0.0, 0.0],
                    },
                    (pairs.div_ceil(256), 1, 1),
                );
            }

            self.dispatch(
                enc,
                "cache_kv",
                [dummy, &self.work.k, &self.work.v, &self.keys[index], &self.values[index], dummy],
                PushParams { p: [kw, position, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                (kw.div_ceil(256), 1, 1),
            );

            let (window, scale, softcap) = match gemma_attn {
                Some((win, _, sc)) => (win as u32, sc, gemma.unwrap().attention_softcap),
                None => (0u32, (s.dim as f32).sqrt().recip(), 0.0f32),
            };
            self.dispatch(
                enc,
                "attention",
                [&self.values[index], &self.work.q, &self.keys[index], &self.work.attended, dummy, dummy],
                PushParams {
                    p: [dim, heads, kv_heads, position + 1, window, 0, 0, 0],
                    f: [scale, softcap, 0.0, 0.0],
                },
                (heads, 1, 1),
            );

            if let Some((pl, state_bits)) = plt1_layer {
                self.dispatch_plt1_matvec(
                    enc,
                    &pl.o,
                    state_bits,
                    &self.work.attended,
                    &self.work.projected,
                    1,
                    false,
                    false,
                    false,
                );
            } else {
                self.dispatch(
                    enc,
                    "matvec",
                    [&l.output.buf, &self.work.attended, dummy, &self.work.projected, dummy, &self.work.ids],
                    PushParams { p: [l.output.kind, l.output.width, l.output.rows, 0, 0, 0, 0, 0], f: [0.0; 4] },
                    (l.output.rows.div_ceil(8), 1, 1),
                );
            }

            if let Some([post_attn, _]) = &l.post_norms {
                self.dispatch(
                    enc,
                    "rmsnorm",
                    [&post_attn.buf, &self.work.projected, dummy, &self.work.normalized, dummy, dummy],
                    PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                    (1, 1, 1),
                );
                self.dispatch(
                    enc,
                    "residual",
                    [dummy, &self.work.normalized, dummy, &self.work.x, dummy, dummy],
                    PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                    (w.div_ceil(256), 1, 1),
                );
            } else if olmo2 {
                if let Some(norm) = &l.norm {
                    self.dispatch(
                        enc,
                        "rmsnorm",
                        [&norm.buf, &self.work.projected, dummy, &self.work.normalized, dummy, dummy],
                        PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                        (1, 1, 1),
                    );
                    self.dispatch(
                        enc,
                        "residual",
                        [dummy, &self.work.normalized, dummy, &self.work.x, dummy, dummy],
                        PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                        (w.div_ceil(256), 1, 1),
                    );
                }
            } else {
                self.dispatch(
                    enc,
                    "residual",
                    [dummy, &self.work.projected, dummy, &self.work.x, dummy, dummy],
                    PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                    (w.div_ceil(256), 1, 1),
                );
            }

            let ffn_in = if olmo2 {
                &self.work.x
            } else if let Some(ffn_norm) = &l.ffn_norm {
                self.dispatch(
                    enc,
                    "rmsnorm",
                    [&ffn_norm.buf, &self.work.x, dummy, &self.work.normalized, dummy, dummy],
                    PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                    (1, 1, 1),
                );
                &self.work.normalized
            } else {
                &self.work.x
            };

            let moe = u32::from(l.router.is_some());
            if let Some(router_t) = &l.router {
                self.dispatch(
                    enc,
                    "matvec",
                    [&router_t.buf, ffn_in, dummy, &self.work.router, dummy, &self.work.ids],
                    PushParams { p: [router_t.kind, router_t.width, router_t.rows, 0, 0, 0, 0, 0], f: [0.0; 4] },
                    (router_t.rows.div_ceil(8), 1, 1),
                );
                self.dispatch(
                    enc,
                    "router",
                    [dummy, &self.work.router, dummy, &self.work.probabilities, dummy, &self.work.ids],
                    PushParams { p: [experts, used, u32::from(olmoe), 0, 0, 0, 0, 0], f: [0.0; 4] },
                    (1, 1, 1),
                );
            }

            let act_count = (s.hidden * s.used) as u32;
            if let Some((pl, state_bits)) = plt1_layer {
                self.dispatch_plt1_matvec(enc, &pl.gate, state_bits, ffn_in, &self.work.gate, used, moe != 0, false, false);
                self.dispatch_plt1_matvec(enc, &pl.up, state_bits, ffn_in, &self.work.up, used, moe != 0, false, false);
                if !pl.down.skip_in {
                    let chunks = pl.down.cols / 256;
                    self.dispatch(
                        enc,
                        "plt1_swiglu_prep",
                        [dummy, &self.work.gate, &pl.down.meta, &self.work.plt1_x, &self.work.up, dummy],
                        PushParams { p: [chunks, pl.down.col_signs_off(), u32::from(gemma.is_some()), 0, 0, 0, 0, 0], f: [0.0; 4] },
                        (chunks * used, 1, 1),
                    );
                    self.dispatch_plt1_matvec(enc, &pl.down, state_bits, &self.work.plt1_x, &self.work.down, used, moe != 0, true, true);
                } else {
                    self.dispatch(
                        enc,
                        "swiglu",
                        [dummy, &self.work.up, dummy, &self.work.gate, dummy, dummy],
                        PushParams { p: [act_count, u32::from(gemma.is_some()), 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                        (act_count.div_ceil(256), 1, 1),
                    );
                    self.dispatch_plt1_matvec(enc, &pl.down, state_bits, &self.work.gate, &self.work.down, used, moe != 0, true, true);
                }
            } else {
                let gate = l.gate.as_ref().unwrap();
                self.dispatch(
                    enc,
                    "matvec",
                    [&gate.buf, ffn_in, dummy, &self.work.gate, dummy, &self.work.ids],
                    PushParams { p: [gate.kind, gate.width, gate.rows, moe, 0, 0, 0, 0], f: [0.0; 4] },
                    (gate.rows.div_ceil(8), used, 1),
                );
                self.dispatch(
                    enc,
                    "matvec",
                    [&l.up.buf, ffn_in, dummy, &self.work.up, dummy, &self.work.ids],
                    PushParams { p: [l.up.kind, l.up.width, l.up.rows, moe, 0, 0, 0, 0], f: [0.0; 4] },
                    (l.up.rows.div_ceil(8), used, 1),
                );
                self.dispatch(
                    enc,
                    "swiglu",
                    [dummy, &self.work.up, dummy, &self.work.gate, dummy, dummy],
                    PushParams { p: [act_count, u32::from(gemma.is_some()), 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                    (act_count.div_ceil(256), 1, 1),
                );
                self.dispatch(
                    enc,
                    "matvec",
                    [&l.down.buf, &self.work.gate, dummy, &self.work.down, dummy, &self.work.ids],
                    PushParams { p: [l.down.kind, l.down.width, l.down.rows, moe, 1, 0, 0, 0], f: [0.0; 4] },
                    (l.down.rows.div_ceil(8), used, 1),
                );
            }

            if moe != 0 {
                self.dispatch(
                    enc,
                    "combine_experts",
                    [dummy, &self.work.down, &self.work.probabilities, &self.work.x, dummy, dummy],
                    PushParams { p: [w, used, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                    (w.div_ceil(256), 1, 1),
                );
            } else if let Some([_, post_ffn]) = &l.post_norms {
                self.dispatch(
                    enc,
                    "rmsnorm",
                    [&post_ffn.buf, &self.work.down, dummy, &self.work.normalized, dummy, dummy],
                    PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                    (1, 1, 1),
                );
                self.dispatch(
                    enc,
                    "residual",
                    [dummy, &self.work.normalized, dummy, &self.work.x, dummy, dummy],
                    PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                    (w.div_ceil(256), 1, 1),
                );
            } else if olmo2 {
                if let Some(ffn_norm) = &l.ffn_norm {
                    self.dispatch(
                        enc,
                        "rmsnorm",
                        [&ffn_norm.buf, &self.work.down, dummy, &self.work.normalized, dummy, dummy],
                        PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                        (1, 1, 1),
                    );
                    self.dispatch(
                        enc,
                        "residual",
                        [dummy, &self.work.normalized, dummy, &self.work.x, dummy, dummy],
                        PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                        (w.div_ceil(256), 1, 1),
                    );
                }
            } else {
                self.dispatch(
                    enc,
                    "residual",
                    [dummy, &self.work.down, dummy, &self.work.x, dummy, dummy],
                    PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                    (w.div_ceil(256), 1, 1),
                );
            }
        }

        if compute_logits {
            if let Some(rt) = &self.plt1
                && let Some(r1) = &rt.r1_signs
            {
                self.dispatch_plt1_r1(enc, "plt1_r1_exit", r1, w, 1);
            }
            let final_in = if let Some(norm) = &self.weights.output_norm {
                self.dispatch(
                    enc,
                    "rmsnorm",
                    [&norm.buf, &self.work.x, dummy, &self.work.normalized, dummy, dummy],
                    PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                    (1, 1, 1),
                );
                &self.work.normalized
            } else {
                &self.work.x
            };
            let head = self.weights.output.as_ref().unwrap_or(&self.weights.embedding);
            self.dispatch(
                enc,
                "matvec",
                [&head.buf, final_in, dummy, &self.work.logits, dummy, &self.work.ids],
                PushParams { p: [head.kind, head.width, head.rows, 0, 0, 0, 0, 0], f: [0.0; 4] },
                (head.rows.div_ceil(8), 1, 1),
            );
            if let Some(gemma) = gemma
                && gemma.final_softcap > 0.0
            {
                let vocab = head.rows;
                self.dispatch(
                    enc,
                    "softcap",
                    [dummy, dummy, dummy, &self.work.logits, dummy, dummy],
                    PushParams { p: [vocab, 0, 0, 0, 0, 0, 0, 0], f: [gemma.final_softcap, 0.0, 0.0, 0.0] },
                    (vocab.div_ceil(256), 1, 1),
                );
            }
        }

        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        if compute_logits {
            self.read_logits()?;
        }
        Ok(())
    }

    fn evaluate_batch(&mut self, tokens: &[i32], position: u32, compute_logits: bool) -> Result<()> {
        let n = tokens.len() as u32;
        unsafe {
            let dst = self.work.token_ids.contents().cast::<i32>();
            std::ptr::copy_nonoverlapping(tokens.as_ptr(), dst, tokens.len());
        }
        let s = &self.weights.spec;
        let w = s.width as u32;
        let heads = s.heads as u32;
        let kv_heads = s.kv_heads as u32;
        let dim = s.dim as u32;
        let qw = heads * dim;
        let kw = kv_heads * dim;
        let neox = u32::from(s.neox);
        let rotary_dim = s.rotary_dim as u32;
        let olmo2 = s.info.architecture == "olmo2";
        let gemma = self.weights.gemma.as_ref();
        let dummy = &self.work.dummy;
        let t_tiles = n.div_ceil(4);

        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();

        self.dispatch(
            enc,
            "embedding_batch",
            [&self.weights.embedding.buf, dummy, dummy, &self.work.x, dummy, &self.work.token_ids],
            PushParams { p: [w, self.weights.embedding.kind, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
            (w.div_ceil(256), n, 1),
        );
        if gemma.is_some() {
            let nw = n * w;
            self.dispatch(
                enc,
                "scale_vec",
                [dummy, dummy, dummy, &self.work.x, dummy, dummy],
                PushParams { p: [nw, 0, 0, 0, 0, 0, 0, 0], f: [(s.width as f32).sqrt(), 0.0, 0.0, 0.0] },
                (nw.div_ceil(256), 1, 1),
            );
        }
        if let Some(rt) = &self.plt1
            && let Some(r1) = &rt.r1_signs
        {
            self.dispatch_plt1_r1(enc, "plt1_r1_enter", r1, w, n);
        }

        for (index, l) in self.weights.layers.iter().enumerate() {
            let plt1_layer = self.plt1.as_ref().map(|rt| (&rt.layers[index], rt.state_bits));
            let gemma_attn = gemma.map(|g| g.attention(s, index));
            let rope_base = gemma_attn.map_or(s.rope_base, |(_, base, _)| base);

            let attn_in = if olmo2 {
                &self.work.x
            } else if let Some(norm) = &l.norm {
                self.dispatch(
                    enc,
                    "rmsnorm_batch",
                    [&norm.buf, &self.work.x, dummy, &self.work.normalized, dummy, dummy],
                    PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                    (n, 1, 1),
                );
                &self.work.normalized
            } else {
                &self.work.x
            };

            if let Some((pl, state_bits)) = plt1_layer {
                for (pt, out) in [(&pl.q, &self.work.q), (&pl.k, &self.work.k), (&pl.v, &self.work.v)] {
                    self.dispatch_plt1_matmul_batch(enc, pt, state_bits, attn_in, out, n, false);
                }
            } else {
                for (tensor, out) in [(&l.q, &self.work.q), (&l.k, &self.work.k), (&l.v, &self.work.v)] {
                    self.dispatch(
                        enc,
                        "matmul_batch",
                        [&tensor.buf, attn_in, dummy, out, dummy, dummy],
                        PushParams { p: [tensor.kind, tensor.width, tensor.rows, n, 0, 0, 0, 0], f: [0.0; 4] },
                        (tensor.rows.div_ceil(8), t_tiles, 1),
                    );
                }
            }
            if let Some(biases) = &l.qkv_bias {
                for (out, bias) in [(&self.work.q, &biases[0]), (&self.work.k, &biases[1]), (&self.work.v, &biases[2])] {
                    self.dispatch(
                        enc,
                        "add_row_bias_batch",
                        [&bias.buf, dummy, dummy, out, dummy, dummy],
                        PushParams { p: [bias.width, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                        (bias.width.div_ceil(256), n, 1),
                    );
                }
            }

            let factors_buf = self.weights.rope_factors.as_ref().map_or(dummy, |f| &f.buf);
            let has_factors = u32::from(self.weights.rope_factors.is_some());
            for (norm, vec_buf, size) in [(&l.q_norm, &self.work.q, qw), (&l.k_norm, &self.work.k, kw)] {
                if let Some(norm) = norm {
                    let norm_w = if olmo2 { size } else { dim };
                    self.dispatch(
                        enc,
                        "head_norm_batch",
                        [&norm.buf, dummy, dummy, vec_buf, dummy, dummy],
                        PushParams { p: [norm_w, size, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                        (size / norm_w, n, 1),
                    );
                }
                let pairs = (size / dim) * (rotary_dim / 2);
                self.dispatch(
                    enc,
                    "rotary_batch",
                    [dummy, dummy, factors_buf, vec_buf, dummy, dummy],
                    PushParams {
                        p: [size, dim, position, neox, rotary_dim, has_factors, 0, 0],
                        f: [rope_base, s.rope_attn_factor, 0.0, 0.0],
                    },
                    (pairs.div_ceil(256), n, 1),
                );
            }

            self.dispatch(
                enc,
                "cache_kv_batch",
                [dummy, &self.work.k, &self.work.v, &self.keys[index], &self.values[index], dummy],
                PushParams { p: [kw, position, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                (kw.div_ceil(256), n, 1),
            );

            let (window, scale, softcap) = match gemma_attn {
                Some((win, _, sc)) => (win as u32, sc, gemma.unwrap().attention_softcap),
                None => (0u32, (s.dim as f32).sqrt().recip(), 0.0f32),
            };
            self.dispatch(
                enc,
                "attention_batch",
                [&self.values[index], &self.work.q, &self.keys[index], &self.work.attended, dummy, dummy],
                PushParams {
                    p: [dim, heads, kv_heads, position + 1, window, 0, 0, 0],
                    f: [scale, softcap, 0.0, 0.0],
                },
                (heads, n, 1),
            );

            if let Some((pl, state_bits)) = plt1_layer {
                self.dispatch_plt1_matmul_batch(
                    enc,
                    &pl.o,
                    state_bits,
                    &self.work.attended,
                    &self.work.projected,
                    n,
                    false,
                );
            } else {
                self.dispatch(
                    enc,
                    "matmul_batch",
                    [&l.output.buf, &self.work.attended, dummy, &self.work.projected, dummy, dummy],
                    PushParams { p: [l.output.kind, l.output.width, l.output.rows, n, 0, 0, 0, 0], f: [0.0; 4] },
                    (l.output.rows.div_ceil(8), t_tiles, 1),
                );
            }

            let nw = n * w;
            if let Some([post_attn, _]) = &l.post_norms {
                self.dispatch(
                    enc,
                    "rmsnorm_batch",
                    [&post_attn.buf, &self.work.projected, dummy, &self.work.normalized, dummy, dummy],
                    PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                    (n, 1, 1),
                );
                self.dispatch(
                    enc,
                    "residual",
                    [dummy, &self.work.normalized, dummy, &self.work.x, dummy, dummy],
                    PushParams { p: [nw, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                    (nw.div_ceil(256), 1, 1),
                );
            } else if olmo2 {
                if let Some(norm) = &l.norm {
                    self.dispatch(
                        enc,
                        "rmsnorm_batch",
                        [&norm.buf, &self.work.projected, dummy, &self.work.normalized, dummy, dummy],
                        PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                        (n, 1, 1),
                    );
                    self.dispatch(
                        enc,
                        "residual",
                        [dummy, &self.work.normalized, dummy, &self.work.x, dummy, dummy],
                        PushParams { p: [nw, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                        (nw.div_ceil(256), 1, 1),
                    );
                }
            } else {
                self.dispatch(
                    enc,
                    "residual",
                    [dummy, &self.work.projected, dummy, &self.work.x, dummy, dummy],
                    PushParams { p: [nw, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                    (nw.div_ceil(256), 1, 1),
                );
            }

            let ffn_in = if olmo2 {
                &self.work.x
            } else if let Some(ffn_norm) = &l.ffn_norm {
                self.dispatch(
                    enc,
                    "rmsnorm_batch",
                    [&ffn_norm.buf, &self.work.x, dummy, &self.work.normalized, dummy, dummy],
                    PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                    (n, 1, 1),
                );
                &self.work.normalized
            } else {
                &self.work.x
            };

            let act_count = n * s.hidden as u32;
            if let Some((pl, state_bits)) = plt1_layer {
                self.dispatch_plt1_matmul_batch(enc, &pl.gate, state_bits, ffn_in, &self.work.gate, n, false);
                self.dispatch_plt1_matmul_batch(enc, &pl.up, state_bits, ffn_in, &self.work.up, n, false);
                if !pl.down.skip_in {
                    let chunks = pl.down.cols / 256;
                    self.dispatch(
                        enc,
                        "plt1_swiglu_prep",
                        [dummy, &self.work.gate, &pl.down.meta, &self.work.plt1_x, &self.work.up, dummy],
                        PushParams { p: [chunks, pl.down.col_signs_off(), u32::from(gemma.is_some()), 0, 0, 0, 0, 0], f: [0.0; 4] },
                        (chunks * n, 1, 1),
                    );
                    self.dispatch_plt1_matmul_batch(enc, &pl.down, state_bits, &self.work.plt1_x, &self.work.down, n, true);
                } else {
                    self.dispatch(
                        enc,
                        "swiglu",
                        [dummy, &self.work.up, dummy, &self.work.gate, dummy, dummy],
                        PushParams { p: [act_count, u32::from(gemma.is_some()), 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                        (act_count.div_ceil(256), 1, 1),
                    );
                    self.dispatch_plt1_matmul_batch(enc, &pl.down, state_bits, &self.work.gate, &self.work.down, n, true);
                }
            } else {
                let gate = l.gate.as_ref().unwrap();
                self.dispatch(
                    enc,
                    "matmul_batch",
                    [&gate.buf, ffn_in, dummy, &self.work.gate, dummy, dummy],
                    PushParams { p: [gate.kind, gate.width, gate.rows, n, 0, 0, 0, 0], f: [0.0; 4] },
                    (gate.rows.div_ceil(8), t_tiles, 1),
                );
                self.dispatch(
                    enc,
                    "matmul_batch",
                    [&l.up.buf, ffn_in, dummy, &self.work.up, dummy, dummy],
                    PushParams { p: [l.up.kind, l.up.width, l.up.rows, n, 0, 0, 0, 0], f: [0.0; 4] },
                    (l.up.rows.div_ceil(8), t_tiles, 1),
                );
                self.dispatch(
                    enc,
                    "swiglu",
                    [dummy, &self.work.up, dummy, &self.work.gate, dummy, dummy],
                    PushParams { p: [act_count, u32::from(gemma.is_some()), 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                    (act_count.div_ceil(256), 1, 1),
                );
                self.dispatch(
                    enc,
                    "matmul_batch",
                    [&l.down.buf, &self.work.gate, dummy, &self.work.down, dummy, dummy],
                    PushParams { p: [l.down.kind, l.down.width, l.down.rows, n, 0, 0, 0, 0], f: [0.0; 4] },
                    (l.down.rows.div_ceil(8), t_tiles, 1),
                );
            }

            if let Some([_, post_ffn]) = &l.post_norms {
                self.dispatch(
                    enc,
                    "rmsnorm_batch",
                    [&post_ffn.buf, &self.work.down, dummy, &self.work.normalized, dummy, dummy],
                    PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                    (n, 1, 1),
                );
                self.dispatch(
                    enc,
                    "residual",
                    [dummy, &self.work.normalized, dummy, &self.work.x, dummy, dummy],
                    PushParams { p: [nw, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                    (nw.div_ceil(256), 1, 1),
                );
            } else if olmo2 {
                if let Some(ffn_norm) = &l.ffn_norm {
                    self.dispatch(
                        enc,
                        "rmsnorm_batch",
                        [&ffn_norm.buf, &self.work.down, dummy, &self.work.normalized, dummy, dummy],
                        PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                        (n, 1, 1),
                    );
                    self.dispatch(
                        enc,
                        "residual",
                        [dummy, &self.work.normalized, dummy, &self.work.x, dummy, dummy],
                        PushParams { p: [nw, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                        (nw.div_ceil(256), 1, 1),
                    );
                }
            } else {
                self.dispatch(
                    enc,
                    "residual",
                    [dummy, &self.work.down, dummy, &self.work.x, dummy, dummy],
                    PushParams { p: [nw, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                    (nw.div_ceil(256), 1, 1),
                );
            }
        }

        if compute_logits {
            self.dispatch(
                enc,
                "copy_last_token",
                [dummy, &self.work.x, dummy, &self.work.projected, dummy, dummy],
                PushParams { p: [w, n - 1, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                (w.div_ceil(256), 1, 1),
            );
            if let Some(rt) = &self.plt1
                && let Some(r1) = &rt.r1_signs
            {
                let chunks = w / 256;
                self.dispatch(
                    enc,
                    "plt1_r1_exit",
                    [dummy, r1, dummy, &self.work.projected, dummy, dummy],
                    PushParams { p: [chunks, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                    (chunks, 1, 1),
                );
            }
            let final_in = if let Some(norm) = &self.weights.output_norm {
                self.dispatch(
                    enc,
                    "rmsnorm",
                    [&norm.buf, &self.work.projected, dummy, &self.work.normalized, dummy, dummy],
                    PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                    (1, 1, 1),
                );
                &self.work.normalized
            } else {
                &self.work.projected
            };
            let head = self.weights.output.as_ref().unwrap_or(&self.weights.embedding);
            self.dispatch(
                enc,
                "matvec",
                [&head.buf, final_in, dummy, &self.work.logits, dummy, &self.work.ids],
                PushParams { p: [head.kind, head.width, head.rows, 0, 0, 0, 0, 0], f: [0.0; 4] },
                (head.rows.div_ceil(8), 1, 1),
            );
            if let Some(gemma) = gemma
                && gemma.final_softcap > 0.0
            {
                let vocab = head.rows;
                self.dispatch(
                    enc,
                    "softcap",
                    [dummy, dummy, dummy, &self.work.logits, dummy, dummy],
                    PushParams { p: [vocab, 0, 0, 0, 0, 0, 0, 0], f: [gemma.final_softcap, 0.0, 0.0, 0.0] },
                    (vocab.div_ceil(256), 1, 1),
                );
            }
        }

        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        if compute_logits {
            self.read_logits()?;
        }
        Ok(())
    }
}

impl Backend for MetalBackend {
    fn info(&self) -> &ModelInfo {
        &self.weights.spec.info
    }

    fn logits(&self) -> Result<&[f32]> {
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

    fn reset(&mut self) -> Result<()> {
        self.state = State::default();
        Ok(())
    }

    fn evaluate(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.state.begin(tokens, position, &self.weights.spec.info)?;
        let cap = self.work.batch_cap;
        if tokens.len() > 1 && cap > 1 {
            let mut offset = 0usize;
            while offset < tokens.len() {
                let end = (offset + cap).min(tokens.len());
                let last = end == tokens.len();
                self.evaluate_batch(&tokens[offset..end], position + offset as u32, last)?;
                offset = end;
            }
        } else {
            for (i, &token) in tokens.iter().enumerate() {
                let last = i + 1 == tokens.len();
                self.evaluate_token(token, position + i as u32, last)?;
            }
        }
        self.state.finish(tokens.len());
        Ok(())
    }

    fn sample_greedy(&mut self) -> Result<i32> {
        greedy(self.logits()?)
    }

    fn is_eog(&self, token: i32) -> bool {
        self.weights.spec.eog.contains(&token)
    }

    fn memory_usage(&self) -> Option<MemoryUsage> {
        let mut usage = self.memory.clone();
        usage.kv_live_bytes = self.state.position as u64
            * self.weights.spec.kv_heads as u64
            * self.weights.spec.dim as u64
            * self.weights.layers.len() as u64
            * 8;
        Some(usage)
    }
}
