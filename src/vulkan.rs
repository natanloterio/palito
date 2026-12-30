//! Native Vulkan compute backend (`--features vulkan`, `--backend vulkan`).
//!
//! Uses `ash` (dynamic `libvulkan` loading, no build-time Vulkan SDK) and `naga`
//! (in-process WGSL -> SPIR-V compilation) to run all 14 GGUF formats and native
//! `.palito` (`PLT1 HYB Q=5`) bundles on AMD, Intel, and NVIDIA GPUs across
//! Linux and Windows.

mod device;
mod pipeline;

use crate::{
    Config, Error, Result,
    backend::{Backend, MemoryUsage, ModelInfo},
    gguf::{Storage, Tensor},
    plt1::{Codec, Plt1Index, SectionKind, flags, tensor_flags},
    transformer::{Weights, invalid},
};
use device::{Buffer, MappedBuffer, VkContext, failure};
use half::f16;
use pipeline::{Pipelines, PushParams};
use serde::Serialize;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

/// Bounded 8 MiB streaming upload staging buffer (host scratch + mapped transfer buffer).
const UPLOAD_STAGING_BYTES: usize = 8 << 20;
const MAX_ATTN_SPLITS: usize = 32;
const MAX_PLT1_SPLITS: usize = 16;

#[derive(Clone, Debug, Serialize)]
pub struct VulkanOptions {
    pub device: usize,
    pub memory_limit_bytes: u64,
}

impl Default for VulkanOptions {
    fn default() -> Self {
        Self {
            device: 0,
            memory_limit_bytes: u64::MAX,
        }
    }
}

struct DeviceTensor {
    buf: Buffer,
    kind: u32,
    width: u32,
    rows: u32,
}

struct Plt1VkTensor {
    tiles: Buffer,
    /// Packed `[lut_f32(64), row_signs(rows), col_signs(cols), scales(experts_or_1)]`.
    meta: Buffer,
    rows: u32,
    cols: u32,
    pair_bits: u8,
    skip_in: bool,
    skip_out: bool,
}

impl Plt1VkTensor {
    fn allocated_bytes(&self) -> u64 {
        self.tiles.size + self.meta.size
    }

    #[inline]
    fn col_signs_off(&self) -> u32 {
        64 + self.rows
    }
}

struct Plt1VkLayer {
    q: Plt1VkTensor,
    k: Plt1VkTensor,
    v: Plt1VkTensor,
    o: Plt1VkTensor,
    gate: Plt1VkTensor,
    up: Plt1VkTensor,
    down: Plt1VkTensor,
    moe_ffn: bool,
}

impl Plt1VkLayer {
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

struct Plt1VkRuntime {
    layers: Vec<Plt1VkLayer>,
    r1_signs: Option<Buffer>,
    state_bits: u32,
}

impl Plt1VkRuntime {
    fn allocated_bytes(&self) -> u64 {
        self.layers
            .iter()
            .map(Plt1VkLayer::allocated_bytes)
            .sum::<u64>()
            + self.r1_signs.as_ref().map_or(0, |b| b.size)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FinalMode {
    None,
    HostLogits,
    GreedyArgmax,
    Embed,
}

#[derive(Default)]
struct State {
    position: usize,
    valid_logits: bool,
    sampled: Option<i32>,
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
        self.valid_logits = false;
        self.sampled = None;
        self.failed = true;
        Ok(())
    }

    fn finish_logits(&mut self, count: usize) {
        self.position += count;
        self.valid_logits = true;
        self.sampled = None;
        self.failed = false;
    }

    fn finish_sampled(&mut self, count: usize, token: i32) {
        self.position += count;
        self.valid_logits = false;
        self.sampled = Some(token);
        self.failed = false;
    }

    fn logits<'a>(&self, logits: &'a [f32]) -> Result<&'a [f32]> {
        if !self.valid_logits || self.failed {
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
    attn_partials: Buffer,
    projected: Buffer,
    gate: Buffer,
    up: Buffer,
    down: Buffer,
    router: Buffer,
    ids: Buffer,
    token_ids: Buffer,
    token_ids_staging: MappedBuffer,
    probabilities: Buffer,
    logits: Buffer,
    logits_staging: MappedBuffer,
    argmax_vals: Buffer,
    argmax_ids: Buffer,
    argmax_staging: MappedBuffer,
    plt1_x: Buffer,
    plt1_partials: Buffer,
    batch_cap: usize,
}

pub struct VulkanBackend {
    ctx: VkContext,
    pipelines: Pipelines,
    weights: Weights<DeviceTensor>,
    plt1: Option<Plt1VkRuntime>,
    keys: Vec<Buffer>,
    values: Vec<Buffer>,
    work: Workspace,
    logits: Vec<f32>,
    state: State,
    memory: MemoryUsage,
}

#[inline]
fn is_supported_gguf_kind(kind: u32) -> bool {
    matches!(
        kind,
        0 | 1 | 2 | 3 | 6 | 7 | 8 | 10 | 11 | 12 | 13 | 14 | 20 | 30 | 42
    )
}

fn upload_tensor_streaming(
    ctx: &VkContext,
    staging: &mut MappedBuffer,
    host_scratch: &mut [u8],
    tensor: Tensor,
) -> Result<DeviceTensor> {
    let width = u32::try_from(tensor.dims.first().copied().unwrap_or(0))
        .map_err(|_| invalid("tensor width overflow"))?;
    let rows = u32::try_from(tensor.dims.get(1).copied().unwrap_or(1))
        .map_err(|_| invalid("tensor rows overflow"))?;
    match tensor.storage {
        Storage::DeferredPacked {
            file,
            kind,
            offset,
            length,
            name,
            ..
        } => {
            if !is_supported_gguf_kind(kind) {
                return Err(invalid(format!(
                    "Vulkan backend does not support tensor kind {kind}"
                )));
            }
            let (_, block_bytes, _) = crate::gguf::layout(kind)?;
            let mut f = file
                .lock()
                .map_err(|_| failure("poisoned GGUF stream file lock"))?;
            f.seek(SeekFrom::Start(offset))?;
            let buf = ctx.upload_chunks_streaming(
                staging,
                host_scratch,
                length,
                block_bytes,
                |slice| {
                    f.read_exact(slice)?;
                    for block in slice.chunks_exact(block_bytes) {
                        if !crate::gguf::finite_packed(kind, block) {
                            return Err(Error::Invalid(format!(
                                "GGUF: non-finite weights in {name}"
                            )));
                        }
                    }
                    Ok(())
                },
            )?;
            Ok(DeviceTensor {
                buf,
                kind,
                width,
                rows,
            })
        }
        Storage::F32(v) => {
            if v.iter().any(|x| !x.is_finite()) {
                return Err(invalid("non-finite F32 tensor weights"));
            }
            #[cfg(target_endian = "little")]
            let buf = {
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        v.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(v.as_slice()),
                    )
                };
                ctx.upload_bytes_streaming(staging, bytes)?
            };
            #[cfg(target_endian = "big")]
            let buf = {
                let bytes: Vec<u8> = v.into_iter().flat_map(f32::to_le_bytes).collect();
                ctx.upload_bytes_streaming(staging, &bytes)?
            };
            Ok(DeviceTensor {
                buf,
                kind: 0,
                width,
                rows,
            })
        }
        Storage::Packed { kind, bytes } => {
            if !is_supported_gguf_kind(kind) {
                return Err(invalid(format!(
                    "Vulkan backend does not support tensor kind {kind}"
                )));
            }
            let buf = ctx.upload_bytes_streaming(staging, &bytes)?;
            Ok(DeviceTensor {
                buf,
                kind,
                width,
                rows,
            })
        }
    }
}

fn read_f32_le(file: &mut File, dst: &mut [f32]) -> Result<()> {
    #[cfg(target_endian = "little")]
    {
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

fn read_u32_le(file: &mut File, dst: &mut [u32]) -> Result<()> {
    #[cfg(target_endian = "little")]
    {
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

/// Streams a `.palito` (`PLT1 HYB Q=5`) bundle directly to Vulkan device memory,
/// returning `(Plt1VkRuntime, r1_signs_host, folded_rmsnorm)`.
fn open_plt1_streaming(
    path: &Path,
    ctx: &VkContext,
    staging: &mut MappedBuffer,
    host_scratch: &mut [u8],
    n_experts: usize,
) -> Result<(Plt1VkRuntime, Option<Vec<f32>>, bool)> {
    crate::plt1::reject_plt2_for_backend(path, "vulkan")?;
    let mut file = File::open(path)?;
    let index = Plt1Index::read_from(&mut file)?;

    let read_f32_opt = |file: &mut File, name: &str| -> Result<Option<Vec<f32>>> {
        let Some(desc) = index.tensors.iter().find(|t| t.name == name) else {
            return Ok(None);
        };
        if desc.data_size % 4 != 0 {
            return Err(invalid(format!(
                "PLT1 Vulkan: F32 tensor {name} data_size {} is not a multiple of 4",
                desc.data_size
            )));
        }
        let n = (desc.data_size / 4) as usize;
        let mut vals = vec![0.0f32; n];
        file.seek(SeekFrom::Start(desc.data_offset))?;
        read_f32_le(file, &mut vals)?;
        if vals.iter().any(|x| !x.is_finite()) {
            return Err(invalid(format!("PLT1 Vulkan: non-finite values in {name}")));
        }
        Ok(Some(vals))
    };

    let r1_host = read_f32_opt(&mut file, "plt1.r1_signs")?;
    let r1_signs = match &r1_host {
        Some(v) => {
            let bytes =
                unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
            Some(ctx.upload_bytes_streaming(staging, bytes)?)
        }
        None => None,
    };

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
            "PLT1 Vulkan: unsupported state_bits {state_bits}"
        )));
    }

    let mut meta_f32 = Vec::new();
    let mut load_hyb =
        |file: &mut File, name: &str, is_moe: bool| -> Result<Plt1VkTensor> {
            let desc = index
                .tensors
                .iter()
                .find(|t| t.name == name && t.codec == Codec::QtipHybQ5)
                .ok_or_else(|| invalid(format!("missing PLT1 HYB Q=5 tensor {name}")))?
                .clone();
            if !(3..=6).contains(&desc.pair_bits) {
                return Err(invalid(format!(
                    "PLT1 Vulkan: unsupported pair_bits {} on {name}",
                    desc.pair_bits
                )));
            }
            if desc.lut_bits != 5 {
                return Err(invalid(format!(
                    "PLT1 Vulkan: expected Q=5 LUT on {name}, got Q={}",
                    desc.lut_bits
                )));
            }
            let rows = desc.rows as usize;
            let cols = desc.cols as usize;
            let skip_in = (desc.flags & tensor_flags::SKIP_IN_RHT) != 0;
            let skip_out = (desc.flags & tensor_flags::SKIP_OUT_RHT) != 0;
            if rows % 16 != 0 || cols % 16 != 0 {
                return Err(invalid(format!(
                    "PLT1 Vulkan: tensor {name} shape {rows}x{cols} not multiple of 16"
                )));
            }
            if (!skip_in && cols % 256 != 0) || (!skip_out && rows % 256 != 0) {
                return Err(invalid(format!(
                    "PLT1 Vulkan: tensor {name} shape {rows}x{cols} requires multiple of 256 for FWHT-256"
                )));
            }
            if desc.data_size % 4 != 0 {
                return Err(invalid(format!(
                    "PLT1 Vulkan: tensor {name} data_size {} not multiple of 4",
                    desc.data_size
                )));
            }
            let wpt = 4 * usize::from(desc.pair_bits);
            let exp_mult = if is_moe { n_experts.max(1) } else { 1 };
            let expected_bytes = exp_mult * (rows / 16) * (cols / 16) * wpt * 4;
            if desc.data_size as usize != expected_bytes {
                return Err(invalid(format!(
                    "PLT1 Vulkan: tensor {name} data_size {} != expected {expected_bytes}",
                    desc.data_size
                )));
            }

            file.seek(SeekFrom::Start(desc.data_offset))?;
            let tiles = ctx.upload_chunks_streaming(
                staging,
                host_scratch,
                desc.data_size as usize,
                4,
                |slice| {
                    file.read_exact(slice)?;
                    #[cfg(target_endian = "big")]
                    for ch in slice.chunks_exact_mut(4) {
                        let w = u32::from_le_bytes(ch.try_into().unwrap());
                        ch.copy_from_slice(&w.to_ne_bytes());
                    }
                    Ok(())
                },
            )?;

            file.seek(SeekFrom::Start(desc.lut_offset))?;
            let mut lut_words = [0u32; 32];
            read_u32_le(file, &mut lut_words)?;

            let scales = match read_f32_opt(file, &format!("{name}.scales"))? {
                Some(sc) => {
                    if is_moe && sc.len() != n_experts {
                        return Err(invalid(format!(
                            "PLT1 Vulkan: {name}.scales length {} != experts {n_experts}",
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
                    return Err(invalid(format!("PLT1 Vulkan: non-finite LUT on {name}")));
                }
                meta_f32[2 * i] = v0;
                meta_f32[2 * i + 1] = v1;
            }
            let signs_name = format!("{name}.signs");
            if let Some(s_desc) = index.tensors.iter().find(|t| t.name == signs_name) {
                if s_desc.data_size as usize != signs_len * 4 {
                    return Err(invalid(format!(
                        "PLT1 Vulkan: {signs_name} size {} != {}",
                        s_desc.data_size,
                        signs_len * 4
                    )));
                }
                file.seek(SeekFrom::Start(s_desc.data_offset))?;
                read_f32_le(file, &mut meta_f32[64..64 + signs_len])?;
                if meta_f32[64..64 + signs_len].iter().any(|x| !x.is_finite()) {
                    return Err(invalid(format!("PLT1 Vulkan: non-finite {signs_name}")));
                }
            }
            meta_f32[64 + signs_len..].copy_from_slice(&scales);

            #[cfg(target_endian = "little")]
            let meta = {
                let bytes = unsafe {
                    std::slice::from_raw_parts(meta_f32.as_ptr().cast::<u8>(), meta_f32.len() * 4)
                };
                ctx.upload_bytes_streaming(staging, bytes)?
            };
            #[cfg(target_endian = "big")]
            let meta = {
                let bytes: Vec<u8> = meta_f32.iter().copied().flat_map(f32::to_le_bytes).collect();
                ctx.upload_bytes_streaming(staging, &bytes)?
            };

            Ok(Plt1VkTensor {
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
        layers.push(Plt1VkLayer {
            q: load_hyb(&mut file, &format!("blk.{l}.attn_q.weight"), false)?,
            k: load_hyb(&mut file, &format!("blk.{l}.attn_k.weight"), false)?,
            v: load_hyb(&mut file, &format!("blk.{l}.attn_v.weight"), false)?,
            o: load_hyb(&mut file, &format!("blk.{l}.attn_output.weight"), false)?,
            gate,
            up,
            down,
            moe_ffn,
        });
    }

    Ok((
        Plt1VkRuntime {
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

#[inline]
fn plt1_cfg(pair_bits: u8, state_bits: u32, skip_out: bool, moe: bool, x_per_sel: bool) -> u32 {
    u32::from(pair_bits)
        | (state_bits << 8)
        | (u32::from(skip_out) << 16)
        | (u32::from(moe) << 17)
        | (u32::from(x_per_sel) << 18)
}

#[inline]
fn plt1_splits(cols: u32, total_row_blocks: u32) -> (u32, u32) {
    let col_tiles = cols >> 4;
    if cols < 256 || (cols & 255) != 0 {
        return (1, col_tiles);
    }
    let col_chunks = cols >> 8;
    let want = (256u32 / total_row_blocks.max(1)).clamp(1, MAX_PLT1_SPLITS as u32);
    let target = want.min(col_chunks);
    let chunks_per_split = col_chunks.div_ceil(target);
    let actual_splits = col_chunks.div_ceil(chunks_per_split);
    (actual_splits, chunks_per_split * 16)
}

pub fn open_backend(
    path: &Path,
    config: &Config,
    options: VulkanOptions,
) -> Result<Box<dyn Backend>> {
    Ok(Box::new(VulkanBackend::open(path, config, options)?))
}

impl VulkanBackend {
    pub fn open(path: &Path, config: &Config, options: VulkanOptions) -> Result<Self> {
        config.validate()?;
        if options.memory_limit_bytes == 0 || config.context_tokens > 65535 {
            return Err(invalid(
                "Vulkan requires a positive device budget and context <= 65535",
            ));
        }
        crate::plt1::reject_plt2_for_backend(path, "vulkan")?;
        let is_plt1 = crate::plt1::is_plt1_file(path);
        let mut raw = Weights::open_deferred(path, config)?;
        if raw.position_embedding.is_some()
            || raw.embedding_norm.is_some()
            || raw.output_norm_bias.is_some()
            || raw.layers.iter().any(|l| l.affine.is_some() || l.gate.is_none())
        {
            return Err(invalid(format!(
                "Vulkan backend does not yet support {} architecture",
                raw.spec.info.architecture
            )));
        }
        if raw.spec.dim > 256 {
            return Err(invalid(format!(
                "Vulkan backend requires head_dim <= 256, got {}",
                raw.spec.dim
            )));
        }
        let ctx = VkContext::new(options.device)?;
        raw.spec.info.backend = format!("vulkan ({})", ctx.device_name());
        let initial_sets = ((raw.layers.len() as u32) * 24 + 64).max(2048);
        let pipelines = Pipelines::compile(ctx.inner.clone(), initial_sets)?;

        // Single reusable 8 MiB streaming buffer pair (dropped right after model upload).
        let mut upload_staging = ctx.alloc_mapped(UPLOAD_STAGING_BYTES as u64)?;
        let mut host_scratch = vec![0u8; UPLOAD_STAGING_BYTES];

        let mut weights_bytes = 0u64;
        let plt1 = if is_plt1 {
            let (rt, r1_host, folded_rmsnorm) = open_plt1_streaming(
                path,
                &ctx,
                &mut upload_staging,
                &mut host_scratch,
                raw.spec.experts,
            )?;
            if rt.layers.len() != raw.layers.len() {
                return Err(invalid(format!(
                    "PLT1 has {} layers but target model has {}",
                    rt.layers.len(),
                    raw.layers.len()
                )));
            }
            if rt.r1_signs.is_some() && raw.spec.width % 256 != 0 {
                return Err(invalid(format!(
                    "PLT1 Vulkan requires width multiple of 256, got {}",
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
                            w_f32,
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

        let kv_elements =
            raw.spec.info.context_tokens as u64 * raw.spec.kv_heads as u64 * raw.spec.dim as u64;
        let kv_bytes_per_layer = kv_elements * 4;
        let kv_total_bytes = kv_bytes_per_layer * 2 * raw.layers.len() as u64;

        let weights = raw.map(|t| {
            let dt = upload_tensor_streaming(&ctx, &mut upload_staging, &mut host_scratch, t)?;
            weights_bytes += dt.buf.size;
            Ok(dt)
        })?;
        drop(host_scratch);
        drop(upload_staging);

        let s = &weights.spec;
        let alloc_f32 = |n: usize| ctx.alloc_zeros((n.max(1) as u64) * 4);
        let qw = s.heads * s.dim;
        let kw = s.kv_heads * s.dim;
        let batch_cap = if s.experts == 0 {
            (s.info.batch_tokens as usize).clamp(1, 128)
        } else {
            (s.info.batch_tokens as usize).clamp(1, 32)
        };
        let ffn_inter_elems = if s.experts == 0 {
            s.hidden * batch_cap
        } else {
            s.used * s.hidden
        };
        let ffn_down_elems = if s.experts == 0 {
            s.width * batch_cap
        } else {
            s.used * s.width
        };
        let n_used = s.used.max(1);
        let (plt1_x_elems, plt1_partial_elems) = if plt1.is_some() {
            let x_elems = (qw.max(s.width).max(s.hidden) * batch_cap).max(n_used * s.hidden);
            let max_group_rows = (qw + 2 * kw)
                .max(2 * n_used * s.hidden)
                .max(n_used * s.width);
            (x_elems, MAX_PLT1_SPLITS * max_group_rows)
        } else {
            (1, 1)
        };
        let staging_read_floats = (s.info.vocab_tokens as usize).max(s.width);

        let work = Workspace {
            x: alloc_f32(s.width * batch_cap)?,
            normalized: alloc_f32(s.width * batch_cap)?,
            q: alloc_f32(qw * batch_cap)?,
            k: alloc_f32(kw * batch_cap)?,
            v: alloc_f32(kw * batch_cap)?,
            attended: alloc_f32(qw * batch_cap)?,
            attn_partials: alloc_f32(s.heads * MAX_ATTN_SPLITS * (2 + s.dim))?,
            projected: alloc_f32(s.width * batch_cap)?,
            gate: alloc_f32(ffn_inter_elems)?,
            up: alloc_f32(ffn_inter_elems)?,
            down: alloc_f32(ffn_down_elems)?,
            router: alloc_f32(s.experts.max(1))?,
            ids: ctx.alloc_zeros((s.used.max(1) as u64) * 4)?,
            token_ids: ctx.alloc_zeros((batch_cap as u64) * 4)?,
            token_ids_staging: ctx.alloc_mapped((batch_cap as u64) * 4)?,
            probabilities: alloc_f32(s.used.max(1))?,
            logits: alloc_f32(s.info.vocab_tokens as usize)?,
            logits_staging: ctx.alloc_mapped((staging_read_floats as u64) * 4)?,
            argmax_vals: alloc_f32(256)?,
            argmax_ids: ctx.alloc_zeros(512 * 4)?,
            argmax_staging: ctx.alloc_mapped(16)?,
            plt1_x: alloc_f32(plt1_x_elems)?,
            plt1_partials: alloc_f32(plt1_partial_elems)?,
            batch_cap,
        };
        let workspace_bytes = work.x.size
            + work.normalized.size
            + work.q.size
            + work.k.size
            + work.v.size
            + work.attended.size
            + work.attn_partials.size
            + work.projected.size
            + work.gate.size
            + work.up.size
            + work.down.size
            + work.router.size
            + work.ids.size
            + work.probabilities.size
            + work.argmax_vals.size
            + work.argmax_ids.size
            + if plt1.is_some() {
                work.plt1_x.size + work.plt1_partials.size
            } else {
                0
            };
        let logits_bytes = work.logits.size;

        let mut keys = Vec::with_capacity(weights.layers.len());
        let mut values = Vec::with_capacity(weights.layers.len());
        for _ in 0..weights.layers.len() {
            keys.push(ctx.alloc_zeros(kv_bytes_per_layer)?);
            values.push(ctx.alloc_zeros(kv_bytes_per_layer)?);
        }
        let reservation = weights_bytes + kv_total_bytes + workspace_bytes + logits_bytes;
        if reservation > options.memory_limit_bytes {
            return Err(Error::Invalid(format!(
                "Vulkan reservation ({reservation} B) exceeds limit ({} B)",
                options.memory_limit_bytes
            )));
        }
        let memory = MemoryUsage {
            allocation_domain: "vulkan",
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
        Ok(Self {
            ctx,
            pipelines,
            weights,
            plt1,
            keys,
            values,
            work,
            logits: vec![0.0; vocab],
            state: State::default(),
            memory,
        })
    }

    fn evaluate_token(&mut self, token: i32, position: u32, mode: FinalMode) -> Result<Option<i32>> {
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
        let dummy = &self.ctx.dummy;
        let n_layers = self.weights.layers.len();
        let vocab = self.logits.len() as u32;
        let logits_bytes = (self.logits.len() * 4) as u64;

        let mut dispatch_err: Option<Error> = None;
        self.ctx.submit_one_shot(|device, cmd| {
            let mut bound_pipe = None;
            let mut exec = |name: &str,
                            bufs: [&Buffer; 6],
                            params: PushParams,
                            grid: (u32, u32, u32),
                            emit_barrier: bool| {
                if dispatch_err.is_none()
                    && let Err(e) = self.pipelines.dispatch_with_bound(
                        cmd,
                        &mut bound_pipe,
                        name,
                        bufs,
                        params,
                        grid,
                        emit_barrier,
                    )
                {
                    dispatch_err = Some(e);
                }
            };

            // 1. Token embedding (+ Gemma scale + PLT1 R_1 enter)
            exec(
                "embedding",
                [&self.weights.embedding.buf, dummy, dummy, &self.work.x, dummy, dummy],
                PushParams {
                    p: [token as u32, w, self.weights.embedding.kind, 0, 0, 0, 0, 0],
                    f: [0.0; 4],
                },
                (w.div_ceil(256), 1, 1),
                true,
            );
            if gemma.is_some() {
                exec(
                    "scale_vec",
                    [dummy, dummy, dummy, &self.work.x, dummy, dummy],
                    PushParams {
                        p: [w, 0, 0, 0, 0, 0, 0, 0],
                        f: [(s.width as f32).sqrt(), 0.0, 0.0, 0.0],
                    },
                    (w.div_ceil(256), 1, 1),
                    true,
                );
            } else if s.embedding_scale != 1.0 {
                exec(
                    "scale_vec",
                    [dummy, dummy, dummy, &self.work.x, dummy, dummy],
                    PushParams {
                        p: [w, 0, 0, 0, 0, 0, 0, 0],
                        f: [s.embedding_scale, 0.0, 0.0, 0.0],
                    },
                    (w.div_ceil(256), 1, 1),
                    true,
                );
            }
            if let Some(r1) = self.plt1.as_ref().and_then(|p| p.r1_signs.as_ref()) {
                let chunks = w / 256;
                exec(
                    "plt1_r1_enter",
                    [dummy, r1, dummy, &self.work.x, dummy, dummy],
                    PushParams { p: [chunks, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                    (chunks, 1, 1),
                    true,
                );
            }

            let mut attn_normed = false;

            // 2. Transformer layers
            for (index, l) in self.weights.layers.iter().enumerate() {
                let gemma_attn = gemma.map(|g| g.attention(s, index));
                let rope_base = gemma_attn.map_or(s.rope_base, |(_, base, _)| base);

                let attn_in = if std::mem::take(&mut attn_normed) {
                    &self.work.normalized
                } else if olmo2 {
                    &self.work.x
                } else if let Some(norm) = &l.norm {
                    exec(
                        "rmsnorm",
                        [&norm.buf, &self.work.x, dummy, &self.work.normalized, dummy, dummy],
                        PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                        (1, 1, 1),
                        true,
                    );
                    &self.work.normalized
                } else {
                    &self.work.x
                };

                // Q, K, V projections (parallel co-issue across SMs)
                if let Some(plt1) = &self.plt1 {
                    let pl = &plt1.layers[index];
                    let sb = plt1.state_bits;
                    if pl.q.skip_in && pl.k.skip_in && pl.v.skip_in && pl.q.cols == pl.k.cols && pl.q.cols == pl.v.cols {
                        let rb_total = pl.q.rows.div_ceil(256)
                            + pl.k.rows.div_ceil(256)
                            + pl.v.rows.div_ceil(256);
                        let (splits, tps) = plt1_splits(pl.q.cols, rb_total);
                        if splits == 1 {
                            for (pt, out) in [(&pl.q, &self.work.q), (&pl.k, &self.work.k), (&pl.v, &self.work.v)] {
                                let cfg = plt1_cfg(pt.pair_bits, sb, pt.skip_out, false, false);
                                exec(
                                    "plt1_hyb_matmul",
                                    [&pt.tiles, attn_in, &pt.meta, out, dummy, &self.work.ids],
                                    PushParams { p: [pt.rows, pt.cols, cfg, tps, 1, 0, 0, 0], f: [0.0; 4] },
                                    (pt.rows.div_ceil(256), 1, 1),
                                    false,
                                );
                            }
                            self.pipelines.barrier(cmd);
                        } else {
                            let off_q = 0u32;
                            let off_k = splits * pl.q.rows;
                            let off_v = off_k + splits * pl.k.rows;
                            for (pt, p_off) in [(&pl.q, off_q), (&pl.k, off_k), (&pl.v, off_v)] {
                                let cfg = plt1_cfg(pt.pair_bits, sb, pt.skip_out, false, false);
                                exec(
                                    "plt1_hyb_matmul",
                                    [&pt.tiles, attn_in, &pt.meta, &self.work.plt1_partials, dummy, &self.work.ids],
                                    PushParams { p: [pt.rows, pt.cols, cfg, tps, splits, p_off, 0, 1], f: [0.0; 4] },
                                    (pt.rows.div_ceil(256), 1, splits),
                                    false,
                                );
                            }
                            self.pipelines.barrier(cmd);
                            for (pt, p_off, out) in [
                                (&pl.q, off_q, &self.work.q),
                                (&pl.k, off_k, &self.work.k),
                                (&pl.v, off_v, &self.work.v),
                            ] {
                                exec(
                                    "plt1_splitk_reduce",
                                    [dummy, &self.work.plt1_partials, dummy, out, dummy, dummy],
                                    PushParams { p: [pt.rows, splits, p_off, 0, 0, 0, 0, 0], f: [0.0; 4] },
                                    (pt.rows.div_ceil(256), 1, 1),
                                    false,
                                );
                            }
                            self.pipelines.barrier(cmd);
                        }
                    } else {
                        for (pt, out) in [(&pl.q, &self.work.q), (&pl.k, &self.work.k), (&pl.v, &self.work.v)] {
                            let x_src = if pt.skip_in {
                                attn_in
                            } else {
                                let chunks = pt.cols / 256;
                                exec(
                                    "plt1_prep_input",
                                    [dummy, attn_in, &pt.meta, &self.work.plt1_x, dummy, dummy],
                                    PushParams { p: [chunks, pt.col_signs_off(), 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                                    (chunks, 1, 1),
                                    true,
                                );
                                &self.work.plt1_x
                            };
                            let (splits, tps) = plt1_splits(pt.cols, pt.rows.div_ceil(256));
                            let cfg = plt1_cfg(pt.pair_bits, sb, pt.skip_out, false, false);
                            if splits == 1 {
                                exec(
                                    "plt1_hyb_matmul",
                                    [&pt.tiles, x_src, &pt.meta, out, dummy, &self.work.ids],
                                    PushParams { p: [pt.rows, pt.cols, cfg, tps, 1, 0, 0, 0], f: [0.0; 4] },
                                    (pt.rows.div_ceil(256), 1, 1),
                                    true,
                                );
                            } else {
                                exec(
                                    "plt1_hyb_matmul",
                                    [&pt.tiles, x_src, &pt.meta, &self.work.plt1_partials, dummy, &self.work.ids],
                                    PushParams { p: [pt.rows, pt.cols, cfg, tps, splits, 0, 0, 1], f: [0.0; 4] },
                                    (pt.rows.div_ceil(256), 1, splits),
                                    true,
                                );
                                exec(
                                    "plt1_splitk_reduce",
                                    [dummy, &self.work.plt1_partials, dummy, out, dummy, dummy],
                                    PushParams { p: [pt.rows, splits, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                                    (pt.rows.div_ceil(256), 1, 1),
                                    true,
                                );
                            }
                        }
                    }
                } else {
                    for (tensor, out) in [(&l.q, &self.work.q), (&l.k, &self.work.k), (&l.v, &self.work.v)] {
                        exec(
                            "matvec",
                            [&tensor.buf, attn_in, dummy, out, dummy, &self.work.ids],
                            PushParams {
                                p: [tensor.kind, tensor.width, tensor.rows, 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (tensor.rows.div_ceil(8), 1, 1),
                            false,
                        );
                    }
                    self.pipelines.barrier(cmd);
                }

                if let Some(biases) = &l.qkv_bias {
                    for (out, bias) in [(&self.work.q, &biases[0]), (&self.work.k, &biases[1]), (&self.work.v, &biases[2])] {
                        exec(
                            "add_row_bias",
                            [&bias.buf, dummy, dummy, out, dummy, dummy],
                            PushParams { p: [bias.width, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                            (bias.width.div_ceil(256), 1, 1),
                            false,
                        );
                    }
                    self.pipelines.barrier(cmd);
                }

                // Q/K norms (parallel) + parallel RoPE(Q) + fused RoPE(K)+Cache(K,V)
                if l.q_norm.is_some() || l.k_norm.is_some() {
                    for (norm, vec_buf, size) in [(&l.q_norm, &self.work.q, qw), (&l.k_norm, &self.work.k, kw)] {
                        if let Some(norm) = norm {
                            let norm_w = if olmo2 || olmoe { size } else { dim };
                            exec(
                                "head_norm",
                                [&norm.buf, dummy, dummy, vec_buf, dummy, dummy],
                                PushParams { p: [norm_w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                                (size / norm_w, 1, 1),
                                false,
                            );
                        }
                    }
                    self.pipelines.barrier(cmd);
                }

                let factors_buf = self.weights.rope_factors.as_ref().map_or(dummy, |f| &f.buf);
                let has_factors = u32::from(self.weights.rope_factors.is_some());
                let q_pairs = (qw / dim) * (rotary_dim / 2);
                exec(
                    "rotary",
                    [dummy, dummy, factors_buf, &self.work.q, dummy, dummy],
                    PushParams {
                        p: [qw, dim, position, neox, rotary_dim, has_factors, 0, 0],
                        f: [rope_base, s.rope_attn_factor, 0.0, 0.0],
                    },
                    (q_pairs.div_ceil(256), 1, 1),
                    false,
                );
                exec(
                    "rotary_kv_cache",
                    [factors_buf, &self.work.k, &self.work.v, &self.keys[index], &self.values[index], dummy],
                    PushParams {
                        p: [kw, dim, position, neox, rotary_dim, has_factors, 0, 0],
                        f: [rope_base, s.rope_attn_factor, 0.0, 0.0],
                    },
                    (kw.div_ceil(256), 1, 1),
                    true,
                );

                // Causal GQA/MHA Attention (8-warp online softmax + Split-KV at long context)
                let (window, scale, softcap) = match gemma_attn {
                    Some((win, _, sc)) => (win as u32, sc, gemma.unwrap().attention_softcap),
                    None => (
                        0u32,
                        s.attention_scale.unwrap_or_else(|| (s.dim as f32).sqrt().recip()),
                        0.0f32,
                    ),
                };
                let count = position + 1;
                let start = if window > 0 && count > window { count - window } else { 0 };
                let span = count - start;
                if span <= 64 {
                    exec(
                        "attention",
                        [&self.values[index], &self.work.q, &self.keys[index], &self.work.attended, dummy, dummy],
                        PushParams {
                            p: [dim, heads, kv_heads, count, window, 0, 0, 0],
                            f: [scale, softcap, 0.0, 0.0],
                        },
                        (heads, 1, 1),
                        true,
                    );
                } else {
                    let kv_per_split = span.div_ceil(MAX_ATTN_SPLITS as u32).max(64).div_ceil(8) * 8;
                    let splits = span.div_ceil(kv_per_split).clamp(1, MAX_ATTN_SPLITS as u32);
                    if splits == 1 {
                        exec(
                            "attention",
                            [&self.values[index], &self.work.q, &self.keys[index], &self.work.attended, dummy, dummy],
                            PushParams {
                                p: [dim, heads, kv_heads, count, window, 0, 0, 0],
                                f: [scale, softcap, 0.0, 0.0],
                            },
                            (heads, 1, 1),
                            true,
                        );
                    } else {
                        exec(
                            "attention_split",
                            [&self.values[index], &self.work.q, &self.keys[index], &self.work.attn_partials, dummy, dummy],
                            PushParams {
                                p: [dim, heads, kv_heads, count, window, kv_per_split, splits, 0],
                                f: [scale, softcap, 0.0, 0.0],
                            },
                            (heads, splits, 1),
                            true,
                        );
                        exec(
                            "attention_reduce",
                            [dummy, &self.work.attn_partials, dummy, &self.work.attended, dummy, dummy],
                            PushParams {
                                p: [dim, splits, 0, 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (heads, 1, 1),
                            true,
                        );
                    }
                }

                // Attention output projection (O)
                if let Some(plt1) = &self.plt1 {
                    let pl = &plt1.layers[index];
                    let sb = plt1.state_bits;
                    let o_in = if pl.o.skip_in {
                        &self.work.attended
                    } else {
                        let chunks = pl.o.cols / 256;
                        exec(
                            "plt1_prep_input",
                            [dummy, &self.work.attended, &pl.o.meta, &self.work.plt1_x, dummy, dummy],
                            PushParams { p: [chunks, pl.o.col_signs_off(), 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                            (chunks, 1, 1),
                            true,
                        );
                        &self.work.plt1_x
                    };
                    let (splits, tps) = plt1_splits(pl.o.cols, pl.o.rows.div_ceil(256));
                    let cfg = plt1_cfg(pl.o.pair_bits, sb, pl.o.skip_out, false, false);
                    if splits == 1 {
                        exec(
                            "plt1_hyb_matmul",
                            [&pl.o.tiles, o_in, &pl.o.meta, &self.work.projected, dummy, &self.work.ids],
                            PushParams { p: [pl.o.rows, pl.o.cols, cfg, tps, 1, 0, 0, 0], f: [0.0; 4] },
                            (pl.o.rows.div_ceil(256), 1, 1),
                            true,
                        );
                    } else {
                        exec(
                            "plt1_hyb_matmul",
                            [&pl.o.tiles, o_in, &pl.o.meta, &self.work.plt1_partials, dummy, &self.work.ids],
                            PushParams { p: [pl.o.rows, pl.o.cols, cfg, tps, splits, 0, 0, 1], f: [0.0; 4] },
                            (pl.o.rows.div_ceil(256), 1, splits),
                            true,
                        );
                        exec(
                            "plt1_splitk_reduce",
                            [dummy, &self.work.plt1_partials, dummy, &self.work.projected, dummy, dummy],
                            PushParams { p: [pl.o.rows, splits, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                            (pl.o.rows.div_ceil(256), 1, 1),
                            true,
                        );
                    }
                } else {
                    exec(
                        "matvec",
                        [&l.output.buf, &self.work.attended, dummy, &self.work.projected, dummy, &self.work.ids],
                        PushParams {
                            p: [l.output.kind, l.output.width, l.output.rows, 0, 0, 0, 0, 0],
                            f: [0.0; 4],
                        },
                        (l.output.rows.div_ceil(8), 1, 1),
                        true,
                    );
                }

                // Post-attention residual + FFN input norm (fused when standard pre-norm!)
                let ffn_in = if l.post_norms.is_none() && !olmo2 && s.residual_scale == 1.0 {
                    if let Some(ffn_norm) = &l.ffn_norm {
                        exec(
                            "residual_rmsnorm",
                            [&ffn_norm.buf, &self.work.projected, dummy, &self.work.normalized, &self.work.x, dummy],
                            PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                            (1, 1, 1),
                            true,
                        );
                        &self.work.normalized
                    } else {
                        exec(
                            "residual",
                            [dummy, &self.work.projected, dummy, &self.work.x, dummy, dummy],
                            PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                            (w.div_ceil(256), 1, 1),
                            true,
                        );
                        &self.work.x
                    }
                } else {
                    if let Some([post_attn, _]) = &l.post_norms {
                        exec(
                            "rmsnorm",
                            [&post_attn.buf, &self.work.projected, dummy, &self.work.normalized, dummy, dummy],
                            PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                            (1, 1, 1),
                            true,
                        );
                        exec(
                            "residual",
                            [dummy, &self.work.normalized, dummy, &self.work.x, dummy, dummy],
                            PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                            (w.div_ceil(256), 1, 1),
                            true,
                        );
                    } else if olmo2
                        && let Some(norm) = &l.norm
                    {
                        exec(
                            "rmsnorm",
                            [&norm.buf, &self.work.projected, dummy, &self.work.normalized, dummy, dummy],
                            PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                            (1, 1, 1),
                            true,
                        );
                        exec(
                            "residual",
                            [dummy, &self.work.normalized, dummy, &self.work.x, dummy, dummy],
                            PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                            (w.div_ceil(256), 1, 1),
                            true,
                        );
                    } else {
                        if s.residual_scale != 1.0 {
                            exec(
                                "scale_vec",
                                [dummy, dummy, dummy, &self.work.projected, dummy, dummy],
                                PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.residual_scale, 0.0, 0.0, 0.0] },
                                (w.div_ceil(256), 1, 1),
                                true,
                            );
                        }
                        exec(
                            "residual",
                            [dummy, &self.work.projected, dummy, &self.work.x, dummy, dummy],
                            PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                            (w.div_ceil(256), 1, 1),
                            true,
                        );
                    }
                    if olmo2 {
                        &self.work.x
                    } else if let Some(ffn_norm) = &l.ffn_norm {
                        exec(
                            "rmsnorm",
                            [&ffn_norm.buf, &self.work.x, dummy, &self.work.normalized, dummy, dummy],
                            PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                            (1, 1, 1),
                            true,
                        );
                        &self.work.normalized
                    } else {
                        &self.work.x
                    }
                };

                // Optional MoE router
                let moe = l.router.is_some();
                if let Some(router_t) = &l.router {
                    exec(
                        "matvec",
                        [&router_t.buf, ffn_in, dummy, &self.work.router, dummy, &self.work.ids],
                        PushParams {
                            p: [router_t.kind, router_t.width, router_t.rows, 0, 0, 0, 0, 0],
                            f: [0.0; 4],
                        },
                        (router_t.rows.div_ceil(8), 1, 1),
                        true,
                    );
                    exec(
                        "router",
                        [dummy, &self.work.router, dummy, &self.work.probabilities, dummy, &self.work.ids],
                        PushParams { p: [experts, used, u32::from(olmoe), 0, 0, 0, 0, 0], f: [0.0; 4] },
                        (1, 1, 1),
                        true,
                    );
                }

                // Gate & Up projections + SwiGLU/GeGLU + Down projection
                let geglu = u32::from(gemma.is_some());
                if let Some(plt1) = &self.plt1 {
                    let pl = &plt1.layers[index];
                    let sb = plt1.state_bits;
                    let is_moe = pl.moe_ffn;
                    let n_sel = if is_moe { used } else { 1 };
                    if pl.gate.skip_in && pl.up.skip_in && pl.gate.cols == pl.up.cols {
                        let rb_total = (pl.gate.rows.div_ceil(256) + pl.up.rows.div_ceil(256)) * n_sel;
                        let (splits, tps) = plt1_splits(pl.gate.cols, rb_total);
                        if splits == 1 {
                            for (pt, out) in [(&pl.gate, &self.work.gate), (&pl.up, &self.work.up)] {
                                let cfg = plt1_cfg(pt.pair_bits, sb, pt.skip_out, is_moe, false);
                                exec(
                                    "plt1_hyb_matmul",
                                    [&pt.tiles, ffn_in, &pt.meta, out, dummy, &self.work.ids],
                                    PushParams { p: [pt.rows, pt.cols, cfg, tps, 1, 0, 0, 0], f: [0.0; 4] },
                                    (pt.rows.div_ceil(256), n_sel, 1),
                                    false,
                                );
                            }
                            self.pipelines.barrier(cmd);
                        } else {
                            let elems_g = n_sel * pl.gate.rows;
                            let elems_u = n_sel * pl.up.rows;
                            let off_g = 0u32;
                            let off_u = splits * elems_g;
                            for (pt, p_off) in [(&pl.gate, off_g), (&pl.up, off_u)] {
                                let cfg = plt1_cfg(pt.pair_bits, sb, pt.skip_out, is_moe, false);
                                exec(
                                    "plt1_hyb_matmul",
                                    [&pt.tiles, ffn_in, &pt.meta, &self.work.plt1_partials, dummy, &self.work.ids],
                                    PushParams { p: [pt.rows, pt.cols, cfg, tps, splits, p_off, 0, n_sel], f: [0.0; 4] },
                                    (pt.rows.div_ceil(256), n_sel, splits),
                                    false,
                                );
                            }
                            self.pipelines.barrier(cmd);
                            for (elems, p_off, out) in [(elems_g, off_g, &self.work.gate), (elems_u, off_u, &self.work.up)] {
                                exec(
                                    "plt1_splitk_reduce",
                                    [dummy, &self.work.plt1_partials, dummy, out, dummy, dummy],
                                    PushParams { p: [elems, splits, p_off, 0, 0, 0, 0, 0], f: [0.0; 4] },
                                    (elems.div_ceil(256), 1, 1),
                                    false,
                                );
                            }
                            self.pipelines.barrier(cmd);
                        }
                    } else {
                        for (pt, out) in [(&pl.gate, &self.work.gate), (&pl.up, &self.work.up)] {
                            let x_src = if pt.skip_in {
                                ffn_in
                            } else {
                                let chunks = pt.cols / 256;
                                exec(
                                    "plt1_prep_input",
                                    [dummy, ffn_in, &pt.meta, &self.work.plt1_x, dummy, dummy],
                                    PushParams { p: [chunks, pt.col_signs_off(), 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                                    (chunks, 1, 1),
                                    true,
                                );
                                &self.work.plt1_x
                            };
                            let (splits, tps) = plt1_splits(pt.cols, pt.rows.div_ceil(256) * n_sel);
                            let cfg = plt1_cfg(pt.pair_bits, sb, pt.skip_out, is_moe, false);
                            let elems = n_sel * pt.rows;
                            if splits == 1 {
                                exec(
                                    "plt1_hyb_matmul",
                                    [&pt.tiles, x_src, &pt.meta, out, dummy, &self.work.ids],
                                    PushParams { p: [pt.rows, pt.cols, cfg, tps, 1, 0, 0, 0], f: [0.0; 4] },
                                    (pt.rows.div_ceil(256), n_sel, 1),
                                    true,
                                );
                            } else {
                                exec(
                                    "plt1_hyb_matmul",
                                    [&pt.tiles, x_src, &pt.meta, &self.work.plt1_partials, dummy, &self.work.ids],
                                    PushParams { p: [pt.rows, pt.cols, cfg, tps, splits, 0, 0, n_sel], f: [0.0; 4] },
                                    (pt.rows.div_ceil(256), n_sel, splits),
                                    true,
                                );
                                exec(
                                    "plt1_splitk_reduce",
                                    [dummy, &self.work.plt1_partials, dummy, out, dummy, dummy],
                                    PushParams { p: [elems, splits, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                                    (elems.div_ceil(256), 1, 1),
                                    true,
                                );
                            }
                        }
                    }

                    let down_in = if !pl.down.skip_in {
                        let chunks_per_item = pl.down.cols / 256;
                        exec(
                            "plt1_swiglu_prep",
                            [dummy, &self.work.gate, &pl.down.meta, &self.work.plt1_x, &self.work.up, dummy],
                            PushParams {
                                p: [chunks_per_item, pl.down.col_signs_off(), geglu, 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (chunks_per_item * n_sel, 1, 1),
                            true,
                        );
                        &self.work.plt1_x
                    } else {
                        let act_count = n_sel * (s.hidden as u32);
                        exec(
                            "swiglu",
                            [dummy, &self.work.up, dummy, &self.work.gate, dummy, dummy],
                            PushParams { p: [act_count, geglu, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                            (act_count.div_ceil(256), 1, 1),
                            true,
                        );
                        &self.work.gate
                    };

                    let (splits, tps) = plt1_splits(pl.down.cols, pl.down.rows.div_ceil(256) * n_sel);
                    let cfg = plt1_cfg(pl.down.pair_bits, sb, pl.down.skip_out, is_moe, is_moe);
                    let down_elems = n_sel * pl.down.rows;
                    if splits == 1 {
                        exec(
                            "plt1_hyb_matmul",
                            [&pl.down.tiles, down_in, &pl.down.meta, &self.work.down, dummy, &self.work.ids],
                            PushParams { p: [pl.down.rows, pl.down.cols, cfg, tps, 1, 0, 0, 0], f: [0.0; 4] },
                            (pl.down.rows.div_ceil(256), n_sel, 1),
                            true,
                        );
                    } else {
                        exec(
                            "plt1_hyb_matmul",
                            [&pl.down.tiles, down_in, &pl.down.meta, &self.work.plt1_partials, dummy, &self.work.ids],
                            PushParams {
                                p: [pl.down.rows, pl.down.cols, cfg, tps, splits, 0, 0, n_sel],
                                f: [0.0; 4],
                            },
                            (pl.down.rows.div_ceil(256), n_sel, splits),
                            true,
                        );
                        exec(
                            "plt1_splitk_reduce",
                            [dummy, &self.work.plt1_partials, dummy, &self.work.down, dummy, dummy],
                            PushParams { p: [down_elems, splits, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                            (down_elems.div_ceil(256), 1, 1),
                            true,
                        );
                    }
                } else {
                    let moe_u = u32::from(moe);
                    let gate = l.gate.as_ref().unwrap();
                    exec(
                        "matvec",
                        [&gate.buf, ffn_in, dummy, &self.work.gate, dummy, &self.work.ids],
                        PushParams {
                            p: [gate.kind, gate.width, gate.rows, moe_u, 0, 0, 0, 0],
                            f: [0.0; 4],
                        },
                        (gate.rows.div_ceil(8), used, 1),
                        false,
                    );
                    exec(
                        "matvec",
                        [&l.up.buf, ffn_in, dummy, &self.work.up, dummy, &self.work.ids],
                        PushParams {
                            p: [l.up.kind, l.up.width, l.up.rows, moe_u, 0, 0, 0, 0],
                            f: [0.0; 4],
                        },
                        (l.up.rows.div_ceil(8), used, 1),
                        true,
                    );
                    let act_count = (s.hidden * s.used) as u32;
                    exec(
                        "swiglu",
                        [dummy, &self.work.up, dummy, &self.work.gate, dummy, dummy],
                        PushParams { p: [act_count, geglu, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                        (act_count.div_ceil(256), 1, 1),
                        true,
                    );
                    exec(
                        "matvec",
                        [&l.down.buf, &self.work.gate, dummy, &self.work.down, dummy, &self.work.ids],
                        PushParams {
                            p: [l.down.kind, l.down.width, l.down.rows, moe_u, 1, 0, 0, 0],
                            f: [0.0; 4],
                        },
                        (l.down.rows.div_ceil(8), used, 1),
                        true,
                    );
                }

                // Combine experts / post-FFN residual (+ fused next-layer attention RMSNorm!)
                let next_attn_norm = if index + 1 < n_layers && !olmo2 && s.residual_scale == 1.0 {
                    self.weights.layers[index + 1].norm.as_ref().map(|t| &t.buf)
                } else {
                    None
                };
                if !moe && l.post_norms.is_none() && !olmo2 && s.residual_scale != 1.0 {
                    exec(
                        "scale_vec",
                        [dummy, dummy, dummy, &self.work.down, dummy, dummy],
                        PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.residual_scale, 0.0, 0.0, 0.0] },
                        (w.div_ceil(256), 1, 1),
                        true,
                    );
                }
                if moe {
                    if let Some(next_norm) = next_attn_norm {
                        exec(
                            "combine_experts_rmsnorm",
                            [next_norm, &self.work.down, &self.work.probabilities, &self.work.normalized, &self.work.x, dummy],
                            PushParams { p: [w, used, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                            (1, 1, 1),
                            true,
                        );
                        attn_normed = true;
                    } else {
                        exec(
                            "combine_experts",
                            [dummy, &self.work.down, &self.work.probabilities, &self.work.x, dummy, dummy],
                            PushParams { p: [w, used, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                            (w.div_ceil(256), 1, 1),
                            true,
                        );
                    }
                } else if let Some([_, post_ffn]) = &l.post_norms {
                    exec(
                        "rmsnorm",
                        [&post_ffn.buf, &self.work.down, dummy, &self.work.normalized, dummy, dummy],
                        PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                        (1, 1, 1),
                        true,
                    );
                    exec(
                        "residual",
                        [dummy, &self.work.normalized, dummy, &self.work.x, dummy, dummy],
                        PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                        (w.div_ceil(256), 1, 1),
                        true,
                    );
                } else if olmo2 {
                    if let Some(ffn_norm) = &l.ffn_norm {
                        exec(
                            "rmsnorm",
                            [&ffn_norm.buf, &self.work.down, dummy, &self.work.normalized, dummy, dummy],
                            PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                            (1, 1, 1),
                            true,
                        );
                        exec(
                            "residual",
                            [dummy, &self.work.normalized, dummy, &self.work.x, dummy, dummy],
                            PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                            (w.div_ceil(256), 1, 1),
                            true,
                        );
                    }
                } else if let Some(next_norm) = next_attn_norm {
                    exec(
                        "residual_rmsnorm",
                        [next_norm, &self.work.down, dummy, &self.work.normalized, &self.work.x, dummy],
                        PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                        (1, 1, 1),
                        true,
                    );
                    attn_normed = true;
                } else {
                    exec(
                        "residual",
                        [dummy, &self.work.down, dummy, &self.work.x, dummy, dummy],
                        PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                        (w.div_ceil(256), 1, 1),
                        true,
                    );
                }
            }

            // 3. Final R_1 exit + output norm + LM head / Argmax / Embed readback
            if mode != FinalMode::None {
                if let Some(r1) = self.plt1.as_ref().and_then(|p| p.r1_signs.as_ref()) {
                    let chunks = w / 256;
                    exec(
                        "plt1_r1_exit",
                        [dummy, r1, dummy, &self.work.x, dummy, dummy],
                        PushParams { p: [chunks, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                        (chunks, 1, 1),
                        true,
                    );
                }
                let final_in = if let Some(norm) = &self.weights.output_norm {
                    exec(
                        "rmsnorm",
                        [&norm.buf, &self.work.x, dummy, &self.work.normalized, dummy, dummy],
                        PushParams { p: [w, 0, 0, 0, 0, 0, 0, 0], f: [s.epsilon, 0.0, 0.0, 0.0] },
                        (1, 1, 1),
                        true,
                    );
                    &self.work.normalized
                } else {
                    &self.work.x
                };

                if mode == FinalMode::Embed {
                    unsafe {
                        let barrier = [ash::vk::MemoryBarrier::default()
                            .src_access_mask(ash::vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(ash::vk::AccessFlags::TRANSFER_READ)];
                        device.cmd_pipeline_barrier(
                            cmd,
                            ash::vk::PipelineStageFlags::COMPUTE_SHADER,
                            ash::vk::PipelineStageFlags::TRANSFER,
                            ash::vk::DependencyFlags::empty(),
                            &barrier,
                            &[],
                            &[],
                        );
                        let region = [ash::vk::BufferCopy::default().size((w as u64) * 4)];
                        device.cmd_copy_buffer(
                            cmd,
                            final_in.handle,
                            self.work.logits_staging.buf.handle,
                            &region,
                        );
                    }
                } else {
                    let head = self.weights.output.as_ref().unwrap_or(&self.weights.embedding);
                    exec(
                        "matvec",
                        [&head.buf, final_in, dummy, &self.work.logits, dummy, &self.work.ids],
                        PushParams {
                            p: [head.kind, head.width, head.rows, 0, 0, 0, 0, 0],
                            f: [0.0; 4],
                        },
                        (head.rows.div_ceil(8), 1, 1),
                        true,
                    );
                    if s.logit_scale != 1.0 {
                        exec(
                            "scale_vec",
                            [dummy, dummy, dummy, &self.work.logits, dummy, dummy],
                            PushParams {
                                p: [vocab, 0, 0, 0, 0, 0, 0, 0],
                                f: [s.logit_scale.recip(), 0.0, 0.0, 0.0],
                            },
                            (vocab.div_ceil(256), 1, 1),
                            true,
                        );
                    }
                    if let Some(gemma) = gemma
                        && gemma.final_softcap > 0.0
                    {
                        exec(
                            "softcap",
                            [dummy, dummy, dummy, &self.work.logits, dummy, dummy],
                            PushParams {
                                p: [vocab, 0, 0, 0, 0, 0, 0, 0],
                                f: [gemma.final_softcap, 0.0, 0.0, 0.0],
                            },
                            (vocab.div_ceil(256), 1, 1),
                            true,
                        );
                    }
                    if mode == FinalMode::GreedyArgmax {
                        exec(
                            "argmax_partials",
                            [dummy, &self.work.logits, dummy, &self.work.argmax_vals, dummy, &self.work.argmax_ids],
                            PushParams { p: [vocab, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                            (256, 1, 1),
                            true,
                        );
                        exec(
                            "argmax_final",
                            [dummy, &self.work.argmax_vals, dummy, dummy, dummy, &self.work.argmax_ids],
                            PushParams { p: [vocab, 0, 0, 0, 0, 0, 0, 0], f: [0.0; 4] },
                            (1, 1, 1),
                            false,
                        );
                        unsafe {
                            let barrier = [ash::vk::MemoryBarrier::default()
                                .src_access_mask(ash::vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(ash::vk::AccessFlags::TRANSFER_READ)];
                            device.cmd_pipeline_barrier(
                                cmd,
                                ash::vk::PipelineStageFlags::COMPUTE_SHADER,
                                ash::vk::PipelineStageFlags::TRANSFER,
                                ash::vk::DependencyFlags::empty(),
                                &barrier,
                                &[],
                                &[],
                            );
                            let region = [ash::vk::BufferCopy::default().size(8)];
                            device.cmd_copy_buffer(
                                cmd,
                                self.work.argmax_ids.handle,
                                self.work.argmax_staging.buf.handle,
                                &region,
                            );
                        }
                    } else {
                        unsafe {
                            let barrier = [ash::vk::MemoryBarrier::default()
                                .src_access_mask(ash::vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(ash::vk::AccessFlags::TRANSFER_READ)];
                            device.cmd_pipeline_barrier(
                                cmd,
                                ash::vk::PipelineStageFlags::COMPUTE_SHADER,
                                ash::vk::PipelineStageFlags::TRANSFER,
                                ash::vk::DependencyFlags::empty(),
                                &barrier,
                                &[],
                                &[],
                            );
                            let region = [ash::vk::BufferCopy::default().size(logits_bytes)];
                            device.cmd_copy_buffer(
                                cmd,
                                self.work.logits.handle,
                                self.work.logits_staging.buf.handle,
                                &region,
                            );
                        }
                    }
                }
            }
        })?;
        if let Some(err) = dispatch_err {
            return Err(err);
        }
        match mode {
            FinalMode::None | FinalMode::Embed => Ok(None),
            FinalMode::HostLogits => {
                self.work.logits_staging.read_f32(&mut self.logits);
                if self.logits.iter().any(|x| !x.is_finite()) {
                    return Err(failure("nonfinite logits; request poisoned"));
                }
                Ok(None)
            }
            FinalMode::GreedyArgmax => {
                let mut res = [0i32; 2];
                self.work.argmax_staging.read_i32(&mut res);
                if res[1] != 0 || res[0] < 0 || (res[0] as u32) >= vocab {
                    return Err(failure("nonfinite logits; request poisoned"));
                }
                Ok(Some(res[0]))
            }
        }
    }
    fn evaluate_batch(
        &mut self,
        tokens: &[i32],
        position: u32,
        mode: FinalMode,
    ) -> Result<Option<i32>> {
        let n = tokens.len() as u32;
        self.work.token_ids_staging.write_i32(tokens);
        let s = &self.weights.spec;
        let w = s.width as u32;
        let nw = n * w;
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
        let geglu = u32::from(gemma.is_some());
        let dummy = &self.ctx.dummy;
        let n_layers = self.weights.layers.len();
        let vocab = self.logits.len() as u32;
        let token_bytes = (tokens.len() * 4) as u64;
        let logits_bytes = (self.logits.len() * 4) as u64;
        let mut dispatch_err: Option<Error> = None;

        self.ctx.submit_one_shot(|device, cmd| {
            // Copy batch token IDs into device-local buffer.
            unsafe {
                let region = [ash::vk::BufferCopy::default().size(token_bytes)];
                device.cmd_copy_buffer(
                    cmd,
                    self.work.token_ids_staging.buf.handle,
                    self.work.token_ids.handle,
                    &region,
                );
                let barrier = [ash::vk::MemoryBarrier::default()
                    .src_access_mask(ash::vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(ash::vk::AccessFlags::SHADER_READ)];
                device.cmd_pipeline_barrier(
                    cmd,
                    ash::vk::PipelineStageFlags::TRANSFER,
                    ash::vk::PipelineStageFlags::COMPUTE_SHADER,
                    ash::vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
            }

            let mut bound_pipe = None;
            let mut exec = |name: &str,
                            bufs: [&Buffer; 6],
                            params: PushParams,
                            grid: (u32, u32, u32),
                            emit_barrier: bool| {
                if dispatch_err.is_none()
                    && let Err(e) = self.pipelines.dispatch_with_bound(
                        cmd,
                        &mut bound_pipe,
                        name,
                        bufs,
                        params,
                        grid,
                        emit_barrier,
                    )
                {
                    dispatch_err = Some(e);
                }
            };

            // 1. Batched token embedding (+ Gemma scale + PLT1 R_1 enter)
            exec(
                "embedding_batch",
                [
                    &self.weights.embedding.buf,
                    dummy,
                    dummy,
                    &self.work.x,
                    dummy,
                    &self.work.token_ids,
                ],
                PushParams {
                    p: [w, self.weights.embedding.kind, 0, 0, 0, 0, 0, 0],
                    f: [0.0; 4],
                },
                (w.div_ceil(256), n, 1),
                true,
            );
            if gemma.is_some() {
                exec(
                    "scale_vec",
                    [dummy, dummy, dummy, &self.work.x, dummy, dummy],
                    PushParams {
                        p: [nw, 0, 0, 0, 0, 0, 0, 0],
                        f: [(s.width as f32).sqrt(), 0.0, 0.0, 0.0],
                    },
                    (nw.div_ceil(256), 1, 1),
                    true,
                );
            } else if s.embedding_scale != 1.0 {
                exec(
                    "scale_vec",
                    [dummy, dummy, dummy, &self.work.x, dummy, dummy],
                    PushParams {
                        p: [nw, 0, 0, 0, 0, 0, 0, 0],
                        f: [s.embedding_scale, 0.0, 0.0, 0.0],
                    },
                    (nw.div_ceil(256), 1, 1),
                    true,
                );
            }
            if let Some(r1) = self.plt1.as_ref().and_then(|p| p.r1_signs.as_ref()) {
                let chunks = w / 256;
                exec(
                    "plt1_r1_enter",
                    [dummy, r1, dummy, &self.work.x, dummy, dummy],
                    PushParams {
                        p: [chunks, 0, 0, 0, 0, 0, 0, 0],
                        f: [0.0; 4],
                    },
                    (chunks * n, 1, 1),
                    true,
                );
            }

            let t_tiles_8 = n.div_ceil(8);
            let t_tiles_4 = n.div_ceil(4);
            let mut attn_normed = false;

            for (index, l) in self.weights.layers.iter().enumerate() {
                let gemma_attn = gemma.map(|g| g.attention(s, index));
                let rope_base = gemma_attn.map_or(s.rope_base, |(_, base, _)| base);

                let attn_in = if std::mem::take(&mut attn_normed) {
                    &self.work.normalized
                } else if olmo2 {
                    &self.work.x
                } else if let Some(norm) = &l.norm {
                    exec(
                        "rmsnorm_batch",
                        [
                            &norm.buf,
                            &self.work.x,
                            dummy,
                            &self.work.normalized,
                            dummy,
                            dummy,
                        ],
                        PushParams {
                            p: [w, 0, 0, 0, 0, 0, 0, 0],
                            f: [s.epsilon, 0.0, 0.0, 0.0],
                        },
                        (n, 1, 1),
                        true,
                    );
                    &self.work.normalized
                } else {
                    &self.work.x
                };

                // Batched Q, K, V projections
                if let Some(plt1) = &self.plt1 {
                    let pl = &plt1.layers[index];
                    let sb = plt1.state_bits;
                    if pl.q.skip_in && pl.k.skip_in && pl.v.skip_in {
                        for (pt, out) in [
                            (&pl.q, &self.work.q),
                            (&pl.k, &self.work.k),
                            (&pl.v, &self.work.v),
                        ] {
                            let cfg = plt1_cfg(pt.pair_bits, sb, pt.skip_out, false, false);
                            exec(
                                "plt1_hyb_matmul_batch",
                                [&pt.tiles, attn_in, &pt.meta, out, dummy, dummy],
                                PushParams {
                                    p: [pt.rows, pt.cols, cfg, n, 0, 0, 0, 0],
                                    f: [0.0; 4],
                                },
                                (pt.rows.div_ceil(256), t_tiles_4, 1),
                                false,
                            );
                        }
                        self.pipelines.barrier(cmd);
                    } else {
                        for (pt, out) in [
                            (&pl.q, &self.work.q),
                            (&pl.k, &self.work.k),
                            (&pl.v, &self.work.v),
                        ] {
                            let x_src = if pt.skip_in {
                                attn_in
                            } else {
                                let chunks = pt.cols / 256;
                                exec(
                                    "plt1_prep_input",
                                    [dummy, attn_in, &pt.meta, &self.work.plt1_x, dummy, dummy],
                                    PushParams {
                                        p: [chunks, pt.col_signs_off(), 0, 0, 0, 0, 0, 0],
                                        f: [0.0; 4],
                                    },
                                    (chunks * n, 1, 1),
                                    true,
                                );
                                &self.work.plt1_x
                            };
                            let cfg = plt1_cfg(pt.pair_bits, sb, pt.skip_out, false, false);
                            exec(
                                "plt1_hyb_matmul_batch",
                                [&pt.tiles, x_src, &pt.meta, out, dummy, dummy],
                                PushParams {
                                    p: [pt.rows, pt.cols, cfg, n, 0, 0, 0, 0],
                                    f: [0.0; 4],
                                },
                                (pt.rows.div_ceil(256), t_tiles_4, 1),
                                true,
                            );
                        }
                    }
                } else {
                    for (tensor, out) in [
                        (&l.q, &self.work.q),
                        (&l.k, &self.work.k),
                        (&l.v, &self.work.v),
                    ] {
                        exec(
                            "matmul_batch",
                            [&tensor.buf, attn_in, dummy, out, dummy, dummy],
                            PushParams {
                                p: [tensor.kind, tensor.width, tensor.rows, n, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (tensor.rows.div_ceil(8), t_tiles_8, 1),
                            false,
                        );
                    }
                    self.pipelines.barrier(cmd);
                }

                if let Some(biases) = &l.qkv_bias {
                    for (out, bias) in [
                        (&self.work.q, &biases[0]),
                        (&self.work.k, &biases[1]),
                        (&self.work.v, &biases[2]),
                    ] {
                        exec(
                            "add_row_bias_batch",
                            [&bias.buf, dummy, dummy, out, dummy, dummy],
                            PushParams {
                                p: [bias.width, 0, 0, 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (bias.width.div_ceil(256), n, 1),
                            false,
                        );
                    }
                    self.pipelines.barrier(cmd);
                }

                if l.q_norm.is_some() || l.k_norm.is_some() {
                    for (norm, vec_buf, size) in
                        [(&l.q_norm, &self.work.q, qw), (&l.k_norm, &self.work.k, kw)]
                    {
                        if let Some(norm) = norm {
                            let norm_w = if olmo2 || olmoe { size } else { dim };
                            exec(
                                "head_norm_batch",
                                [&norm.buf, dummy, dummy, vec_buf, dummy, dummy],
                                PushParams {
                                    p: [norm_w, size, 0, 0, 0, 0, 0, 0],
                                    f: [s.epsilon, 0.0, 0.0, 0.0],
                                },
                                (size / norm_w, n, 1),
                                false,
                            );
                        }
                    }
                    self.pipelines.barrier(cmd);
                }

                let factors_buf = self.weights.rope_factors.as_ref().map_or(dummy, |f| &f.buf);
                let has_factors = u32::from(self.weights.rope_factors.is_some());
                let q_pairs = (qw / dim) * (rotary_dim / 2);
                exec(
                    "rotary_batch",
                    [dummy, dummy, factors_buf, &self.work.q, dummy, dummy],
                    PushParams {
                        p: [qw, dim, position, neox, rotary_dim, has_factors, 0, 0],
                        f: [rope_base, s.rope_attn_factor, 0.0, 0.0],
                    },
                    (q_pairs.div_ceil(256), n, 1),
                    false,
                );
                exec(
                    "rotary_kv_cache_batch",
                    [
                        factors_buf,
                        &self.work.k,
                        &self.work.v,
                        &self.keys[index],
                        &self.values[index],
                        dummy,
                    ],
                    PushParams {
                        p: [kw, dim, position, neox, rotary_dim, has_factors, 0, 0],
                        f: [rope_base, s.rope_attn_factor, 0.0, 0.0],
                    },
                    (kw.div_ceil(256), n, 1),
                    true,
                );

                let (window, scale, softcap) = match gemma_attn {
                    Some((win, _, sc)) => (win as u32, sc, gemma.unwrap().attention_softcap),
                    None => (
                        0u32,
                        s.attention_scale.unwrap_or_else(|| (s.dim as f32).sqrt().recip()),
                        0.0f32,
                    ),
                };
                exec(
                    "attention_batch",
                    [
                        &self.values[index],
                        &self.work.q,
                        &self.keys[index],
                        &self.work.attended,
                        dummy,
                        dummy,
                    ],
                    PushParams {
                        p: [dim, heads, kv_heads, position + 1, window, 0, 0, 0],
                        f: [scale, softcap, 0.0, 0.0],
                    },
                    (heads, n, 1),
                    true,
                );

                // Batched O projection
                if let Some(plt1) = &self.plt1 {
                    let pl = &plt1.layers[index];
                    let sb = plt1.state_bits;
                    let o_in = if pl.o.skip_in {
                        &self.work.attended
                    } else {
                        let chunks = pl.o.cols / 256;
                        exec(
                            "plt1_prep_input",
                            [
                                dummy,
                                &self.work.attended,
                                &pl.o.meta,
                                &self.work.plt1_x,
                                dummy,
                                dummy,
                            ],
                            PushParams {
                                p: [chunks, pl.o.col_signs_off(), 0, 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (chunks * n, 1, 1),
                            true,
                        );
                        &self.work.plt1_x
                    };
                    let cfg = plt1_cfg(pl.o.pair_bits, sb, pl.o.skip_out, false, false);
                    exec(
                        "plt1_hyb_matmul_batch",
                        [&pl.o.tiles, o_in, &pl.o.meta, &self.work.projected, dummy, dummy],
                        PushParams {
                            p: [pl.o.rows, pl.o.cols, cfg, n, 0, 0, 0, 0],
                            f: [0.0; 4],
                        },
                        (pl.o.rows.div_ceil(256), t_tiles_4, 1),
                        true,
                    );
                } else {
                    exec(
                        "matmul_batch",
                        [
                            &l.output.buf,
                            &self.work.attended,
                            dummy,
                            &self.work.projected,
                            dummy,
                            dummy,
                        ],
                        PushParams {
                            p: [l.output.kind, l.output.width, l.output.rows, n, 0, 0, 0, 0],
                            f: [0.0; 4],
                        },
                        (l.output.rows.div_ceil(8), t_tiles_8, 1),
                        true,
                    );
                }

                // Post-attention residual + FFN input norm
                let ffn_in = if l.post_norms.is_none() && !olmo2 && s.residual_scale == 1.0 {
                    if let Some(ffn_norm) = &l.ffn_norm {
                        exec(
                            "residual_rmsnorm_batch",
                            [
                                &ffn_norm.buf,
                                &self.work.projected,
                                dummy,
                                &self.work.normalized,
                                &self.work.x,
                                dummy,
                            ],
                            PushParams {
                                p: [w, 0, 0, 0, 0, 0, 0, 0],
                                f: [s.epsilon, 0.0, 0.0, 0.0],
                            },
                            (n, 1, 1),
                            true,
                        );
                        &self.work.normalized
                    } else {
                        exec(
                            "residual",
                            [dummy, &self.work.projected, dummy, &self.work.x, dummy, dummy],
                            PushParams {
                                p: [nw, 0, 0, 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (nw.div_ceil(256), 1, 1),
                            true,
                        );
                        &self.work.x
                    }
                } else {
                    if let Some([post_attn, _]) = &l.post_norms {
                        exec(
                            "rmsnorm_batch",
                            [
                                &post_attn.buf,
                                &self.work.projected,
                                dummy,
                                &self.work.normalized,
                                dummy,
                                dummy,
                            ],
                            PushParams {
                                p: [w, 0, 0, 0, 0, 0, 0, 0],
                                f: [s.epsilon, 0.0, 0.0, 0.0],
                            },
                            (n, 1, 1),
                            true,
                        );
                        exec(
                            "residual",
                            [dummy, &self.work.normalized, dummy, &self.work.x, dummy, dummy],
                            PushParams {
                                p: [nw, 0, 0, 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (nw.div_ceil(256), 1, 1),
                            true,
                        );
                    } else if olmo2
                        && let Some(norm) = &l.norm
                    {
                        exec(
                            "rmsnorm_batch",
                            [
                                &norm.buf,
                                &self.work.projected,
                                dummy,
                                &self.work.normalized,
                                dummy,
                                dummy,
                            ],
                            PushParams {
                                p: [w, 0, 0, 0, 0, 0, 0, 0],
                                f: [s.epsilon, 0.0, 0.0, 0.0],
                            },
                            (n, 1, 1),
                            true,
                        );
                        exec(
                            "residual",
                            [dummy, &self.work.normalized, dummy, &self.work.x, dummy, dummy],
                            PushParams {
                                p: [nw, 0, 0, 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (nw.div_ceil(256), 1, 1),
                            true,
                        );
                    } else {
                        if s.residual_scale != 1.0 {
                            exec(
                                "scale_vec",
                                [dummy, dummy, dummy, &self.work.projected, dummy, dummy],
                                PushParams {
                                    p: [nw, 0, 0, 0, 0, 0, 0, 0],
                                    f: [s.residual_scale, 0.0, 0.0, 0.0],
                                },
                                (nw.div_ceil(256), 1, 1),
                                true,
                            );
                        }
                        exec(
                            "residual",
                            [dummy, &self.work.projected, dummy, &self.work.x, dummy, dummy],
                            PushParams {
                                p: [nw, 0, 0, 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (nw.div_ceil(256), 1, 1),
                            true,
                        );
                    }
                    if olmo2 {
                        &self.work.x
                    } else if let Some(ffn_norm) = &l.ffn_norm {
                        exec(
                            "rmsnorm_batch",
                            [
                                &ffn_norm.buf,
                                &self.work.x,
                                dummy,
                                &self.work.normalized,
                                dummy,
                                dummy,
                            ],
                            PushParams {
                                p: [w, 0, 0, 0, 0, 0, 0, 0],
                                f: [s.epsilon, 0.0, 0.0, 0.0],
                            },
                            (n, 1, 1),
                            true,
                        );
                        &self.work.normalized
                    } else {
                        &self.work.x
                    }
                };

                let next_attn_norm = if index + 1 < n_layers && !olmo2 && s.residual_scale == 1.0 {
                    self.weights.layers[index + 1].norm.as_ref().map(|t| &t.buf)
                } else {
                    None
                };

                if let Some(router_t) = &l.router {
                    // MoE FFN: record all `n` tokens in a single command buffer without host round-trips!
                    for tok in 0..n {
                        let tok_off = tok * w;
                        exec(
                            "matvec",
                            [
                                &router_t.buf,
                                ffn_in,
                                dummy,
                                &self.work.router,
                                dummy,
                                &self.work.ids,
                            ],
                            PushParams {
                                p: [
                                    router_t.kind,
                                    router_t.width,
                                    router_t.rows,
                                    0,
                                    0,
                                    tok_off,
                                    0,
                                    0,
                                ],
                                f: [0.0; 4],
                            },
                            (router_t.rows.div_ceil(8), 1, 1),
                            true,
                        );
                        exec(
                            "router",
                            [
                                dummy,
                                &self.work.router,
                                dummy,
                                &self.work.probabilities,
                                dummy,
                                &self.work.ids,
                            ],
                            PushParams {
                                p: [experts, used, u32::from(olmoe), 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (1, 1, 1),
                            true,
                        );

                        if let Some(plt1) = &self.plt1 {
                            let pl = &plt1.layers[index];
                            let sb = plt1.state_bits;
                            if pl.gate.skip_in && pl.up.skip_in && pl.gate.cols == pl.up.cols {
                                let rb_total = (pl.gate.rows.div_ceil(256)
                                    + pl.up.rows.div_ceil(256))
                                    * used;
                                let (splits, tps) = plt1_splits(pl.gate.cols, rb_total);
                                if splits == 1 {
                                    for (pt, out) in
                                        [(&pl.gate, &self.work.gate), (&pl.up, &self.work.up)]
                                    {
                                        let cfg = plt1_cfg(pt.pair_bits, sb, pt.skip_out, true, false);
                                        exec(
                                            "plt1_hyb_matmul",
                                            [
                                                &pt.tiles,
                                                ffn_in,
                                                &pt.meta,
                                                out,
                                                dummy,
                                                &self.work.ids,
                                            ],
                                            PushParams {
                                                p: [pt.rows, pt.cols, cfg, tps, 1, 0, tok_off, 0],
                                                f: [0.0; 4],
                                            },
                                            (pt.rows.div_ceil(256), used, 1),
                                            false,
                                        );
                                    }
                                    self.pipelines.barrier(cmd);
                                } else {
                                    let elems_g = used * pl.gate.rows;
                                    let elems_u = used * pl.up.rows;
                                    let off_g = 0u32;
                                    let off_u = splits * elems_g;
                                    for (pt, p_off) in [(&pl.gate, off_g), (&pl.up, off_u)] {
                                        let cfg = plt1_cfg(pt.pair_bits, sb, pt.skip_out, true, false);
                                        exec(
                                            "plt1_hyb_matmul",
                                            [
                                                &pt.tiles,
                                                ffn_in,
                                                &pt.meta,
                                                &self.work.plt1_partials,
                                                dummy,
                                                &self.work.ids,
                                            ],
                                            PushParams {
                                                p: [
                                                    pt.rows, pt.cols, cfg, tps, splits, p_off,
                                                    tok_off, used,
                                                ],
                                                f: [0.0; 4],
                                            },
                                            (pt.rows.div_ceil(256), used, splits),
                                            false,
                                        );
                                    }
                                    self.pipelines.barrier(cmd);
                                    for (elems, p_off, out) in [
                                        (elems_g, off_g, &self.work.gate),
                                        (elems_u, off_u, &self.work.up),
                                    ] {
                                        exec(
                                            "plt1_splitk_reduce",
                                            [
                                                dummy,
                                                &self.work.plt1_partials,
                                                dummy,
                                                out,
                                                dummy,
                                                dummy,
                                            ],
                                            PushParams {
                                                p: [elems, splits, p_off, 0, 0, 0, 0, 0],
                                                f: [0.0; 4],
                                            },
                                            (elems.div_ceil(256), 1, 1),
                                            false,
                                        );
                                    }
                                    self.pipelines.barrier(cmd);
                                }
                            } else {
                                for (pt, out) in
                                    [(&pl.gate, &self.work.gate), (&pl.up, &self.work.up)]
                                {
                                    let (x_src, x_off) = if pt.skip_in {
                                        (ffn_in, tok_off)
                                    } else {
                                        let chunks = pt.cols / 256;
                                        exec(
                                            "plt1_prep_input",
                                            [
                                                dummy,
                                                ffn_in,
                                                &pt.meta,
                                                &self.work.plt1_x,
                                                dummy,
                                                dummy,
                                            ],
                                            PushParams {
                                                p: [
                                                    chunks,
                                                    pt.col_signs_off(),
                                                    tok_off,
                                                    0,
                                                    0,
                                                    0,
                                                    0,
                                                    0,
                                                ],
                                                f: [0.0; 4],
                                            },
                                            (chunks, 1, 1),
                                            true,
                                        );
                                        (&self.work.plt1_x, 0u32)
                                    };
                                    let (splits, tps) =
                                        plt1_splits(pt.cols, pt.rows.div_ceil(256) * used);
                                    let cfg = plt1_cfg(pt.pair_bits, sb, pt.skip_out, true, false);
                                    let elems = used * pt.rows;
                                    if splits == 1 {
                                        exec(
                                            "plt1_hyb_matmul",
                                            [
                                                &pt.tiles,
                                                x_src,
                                                &pt.meta,
                                                out,
                                                dummy,
                                                &self.work.ids,
                                            ],
                                            PushParams {
                                                p: [pt.rows, pt.cols, cfg, tps, 1, 0, x_off, 0],
                                                f: [0.0; 4],
                                            },
                                            (pt.rows.div_ceil(256), used, 1),
                                            true,
                                        );
                                    } else {
                                        exec(
                                            "plt1_hyb_matmul",
                                            [
                                                &pt.tiles,
                                                x_src,
                                                &pt.meta,
                                                &self.work.plt1_partials,
                                                dummy,
                                                &self.work.ids,
                                            ],
                                            PushParams {
                                                p: [
                                                    pt.rows, pt.cols, cfg, tps, splits, 0, x_off,
                                                    used,
                                                ],
                                                f: [0.0; 4],
                                            },
                                            (pt.rows.div_ceil(256), used, splits),
                                            true,
                                        );
                                        exec(
                                            "plt1_splitk_reduce",
                                            [
                                                dummy,
                                                &self.work.plt1_partials,
                                                dummy,
                                                out,
                                                dummy,
                                                dummy,
                                            ],
                                            PushParams {
                                                p: [elems, splits, 0, 0, 0, 0, 0, 0],
                                                f: [0.0; 4],
                                            },
                                            (elems.div_ceil(256), 1, 1),
                                            true,
                                        );
                                    }
                                }
                            }

                            let down_in = if !pl.down.skip_in {
                                let chunks_per_item = pl.down.cols / 256;
                                exec(
                                    "plt1_swiglu_prep",
                                    [
                                        dummy,
                                        &self.work.gate,
                                        &pl.down.meta,
                                        &self.work.plt1_x,
                                        &self.work.up,
                                        dummy,
                                    ],
                                    PushParams {
                                        p: [
                                            chunks_per_item,
                                            pl.down.col_signs_off(),
                                            geglu,
                                            0,
                                            0,
                                            0,
                                            0,
                                            0,
                                        ],
                                        f: [0.0; 4],
                                    },
                                    (chunks_per_item * used, 1, 1),
                                    true,
                                );
                                &self.work.plt1_x
                            } else {
                                let act_count = used * (s.hidden as u32);
                                exec(
                                    "swiglu",
                                    [dummy, &self.work.up, dummy, &self.work.gate, dummy, dummy],
                                    PushParams {
                                        p: [act_count, geglu, 0, 0, 0, 0, 0, 0],
                                        f: [0.0; 4],
                                    },
                                    (act_count.div_ceil(256), 1, 1),
                                    true,
                                );
                                &self.work.gate
                            };

                            let (splits, tps) =
                                plt1_splits(pl.down.cols, pl.down.rows.div_ceil(256) * used);
                            let cfg = plt1_cfg(pl.down.pair_bits, sb, pl.down.skip_out, true, true);
                            let down_elems = used * pl.down.rows;
                            if splits == 1 {
                                exec(
                                    "plt1_hyb_matmul",
                                    [
                                        &pl.down.tiles,
                                        down_in,
                                        &pl.down.meta,
                                        &self.work.down,
                                        dummy,
                                        &self.work.ids,
                                    ],
                                    PushParams {
                                        p: [pl.down.rows, pl.down.cols, cfg, tps, 1, 0, 0, 0],
                                        f: [0.0; 4],
                                    },
                                    (pl.down.rows.div_ceil(256), used, 1),
                                    true,
                                );
                            } else {
                                exec(
                                    "plt1_hyb_matmul",
                                    [
                                        &pl.down.tiles,
                                        down_in,
                                        &pl.down.meta,
                                        &self.work.plt1_partials,
                                        dummy,
                                        &self.work.ids,
                                    ],
                                    PushParams {
                                        p: [
                                            pl.down.rows,
                                            pl.down.cols,
                                            cfg,
                                            tps,
                                            splits,
                                            0,
                                            0,
                                            used,
                                        ],
                                        f: [0.0; 4],
                                    },
                                    (pl.down.rows.div_ceil(256), used, splits),
                                    true,
                                );
                                exec(
                                    "plt1_splitk_reduce",
                                    [
                                        dummy,
                                        &self.work.plt1_partials,
                                        dummy,
                                        &self.work.down,
                                        dummy,
                                        dummy,
                                    ],
                                    PushParams {
                                        p: [down_elems, splits, 0, 0, 0, 0, 0, 0],
                                        f: [0.0; 4],
                                    },
                                    (down_elems.div_ceil(256), 1, 1),
                                    true,
                                );
                            }
                        } else {
                            let gate = l.gate.as_ref().unwrap();
                            exec(
                                "matvec",
                                [
                                    &gate.buf,
                                    ffn_in,
                                    dummy,
                                    &self.work.gate,
                                    dummy,
                                    &self.work.ids,
                                ],
                                PushParams {
                                    p: [gate.kind, gate.width, gate.rows, 1, 0, tok_off, 0, 0],
                                    f: [0.0; 4],
                                },
                                (gate.rows.div_ceil(8), used, 1),
                                false,
                            );
                            exec(
                                "matvec",
                                [
                                    &l.up.buf,
                                    ffn_in,
                                    dummy,
                                    &self.work.up,
                                    dummy,
                                    &self.work.ids,
                                ],
                                PushParams {
                                    p: [l.up.kind, l.up.width, l.up.rows, 1, 0, tok_off, 0, 0],
                                    f: [0.0; 4],
                                },
                                (l.up.rows.div_ceil(8), used, 1),
                                true,
                            );
                            let act_count = (s.hidden * s.used) as u32;
                            exec(
                                "swiglu",
                                [dummy, &self.work.up, dummy, &self.work.gate, dummy, dummy],
                                PushParams {
                                    p: [act_count, geglu, 0, 0, 0, 0, 0, 0],
                                    f: [0.0; 4],
                                },
                                (act_count.div_ceil(256), 1, 1),
                                true,
                            );
                            exec(
                                "matvec",
                                [
                                    &l.down.buf,
                                    &self.work.gate,
                                    dummy,
                                    &self.work.down,
                                    dummy,
                                    &self.work.ids,
                                ],
                                PushParams {
                                    p: [l.down.kind, l.down.width, l.down.rows, 1, 1, 0, 0, 0],
                                    f: [0.0; 4],
                                },
                                (l.down.rows.div_ceil(8), used, 1),
                                true,
                            );
                        }

                        if let Some(next_norm) = next_attn_norm {
                            exec(
                                "combine_experts_rmsnorm",
                                [
                                    next_norm,
                                    &self.work.down,
                                    &self.work.probabilities,
                                    &self.work.normalized,
                                    &self.work.x,
                                    dummy,
                                ],
                                PushParams {
                                    p: [w, used, tok_off, tok_off, 0, 0, 0, 0],
                                    f: [s.epsilon, 0.0, 0.0, 0.0],
                                },
                                (1, 1, 1),
                                true,
                            );
                        } else {
                            exec(
                                "combine_experts",
                                [
                                    dummy,
                                    &self.work.down,
                                    &self.work.probabilities,
                                    &self.work.x,
                                    dummy,
                                    dummy,
                                ],
                                PushParams {
                                    p: [w, used, tok_off, 0, 0, 0, 0, 0],
                                    f: [0.0; 4],
                                },
                                (w.div_ceil(256), 1, 1),
                                true,
                            );
                        }
                    }
                    if next_attn_norm.is_some() {
                        attn_normed = true;
                    }
                } else {
                    // Dense batched FFN
                    if let Some(plt1) = &self.plt1 {
                        let pl = &plt1.layers[index];
                        let sb = plt1.state_bits;
                        if pl.gate.skip_in && pl.up.skip_in {
                            for (pt, out) in [(&pl.gate, &self.work.gate), (&pl.up, &self.work.up)]
                            {
                                let cfg = plt1_cfg(pt.pair_bits, sb, pt.skip_out, false, false);
                                exec(
                                    "plt1_hyb_matmul_batch",
                                    [&pt.tiles, ffn_in, &pt.meta, out, dummy, dummy],
                                    PushParams {
                                        p: [pt.rows, pt.cols, cfg, n, 0, 0, 0, 0],
                                        f: [0.0; 4],
                                    },
                                    (pt.rows.div_ceil(256), t_tiles_4, 1),
                                    false,
                                );
                            }
                            self.pipelines.barrier(cmd);
                        } else {
                            for (pt, out) in [(&pl.gate, &self.work.gate), (&pl.up, &self.work.up)]
                            {
                                let x_src = if pt.skip_in {
                                    ffn_in
                                } else {
                                    let chunks = pt.cols / 256;
                                    exec(
                                        "plt1_prep_input",
                                        [
                                            dummy,
                                            ffn_in,
                                            &pt.meta,
                                            &self.work.plt1_x,
                                            dummy,
                                            dummy,
                                        ],
                                        PushParams {
                                            p: [chunks, pt.col_signs_off(), 0, 0, 0, 0, 0, 0],
                                            f: [0.0; 4],
                                        },
                                        (chunks * n, 1, 1),
                                        true,
                                    );
                                    &self.work.plt1_x
                                };
                                let cfg = plt1_cfg(pt.pair_bits, sb, pt.skip_out, false, false);
                                exec(
                                    "plt1_hyb_matmul_batch",
                                    [&pt.tiles, x_src, &pt.meta, out, dummy, dummy],
                                    PushParams {
                                        p: [pt.rows, pt.cols, cfg, n, 0, 0, 0, 0],
                                        f: [0.0; 4],
                                    },
                                    (pt.rows.div_ceil(256), t_tiles_4, 1),
                                    true,
                                );
                            }
                        }

                        let down_in = if !pl.down.skip_in {
                            let chunks_per_item = pl.down.cols / 256;
                            exec(
                                "plt1_swiglu_prep",
                                [
                                    dummy,
                                    &self.work.gate,
                                    &pl.down.meta,
                                    &self.work.plt1_x,
                                    &self.work.up,
                                    dummy,
                                ],
                                PushParams {
                                    p: [
                                        chunks_per_item,
                                        pl.down.col_signs_off(),
                                        geglu,
                                        0,
                                        0,
                                        0,
                                        0,
                                        0,
                                    ],
                                    f: [0.0; 4],
                                },
                                (chunks_per_item * n, 1, 1),
                                true,
                            );
                            &self.work.plt1_x
                        } else {
                            let act_count = n * (s.hidden as u32);
                            exec(
                                "swiglu",
                                [dummy, &self.work.up, dummy, &self.work.gate, dummy, dummy],
                                PushParams {
                                    p: [act_count, geglu, 0, 0, 0, 0, 0, 0],
                                    f: [0.0; 4],
                                },
                                (act_count.div_ceil(256), 1, 1),
                                true,
                            );
                            &self.work.gate
                        };

                        let cfg =
                            plt1_cfg(pl.down.pair_bits, sb, pl.down.skip_out, false, false);
                        exec(
                            "plt1_hyb_matmul_batch",
                            [
                                &pl.down.tiles,
                                down_in,
                                &pl.down.meta,
                                &self.work.down,
                                dummy,
                                dummy,
                            ],
                            PushParams {
                                p: [pl.down.rows, pl.down.cols, cfg, n, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (pl.down.rows.div_ceil(256), t_tiles_4, 1),
                            true,
                        );
                    } else {
                        let gate = l.gate.as_ref().unwrap();
                        exec(
                            "matmul_batch",
                            [&gate.buf, ffn_in, dummy, &self.work.gate, dummy, dummy],
                            PushParams {
                                p: [gate.kind, gate.width, gate.rows, n, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (gate.rows.div_ceil(8), t_tiles_8, 1),
                            false,
                        );
                        exec(
                            "matmul_batch",
                            [&l.up.buf, ffn_in, dummy, &self.work.up, dummy, dummy],
                            PushParams {
                                p: [l.up.kind, l.up.width, l.up.rows, n, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (l.up.rows.div_ceil(8), t_tiles_8, 1),
                            true,
                        );
                        let act_count = n * (s.hidden as u32);
                        exec(
                            "swiglu",
                            [dummy, &self.work.up, dummy, &self.work.gate, dummy, dummy],
                            PushParams {
                                p: [act_count, geglu, 0, 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (act_count.div_ceil(256), 1, 1),
                            true,
                        );
                        exec(
                            "matmul_batch",
                            [
                                &l.down.buf,
                                &self.work.gate,
                                dummy,
                                &self.work.down,
                                dummy,
                                dummy,
                            ],
                            PushParams {
                                p: [l.down.kind, l.down.width, l.down.rows, n, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (l.down.rows.div_ceil(8), t_tiles_8, 1),
                            true,
                        );
                    }

                    if let Some([_, post_ffn]) = &l.post_norms {
                        exec(
                            "rmsnorm_batch",
                            [
                                &post_ffn.buf,
                                &self.work.down,
                                dummy,
                                &self.work.normalized,
                                dummy,
                                dummy,
                            ],
                            PushParams {
                                p: [w, 0, 0, 0, 0, 0, 0, 0],
                                f: [s.epsilon, 0.0, 0.0, 0.0],
                            },
                            (n, 1, 1),
                            true,
                        );
                        exec(
                            "residual",
                            [dummy, &self.work.normalized, dummy, &self.work.x, dummy, dummy],
                            PushParams {
                                p: [nw, 0, 0, 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (nw.div_ceil(256), 1, 1),
                            true,
                        );
                    } else if olmo2 {
                        if let Some(ffn_norm) = &l.ffn_norm {
                            exec(
                                "rmsnorm_batch",
                                [
                                    &ffn_norm.buf,
                                    &self.work.down,
                                    dummy,
                                    &self.work.normalized,
                                    dummy,
                                    dummy,
                                ],
                                PushParams {
                                    p: [w, 0, 0, 0, 0, 0, 0, 0],
                                    f: [s.epsilon, 0.0, 0.0, 0.0],
                                },
                                (n, 1, 1),
                                true,
                            );
                            exec(
                                "residual",
                                [
                                    dummy,
                                    &self.work.normalized,
                                    dummy,
                                    &self.work.x,
                                    dummy,
                                    dummy,
                                ],
                                PushParams {
                                    p: [nw, 0, 0, 0, 0, 0, 0, 0],
                                    f: [0.0; 4],
                                },
                                (nw.div_ceil(256), 1, 1),
                                true,
                            );
                        }
                    } else if let Some(next_norm) = next_attn_norm {
                        exec(
                            "residual_rmsnorm_batch",
                            [
                                next_norm,
                                &self.work.down,
                                dummy,
                                &self.work.normalized,
                                &self.work.x,
                                dummy,
                            ],
                            PushParams {
                                p: [w, 0, 0, 0, 0, 0, 0, 0],
                                f: [s.epsilon, 0.0, 0.0, 0.0],
                            },
                            (n, 1, 1),
                            true,
                        );
                        attn_normed = true;
                    } else {
                        if s.residual_scale != 1.0 {
                            exec(
                                "scale_vec",
                                [dummy, dummy, dummy, &self.work.down, dummy, dummy],
                                PushParams {
                                    p: [nw, 0, 0, 0, 0, 0, 0, 0],
                                    f: [s.residual_scale, 0.0, 0.0, 0.0],
                                },
                                (nw.div_ceil(256), 1, 1),
                                true,
                            );
                        }
                        exec(
                            "residual",
                            [dummy, &self.work.down, dummy, &self.work.x, dummy, dummy],
                            PushParams {
                                p: [nw, 0, 0, 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (nw.div_ceil(256), 1, 1),
                            true,
                        );
                    }
                }
            }

            if mode != FinalMode::None {
                exec(
                    "copy_last_token",
                    [dummy, &self.work.x, dummy, &self.work.projected, dummy, dummy],
                    PushParams {
                        p: [w, n - 1, 0, 0, 0, 0, 0, 0],
                        f: [0.0; 4],
                    },
                    (w.div_ceil(256), 1, 1),
                    true,
                );
                if let Some(r1) = self.plt1.as_ref().and_then(|p| p.r1_signs.as_ref()) {
                    let chunks = w / 256;
                    exec(
                        "plt1_r1_exit",
                        [dummy, r1, dummy, &self.work.projected, dummy, dummy],
                        PushParams {
                            p: [chunks, 0, 0, 0, 0, 0, 0, 0],
                            f: [0.0; 4],
                        },
                        (chunks, 1, 1),
                        true,
                    );
                }
                let final_in = if let Some(norm) = &self.weights.output_norm {
                    exec(
                        "rmsnorm",
                        [
                            &norm.buf,
                            &self.work.projected,
                            dummy,
                            &self.work.normalized,
                            dummy,
                            dummy,
                        ],
                        PushParams {
                            p: [w, 0, 0, 0, 0, 0, 0, 0],
                            f: [s.epsilon, 0.0, 0.0, 0.0],
                        },
                        (1, 1, 1),
                        true,
                    );
                    &self.work.normalized
                } else {
                    &self.work.projected
                };

                if mode == FinalMode::Embed {
                    unsafe {
                        let barrier = [ash::vk::MemoryBarrier::default()
                            .src_access_mask(ash::vk::AccessFlags::SHADER_WRITE)
                            .dst_access_mask(ash::vk::AccessFlags::TRANSFER_READ)];
                        device.cmd_pipeline_barrier(
                            cmd,
                            ash::vk::PipelineStageFlags::COMPUTE_SHADER,
                            ash::vk::PipelineStageFlags::TRANSFER,
                            ash::vk::DependencyFlags::empty(),
                            &barrier,
                            &[],
                            &[],
                        );
                        let region = [ash::vk::BufferCopy::default().size((w as u64) * 4)];
                        device.cmd_copy_buffer(
                            cmd,
                            final_in.handle,
                            self.work.logits_staging.buf.handle,
                            &region,
                        );
                    }
                } else {
                    let head = self.weights.output.as_ref().unwrap_or(&self.weights.embedding);
                    exec(
                        "matvec",
                        [
                            &head.buf,
                            final_in,
                            dummy,
                            &self.work.logits,
                            dummy,
                            &self.work.ids,
                        ],
                        PushParams {
                            p: [head.kind, head.width, head.rows, 0, 0, 0, 0, 0],
                            f: [0.0; 4],
                        },
                        (head.rows.div_ceil(8), 1, 1),
                        true,
                    );
                    if s.logit_scale != 1.0 {
                        exec(
                            "scale_vec",
                            [dummy, dummy, dummy, &self.work.logits, dummy, dummy],
                            PushParams {
                                p: [vocab, 0, 0, 0, 0, 0, 0, 0],
                                f: [s.logit_scale.recip(), 0.0, 0.0, 0.0],
                            },
                            (vocab.div_ceil(256), 1, 1),
                            true,
                        );
                    }
                    if let Some(gemma) = gemma
                        && gemma.final_softcap > 0.0
                    {
                        exec(
                            "softcap",
                            [dummy, dummy, dummy, &self.work.logits, dummy, dummy],
                            PushParams {
                                p: [vocab, 0, 0, 0, 0, 0, 0, 0],
                                f: [gemma.final_softcap, 0.0, 0.0, 0.0],
                            },
                            (vocab.div_ceil(256), 1, 1),
                            true,
                        );
                    }
                    if mode == FinalMode::GreedyArgmax {
                        exec(
                            "argmax_partials",
                            [
                                dummy,
                                &self.work.logits,
                                dummy,
                                &self.work.argmax_vals,
                                dummy,
                                &self.work.argmax_ids,
                            ],
                            PushParams {
                                p: [vocab, 0, 0, 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (256, 1, 1),
                            true,
                        );
                        exec(
                            "argmax_final",
                            [
                                dummy,
                                &self.work.argmax_vals,
                                dummy,
                                dummy,
                                dummy,
                                &self.work.argmax_ids,
                            ],
                            PushParams {
                                p: [vocab, 0, 0, 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (1, 1, 1),
                            false,
                        );
                        unsafe {
                            let barrier = [ash::vk::MemoryBarrier::default()
                                .src_access_mask(ash::vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(ash::vk::AccessFlags::TRANSFER_READ)];
                            device.cmd_pipeline_barrier(
                                cmd,
                                ash::vk::PipelineStageFlags::COMPUTE_SHADER,
                                ash::vk::PipelineStageFlags::TRANSFER,
                                ash::vk::DependencyFlags::empty(),
                                &barrier,
                                &[],
                                &[],
                            );
                            let region = [ash::vk::BufferCopy::default().size(8)];
                            device.cmd_copy_buffer(
                                cmd,
                                self.work.argmax_ids.handle,
                                self.work.argmax_staging.buf.handle,
                                &region,
                            );
                        }
                    } else {
                        unsafe {
                            let barrier = [ash::vk::MemoryBarrier::default()
                                .src_access_mask(ash::vk::AccessFlags::SHADER_WRITE)
                                .dst_access_mask(ash::vk::AccessFlags::TRANSFER_READ)];
                            device.cmd_pipeline_barrier(
                                cmd,
                                ash::vk::PipelineStageFlags::COMPUTE_SHADER,
                                ash::vk::PipelineStageFlags::TRANSFER,
                                ash::vk::DependencyFlags::empty(),
                                &barrier,
                                &[],
                                &[],
                            );
                            let region = [ash::vk::BufferCopy::default().size(logits_bytes)];
                            device.cmd_copy_buffer(
                                cmd,
                                self.work.logits.handle,
                                self.work.logits_staging.buf.handle,
                                &region,
                            );
                        }
                    }
                }
            }
        })?;
        if let Some(err) = dispatch_err {
            return Err(err);
        }
        match mode {
            FinalMode::None | FinalMode::Embed => Ok(None),
            FinalMode::HostLogits => {
                self.work.logits_staging.read_f32(&mut self.logits);
                if self.logits.iter().any(|x| !x.is_finite()) {
                    return Err(failure("nonfinite logits; request poisoned"));
                }
                Ok(None)
            }
            FinalMode::GreedyArgmax => {
                let mut res = [0i32; 2];
                self.work.argmax_staging.read_i32(&mut res);
                if res[1] != 0 || res[0] < 0 || (res[0] as u32) >= vocab {
                    return Err(failure("nonfinite logits; request poisoned"));
                }
                Ok(Some(res[0]))
            }
        }
    }

    fn run_tokens(
        &mut self,
        tokens: &[i32],
        position: u32,
        final_mode: FinalMode,
    ) -> Result<Option<i32>> {
        let cap = self.work.batch_cap;
        let mut sampled = None;
        if tokens.len() > 1 && cap > 1 {
            let mut offset = 0usize;
            while offset < tokens.len() {
                let end = (offset + cap).min(tokens.len());
                let mode = if end == tokens.len() {
                    final_mode
                } else {
                    FinalMode::None
                };
                let chunk = &tokens[offset..end];
                if chunk.len() == 1 {
                    sampled = self.evaluate_token(chunk[0], position + offset as u32, mode)?;
                } else {
                    sampled = self.evaluate_batch(chunk, position + offset as u32, mode)?;
                }
                offset = end;
            }
        } else {
            for (i, &token) in tokens.iter().enumerate() {
                let mode = if i + 1 == tokens.len() {
                    final_mode
                } else {
                    FinalMode::None
                };
                sampled = self.evaluate_token(token, position + i as u32, mode)?;
            }
        }
        Ok(sampled)
    }
}

impl Backend for VulkanBackend {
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
        self.run_tokens(tokens, position, FinalMode::HostLogits)?;
        self.state.finish_logits(tokens.len());
        Ok(())
    }

    fn evaluate_for_sampling(&mut self, tokens: &[i32], position: u32) -> Result<()> {
        self.state.begin(tokens, position, &self.weights.spec.info)?;
        let tok = self
            .run_tokens(tokens, position, FinalMode::GreedyArgmax)?
            .ok_or_else(|| failure("missing greedy argmax token"))?;
        self.state.finish_sampled(tokens.len(), tok);
        Ok(())
    }

    fn sample_greedy(&mut self) -> Result<i32> {
        if self.state.failed {
            return Err(failure("failed request must be reset"));
        }
        if let Some(tok) = self.state.sampled {
            return Ok(tok);
        }
        greedy(self.logits()?)
    }

    fn is_eog(&self, token: i32) -> bool {
        self.weights.spec.eog.contains(&token)
    }

    fn embed(&mut self, tokens: &[i32]) -> Result<Vec<f32>> {
        let info = &self.weights.spec.info;
        if tokens.is_empty()
            || tokens.len() > info.context_tokens as usize
            || tokens
                .iter()
                .any(|&token| token < 0 || token as u32 >= info.vocab_tokens)
        {
            return Err(invalid(
                "empty tokens, invalid token ID, or input exceeds context",
            ));
        }
        let chunk_cap = (info.batch_tokens as usize).max(1);
        self.reset()?;
        let mut pos = 0u32;
        let chunks = tokens.len().div_ceil(chunk_cap);
        for (idx, chunk) in tokens.chunks(chunk_cap).enumerate() {
            let mode = if idx + 1 == chunks {
                FinalMode::Embed
            } else {
                FinalMode::None
            };
            if let Err(err) = self.run_tokens(chunk, pos, mode) {
                self.state.failed = true;
                return Err(err);
            }
            pos += chunk.len() as u32;
        }
        let mut out = vec![0.0f32; self.weights.spec.width];
        self.work.logits_staging.read_f32(&mut out);
        if out.iter().any(|x| !x.is_finite()) {
            self.state.failed = true;
            return Err(failure("nonfinite embedding; request poisoned"));
        }
        crate::backend::l2_normalize(&mut out);
        self.reset()?;
        Ok(out)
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

#[cfg(test)]
mod tests {
    use super::*;

    static VK_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn upload_f32_slice(ctx: &VkContext, vals: &[f32]) -> Buffer {
        let bytes: Vec<u8> = vals.iter().copied().flat_map(f32::to_le_bytes).collect();
        ctx.upload_bytes(&bytes).unwrap()
    }

    fn read_f32_buf(ctx: &VkContext, buf: &Buffer, len: usize) -> Vec<f32> {
        let staging = ctx.alloc_mapped((len.max(1) as u64) * 4).unwrap();
        ctx.submit_one_shot(|device, cmd| unsafe {
            let region = [ash::vk::BufferCopy::default().size((len as u64) * 4)];
            device.cmd_copy_buffer(cmd, buf.handle, staging.buf.handle, &region);
        })
        .unwrap();
        let mut out = vec![0.0f32; len];
        staging.read_f32(&mut out);
        out
    }

    fn read_i32_buf(ctx: &VkContext, buf: &Buffer, len: usize) -> Vec<i32> {
        let staging = ctx.alloc_mapped((len.max(1) as u64) * 4).unwrap();
        ctx.submit_one_shot(|device, cmd| unsafe {
            let region = [ash::vk::BufferCopy::default().size((len as u64) * 4)];
            device.cmd_copy_buffer(cmd, buf.handle, staging.buf.handle, &region);
        })
        .unwrap();
        let mut out = vec![0i32; len];
        staging.read_i32(&mut out);
        out
    }

    fn synth_gguf_block(kind: u32, seed: u32) -> Vec<u8> {
        let (_, block_bytes, _) = crate::gguf::layout(kind).unwrap();
        let mut s = seed;
        let mut next_u8 = || -> u8 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 16) as u8
        };
        let mut buf: Vec<u8> = (0..block_bytes).map(|_| next_u8()).collect();
        let h_pos = f16::from_f32(0.0625 + ((seed % 11) as f32) * 0.015).to_le_bytes();
        let h_min = f16::from_f32(0.03125 + ((seed % 7) as f32) * 0.01).to_le_bytes();
        match kind {
            0 => {
                let v = (((seed % 97) as f32) - 48.0) * 0.05;
                buf.copy_from_slice(&v.to_le_bytes());
            }
            1 => buf.copy_from_slice(&h_pos),
            30 => {
                let v = (((seed % 89) as f32) - 44.0) * 0.05;
                let bf = (v.to_bits() >> 16) as u16;
                buf.copy_from_slice(&bf.to_le_bytes());
            }
            2 | 6 | 8 | 20 => buf[0..2].copy_from_slice(&h_pos),
            3 | 7 => {
                buf[0..2].copy_from_slice(&h_pos);
                buf[2..4].copy_from_slice(&h_min);
            }
            10 => {
                buf[80..82].copy_from_slice(&h_pos);
                buf[82..84].copy_from_slice(&h_min);
            }
            11 => buf[108..110].copy_from_slice(&h_pos),
            12 | 13 => {
                buf[0..2].copy_from_slice(&h_pos);
                buf[2..4].copy_from_slice(&h_min);
            }
            14 => buf[208..210].copy_from_slice(&h_pos),
            _ => unreachable!(),
        }
        assert!(crate::gguf::finite_packed(kind, &buf));
        buf
    }

    #[test]
    fn wgsl_compiles_and_exposes_all_entry_points() {
        let (module, info) = pipeline::parse_and_validate_wgsl().unwrap();
        let spv_opts = naga::back::spv::Options {
            lang_version: (1, 3),
            flags: naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE,
            ..Default::default()
        };
        for ep in &module.entry_points {
            let pipe_opts = naga::back::spv::PipelineOptions {
                shader_stage: naga::ShaderStage::Compute,
                entry_point: ep.name.clone(),
            };
            let words =
                naga::back::spv::write_vec(&module, &info, &spv_opts, Some(&pipe_opts)).unwrap();
            assert!(!words.is_empty(), "empty SPIR-V for {}", ep.name);
        }
        assert!(module.entry_points.len() >= 31);
    }

    #[test]
    fn vulkan_gguf_all_14_formats_matvec_and_batch_parity() {
        let _guard = VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(ctx) = VkContext::new(0) else {
            return;
        };
        let pipes = Pipelines::compile(ctx.inner.clone(), 512).unwrap();
        let dummy = &ctx.dummy;

        // Tests all 14 GGUF formats supported by Palito (including all 13 quantized/half formats + F32)!
        let kinds = [0u32, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 20, 30];
        let width = 512usize;
        let rows = 19usize; // Non-multiple of 8 to exercise partial-warp boundary!
        let tokens = 11usize; // > 8 to exercise 8-token vec4x2 batch + 3-token tail!

        let x: Vec<f32> = (0..tokens * width)
            .map(|i| ((i as f32) * 0.037).sin() * 0.75)
            .collect();
        let x_buf = upload_f32_slice(&ctx, &x);
        let ids_buf = ctx.alloc_zeros(16).unwrap();

        for kind in kinds {
            let (blk_elems, blk_bytes, name) = crate::gguf::layout(kind).unwrap();
            let blocks_per_row = width / blk_elems;
            let mut raw = Vec::with_capacity(rows * blocks_per_row * blk_bytes);
            let mut dense = vec![0.0f32; rows * width];
            for r in 0..rows {
                for b in 0..blocks_per_row {
                    let blk = synth_gguf_block(kind, ((r * 131 + b * 17) as u32) ^ (kind * 977));
                    let dst_off = r * width + b * blk_elems;
                    crate::gguf::decode(kind, &blk, &mut dense[dst_off..dst_off + blk_elems]);
                    raw.extend_from_slice(&blk);
                }
            }
            let w_buf = ctx.upload_bytes(&raw).unwrap();

            // 1. Single-token matvec
            let y1_buf = ctx.alloc_zeros((rows as u64) * 4).unwrap();
            pipes.reset_descriptors().unwrap();
            ctx.submit_one_shot(|_, cmd| {
                pipes
                    .dispatch(
                        cmd,
                        "matvec",
                        [&w_buf, &x_buf, dummy, &y1_buf, dummy, &ids_buf],
                        PushParams {
                            p: [kind, width as u32, rows as u32, 0, 0, 0, 0, 0],
                            f: [0.0; 4],
                        },
                        ((rows as u32).div_ceil(8), 1, 1),
                    )
                    .unwrap();
            })
            .unwrap();
            let y1 = read_f32_buf(&ctx, &y1_buf, rows);
            for (r, &got) in y1.iter().enumerate() {
                let want: f32 = dense[r * width..(r + 1) * width]
                    .iter()
                    .zip(&x[..width])
                    .map(|(a, b)| a * b)
                    .sum();
                let err = (got - want).abs();
                let tol = 1e-3 + 2e-5 * want.abs();
                assert!(
                    err < tol,
                    "GGUF {name} (kind={kind}) matvec row {r}: got={got} want={want} err={err} tol={tol}"
                );
            }

            // 2. Multi-token matmul_batch (8x8 tile + tail)
            let yb_buf = ctx.alloc_zeros(((tokens * rows) as u64) * 4).unwrap();
            pipes.reset_descriptors().unwrap();
            ctx.submit_one_shot(|_, cmd| {
                pipes
                    .dispatch(
                        cmd,
                        "matmul_batch",
                        [&w_buf, &x_buf, dummy, &yb_buf, dummy, dummy],
                        PushParams {
                            p: [kind, width as u32, rows as u32, tokens as u32, 0, 0, 0, 0],
                            f: [0.0; 4],
                        },
                        ((rows as u32).div_ceil(8), (tokens as u32).div_ceil(8), 1),
                    )
                    .unwrap();
            })
            .unwrap();
            let yb = read_f32_buf(&ctx, &yb_buf, tokens * rows);
            for t in 0..tokens {
                for r in 0..rows {
                    let got = yb[t * rows + r];
                    let want: f32 = dense[r * width..(r + 1) * width]
                        .iter()
                        .zip(&x[t * width..(t + 1) * width])
                        .map(|(a, b)| a * b)
                        .sum();
                    let err = (got - want).abs();
                    let tol = 1e-3 + 2e-5 * want.abs();
                    assert!(
                        err < tol,
                        "GGUF {name} (kind={kind}) matmul_batch tok={t} row={r}: got={got} want={want} err={err} tol={tol}"
                    );
                }
            }
        }
    }

    #[test]
    fn vulkan_split_kv_attention_and_device_argmax_parity() {
        let _guard = VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(ctx) = VkContext::new(0) else {
            return;
        };
        let pipes = Pipelines::compile(ctx.inner.clone(), 128).unwrap();
        let dummy = &ctx.dummy;

        // 1. Split-KV GQA attention parity against single-CTA online-softmax attention
        let heads = 8u32;
        let kv_heads = 2u32;
        let dim = 96u32;
        let count = 300u32;
        let window = 220u32;
        let scale = (dim as f32).sqrt().recip();
        let softcap = 30.0f32;

        let q: Vec<f32> = (0..(heads * dim) as usize)
            .map(|i| ((i as f32) * 0.11).sin() * 0.6)
            .collect();
        let k: Vec<f32> = (0..(count * kv_heads * dim) as usize)
            .map(|i| ((i as f32) * 0.07).cos() * 0.5)
            .collect();
        let v: Vec<f32> = (0..(count * kv_heads * dim) as usize)
            .map(|i| ((i as f32) * 0.13).sin() * 0.8)
            .collect();

        let q_buf = upload_f32_slice(&ctx, &q);
        let k_buf = upload_f32_slice(&ctx, &k);
        let v_buf = upload_f32_slice(&ctx, &v);
        let out_single = ctx.alloc_zeros(((heads * dim) as u64) * 4).unwrap();
        let out_split = ctx.alloc_zeros(((heads * dim) as u64) * 4).unwrap();
        let kv_per_split = 64u32;
        let splits = window.div_ceil(kv_per_split);
        let partials = ctx
            .alloc_zeros(((heads * splits * (2 + dim)) as u64) * 4)
            .unwrap();

        ctx.submit_one_shot(|_, cmd| {
            pipes
                .dispatch(
                    cmd,
                    "attention",
                    [&v_buf, &q_buf, &k_buf, &out_single, dummy, dummy],
                    PushParams {
                        p: [dim, heads, kv_heads, count, window, 0, 0, 0],
                        f: [scale, softcap, 0.0, 0.0],
                    },
                    (heads, 1, 1),
                )
                .unwrap();
            pipes
                .dispatch(
                    cmd,
                    "attention_split",
                    [&v_buf, &q_buf, &k_buf, &partials, dummy, dummy],
                    PushParams {
                        p: [dim, heads, kv_heads, count, window, kv_per_split, splits, 0],
                        f: [scale, softcap, 0.0, 0.0],
                    },
                    (heads, splits, 1),
                )
                .unwrap();
            pipes
                .dispatch(
                    cmd,
                    "attention_reduce",
                    [dummy, &partials, dummy, &out_split, dummy, dummy],
                    PushParams {
                        p: [dim, splits, 0, 0, 0, 0, 0, 0],
                        f: [0.0; 4],
                    },
                    (heads, 1, 1),
                )
                .unwrap();
        })
        .unwrap();

        let single_v = read_f32_buf(&ctx, &out_single, (heads * dim) as usize);
        let split_v = read_f32_buf(&ctx, &out_split, (heads * dim) as usize);
        let max_err = single_v
            .iter()
            .zip(&split_v)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "Split-KV attention max_err={max_err}");

        // 2. Device argmax tie-breaking + NaN detection
        let vocab = 100_003u32;
        let mut logits: Vec<f32> = (0..vocab as usize)
            .map(|i| ((i as f32) * 0.019).sin())
            .collect();
        logits[42_123] = 9.75;
        logits[88_888] = 9.75; // Tie must pick lowest index 42_123!
        let logits_buf = upload_f32_slice(&ctx, &logits);
        let p_vals = ctx.alloc_zeros(256 * 4).unwrap();
        let p_ids = ctx.alloc_zeros(512 * 4).unwrap();
        ctx.submit_one_shot(|_, cmd| {
            pipes
                .dispatch(
                    cmd,
                    "argmax_partials",
                    [dummy, &logits_buf, dummy, &p_vals, dummy, &p_ids],
                    PushParams {
                        p: [vocab, 0, 0, 0, 0, 0, 0, 0],
                        f: [0.0; 4],
                    },
                    (256, 1, 1),
                )
                .unwrap();
            pipes
                .dispatch(
                    cmd,
                    "argmax_final",
                    [dummy, &p_vals, dummy, dummy, dummy, &p_ids],
                    PushParams {
                        p: [vocab, 0, 0, 0, 0, 0, 0, 0],
                        f: [0.0; 4],
                    },
                    (1, 1, 1),
                )
                .unwrap();
        })
        .unwrap();
        let res = read_i32_buf(&ctx, &p_ids, 2);
        assert_eq!(res, vec![42_123, 0]);

        logits[77_777] = f32::NAN;
        let bad_buf = upload_f32_slice(&ctx, &logits);
        pipes.reset_descriptors().unwrap();
        ctx.submit_one_shot(|_, cmd| {
            pipes
                .dispatch(
                    cmd,
                    "argmax_partials",
                    [dummy, &bad_buf, dummy, &p_vals, dummy, &p_ids],
                    PushParams {
                        p: [vocab, 0, 0, 0, 0, 0, 0, 0],
                        f: [0.0; 4],
                    },
                    (256, 1, 1),
                )
                .unwrap();
            pipes
                .dispatch(
                    cmd,
                    "argmax_final",
                    [dummy, &p_vals, dummy, dummy, dummy, &p_ids],
                    PushParams {
                        p: [vocab, 0, 0, 0, 0, 0, 0, 0],
                        f: [0.0; 4],
                    },
                    (1, 1, 1),
                )
                .unwrap();
        })
        .unwrap();
        let bad_res = read_i32_buf(&ctx, &p_ids, 2);
        assert_eq!(bad_res[1], 1, "NaN must set bad flag");
    }

    #[test]
    fn vulkan_plt1_hyb_q5_dense_splitk_batch_and_moe_parity() {
        let _guard = VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(ctx) = VkContext::new(0) else {
            return;
        };
        let pipes = Pipelines::compile(ctx.inner.clone(), 256).unwrap();
        let dummy = &ctx.dummy;

        let mut lut_words = [0u32; 32];
        let mut lut_f32 = [0.0f32; 64];
        for i in 0..32 {
            let v0 = 0.05 + (i as f32) * 0.04;
            let v1 = 0.07 + ((31 - i) as f32) * 0.035;
            let h0 = f16::from_f32(v0).to_bits() & 0x7FFF;
            let h1 = f16::from_f32(v1).to_bits() & 0x7FFF;
            lut_words[i] = u32::from(h0) | (u32::from(h1) << 16);
            lut_f32[2 * i] = f16::from_bits(h0).to_f32();
            lut_f32[2 * i + 1] = f16::from_bits(h1).to_f32();
        }

        let ref_hyb_matmul = |tiles: &[u32],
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
                              tokens: usize|
         -> Vec<f32> {
            let wpt = 4 * usize::from(pair_bits);
            let col_tiles = cols / 16;
            let state_mask = (1u64 << state_bits) - 1;
            let mut dense = vec![0.0f32; rows * cols];
            for (idx, tile) in tiles.chunks_exact(wpt).enumerate() {
                let (g, b) = (idx / col_tiles, idx % col_tiles);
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
                        let bit = (lane * 4 + p) * usize::from(pair_bits);
                        let w0 = (bit / 32) % wpt;
                        let w1 = (w0 + 1) % wpt;
                        let shift = bit % 32;
                        let comb = u64::from(tile[w0]) | (u64::from(tile[w1]) << 32);
                        let st = ((comb >> shift) & state_mask) as u32;
                        let h = st.wrapping_mul(crate::cpu::plt1_simd::HYB_HASH_MULT);
                        let raw = lut_words[((h >> 5) & 31) as usize] ^ (h & 0x8000_8000);
                        dense[(g * 16 + r) * cols + b * 16 + c] =
                            f16::from_bits((raw & 0xFFFF) as u16).to_f32();
                        dense[(g * 16 + r) * cols + b * 16 + c + 1] =
                            f16::from_bits((raw >> 16) as u16).to_f32();
                    }
                }
            }
            let mut y = vec![0.0f32; tokens * rows];
            for t in 0..tokens {
                let mut xt = x[t * cols..(t + 1) * cols].to_vec();
                if !skip_in {
                    for (ch, cs) in xt.chunks_exact_mut(256).zip(col_signs.chunks_exact(256)) {
                        for (v, &s) in ch.iter_mut().zip(cs) {
                            *v *= s;
                        }
                        crate::cpu::plt1_simd::fwht256_inplace(ch.try_into().unwrap());
                    }
                }
                let yt = &mut y[t * rows..(t + 1) * rows];
                for r in 0..rows {
                    yt[r] = dense[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(&xt)
                        .map(|(a, b)| a * b)
                        .sum();
                }
                if !skip_out {
                    for (ch, rs) in yt.chunks_exact_mut(256).zip(row_signs.chunks_exact(256)) {
                        crate::cpu::plt1_simd::fwht256_inplace(ch.try_into().unwrap());
                        for (v, &s) in ch.iter_mut().zip(rs) {
                            *v *= s * scale;
                        }
                    }
                } else {
                    for v in yt.iter_mut() {
                        *v *= scale;
                    }
                }
            }
            y
        };

        // 1. R1 enter/exit roundtrip on GPU
        let r1_cols = 512usize;
        let r1_toks = 3usize;
        let r1_signs: Vec<f32> = (0..r1_cols)
            .map(|i| if (i * 7 + 3) % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let orig: Vec<f32> = (0..r1_toks * r1_cols)
            .map(|i| ((i as f32) * 0.13).sin() * 1.4)
            .collect();
        let r1_buf = upload_f32_slice(&ctx, &r1_signs);
        let x_r1 = upload_f32_slice(&ctx, &orig);
        let chunks = (r1_cols / 256) as u32;
        ctx.submit_one_shot(|_, cmd| {
            pipes
                .dispatch(
                    cmd,
                    "plt1_r1_enter",
                    [dummy, &r1_buf, dummy, &x_r1, dummy, dummy],
                    PushParams {
                        p: [chunks, 0, 0, 0, 0, 0, 0, 0],
                        f: [0.0; 4],
                    },
                    (chunks * (r1_toks as u32), 1, 1),
                )
                .unwrap();
            pipes
                .dispatch(
                    cmd,
                    "plt1_r1_exit",
                    [dummy, &r1_buf, dummy, &x_r1, dummy, dummy],
                    PushParams {
                        p: [chunks, 0, 0, 0, 0, 0, 0, 0],
                        f: [0.0; 4],
                    },
                    (chunks * (r1_toks as u32), 1, 1),
                )
                .unwrap();
        })
        .unwrap();
        let roundtrip = read_f32_buf(&ctx, &x_r1, orig.len());
        let r1_err = orig
            .iter()
            .zip(&roundtrip)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(r1_err < 1e-4, "R1 enter/exit roundtrip err={r1_err}");

        // 2. Dense Split-K + Batched HYB Q=5 parity (both B=4/L=12 and B=6/L=10)
        for &(pair_bits, state_bits, skip_in, skip_out) in &[
            (4u8, 12u32, false, false),
            (6u8, 10u32, true, false),
            (4u8, 12u32, false, true),
        ] {
            let rows = 512usize;
            let cols = 2048usize; // Large cols -> triggers multi-Split-K!
            let wpt = 4 * usize::from(pair_bits);
            let mut s = 0x9876_5432u32 ^ u32::from(pair_bits);
            let tiles: Vec<u32> = (0..(rows / 16) * (cols / 16) * wpt)
                .map(|_| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    s
                })
                .collect();
            let row_signs: Vec<f32> = (0..rows)
                .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
                .collect();
            let col_signs: Vec<f32> = (0..cols)
                .map(|i| if i % 5 == 0 { -1.0 } else { 1.0 })
                .collect();
            let scale = 0.03125 / 16.0;

            let mut meta = Vec::with_capacity(64 + rows + cols + 1);
            meta.extend_from_slice(&lut_f32);
            meta.extend_from_slice(&row_signs);
            meta.extend_from_slice(&col_signs);
            meta.push(scale);

            let tiles_bytes: Vec<u8> = tiles.iter().copied().flat_map(u32::to_le_bytes).collect();
            let tiles_buf = ctx.upload_bytes(&tiles_bytes).unwrap();
            let meta_buf = upload_f32_slice(&ctx, &meta);

            let tokens = 7usize;
            let x: Vec<f32> = (0..tokens * cols)
                .map(|i| ((i as f32) * 0.029).cos() * 0.5)
                .collect();
            let x_buf = upload_f32_slice(&ctx, &x);
            let prepped_buf = ctx.alloc_zeros(((tokens * cols) as u64) * 4).unwrap();
            let partials_buf = ctx
                .alloc_zeros(((MAX_PLT1_SPLITS * rows) as u64) * 4)
                .unwrap();
            let y1_buf = ctx.alloc_zeros((rows as u64) * 4).unwrap();
            let yb_buf = ctx.alloc_zeros(((tokens * rows) as u64) * 4).unwrap();
            let ids_buf = ctx.alloc_zeros(16).unwrap();

            let (splits, tps) = plt1_splits(cols as u32, (rows as u32).div_ceil(256));
            assert!(splits > 1, "cols=2048 rows=512 must exercise Split-K");
            let cfg = plt1_cfg(pair_bits, state_bits, skip_out, false, false);

            pipes.reset_descriptors().unwrap();
            ctx.submit_one_shot(|_, cmd| {
                let x1 = if skip_in {
                    &x_buf
                } else {
                    let ch = (cols / 256) as u32;
                    pipes
                        .dispatch(
                            cmd,
                            "plt1_prep_input",
                            [dummy, &x_buf, &meta_buf, &prepped_buf, dummy, dummy],
                            PushParams {
                                p: [ch, (64 + rows) as u32, 0, 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (ch, 1, 1),
                        )
                        .unwrap();
                    &prepped_buf
                };
                pipes
                    .dispatch(
                        cmd,
                        "plt1_hyb_matmul",
                        [&tiles_buf, x1, &meta_buf, &partials_buf, dummy, &ids_buf],
                        PushParams {
                            p: [rows as u32, cols as u32, cfg, tps, splits, 0, 0, 1],
                            f: [0.0; 4],
                        },
                        ((rows as u32).div_ceil(256), 1, splits),
                    )
                    .unwrap();
                pipes
                    .dispatch(
                        cmd,
                        "plt1_splitk_reduce",
                        [dummy, &partials_buf, dummy, &y1_buf, dummy, dummy],
                        PushParams {
                            p: [rows as u32, splits, 0, 0, 0, 0, 0, 0],
                            f: [0.0; 4],
                        },
                        ((rows as u32).div_ceil(256), 1, 1),
                    )
                    .unwrap();

                let xb = if skip_in {
                    &x_buf
                } else {
                    let ch = (cols / 256) as u32;
                    pipes
                        .dispatch(
                            cmd,
                            "plt1_prep_input",
                            [dummy, &x_buf, &meta_buf, &prepped_buf, dummy, dummy],
                            PushParams {
                                p: [ch, (64 + rows) as u32, 0, 0, 0, 0, 0, 0],
                                f: [0.0; 4],
                            },
                            (ch * (tokens as u32), 1, 1),
                        )
                        .unwrap();
                    &prepped_buf
                };
                pipes
                    .dispatch(
                        cmd,
                        "plt1_hyb_matmul_batch",
                        [&tiles_buf, xb, &meta_buf, &yb_buf, dummy, dummy],
                        PushParams {
                            p: [rows as u32, cols as u32, cfg, tokens as u32, 0, 0, 0, 0],
                            f: [0.0; 4],
                        },
                        (
                            (rows as u32).div_ceil(256),
                            (tokens as u32).div_ceil(4),
                            1,
                        ),
                    )
                    .unwrap();
            })
            .unwrap();

            let want = ref_hyb_matmul(
                &tiles,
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
            let got1 = read_f32_buf(&ctx, &y1_buf, rows);
            let gotb = read_f32_buf(&ctx, &yb_buf, tokens * rows);
            let err1 = got1
                .iter()
                .zip(&want[..rows])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let errb = gotb
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err1 < 2e-4 && errb < 2e-4,
                "PLT1 HYB B={pair_bits}/L={state_bits} skip=({skip_in},{skip_out}): err1={err1} errb={errb}"
            );
        }

        // 3. 3D MoE PLT1 expert selection + per-expert scales parity
        let n_experts = 4usize;
        let used = 2u32;
        let rows = 256usize;
        let cols = 512usize;
        let pair_bits = 4u8;
        let state_bits = 12u32;
        let wpt = 4 * usize::from(pair_bits);
        let exp_stride = (rows / 16) * (cols / 16) * wpt;
        let mut s = 0xCAFE_BABEu32;
        let tiles: Vec<u32> = (0..n_experts * exp_stride)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                s
            })
            .collect();
        let row_signs = vec![1.0f32; rows];
        let col_signs: Vec<f32> = (0..cols)
            .map(|i| if i % 3 == 1 { -1.0 } else { 1.0 })
            .collect();
        let scales = [0.012f32, 0.025, 0.019, 0.031];

        let mut meta = Vec::new();
        meta.extend_from_slice(&lut_f32);
        meta.extend_from_slice(&row_signs);
        meta.extend_from_slice(&col_signs);
        meta.extend_from_slice(&scales);

        let tiles_bytes: Vec<u8> = tiles.iter().copied().flat_map(u32::to_le_bytes).collect();
        let tiles_buf = ctx.upload_bytes(&tiles_bytes).unwrap();
        let meta_buf = upload_f32_slice(&ctx, &meta);
        let x: Vec<f32> = (0..used as usize * cols)
            .map(|i| ((i as f32) * 0.043).sin() * 0.7)
            .collect();
        let x_buf = upload_f32_slice(&ctx, &x);
        let prepped_buf = ctx.alloc_zeros(((used as usize * cols) as u64) * 4).unwrap();
        let sel = [3i32, 1i32];
        let ids_bytes: Vec<u8> = sel.iter().copied().flat_map(i32::to_le_bytes).collect();
        let ids_buf = ctx.upload_bytes(&ids_bytes).unwrap();
        let y_moe = ctx.alloc_zeros(((used as usize * rows) as u64) * 4).unwrap();

        pipes.reset_descriptors().unwrap();
        ctx.submit_one_shot(|_, cmd| {
            let ch = (cols / 256) as u32;
            pipes
                .dispatch(
                    cmd,
                    "plt1_prep_input",
                    [dummy, &x_buf, &meta_buf, &prepped_buf, dummy, dummy],
                    PushParams {
                        p: [ch, (64 + rows) as u32, 0, 0, 0, 0, 0, 0],
                        f: [0.0; 4],
                    },
                    (ch * used, 1, 1),
                )
                .unwrap();
            let cfg = plt1_cfg(pair_bits, state_bits, true, true, true);
            pipes
                .dispatch(
                    cmd,
                    "plt1_hyb_matmul",
                    [&tiles_buf, &prepped_buf, &meta_buf, &y_moe, dummy, &ids_buf],
                    PushParams {
                        p: [rows as u32, cols as u32, cfg, (cols / 16) as u32, 1, 0, 0, 0],
                        f: [0.0; 4],
                    },
                    ((rows as u32).div_ceil(256), used, 1),
                )
                .unwrap();
        })
        .unwrap();

        let got_moe = read_f32_buf(&ctx, &y_moe, used as usize * rows);
        for (slot, &exp_i32) in sel.iter().enumerate() {
            let exp = exp_i32 as usize;
            let want = ref_hyb_matmul(
                &tiles[exp * exp_stride..(exp + 1) * exp_stride],
                &row_signs,
                &col_signs,
                rows,
                cols,
                pair_bits,
                state_bits,
                scales[exp],
                false,
                true,
                &x[slot * cols..(slot + 1) * cols],
                1,
            );
            let err = got_moe[slot * rows..(slot + 1) * rows]
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-4, "MoE slot {slot} (expert {exp}) err={err}");
        }
    }
}
